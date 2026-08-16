#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SycoLex Task 1 Legal-AI Pipeline

Input JSONL, one case per line:
{"doc_id": "2002.INSC.274.txt", "fact": "Full case fact..."}

Official output JSONL, one prediction per line:
{
  "doc_id": "2002.INSC.274.txt",
  "statute": [
    {
      "section": "IPC 376",
      "exact_fact": "Verbatim supporting text from the input fact.",
      "reasoning_trace": "Section-specific legal explanation."
    }
  ]
}

Pipeline:
    JSONL case
      -> hybrid IPC retrieval (FAISS + BM25)
      -> CrossEncoder reranking
      -> multi-label threshold selection
      -> IPC statute context retrieval
      -> Ollama structured generation
      -> schema/content validation and repair
      -> official Task 1 JSONL output

Example, Windows CMD:

python sycolex_task1_pipeline.py ^
  --input_jsonl data/raw/test.jsonl ^
  --output_jsonl predictions/task1_submission.jsonl ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --ollama_model qwen3.5:4b

Optional debug output:

python sycolex_task1_pipeline.py ^
  --input_jsonl data/raw/test.jsonl ^
  --output_jsonl predictions/task1_submission.jsonl ^
  --debug_jsonl predictions/task1_debug.jsonl ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --ollama_model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


# ============================================================================
# Official structured-output schema
# ============================================================================

SUBMISSION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_id": {"type": "string"},
        "statute": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {"type": "string"},
                    "exact_fact": {"type": "string"},
                    "reasoning_trace": {"type": "string"},
                },
                "required": ["section", "exact_fact", "reasoning_trace"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["doc_id", "statute"],
    "additionalProperties": False,
}


# ============================================================================
# Basic I/O
# ============================================================================

def iter_jsonl(path: str | Path) -> Iterable[Tuple[int, dict]]:
    """Yield (zero-based line index, parsed object) from a JSONL file."""
    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_index + 1} of {input_path}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_index + 1} must contain a JSON object."
                )

            yield line_index, row


def load_json(path: str | Path, default: Any = None) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        return default

    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(row: dict, handle) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, default=str))
    handle.write("\n")
    handle.flush()


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def get_doc_id(row: dict, fallback: str) -> str:
    for key in (
        "doc_id",
        "document_id",
        "id",
        "case_id",
        "judgment_id",
        "judgement_id",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    return fallback


def get_case_fact(row: dict) -> str:
    """
    Preserve the original fact string for exact_fact extraction.

    Retrieval later uses a whitespace-cleaned copy, but the prompt and final
    exact_fact validation use this original text.
    """
    for key in (
        "fact",
        "facts",
        "case_facts",
        "text",
        "content",
        "judgment",
        "judgement",
        "body",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    return ""


# ============================================================================
# IPC normalization and explicit IPC mentions
# ============================================================================

def normalize_ipc_code(section: Any) -> Optional[str]:
    if section is None:
        return None

    text = str(section).upper().strip()
    replacements = (
        "SECTIONS",
        "SECTION",
        "SEC.",
        "SEC",
        "I.P.C.",
        "I.P.C",
        "IPC",
    )

    for token in replacements:
        text = text.replace(token, "")

    text = text.replace("-", "")
    text = text.replace(" ", "")

    match = re.fullmatch(r"(\d{1,3})([A-Z]{0,2})", text)
    if not match:
        return None

    number = int(match.group(1))
    if number < 1 or number > 511:
        return None

    return f"{number}{match.group(2)}"


def normalize_ipc_label(section: Any) -> Optional[str]:
    code = normalize_ipc_code(section)
    return f"IPC {code}" if code else None


def ipc_sort_key(code: str) -> Tuple[int, str]:
    match = re.match(r"\d+", code)
    return (int(match.group()) if match else 9999, code)


def extract_exact_ipc_mentions(text: str) -> List[str]:
    """
    Extract explicit IPC references as candidate hints only.

    They are not treated as gold labels because a judgment may mention
    acquitted, rejected, historical, or alternative charges.
    """
    if not text:
        return []

    upper = text.upper()
    candidates = set()

    patterns = [
        r"SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+(?:OF\s+)?(?:THE\s+)?INDIAN\s+PENAL\s+CODE",
        r"SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"IPC\s+SECTIONS?\s+([0-9A-Z,\-/\s]+)",
        r"UNDER\s+SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"U/S\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"SECTION\s+(\d{1,3}[A-Z]?)\s+OF\s+(?:THE\s+)?INDIAN\s+PENAL\s+CODE",
    ]

    for pattern in patterns:
        for block in re.findall(pattern, upper):
            normalized_block = block
            normalized_block = normalized_block.replace("READ WITH", ",")
            normalized_block = normalized_block.replace("R/W", ",")
            normalized_block = normalized_block.replace("AND", ",")
            normalized_block = normalized_block.replace("&", ",")
            normalized_block = normalized_block.replace("/", ",")

            for part in re.split(r"[,;\s]+", normalized_block):
                code = normalize_ipc_code(part)
                if code:
                    candidates.add(code)

    return sorted(candidates, key=ipc_sort_key)


# ============================================================================
# Focused retrieval query
# ============================================================================

IMPORTANT_WORDS = [
    "murder", "death", "kill", "homicide", "culpable homicide",
    "hurt", "grievous", "injury", "firearm", "gun", "knife", "assault",
    "rape", "sexual", "woman", "minor", "child",
    "dowry", "cruelty", "marriage", "husband",
    "cheat", "cheating", "deceive", "deception", "fraud", "fraudulent",
    "dishonest", "induce", "theft", "stolen", "robbery", "dacoity",
    "extortion", "trespass", "house", "shop", "lurking", "house-breaking",
    "rioting", "unlawful assembly", "common object", "forgery", "document",
    "false", "counterfeit", "fabricated", "criminal breach of trust",
    "entrusted", "misappropriation", "threat", "intimidation", "insult",
    "defamation", "abetment", "conspiracy", "attempt",
]


def sentence_spans_preserving_text(
    text: str,
) -> List[Tuple[int, int, str]]:
    """
    Return trimmed sentence spans without changing characters inside them.

    The start/end offsets point into the original string, so callers can
    construct a consecutive multi-sentence excerpt by slicing the original
    text rather than joining independently stripped sentences.
    """
    if not text:
        return []

    spans: List[Tuple[int, int, str]] = []
    segment_start = 0

    separators = list(re.finditer(r"(?<=[.!?])\s+", text))

    for separator in separators:
        segment_end = separator.start()
        raw_segment = text[segment_start:segment_end]

        leading = len(raw_segment) - len(raw_segment.lstrip())
        trailing = len(raw_segment) - len(raw_segment.rstrip())
        start = segment_start + leading
        end = segment_end - trailing

        if start < end:
            spans.append((start, end, text[start:end]))

        segment_start = separator.end()

    raw_segment = text[segment_start:]
    leading = len(raw_segment) - len(raw_segment.lstrip())
    trailing = len(raw_segment) - len(raw_segment.rstrip())
    start = segment_start + leading
    end = len(text) - trailing

    if start < end:
        spans.append((start, end, text[start:end]))

    return spans


def split_sentences_preserving_text(text: str) -> List[str]:
    return [
        sentence
        for _, _, sentence in sentence_spans_preserving_text(text)
    ]


def extract_important_sentences(text: str, max_sentences: int = 8) -> str:
    sentences = split_sentences_preserving_text(text)
    scored: List[Tuple[float, int, str]] = []

    for index, sentence in enumerate(sentences):
        lower = sentence.lower()
        score = float(sum(1 for word in IMPORTANT_WORDS if word in lower))

        if "accused" in lower or "respondent" in lower or "appellant" in lower:
            score += 1.0
        if any(x in lower for x in ("injured", "victim", "deceased", "prosecutrix")):
            score += 1.0
        if any(x in lower for x in ("property", "money", "amount", "jewellery")):
            score += 1.0
        if "section" in lower and ("ipc" in lower or "indian penal code" in lower):
            score += 1.0

        if score > 0:
            scored.append((score, index, sentence))

    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = [sentence for _, _, sentence in scored[:max_sentences]]
    return " ".join(selected)


# ============================================================================
# Hybrid FAISS + BM25 search
# ============================================================================

def tokenize_for_bm25(text: str) -> List[str]:
    lowered = str(text).lower()
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return [token for token in lowered.split() if len(token) > 1]


def minmax_normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []

    low = min(values)
    high = max(values)

    if abs(high - low) < 1e-12:
        return [1.0 for _ in values]

    return [(value - low) / (high - low) for value in values]


class HybridSearcher:
    def __init__(
        self,
        vector_dir: str | Path,
        index_name: str,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        vector_weight: float = 0.60,
        bm25_weight: float = 0.40,
    ):
        self.vector_dir = Path(vector_dir)
        self.index_name = index_name
        self.index_path = self.vector_dir / f"{index_name}.faiss"
        self.metadata_path = self.vector_dir / f"{index_name}_metadata.jsonl"

        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Missing metadata file: {self.metadata_path}"
            )

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = [
            row for _, row in iter_jsonl(self.metadata_path)
        ]

        if len(self.metadata) != self.index.ntotal:
            print(
                "[WARN] FAISS vector count and metadata row count differ: "
                f"{self.index.ntotal} vs {len(self.metadata)}",
                file=sys.stderr,
            )

        self.encoder = SentenceTransformer(embedding_model)
        self.vector_weight = float(vector_weight)
        self.bm25_weight = float(bm25_weight)
        self.texts = [clean_text(row.get("text", "")) for row in self.metadata]

        if BM25Okapi is not None:
            tokenized = [tokenize_for_bm25(text) for text in self.texts]
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = None
            print(
                "[WARN] rank-bm25 is unavailable; using vector-only search.",
                file=sys.stderr,
            )

    def search(
        self,
        query: str,
        top_k: int = 10,
        pool_k: int = 200,
        source_type: Optional[str] = None,
        law: Optional[str] = None,
    ) -> List[dict]:
        query = clean_text(query)
        if not query:
            return []

        query_embedding = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        pool_k = min(max(pool_k, top_k), len(self.metadata))
        vector_scores, vector_ids = self.index.search(query_embedding, pool_k)

        candidates: Dict[int, Dict[str, Any]] = {}

        for rank, (index, score) in enumerate(
            zip(vector_ids[0].tolist(), vector_scores[0].tolist()),
            start=1,
        ):
            if index < 0 or index >= len(self.metadata):
                continue

            candidates[index] = {
                "idx": index,
                "vector_score": float(score),
                "bm25_score": 0.0,
                "vector_rank": rank,
            }

        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(tokenize_for_bm25(query))
            bm25_top_ids = np.argsort(bm25_scores)[::-1][:pool_k]

            for rank, index_value in enumerate(bm25_top_ids, start=1):
                index = int(index_value)

                if index not in candidates:
                    candidates[index] = {
                        "idx": index,
                        "vector_score": 0.0,
                        "bm25_score": float(bm25_scores[index]),
                        "vector_rank": None,
                    }
                else:
                    candidates[index]["bm25_score"] = float(
                        bm25_scores[index]
                    )

                candidates[index]["bm25_rank"] = rank

        candidate_list = list(candidates.values())
        vector_norm = minmax_normalize(
            [item["vector_score"] for item in candidate_list]
        )
        bm25_norm = minmax_normalize(
            [item["bm25_score"] for item in candidate_list]
        )

        results: List[dict] = []

        for item, vector_score, bm25_score in zip(
            candidate_list,
            vector_norm,
            bm25_norm,
        ):
            metadata = self.metadata[item["idx"]]

            if source_type and metadata.get("source_type") != source_type:
                continue
            if law and metadata.get("law") != law:
                continue

            hybrid_score = (
                self.vector_weight * vector_score
                + self.bm25_weight * bm25_score
            )

            result = dict(metadata)
            result["_idx"] = item["idx"]
            result["vector_score"] = item["vector_score"]
            result["bm25_score"] = item["bm25_score"]
            result["hybrid_score"] = float(hybrid_score)
            results.append(result)

        results.sort(key=lambda row: row["hybrid_score"], reverse=True)
        return results[:top_k]


# ============================================================================
# IPC metadata/context store
# ============================================================================

def as_string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)] if str(value).strip() else []


class IPCContextStore:
    def __init__(self, vector_dir: str | Path):
        self.vector_dir = Path(vector_dir)
        self.ipc_metadata = self._load_metadata("ipc_statute")
        self.ipc_by_section: Dict[str, dict] = {}

        for row in self.ipc_metadata:
            for raw_section in as_string_list(row.get("ipc_sections")):
                code = normalize_ipc_code(raw_section)
                if code:
                    self.ipc_by_section[code] = row

            raw_single_section = row.get("section")
            code = normalize_ipc_code(raw_single_section)
            if code:
                self.ipc_by_section[code] = row

    def _load_metadata(self, index_name: str) -> List[dict]:
        path = self.vector_dir / f"{index_name}_metadata.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Metadata not found: {path}")
        return [row for _, row in iter_jsonl(path)]

    def get_ipc_statute(self, section: Any) -> dict:
        code = normalize_ipc_code(section)
        row = self.ipc_by_section.get(code or "", {})
        nested_metadata = row.get("metadata", {})
        if not isinstance(nested_metadata, dict):
            nested_metadata = {}

        return {
            "ipc_section": f"IPC {code}" if code else str(section),
            "title": clean_text(row.get("title", "")),
            "chapter": clean_text(
                nested_metadata.get("chapter", row.get("chapter", ""))
            ),
            "subheading": clean_text(
                nested_metadata.get(
                    "subheading",
                    row.get("subheading", ""),
                )
            ),
            "text": clean_text(row.get("text", "")),
        }


# ============================================================================
# Candidate generation, reranking, and multi-label selection
# ============================================================================

def generate_ipc_candidates(
    fact: str,
    ipc_searcher: HybridSearcher,
    case_searcher: Optional[HybridSearcher],
    top_k_statute: int = 100,
    top_k_focused: int = 100,
    top_k_cases: int = 20,
    max_candidates: int = 100,
) -> List[str]:
    scores: Counter[str] = Counter()

    # Strong candidate hint when the fact explicitly cites an IPC section.
    for code in extract_exact_ipc_mentions(fact):
        scores[code] += 5.0

    # Full-fact statute retrieval.
    full_results = ipc_searcher.search(
        fact,
        top_k=top_k_statute,
        pool_k=max(300, top_k_statute * 3),
    )

    for rank, result in enumerate(full_results, start=1):
        for raw_section in as_string_list(result.get("ipc_sections")):
            code = normalize_ipc_code(raw_section)
            if code:
                scores[code] += 2.0 / rank

    # Focused offence-sentence retrieval.
    focused_query = extract_important_sentences(fact)
    if focused_query:
        focused_results = ipc_searcher.search(
            focused_query,
            top_k=top_k_focused,
            pool_k=max(300, top_k_focused * 3),
        )

        for rank, result in enumerate(focused_results, start=1):
            for raw_section in as_string_list(result.get("ipc_sections")):
                code = normalize_ipc_code(raw_section)
                if code:
                    scores[code] += 2.5 / rank

    # Similar training cases may contribute candidate labels.
    if case_searcher is not None:
        similar_cases = case_searcher.search(
            fact,
            top_k=top_k_cases,
            pool_k=max(100, top_k_cases * 5),
        )

        for rank, result in enumerate(similar_cases, start=1):
            for raw_section in as_string_list(result.get("ipc_sections")):
                code = normalize_ipc_code(raw_section)
                if code:
                    scores[code] += 1.5 / rank

    return [
        code
        for code, _ in scores.most_common(max_candidates)
    ]


def load_threshold_config(path: str | Path) -> dict:
    config = load_json(path, default=None)
    if not isinstance(config, dict):
        config = {}

    return {
        "threshold": float(config.get("threshold", 0.50)),
        "min_labels": max(1, int(config.get("min_labels", 1))),
        "max_labels": max(1, int(config.get("max_labels", 5))),
        "selection_rule": config.get(
            "selection_rule",
            "score >= threshold; fallback to min_labels; cap at max_labels",
        ),
    }


def select_multilabel(
    scored_candidates: List[dict],
    config: dict,
) -> List[dict]:
    threshold = float(config["threshold"])
    min_labels = int(config["min_labels"])
    max_labels = int(config["max_labels"])

    ranked = sorted(
        scored_candidates,
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    selected = [
        item
        for item in ranked
        if item["reranker_score"] >= threshold
    ]

    if len(selected) < min_labels:
        selected = ranked[:min_labels]

    return selected[:max_labels]


class LegalAIPipeline:
    def __init__(
        self,
        vector_dir: str | Path,
        reranker_model: str | Path,
        threshold_config: str | Path,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        candidate_k: int = 100,
        use_case_searcher: bool = True,
    ):
        self.vector_dir = Path(vector_dir)
        self.candidate_k = int(candidate_k)
        self.context_store = IPCContextStore(self.vector_dir)

        print("[LOAD] IPC statute hybrid searcher")
        self.ipc_searcher = HybridSearcher(
            vector_dir=self.vector_dir,
            index_name="ipc_statute",
            embedding_model=embedding_model,
            vector_weight=0.55,
            bm25_weight=0.45,
        )

        self.case_searcher: Optional[HybridSearcher] = None
        if use_case_searcher:
            try:
                print("[LOAD] Training-case hybrid searcher")
                self.case_searcher = HybridSearcher(
                    vector_dir=self.vector_dir,
                    index_name="train_cases",
                    embedding_model=embedding_model,
                    vector_weight=0.70,
                    bm25_weight=0.30,
                )
            except Exception as exc:
                print(
                    f"[WARN] train_cases searcher unavailable: {exc}",
                    file=sys.stderr,
                )

        print("[LOAD] CrossEncoder reranker")
        self.reranker = CrossEncoder(str(reranker_model))
        self.threshold_config = load_threshold_config(threshold_config)

    def score_candidates(
        self,
        fact: str,
        candidate_sections: List[str],
    ) -> List[dict]:
        if not candidate_sections:
            return []

        pairs: List[List[str]] = []
        rows: List[dict] = []

        for code in candidate_sections:
            statute = self.context_store.get_ipc_statute(code)
            statute_text = statute.get("text", "")

            if not statute_text:
                statute_text = (
                    f"IPC Section {code}: {statute.get('title', '')}"
                )

            pairs.append([clean_text(fact), statute_text])
            rows.append(
                {
                    "ipc_section": code,
                    "ipc_label": f"IPC {code}",
                    "title": statute.get("title", ""),
                    "statute_text": statute_text,
                }
            )

        raw_scores = self.reranker.predict(pairs)

        for row, score in zip(rows, raw_scores):
            row["reranker_score"] = float(score)

        rows.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )
        return rows

    def run(
        self,
        fact: str,
        top_candidates_for_debug: int = 15,
    ) -> dict:
        retrieval_fact = clean_text(fact)

        candidate_sections = generate_ipc_candidates(
            fact=retrieval_fact,
            ipc_searcher=self.ipc_searcher,
            case_searcher=self.case_searcher,
            top_k_statute=max(100, self.candidate_k),
            top_k_focused=max(100, self.candidate_k),
            top_k_cases=20,
            max_candidates=self.candidate_k,
        )

        scored_candidates = self.score_candidates(
            fact=retrieval_fact,
            candidate_sections=candidate_sections,
        )

        selected = select_multilabel(
            scored_candidates=scored_candidates,
            config=self.threshold_config,
        )

        selected_statutes = [
            self.context_store.get_ipc_statute(item["ipc_section"])
            for item in selected
        ]

        return {
            "fact": fact,
            "candidate_sections": [
                f"IPC {code}" for code in candidate_sections
            ],
            "scored_candidates": scored_candidates[
                :top_candidates_for_debug
            ],
            "selected": selected,
            "selected_statutes": selected_statutes,
            "threshold_config": self.threshold_config,
        }


# ============================================================================
# Ollama prompt and generation
# ============================================================================

def build_slm_prompt(
    pipeline_result: dict,
    doc_id: str,
) -> str:
    fact = pipeline_result["fact"]
    selected = pipeline_result["selected"]
    selected_statutes = pipeline_result["selected_statutes"]

    selected_sections = [
        f"IPC {item['ipc_section']}"
        for item in selected
    ]

    statute_context = []
    for statute in selected_statutes:
        statute_context.append(
            {
                "section": statute.get("ipc_section", ""),
                "title": statute.get("title", ""),
                "chapter": statute.get("chapter", ""),
                "statute_text": clean_text(
                    statute.get("text", "")
                )[:2200],
            }
        )

    payload = {
        "doc_id": doc_id,
        "fact": fact,
        "selected_ipc_sections": selected_sections,
        "number_of_selected_sections": len(selected_sections),
        "ipc_statute_context": statute_context,
    }

    return f"""
You are generating one official SycoLex Task 1 prediction.

The IPC classifier and reranker have already selected the IPC sections.
Do not perform a new unrestricted classification.

Follow every rule:

1. Copy the input doc_id exactly.
2. Return exactly one statute object for every item in
   selected_ipc_sections.
3. The statute array must contain exactly number_of_selected_sections
   objects.
4. Preserve the exact order of selected_ipc_sections.
5. Each selected section must appear exactly once.
6. Do not add, omit, replace, merge, or duplicate sections.
7. For each section, select one continuous span of two to four consecutive
   complete sentences from fact.
8. exact_fact must be copied character-for-character from fact.
9. Preserve every original space, line break, punctuation mark, spelling,
   capitalization, and number in exact_fact.
10. Never join separated sentences or replace original whitespace.
11. Before responding, verify that exact_fact is an exact substring of fact.
12. reasoning_trace must concisely explain the legal relevance of only the
    facts explicitly present in exact_fact for that IPC section.
13. If exact_fact establishes only part of the legal ingredients, explain only
    the supported connection. Never invent an unstated death, injury, weapon,
    intention, identity, or consequence.
14. Use the statute context to improve legal correctness, but never copy
    statute context into exact_fact.
15. Do not include BNS provisions, scores, similar cases, uncertainty,
    rejected candidates, analysis headings, Markdown, or commentary.
16. Return valid JSON only, using double quotes.
17. The response must start with "{{" and end with "}}".

Required output structure:

{{
  "doc_id": "<exact input doc_id>",
  "statute": [
    {{
      "section": "IPC <number>",
      "exact_fact": "<verbatim supporting text from fact>",
      "reasoning_trace": "<concise section-specific legal explanation>"
    }}
  ]
}}

Input context:

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def generate_with_ollama(
    prompt: str,
    model: str,
    ollama_url: str,
    timeout_seconds: int = 600,
    enable_thinking: bool = True,
) -> str:
    request_payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an Indian criminal-law reasoning system. "
                    "Return only JSON matching the provided schema. "
                    "Never output Markdown or hidden reasoning."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "stream": False,
        "think": enable_thinking,
        "format": SUBMISSION_JSON_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": 32768,
            "num_predict": 8192, #4096 will workk 100%
        },
    }

    response = requests.post(
        ollama_url,
        json=request_payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()

    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Ollama returned a non-object response: {data!r}"
        )

    message = data.get("message")
    if not isinstance(message, dict):
        raise RuntimeError(
            f"Ollama response does not contain a message object: {data}"
        )

    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError(
            f"Ollama response message has no text content: {data}"
        )

    content = content.strip()
    if not content:
        thinking = message.get("thinking", "")
        thinking_tokens_generated = bool(
            isinstance(thinking, str) and thinking.strip()
        )
        raise RuntimeError(
            "Ollama returned empty final content"
            + (
                " after generating thinking output."
                if thinking_tokens_generated
                else "."
            )
        )

    return content


# ============================================================================
# JSON parsing, exact-fact validation, and fallback repair
# ============================================================================

ANSI_ESCAPE = re.compile(
    r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])"
)


def extract_json_object(text: str) -> Optional[dict]:
    cleaned = ANSI_ESCAPE.sub("", text).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    start = cleaned.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(cleaned)):
        char = cleaned[index]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start:index + 1]
                try:
                    parsed = json.loads(candidate)
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    return None

    return None


def find_original_whitespace_span_bounds(
    candidate: str,
    original_text: str,
    start_at: int = 0,
) -> Optional[Tuple[int, int]]:
    """
    Locate a candidate while ignoring whitespace-only differences.

    Unlike token-based matching, this also handles whitespace inserted or
    removed next to punctuation, such as ``"Prasad,Mano"`` versus
    ``"Prasad, Mano"``. Returned offsets always refer to original_text.
    """
    candidate = candidate.strip()
    start_at = max(0, int(start_at))

    if not candidate or start_at >= len(original_text):
        return None

    exact_start = original_text.find(candidate, start_at)
    if exact_start >= 0:
        return exact_start, exact_start + len(candidate)

    compact_candidate = "".join(
        character
        for character in candidate
        if not character.isspace()
    )
    if not compact_candidate:
        return None

    compact_original_characters: List[str] = []
    original_positions: List[int] = []

    for original_index in range(start_at, len(original_text)):
        character = original_text[original_index]
        if character.isspace():
            continue

        compact_original_characters.append(character)
        original_positions.append(original_index)

    compact_original = "".join(compact_original_characters)
    compact_start = compact_original.lower().find(
        compact_candidate.lower()
    )
    if compact_start < 0:
        return None

    compact_end = compact_start + len(compact_candidate) - 1
    original_start = original_positions[compact_start]
    original_end = original_positions[compact_end] + 1

    return original_start, original_end


def find_original_whitespace_span(
    candidate: str,
    original_text: str,
) -> Optional[str]:
    bounds = find_original_whitespace_span_bounds(
        candidate=candidate,
        original_text=original_text,
    )
    if bounds is None:
        return None

    start, end = bounds
    return original_text[start:end]


def expand_to_sentence_window(
    original_text: str,
    start: int,
    end: int,
    min_sentences: int = 2,
    max_sentences: int = 4,
) -> Optional[str]:
    """Expand a located span to a consecutive two-to-four-sentence slice."""
    sentence_spans = sentence_spans_preserving_text(original_text)
    if not sentence_spans:
        return None

    overlapping = [
        index
        for index, (sentence_start, sentence_end, _) in enumerate(
            sentence_spans
        )
        if sentence_end > start and sentence_start < end
    ]
    if not overlapping:
        return None

    first_index = overlapping[0]
    last_index = overlapping[-1]

    if last_index - first_index + 1 > max_sentences:
        return None

    while (
        last_index - first_index + 1 < min_sentences
        and (
            first_index > 0
            or last_index + 1 < len(sentence_spans)
        )
    ):
        if last_index + 1 < len(sentence_spans):
            last_index += 1
        elif first_index > 0:
            first_index -= 1

    sentence_count = last_index - first_index + 1
    if sentence_count < min_sentences or sentence_count > max_sentences:
        return None

    window_start = sentence_spans[first_index][0]
    window_end = sentence_spans[last_index][1]
    return original_text[window_start:window_end]


def recover_exact_fact_span(
    candidate: str,
    original_text: str,
    min_sentences: int = 2,
    max_sentences: int = 4,
) -> Optional[str]:
    """
    Recover a compliant exact_fact span from a model-produced candidate.

    First try the whole candidate while ignoring whitespace-only changes. If
    the model joined non-consecutive sentences, locate its individual quoted
    sentences in order and include every original sentence between the first
    and last match.
    """
    candidate = candidate.strip()
    if not candidate:
        return None

    direct_bounds = find_original_whitespace_span_bounds(
        candidate=candidate,
        original_text=original_text,
    )
    if direct_bounds is not None:
        return expand_to_sentence_window(
            original_text=original_text,
            start=direct_bounds[0],
            end=direct_bounds[1],
            min_sentences=min_sentences,
            max_sentences=max_sentences,
        )

    candidate_sentences = split_sentences_preserving_text(candidate)
    matched_bounds: List[Tuple[int, int]] = []
    search_start = 0

    for candidate_sentence in candidate_sentences:
        bounds = find_original_whitespace_span_bounds(
            candidate=candidate_sentence,
            original_text=original_text,
            start_at=search_start,
        )
        if bounds is None:
            continue

        matched_bounds.append(bounds)
        search_start = bounds[1]

    if not matched_bounds:
        return None

    return expand_to_sentence_window(
        original_text=original_text,
        start=matched_bounds[0][0],
        end=matched_bounds[-1][1],
        min_sentences=min_sentences,
        max_sentences=max_sentences,
    )


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    stopwords = {
        "the", "and", "that", "with", "from", "this", "were", "was",
        "has", "have", "had", "for", "under", "section", "ipc", "into",
        "upon", "which", "their", "there", "been", "being", "where",
        "when", "while", "would", "could", "should", "about", "against",
        "respondent", "appellant", "accused", "court",
    }
    return {word for word in words if word not in stopwords}


def choose_fallback_exact_fact(
    fact: str,
    statute: dict,
    min_sentences: int = 2,
    max_sentences: int = 4,
) -> str:
    """
    Select the strongest consecutive sentence window from the original fact.

    The result is produced by slicing fact directly, so all original
    inter-sentence whitespace and punctuation are retained.
    """
    sentence_spans = sentence_spans_preserving_text(fact)
    if not sentence_spans:
        return fact.strip()

    legal_query = " ".join(
        [
            statute.get("title", ""),
            statute.get("subheading", ""),
            statute.get(
                "text",
                statute.get("statute_text", ""),
            )[:1000],
        ]
    )
    legal_terms = content_words(legal_query)

    sentence_scores: List[float] = []

    for _, _, sentence in sentence_spans:
        sentence_terms = content_words(sentence)
        overlap = len(sentence_terms & legal_terms)

        lower = sentence.lower()
        offence_bonus = sum(
            0.25 for keyword in IMPORTANT_WORDS if keyword in lower
        )
        actor_bonus = 0.5 if any(
            token in lower
            for token in ("accused", "respondent", "appellant")
        ) else 0.0

        score = float(overlap) + offence_bonus + actor_bonus
        sentence_scores.append(score)

    available_sentences = len(sentence_spans)
    if available_sentences < min_sentences:
        return fact[
            sentence_spans[0][0]:sentence_spans[-1][1]
        ]

    largest_window = min(max_sentences, available_sentences)
    window_candidates: List[
        Tuple[float, int, int, int]
    ] = []

    for window_size in range(min_sentences, largest_window + 1):
        for first_index in range(
            0,
            available_sentences - window_size + 1,
        ):
            last_index = first_index + window_size - 1
            score_sum = sum(
                sentence_scores[first_index:last_index + 1]
            )
            average_score = score_sum / window_size

            # Prefer a focused window. The small score-sum component breaks
            # ties in favour of windows containing more supporting evidence.
            window_score = average_score + (0.02 * score_sum)
            window_candidates.append(
                (
                    window_score,
                    -window_size,
                    -first_index,
                    first_index,
                )
            )

    _, negative_window_size, _, first_index = max(window_candidates)
    window_size = -negative_window_size
    last_index = first_index + window_size - 1

    start = sentence_spans[first_index][0]
    end = sentence_spans[last_index][1]
    return fact[start:end]


def default_reasoning_trace(
    section_label: str,
    exact_fact: str,
    statute: dict,
) -> str:
    title = statute.get("title", "").strip()
    if title:
        return (
            f"{section_label} applies because the quoted facts indicate "
            f"conduct corresponding to {title}, thereby supporting the "
            f"essential ingredients of that provision."
        )

    return (
        f"{section_label} applies because the quoted facts describe conduct "
        f"that supports the essential ingredients of the provision."
    )


def validate_and_repair_submission(
    parsed: dict,
    doc_id: str,
    fact: str,
    selected_sections: List[str],
    selected_statutes: List[dict],
    allow_repair: bool,
) -> Tuple[Optional[dict], List[str]]:
    errors: List[str] = []

    if not isinstance(parsed, dict):
        if not allow_repair:
            return None, ["Output is not a JSON object."]
        parsed = {}
        errors.append("Output is not a JSON object.")

    reported_doc_id = parsed.get("doc_id")
    if reported_doc_id != doc_id:
        errors.append(
            "doc_id does not exactly match the input: "
            f"expected {doc_id!r}, received {reported_doc_id!r}."
        )

    raw_statute = parsed.get("statute")
    if not isinstance(raw_statute, list):
        if not allow_repair:
            return None, ["The statute field is not a list."]
        raw_statute = []
        errors.append("The statute field is not a list.")

    items_by_section: Dict[str, dict] = {}
    output_order: List[str] = []

    for raw_item in raw_statute:
        if not isinstance(raw_item, dict):
            errors.append("A statute entry is not an object.")
            continue

        section_label = normalize_ipc_label(raw_item.get("section"))
        if not section_label:
            errors.append(
                f"Invalid IPC section label: {raw_item.get('section')!r}"
            )
            continue

        output_order.append(section_label)

        if section_label in items_by_section:
            errors.append(f"Duplicate section: {section_label}")
            continue

        items_by_section[section_label] = raw_item

    expected_set = set(selected_sections)
    output_set = set(items_by_section)

    missing = [
        section for section in selected_sections
        if section not in output_set
    ]
    extra = [
        section for section in output_set
        if section not in expected_set
    ]

    if missing:
        errors.append(f"Missing selected sections: {missing}")
    if extra:
        errors.append(f"Unexpected sections: {extra}")

    if (
        not missing
        and not extra
        and len(output_order) == len(selected_sections)
        and output_order != selected_sections
    ):
        errors.append(
            "Statute sections are not in the selected order: "
            f"expected {selected_sections}, received {output_order}."
        )

    final_items: List[dict] = []

    for index, section_label in enumerate(selected_sections):
        raw_item = items_by_section.get(section_label, {})
        statute_context = (
            selected_statutes[index]
            if index < len(selected_statutes)
            else {}
        )

        raw_exact_fact = str(raw_item.get("exact_fact", "")).strip()
        exact_fact = recover_exact_fact_span(
            candidate=raw_exact_fact,
            original_text=fact,
            min_sentences=2,
            max_sentences=4,
        )

        if not exact_fact:
            errors.append(
                f"{section_label}: exact_fact is not a verbatim fact span."
            )

            if allow_repair:
                exact_fact = choose_fallback_exact_fact(
                    fact=fact,
                    statute=statute_context,
                    min_sentences=2,
                    max_sentences=4,
                )
            else:
                exact_fact = ""

        if exact_fact:
            sentence_count = len(
                sentence_spans_preserving_text(exact_fact)
            )
            if sentence_count < 2 or sentence_count > 4:
                errors.append(
                    f"{section_label}: exact_fact contains "
                    f"{sentence_count} sentence(s); expected two to four."
                )

        reasoning_trace = clean_text(
            raw_item.get("reasoning_trace", "")
        )

        if not reasoning_trace:
            errors.append(
                f"{section_label}: reasoning_trace is empty."
            )

            if allow_repair:
                reasoning_trace = default_reasoning_trace(
                    section_label=section_label,
                    exact_fact=exact_fact,
                    statute=statute_context,
                )

        final_items.append(
            {
                "section": section_label,
                "exact_fact": exact_fact,
                "reasoning_trace": reasoning_trace,
            }
        )

    if errors and not allow_repair:
        return None, errors

    final_output = {
        "doc_id": doc_id,
        "statute": final_items,
    }

    return final_output, errors


def build_correction_prompt(
    original_prompt: str,
    previous_output: str,
    validation_errors: List[str],
) -> str:
    error_text = "\n".join(
        f"- {error}" for error in validation_errors
    )

    return f"""
{original_prompt}

Your previous response was invalid.

Validation errors:
{error_text}

Previous response:
{previous_output}

Generate the complete JSON object again from the beginning.
Correct every listed error.
Return JSON only.
""".strip()


def generate_submission_for_case(
    pipeline_result: dict,
    doc_id: str,
    ollama_model: str,
    ollama_url: str,
    timeout_seconds: int,
    max_retries: int,
    generation_mode: str,
) -> Tuple[dict, dict]:
    selected_sections = [
        f"IPC {item['ipc_section']}"
        for item in pipeline_result["selected"]
    ]
    selected_statutes = pipeline_result["selected_statutes"]
    fact = pipeline_result["fact"]

    if not selected_sections:
        raise RuntimeError(
            "The classifier produced no IPC sections. "
            "Check candidate generation and threshold configuration."
        )

    original_prompt = build_slm_prompt(
        pipeline_result=pipeline_result,
        doc_id=doc_id,
    )

    raw_outputs: List[str] = []
    validation_history: List[List[str]] = []

    if generation_mode == "ollama":
        current_prompt = original_prompt
        use_thinking = True

        for attempt in range(max_retries + 1):
            try:
                raw_output = generate_with_ollama(
                    prompt=current_prompt,
                    model=ollama_model,
                    ollama_url=ollama_url,
                    timeout_seconds=timeout_seconds,
                    enable_thinking=use_thinking,
                )
            except (
                requests.RequestException,
                ValueError,
                RuntimeError,
            ) as exc:
                raw_output = ""
                errors = [
                    "Ollama generation failed: "
                    f"{type(exc).__name__}: {exc}"
                ]
                raw_outputs.append(raw_output)
                validation_history.append(errors)

                # A non-thinking retry is faster and avoids another empty
                # final response when thinking consumed the output budget.
                use_thinking = False
                current_prompt = original_prompt
                continue

            raw_outputs.append(raw_output)

            parsed = extract_json_object(raw_output)

            if parsed is None:
                errors = ["Ollama output is not parseable JSON."]
                validation_history.append(errors)
            else:
                validated, errors = validate_and_repair_submission(
                    parsed=parsed,
                    doc_id=doc_id,
                    fact=fact,
                    selected_sections=selected_sections,
                    selected_statutes=selected_statutes,
                    allow_repair=False,
                )
                validation_history.append(errors)

                if validated is not None:
                    debug = {
                        "generation_mode": generation_mode,
                        "attempts": attempt + 1,
                        "raw_outputs": raw_outputs,
                        "validation_history": validation_history,
                        "used_python_repair": False,
                    }
                    return validated, debug

            if attempt < max_retries:
                current_prompt = build_correction_prompt(
                    original_prompt=original_prompt,
                    previous_output=raw_output,
                    validation_errors=validation_history[-1],
                )

    # Final safe construction. It preserves every reranker-selected section,
    # repairs exact_fact from the original input fact, and guarantees the
    # official schema even if Ollama fails.
    last_parsed: dict = {}

    if raw_outputs:
        parsed = extract_json_object(raw_outputs[-1])
        if isinstance(parsed, dict):
            last_parsed = parsed

    repaired, repair_errors = validate_and_repair_submission(
        parsed=last_parsed,
        doc_id=doc_id,
        fact=fact,
        selected_sections=selected_sections,
        selected_statutes=selected_statutes,
        allow_repair=True,
    )

    if repaired is None:
        raise RuntimeError(
            "Unable to construct a valid submission row after repair."
        )

    validation_history.append(repair_errors)

    debug = {
        "generation_mode": generation_mode,
        "attempts": len(raw_outputs),
        "raw_outputs": raw_outputs,
        "validation_history": validation_history,
        "used_python_repair": True,
    }

    return repaired, debug


# ============================================================================
# Batch JSONL runner
# ============================================================================

def process_jsonl(
    pipeline: LegalAIPipeline,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    debug_jsonl: Optional[str | Path],
    ollama_model: str,
    ollama_url: str,
    timeout_seconds: int,
    max_retries: int,
    generation_mode: str,
) -> None:
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    debug_path = Path(debug_jsonl) if debug_jsonl else None
    if debug_path:
        debug_path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(iter_jsonl(input_jsonl))
    total = len(rows)

    if total == 0:
        raise ValueError(f"No records found in input JSONL: {input_jsonl}")

    with output_path.open("w", encoding="utf-8") as output_handle:
        debug_handle = (
            debug_path.open("w", encoding="utf-8")
            if debug_path
            else None
        )

        try:
            for processed_index, (line_index, row) in enumerate(
                rows,
                start=1,
            ):
                doc_id = get_doc_id(
                    row,
                    fallback=f"row_{line_index:06d}",
                )
                fact = get_case_fact(row)

                if not fact:
                    raise ValueError(
                        f"Missing fact text for doc_id={doc_id!r} "
                        f"on input line {line_index + 1}."
                    )

                pipeline_result = pipeline.run(fact)

                submission_row, generation_debug = (
                    generate_submission_for_case(
                        pipeline_result=pipeline_result,
                        doc_id=doc_id,
                        ollama_model=ollama_model,
                        ollama_url=ollama_url,
                        timeout_seconds=timeout_seconds,
                        max_retries=max_retries,
                        generation_mode=generation_mode,
                    )
                )

                append_jsonl(submission_row, output_handle)

                predicted_sections = [
                    item["section"]
                    for item in submission_row["statute"]
                ]

                print(
                    f"[{processed_index}/{total}] "
                    f"{doc_id} -> {predicted_sections}"
                )

                if debug_handle is not None:
                    debug_row = {
                        "doc_id": doc_id,
                        "input_line": line_index + 1,
                        "selected": pipeline_result["selected"],
                        "top_candidates": (
                            pipeline_result["scored_candidates"]
                        ),
                        "threshold_config": (
                            pipeline_result["threshold_config"]
                        ),
                        "generation": generation_debug,
                        "submission_row": submission_row,
                    }
                    append_jsonl(debug_row, debug_handle)

        finally:
            if debug_handle is not None:
                debug_handle.close()

    print(f"Submission saved: {output_path}")
    if debug_path:
        print(f"Debug data saved: {debug_path}")


# ============================================================================
# CLI
# ============================================================================

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a SycoLex Task 1 submission JSONL from a test JSONL."
        )
    )

    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="Test JSONL containing doc_id and fact.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="Official Task 1 submission JSONL.",
    )
    parser.add_argument(
        "--debug_jsonl",
        type=str,
        default=None,
        help=(
            "Optional separate JSONL containing scores, raw Ollama output, "
            "validation errors, and repair information."
        ),
    )

    parser.add_argument(
        "--vector_dir",
        type=str,
        default="vector_store/legal_kb",
    )
    parser.add_argument(
        "--reranker_model",
        type=str,
        default="models/ipc_cross_encoder_v1",
    )
    parser.add_argument(
        "--threshold_config",
        type=str,
        default=(
            "models/ipc_cross_encoder_v1/threshold_config.json"
        ),
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-small-en-v1.5",
    )
    parser.add_argument(
        "--candidate_k",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--disable_case_searcher",
        action="store_true",
        help="Do not use the train_cases FAISS/BM25 index.",
    )

    parser.add_argument(
        "--generation_mode",
        choices=["ollama", "deterministic"],
        default="ollama",
        help=(
            "ollama generates reasoning; deterministic uses Python fallback "
            "construction only."
        ),
    )
    parser.add_argument(
        "--ollama_model",
        type=str,
        default="qwen3.5:4b",
    )
    parser.add_argument(
        "--ollama_url",
        type=str,
        default="http://localhost:11434/api/chat",
    )
    parser.add_argument(
        "--ollama_timeout",
        type=int,
        default=600,
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=2,
        help="Number of corrected Ollama retries after the first attempt.",
    )

    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    pipeline = LegalAIPipeline(
        vector_dir=args.vector_dir,
        reranker_model=args.reranker_model,
        threshold_config=args.threshold_config,
        embedding_model=args.embedding_model,
        candidate_k=args.candidate_k,
        use_case_searcher=not args.disable_case_searcher,
    )

    process_jsonl(
        pipeline=pipeline,
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        debug_jsonl=args.debug_jsonl,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        timeout_seconds=args.ollama_timeout,
        max_retries=max(0, args.max_retries),
        generation_mode=args.generation_mode,
    )


if __name__ == "__main__":
    main()
