#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SycoLex Task 1 Legal-AI Pipeline

Input JSONL, one case per line:
{
  "id": "ST-PRED-0001",
  "fact": "Full case fact...",
  "reasoning_traces": null,
  "explanation": {"": []}
}

Official output JSONL, one prediction per line:
{
  "id": "ST-PRED-0001",
  "fact": "Full case fact...",
  "reasoning_traces": "Concise step-by-step legal analysis.",
  "explanation": {
    "One complete sentence copied verbatim from fact.": ["IPC 376"]
  }
}

Pipeline:
    JSONL case
      -> optional IPC statute retrieval (FAISS + BM25)
      -> optional training-case retrieval (FAISS + BM25)
      -> CrossEncoder reranking when IPC retrieval is enabled
      -> Ollama structured generation
      -> exact-sentence validation and repair
      -> official Task 1 JSONL output

Example, Windows CMD:

python sycolex_task1_pipeline_submission.py ^
  --input_jsonl task_1_statute_prediction.jsonl ^
  --output_jsonl predictions/task1_submission.jsonl ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --ollama_model qwen3.5:4b

Optional debug output:

python sycolex_task1_pipeline_submission.py ^
  --input_jsonl data/raw/test.jsonl ^
  --output_jsonl predictions/task1_submission.jsonl ^
  --debug_jsonl predictions/task1_debug.jsonl ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --ollama_model qwen3.5:4b

Independent retrieval checks:

  --disable_case_searcher
      Uses the IPC statute database only.

  --disable_ipc_searcher
      Does not load or query the IPC statute database. If training-case search
      remains enabled, Ollama selects from the case-derived IPC candidates.

  --disable_ipc_searcher --disable_case_searcher
      Does not load either vector database. Ollama predicts directly from the
      input fact.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import requests
except Exception:
    class _RequestsFallback:
        class RequestException(RuntimeError):
            pass

        @staticmethod
        def post(*args, **kwargs):
            raise _RequestsFallback.RequestException(
                "requests is required for Ollama generation."
            )

    requests = _RequestsFallback()

try:
    import faiss
except Exception:
    faiss = None

try:
    from sentence_transformers import CrossEncoder, SentenceTransformer
except Exception:
    CrossEncoder = None
    SentenceTransformer = None

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


# ============================================================================
# Ollama intermediate structured-output schema
# ============================================================================

# An evidence array is used during generation because JSON Schema cannot
# reliably constrain arbitrary explanation-object keys. Python validates each
# evidence sentence against the original fact and then converts this array to
# the official sentence-keyed explanation object.
GENERATION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "reasoning_traces": {"type": "string"},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "string"},
                    "sections": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                },
                "required": ["sentence", "sections"],
                "additionalProperties": False,
            },
            "minItems": 1,
        },
    },
    "required": ["id", "reasoning_traces", "evidence"],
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
    Preserve the original fact string for official output and sentence keys.

    Retrieval later uses a whitespace-cleaned copy, but the prompt and final
    explanation validation use this original text.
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
            return str(value)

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

    # Indian judgments commonly write lettered provisions as ``120(B)`` and
    # subsections as ``153A(1)``.  Preserve a parenthesised letter when it is
    # part of the section number, but discard numeric subsection qualifiers.
    text = re.sub(r"\(\s*([A-Z]{1,2})\s*\)", r"\1", text)
    text = re.sub(r"\(\s*\d+[A-Z]?\s*\)", "", text)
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
    candidates: List[str] = []
    seen: set[str] = set()

    # The earlier character-class pattern stopped at subsection notation such
    # as ``153A(1)`` and therefore missed the entire IPC list.  Capture the
    # bounded block before the code name, then extract section-shaped tokens
    # from that block.
    block_patterns = [
        (
            r"\bSECTIONS?\s+(.{1,600}?)\s+"
            r"(?:OF\s+)?(?:THE\s+)?INDIAN\s+PENAL\s+CODE\b"
        ),
        r"\bSECTIONS?\s+(.{1,400}?)\s+(?:OF\s+)?IPC\b",
        r"\bU/S\.?\s+(.{1,400}?)\s+(?:OF\s+)?IPC\b",
        r"\bIPC\s+SECTIONS?\s+([^.;:\n]{1,400})",
    ]

    for pattern in block_patterns:
        for block in re.findall(pattern, upper, flags=re.DOTALL):
            for raw_code in re.findall(
                (
                    r"(?<!\d)(\d{1,3}"
                    r"(?:\s*-\s*[A-Z]|[A-Z]|\s*\([A-Z]{1,2}\))?"
                    r"(?:\s*\(\s*\d+[A-Z]?\s*\))?)(?!\d)"
                ),
                block,
            ):
                code = normalize_ipc_code(raw_code)
                if code and code not in seen:
                    seen.add(code)
                    candidates.append(code)

    # Also catch a single provision written with the full code name.
    for raw_code in re.findall(
        (
            r"\bSECTION\s+(\d{1,3}(?:\s*-\s*[A-Z]|\s*[A-Z])?"
            r"(?:\s*\(\s*\d+[A-Z]?\s*\))?)\s+OF\s+"
            r"(?:THE\s+)?INDIAN\s+PENAL\s+CODE\b"
        ),
        upper,
    ):
        code = normalize_ipc_code(raw_code)
        if code and code not in seen:
            seen.add(code)
            candidates.append(code)

    return candidates


def extract_explicit_crpc_mentions(text: str) -> List[str]:
    """
    Return provisions explicitly attributed to the Code of Criminal Procedure.

    These are negative guards for IPC-only prediction.  For example, transfer
    under Section 406 CrPC must never be relabelled as IPC 406 (criminal breach
    of trust).
    """
    if not text:
        return []

    upper = text.upper()
    candidates: List[str] = []
    seen: set[str] = set()
    code_name = (
        r"(?:THE\s+)?(?:CODE\s+OF\s+CRIMINAL\s+PROCEDURE|"
        r"CR\.?\s*P\.?\s*C\.?|CRPC)"
    )
    patterns = [
        rf"\bSECTIONS?\s+(.{{1,300}}?)\s+(?:OF\s+)?{code_name}\b",
        rf"\b{code_name}\s+SECTIONS?\s+([^.;:\n]{{1,300}})",
    ]

    for pattern in patterns:
        for block in re.findall(pattern, upper, flags=re.DOTALL):
            # A pattern containing a non-capturing code-name group returns the
            # section block as one string, not a tuple.
            if isinstance(block, tuple):
                block = block[0]
            for raw_code in re.findall(
                r"(?<!\d)(\d{1,3}(?:[A-Z])?)(?!\d)",
                block,
            ):
                code = normalize_ipc_code(raw_code)
                if code and code not in seen:
                    seen.add(code)
                    candidates.append(code)

    return candidates


def is_likely_cross_code_confusion(
    section_label: str,
    fact: str,
    reasoning_traces: str,
) -> bool:
    """
    Detect the narrow, high-confidence CrPC-as-IPC mistake.

    A number is rejected only when it is expressly attributed to CrPC in the
    fact, is not expressly attributed to IPC, and the generated reasoning
    discusses procedure/transfer rather than an IPC offence.
    """
    code = normalize_ipc_code(section_label)
    if not code:
        return False
    if code not in set(extract_explicit_crpc_mentions(fact)):
        return False
    if code in set(extract_exact_ipc_mentions(fact)):
        return False

    reasoning_lower = reasoning_traces.lower()
    procedural_terms = (
        "transfer",
        "fair trial",
        "criminal procedure",
        "crpc",
        "cr. p.c",
        "cr.p.c",
        "procedural",
    )
    return any(term in reasoning_lower for term in procedural_terms)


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
        if faiss is None:
            raise ImportError(
                "faiss is required when a vector searcher is enabled. "
                "Install faiss-cpu/faiss-gpu or disable both searchers."
            )
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required when a vector searcher "
                "is enabled."
            )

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
    ipc_searcher: Optional[HybridSearcher],
    case_searcher: Optional[HybridSearcher],
    top_k_statute: int = 100,
    top_k_focused: int = 100,
    top_k_cases: int = 20,
    max_candidates: int = 100,
) -> List[str]:
    scores: Counter[str] = Counter()

    # Strong candidate hint when the fact explicitly cites an IPC section.
    explicit_ipc_codes = set(extract_exact_ipc_mentions(fact))
    explicit_crpc_codes = set(extract_explicit_crpc_mentions(fact))
    for code in extract_exact_ipc_mentions(fact):
        scores[code] += 5.0

    if ipc_searcher is not None:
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
                for raw_section in as_string_list(
                    result.get("ipc_sections")
                ):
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

    # A provision expressly attributed only to CrPC is not an IPC candidate.
    # This prevents surface-number collisions such as Section 406 CrPC
    # (transfer) versus Section 406 IPC (criminal breach of trust).
    crpc_only_codes = explicit_crpc_codes - explicit_ipc_codes

    return [
        code
        for code, _ in scores.most_common()
        if code not in crpc_only_codes
    ][:max_candidates]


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
        use_ipc_searcher: bool = True,
        use_case_searcher: bool = True,
    ):
        self.vector_dir = Path(vector_dir)
        self.candidate_k = int(candidate_k)
        self.use_ipc_searcher = bool(use_ipc_searcher)
        self.use_case_searcher = bool(use_case_searcher)
        self.context_store: Optional[IPCContextStore] = None
        self.ipc_searcher: Optional[HybridSearcher] = None
        self.reranker: Optional[CrossEncoder] = None
        self.threshold_config = load_threshold_config(threshold_config)

        if self.use_ipc_searcher:
            print("[LOAD] IPC statute metadata")
            self.context_store = IPCContextStore(self.vector_dir)

            print("[LOAD] IPC statute hybrid searcher")
            self.ipc_searcher = HybridSearcher(
                vector_dir=self.vector_dir,
                index_name="ipc_statute",
                embedding_model=embedding_model,
                vector_weight=0.55,
                bm25_weight=0.45,
            )

            print("[LOAD] CrossEncoder reranker")
            if CrossEncoder is None:
                raise ImportError(
                    "sentence-transformers is required for the IPC "
                    "CrossEncoder reranker."
                )
            self.reranker = CrossEncoder(str(reranker_model))
        else:
            print(
                "[MODE] IPC statute vector database disabled; "
                "IPC metadata and reranker are not loaded."
            )

        self.case_searcher: Optional[HybridSearcher] = None
        if self.use_case_searcher:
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
        else:
            print("[MODE] Training-case vector database disabled.")

        if self.ipc_searcher is None and self.case_searcher is None:
            print(
                "[MODE] Retrieval-free prediction: Ollama will classify "
                "directly from each input fact."
            )

    def score_candidates(
        self,
        fact: str,
        candidate_sections: List[str],
    ) -> List[dict]:
        if not candidate_sections:
            return []
        if self.context_store is None or self.reranker is None:
            return [
                {
                    "ipc_section": code,
                    "ipc_label": f"IPC {code}",
                    "candidate_rank": rank,
                    "reranker_score": None,
                }
                for rank, code in enumerate(candidate_sections, start=1)
            ]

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

        selected: List[dict] = []
        selected_statutes: List[dict] = []

        if (
            self.ipc_searcher is not None
            and self.context_store is not None
            and self.reranker is not None
        ):
            selected = select_multilabel(
                scored_candidates=scored_candidates,
                config=self.threshold_config,
            )
            selected_statutes = [
                self.context_store.get_ipc_statute(
                    item["ipc_section"]
                )
                for item in selected
            ]
            if selected:
                selection_mode = "reranker_fixed"
            elif candidate_sections:
                # Do not enter a fixed-label mode with an empty fixed list.
                # That state made every generated label "unexpected" and
                # prevented final repair.
                selection_mode = "llm_candidate_selection"
            else:
                selection_mode = "llm_direct"
        elif self.case_searcher is not None and candidate_sections:
            # The case-only experiment deliberately avoids IPC statute
            # metadata and reranking. Ollama selects a small, high-confidence
            # subset from labels contributed by similar training cases.
            selection_mode = "llm_candidate_selection"
        else:
            # With both vector databases disabled, any explicit IPC mentions
            # are merely input-fact hints. Ollama performs direct prediction.
            selection_mode = "llm_direct"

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
            "selection_mode": selection_mode,
            "ipc_search_enabled": self.ipc_searcher is not None,
            "case_search_enabled": self.case_searcher is not None,
        }


# ============================================================================
# Ollama prompt and generation
# ============================================================================

def build_slm_prompt(
    pipeline_result: dict,
    case_id: str,
) -> str:
    fact = pipeline_result["fact"]
    selected = pipeline_result["selected"]
    selected_statutes = pipeline_result["selected_statutes"]
    selection_mode = pipeline_result["selection_mode"]

    selected_sections = [
        f"IPC {item['ipc_section']}"
        for item in selected
    ]
    candidate_sections = pipeline_result["candidate_sections"][:30]
    explicit_mentions = [
        f"IPC {code}" for code in extract_exact_ipc_mentions(fact)
    ]
    explicit_crpc_mentions = [
        f"CrPC {code}" for code in extract_explicit_crpc_mentions(fact)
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
        "id": case_id,
        "fact": fact,
        "selection_mode": selection_mode,
        "selected_ipc_sections": selected_sections,
        "number_of_selected_sections": len(selected_sections),
        "candidate_ipc_sections": candidate_sections,
        "explicit_ipc_mentions_in_fact": explicit_mentions,
        "explicit_crpc_mentions_in_fact": explicit_crpc_mentions,
        "ipc_statute_context": statute_context,
    }

    if selection_mode == "reranker_fixed":
        selection_rules = """
The IPC retriever and reranker have already selected the provisions.
- Use every item in selected_ipc_sections exactly once or more in evidence.
- Do not add, omit, replace, or duplicate a selected IPC provision.
- Do not perform a new unrestricted statute classification.
""".strip()
    elif selection_mode == "llm_candidate_selection":
        selection_rules = """
The retrieval stage supplied only a candidate list; it did not lock final
labels.
- Select only the high-confidence applicable provisions from
  candidate_ipc_sections.
- Do not use an IPC provision outside candidate_ipc_sections.
- Prefer precision over recall and normally select one to three provisions.
- Do not copy a candidate merely because it appeared in a similar case.
""".strip()
    else:
        selection_rules = """
Both vector databases are disabled.
- Predict the high-confidence applicable IPC provisions directly from fact.
- explicit_ipc_mentions_in_fact are only textual hints, not automatically
  correct labels; distinguish conviction, charge, acquittal, comparison, and
  rejected provisions.
- explicit_crpc_mentions_in_fact are procedural provisions and must never be
  converted into IPC labels. For example, transfer under Section 406 CrPC is
  not IPC 406.
- Prefer precision over recall and normally select one to three provisions.
""".strip()

    return f"""
You are generating one official SycoLex Task 1 prediction.

Statute-selection rules for this run:

{selection_rules}

Follow every rule:

1. Copy the input id exactly.
2. Write reasoning_traces as concise, step-by-step legal analysis based only
   on the supplied fact: identify the material conduct/result/mental element,
   connect it to the relevant IPC ingredients, and state the final provisions.
3. In each evidence item, sentence must be exactly one complete sentence
   copied character-for-character from fact.
4. Preserve the sentence's original spaces, punctuation, spelling,
   capitalization, and numbers.
5. Never paraphrase a sentence, join separated sentences, or copy a sentence
   from statute context.
6. Every predicted IPC provision must appear in at least one evidence item.
7. A sentence may support multiple provisions by listing multiple strings in
   sections.
8. If several sentences support the same provision, use separate evidence
   items.
9. Every provision string must use the exact format "IPC <number>", including
   any valid letter suffix, for example "IPC 302" or "IPC 498A".
10. Never relabel a CrPC, Evidence Act, Arms Act, or other non-IPC provision as
    IPC merely because its section number looks valid.
11. Never include BNS provisions, retrieval scores, similar-case details,
    rejected candidates, Markdown, or commentary.
12. Return valid JSON only, using double quotes.
13. The response must start with "{{" and end with "}}".

Return this intermediate structure. Python will validate the verbatim
sentences and convert evidence into the official explanation object:

{{
  "id": "<exact input id>",
  "reasoning_traces": "<concise step-by-step legal analysis>",
  "evidence": [
    {{
      "sentence": "<one complete verbatim sentence from fact>",
      "sections": ["IPC <number>"]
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
        "format": GENERATION_JSON_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": 32768,
            "num_predict": 8192,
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
# JSON parsing, exact-sentence validation, and fallback repair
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


def choose_explicit_ipc_sentence(
    fact: str,
    section_label: str,
) -> Optional[str]:
    """
    Return a full fact sentence that expressly attributes the section to IPC.

    This is stronger fallback evidence than lexical similarity when a judgment
    contains an explicit charge/conviction list.
    """
    code = normalize_ipc_code(section_label)
    if not code:
        return None

    for _, _, sentence in sentence_spans_preserving_text(fact):
        if code in set(extract_exact_ipc_mentions(sentence)):
            return sentence

    return None


def choose_fallback_sentence(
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


def exact_sentence_from_fact(
    candidate: str,
    fact: str,
) -> Optional[str]:
    """Return candidate only when it is one complete verbatim fact sentence."""
    candidate = str(candidate).strip()
    if not candidate:
        return None

    for sentence in split_sentences_preserving_text(fact):
        if candidate == sentence:
            return sentence

    # Legal text contains abbreviations such as "Mr.", "No.", "PW-1", and
    # "v." that defeat a simple punctuation-based sentence splitter. Accept
    # an exact fact substring when its outer boundaries still look like one
    # complete sentence; internal abbreviation punctuation is harmless.
    search_start = 0
    while True:
        start = fact.find(candidate, search_start)
        if start < 0:
            break

        end = start + len(candidate)
        prefix = fact[:start].rstrip()
        suffix = fact[end:].lstrip()

        start_is_boundary = (
            start == 0
            or not prefix
            or prefix[-1] in ".!?"
        )
        end_is_boundary = (
            end == len(fact)
            or not suffix
            or candidate[-1] in ".!?"
        )

        if start_is_boundary and end_is_boundary:
            return fact[start:end]

        search_start = start + 1

    return None


def recover_sentence_from_fact(
    candidate: str,
    fact: str,
) -> Optional[str]:
    """
    Recover one original complete sentence from an imperfect model quotation.

    Recovery is used only after generation/retry validation fails. The returned
    value is always sliced from the original fact.
    """
    candidate = str(candidate).strip()
    if not candidate:
        return None

    exact = exact_sentence_from_fact(candidate, fact)
    if exact:
        return exact

    # Models often wrap a copied sentence in JSON-visible quotation marks
    # which are not part of the source sentence.  Strict validation still
    # rejects that response and asks for a retry; Python's final repair may
    # remove only this single matching wrapper and then recover the source
    # slice.
    quote_pairs = (
        ('"', '"'),
        ("'", "'"),
        ("\u201c", "\u201d"),
        ("\u2018", "\u2019"),
    )
    for opening_quote, closing_quote in quote_pairs:
        if (
            len(candidate) >= 2
            and candidate.startswith(opening_quote)
            and candidate.endswith(closing_quote)
        ):
            unwrapped = candidate[
                len(opening_quote):len(candidate) - len(closing_quote)
            ].strip()
            unwrapped_exact = exact_sentence_from_fact(unwrapped, fact)
            if unwrapped_exact:
                return unwrapped_exact
            candidate = unwrapped
            break

    sentence_spans = sentence_spans_preserving_text(fact)
    compact_candidate = re.sub(r"\s+", "", candidate).lower()

    if compact_candidate:
        for _, _, sentence in sentence_spans:
            compact_sentence = re.sub(r"\s+", "", sentence).lower()
            if compact_candidate == compact_sentence:
                return sentence

    bounds = find_original_whitespace_span_bounds(
        candidate=candidate,
        original_text=fact,
    )
    if bounds is not None:
        overlapping = [
            sentence
            for start, end, sentence in sentence_spans
            if end > bounds[0] and start < bounds[1]
        ]
        if len(overlapping) == 1:
            return overlapping[0]

    # If the model returned several sentences, recover the single quoted
    # sentence with the greatest lexical overlap.
    candidate_parts = split_sentences_preserving_text(candidate)
    recovered: List[Tuple[int, str]] = []
    for part in candidate_parts:
        part_bounds = find_original_whitespace_span_bounds(
            candidate=part,
            original_text=fact,
        )
        if part_bounds is None:
            continue

        for start, end, sentence in sentence_spans:
            if end > part_bounds[0] and start < part_bounds[1]:
                overlap = len(content_words(part) & content_words(sentence))
                recovered.append((overlap, sentence))
                break

    if recovered:
        recovered.sort(key=lambda item: item[0], reverse=True)
        return recovered[0][1]

    return None


def default_reasoning_traces(
    section_labels: List[str],
    selected_statutes: List[dict],
) -> str:
    statute_by_section: Dict[str, dict] = {}
    for statute in selected_statutes:
        label = normalize_ipc_label(statute.get("ipc_section"))
        if label:
            statute_by_section[label] = statute

    conclusions: List[str] = []
    for section_label in section_labels:
        statute = statute_by_section.get(section_label, {})
        title = clean_text(statute.get("title", ""))
        if title:
            conclusions.append(f"{section_label} ({title})")
        else:
            conclusions.append(section_label)

    joined = ", ".join(conclusions)
    return (
        "The material conduct and consequences described in the quoted fact "
        "sentences were matched to the required legal ingredients. On that "
        f"basis, the high-confidence applicable provision(s) are {joined}."
    )


def extract_reasoning_ipc_labels(reasoning_traces: str) -> List[str]:
    """Extract explicitly IPC-labelled provisions from generated reasoning."""
    labels: List[str] = []
    for raw_code in re.findall(
        (
            r"\bIPC(?:\s+SECTIONS?)?\s+"
            r"(\d{1,3}(?:\s*-\s*[A-Z]|[A-Z]|\s*\([A-Z]{1,2}\))?"
            r"(?:\s*\(\s*\d+[A-Z]?\s*\))?)"
        ),
        reasoning_traces.upper(),
    ):
        label = normalize_ipc_label(raw_code)
        if label and label not in labels:
            labels.append(label)
    return labels


def validate_and_repair_submission(
    parsed: dict,
    case_id: str,
    fact: str,
    fixed_sections: List[str],
    candidate_sections: List[str],
    selected_statutes: List[dict],
    selection_mode: str,
    max_llm_sections: int,
    allow_repair: bool,
) -> Tuple[Optional[dict], List[str]]:
    errors: List[str] = []

    if not isinstance(parsed, dict):
        if not allow_repair:
            return None, ["Output is not a JSON object."]
        parsed = {}
        errors.append("Output is not a JSON object.")

    reported_id = parsed.get("id")
    if reported_id != case_id:
        errors.append(
            "id does not exactly match the input: "
            f"expected {case_id!r}, received {reported_id!r}."
        )

    reasoning_traces = clean_text(parsed.get("reasoning_traces", ""))
    if not reasoning_traces:
        errors.append("reasoning_traces is empty.")

    raw_evidence = parsed.get("evidence")
    if not isinstance(raw_evidence, list):
        if not allow_repair:
            return None, errors + ["The evidence field is not a list."]
        raw_evidence = []
        errors.append("The evidence field is not a list.")

        # Accept an already sentence-keyed explanation only during Python
        # repair. This makes the runner robust to a model that skipped the
        # documented intermediate evidence structure.
        raw_explanation = parsed.get("explanation")
        if isinstance(raw_explanation, dict):
            raw_evidence = [
                {
                    "sentence": sentence,
                    "sections": sections,
                }
                for sentence, sections in raw_explanation.items()
            ]

    allowed_sections: Optional[set[str]]
    if selection_mode == "reranker_fixed":
        allowed_sections = set(fixed_sections)
    elif selection_mode == "llm_candidate_selection":
        allowed_sections = set(candidate_sections)
    else:
        allowed_sections = None

    valid_evidence: List[Tuple[str, List[str]]] = []
    predicted_order: List[str] = []

    for raw_item in raw_evidence:
        if not isinstance(raw_item, dict):
            errors.append("An evidence entry is not an object.")
            continue

        # Recover section labels independently of sentence validity.  The old
        # order discarded an otherwise valid model prediction as soon as its
        # copied sentence contained an extra quote or whitespace difference;
        # direct mode then had no label available for final safe construction.
        raw_sections = raw_item.get("sections")
        if not isinstance(raw_sections, list):
            errors.append(
                "Evidence sections must be a list: "
                f"{raw_sections!r}"
            )
            if allow_repair and raw_sections is not None:
                raw_sections = [raw_sections]
            else:
                continue

        normalized_sections: List[str] = []
        for raw_section in raw_sections:
            section_label = normalize_ipc_label(raw_section)
            if not section_label:
                errors.append(
                    f"Invalid IPC section label: {raw_section!r}"
                )
                continue

            if is_likely_cross_code_confusion(
                section_label=section_label,
                fact=fact,
                reasoning_traces=reasoning_traces,
            ):
                errors.append(
                    f"{section_label} is expressly a CrPC provision in this "
                    "fact and cannot be relabelled as IPC."
                )
                continue

            if (
                allowed_sections is not None
                and section_label not in allowed_sections
            ):
                errors.append(
                    f"Unexpected IPC section for {selection_mode}: "
                    f"{section_label}"
                )
                continue

            if section_label not in normalized_sections:
                normalized_sections.append(section_label)
            if section_label not in predicted_order:
                predicted_order.append(section_label)

        raw_sentence = str(raw_item.get("sentence", "")).strip()
        sentence = exact_sentence_from_fact(raw_sentence, fact)

        if sentence is None:
            errors.append(
                "Evidence sentence is not one complete verbatim sentence "
                f"from fact: {raw_sentence[:160]!r}"
            )

            if allow_repair:
                sentence = recover_sentence_from_fact(
                    candidate=raw_sentence,
                    fact=fact,
                )

        if sentence is None:
            continue

        if normalized_sections:
            valid_evidence.append((sentence, normalized_sections))

    if selection_mode == "reranker_fixed":
        missing = [
            section
            for section in fixed_sections
            if section not in predicted_order
        ]
        if missing:
            errors.append(f"Missing selected sections: {missing}")
        final_sections = list(fixed_sections)
    else:
        final_sections = list(predicted_order)
        max_llm_sections = max(1, int(max_llm_sections))

        if len(final_sections) > max_llm_sections:
            errors.append(
                "Too many IPC sections predicted: "
                f"{len(final_sections)} > {max_llm_sections}."
            )
            if allow_repair:
                final_sections = final_sections[:max_llm_sections]

        if not final_sections and allow_repair:
            if selection_mode == "llm_candidate_selection":
                final_sections = candidate_sections[:max_llm_sections]
            else:
                # In retrieval-free mode candidate_sections contains only
                # provisions explicitly attributed to IPC in the input fact.
                # Prefer that occurrence-ordered list after an invalid model
                # response (for example, a CrPC-as-IPC confusion).
                final_sections = (
                    candidate_sections[:max_llm_sections]
                    or [
                        f"IPC {code}"
                        for code in extract_exact_ipc_mentions(fact)
                    ][:max_llm_sections]
                )

        if not final_sections:
            errors.append("No valid IPC section was predicted.")

    reasoning_labels = extract_reasoning_ipc_labels(reasoning_traces)
    if (
        reasoning_labels
        and set(reasoning_labels) != set(final_sections)
    ):
        errors.append(
            "reasoning_traces IPC labels do not match the final sections: "
            f"reasoning={reasoning_labels}, final={final_sections}."
        )
        if allow_repair:
            reasoning_traces = ""

    if errors and not allow_repair:
        return None, errors

    if not final_sections:
        return None, errors

    statute_by_section: Dict[str, dict] = {}
    for statute in selected_statutes:
        label = normalize_ipc_label(statute.get("ipc_section"))
        if label:
            statute_by_section[label] = statute

    final_section_set = set(final_sections)
    explanation: Dict[str, List[str]] = {}

    for sentence, sections in valid_evidence:
        kept_sections = [
            section
            for section in sections
            if section in final_section_set
        ]
        if not kept_sections:
            continue

        target = explanation.setdefault(sentence, [])
        for section in kept_sections:
            if section not in target:
                target.append(section)

    explained_sections = {
        section
        for sections in explanation.values()
        for section in sections
    }

    # Guarantee evidence for every final provision. The fallback is one full
    # sentence sliced from the original fact, never a paraphrase.
    for section_label in final_sections:
        if section_label in explained_sections:
            continue

        fallback_sentence = (
            choose_explicit_ipc_sentence(
                fact=fact,
                section_label=section_label,
            )
            or choose_fallback_sentence(
                fact=fact,
                statute=statute_by_section.get(section_label, {}),
                min_sentences=1,
                max_sentences=1,
            )
        )
        fallback_sentence = (
            exact_sentence_from_fact(fallback_sentence, fact)
            or recover_sentence_from_fact(fallback_sentence, fact)
        )
        if not fallback_sentence:
            errors.append(
                f"Unable to select a verbatim sentence for {section_label}."
            )
            continue

        target = explanation.setdefault(fallback_sentence, [])
        if section_label not in target:
            target.append(section_label)

    if not explanation:
        return None, errors + ["Unable to construct a non-empty explanation."]

    section_position = {
        section: index for index, section in enumerate(final_sections)
    }
    for sections in explanation.values():
        sections.sort(
            key=lambda section: section_position.get(section, 9999)
        )

    if not reasoning_traces:
        reasoning_traces = default_reasoning_traces(
            section_labels=final_sections,
            selected_statutes=selected_statutes,
        )

    final_output = {
        "id": case_id,
        "fact": fact,
        "reasoning_traces": reasoning_traces,
        "explanation": explanation,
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
    case_id: str,
    ollama_model: str,
    ollama_url: str,
    timeout_seconds: int,
    max_retries: int,
    generation_mode: str,
    max_llm_sections: int,
) -> Tuple[dict, dict]:
    fixed_sections = [
        f"IPC {item['ipc_section']}"
        for item in pipeline_result["selected"]
    ]
    candidate_sections = pipeline_result["candidate_sections"][:30]
    selected_statutes = pipeline_result["selected_statutes"]
    fact = pipeline_result["fact"]
    selection_mode = pipeline_result["selection_mode"]

    original_prompt = build_slm_prompt(
        pipeline_result=pipeline_result,
        case_id=case_id,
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
                    case_id=case_id,
                    fact=fact,
                    fixed_sections=fixed_sections,
                    candidate_sections=candidate_sections,
                    selected_statutes=selected_statutes,
                    selection_mode=selection_mode,
                    max_llm_sections=max_llm_sections,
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

    # Final safe construction. It preserves every fixed reranker selection,
    # recovers explanation keys from the original fact, and guarantees the
    # official schema even if Ollama first returns an invalid structure.
    last_parsed: dict = {}

    if raw_outputs:
        parsed = extract_json_object(raw_outputs[-1])
        if isinstance(parsed, dict):
            last_parsed = parsed

    repaired, repair_errors = validate_and_repair_submission(
        parsed=last_parsed,
        case_id=case_id,
        fact=fact,
        fixed_sections=fixed_sections,
        candidate_sections=candidate_sections,
        selected_statutes=selected_statutes,
        selection_mode=selection_mode,
        max_llm_sections=max_llm_sections,
        allow_repair=True,
    )

    if repaired is None:
        diagnostic_errors = repair_errors
        if validation_history:
            diagnostic_errors = (
                validation_history[-1] + repair_errors
            )
        diagnostic_text = "; ".join(
            dict.fromkeys(diagnostic_errors)
        )
        if not diagnostic_text:
            diagnostic_text = (
                "no valid IPC label or verbatim evidence sentence was "
                "available."
            )
        raise RuntimeError(
            "Unable to construct a valid submission row after repair "
            f"for id={case_id!r}, selection_mode={selection_mode!r}. "
            f"Validation details: {diagnostic_text}"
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
    max_llm_sections: int,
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
                case_id = get_doc_id(
                    row,
                    fallback=f"row_{line_index:06d}",
                )
                fact = get_case_fact(row)

                if not fact:
                    raise ValueError(
                        f"Missing fact text for id={case_id!r} "
                        f"on input line {line_index + 1}."
                    )

                pipeline_result = pipeline.run(fact)

                submission_row, generation_debug = (
                    generate_submission_for_case(
                        pipeline_result=pipeline_result,
                        case_id=case_id,
                        ollama_model=ollama_model,
                        ollama_url=ollama_url,
                        timeout_seconds=timeout_seconds,
                        max_retries=max_retries,
                        generation_mode=generation_mode,
                        max_llm_sections=max_llm_sections,
                    )
                )

                append_jsonl(submission_row, output_handle)

                predicted_sections: List[str] = []
                for sections in submission_row["explanation"].values():
                    for section in sections:
                        if section not in predicted_sections:
                            predicted_sections.append(section)

                print(
                    f"[{processed_index}/{total}] "
                    f"{case_id} -> {predicted_sections} "
                    f"({pipeline_result['selection_mode']})"
                )

                if debug_handle is not None:
                    debug_row = {
                        "id": case_id,
                        "input_line": line_index + 1,
                        "selection_mode": (
                            pipeline_result["selection_mode"]
                        ),
                        "ipc_search_enabled": (
                            pipeline_result["ipc_search_enabled"]
                        ),
                        "case_search_enabled": (
                            pipeline_result["case_search_enabled"]
                        ),
                        "candidate_sections": (
                            pipeline_result["candidate_sections"]
                        ),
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
        help="Task 1 JSONL containing id and fact.",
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
        "--disable_ipc_searcher",
        action="store_true",
        help=(
            "Do not load or use the ipc_statute FAISS/BM25 database, "
            "its metadata, or the statute CrossEncoder reranker."
        ),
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
    parser.add_argument(
        "--max_llm_sections",
        type=int,
        default=3,
        help=(
            "Maximum IPC provisions accepted when Ollama selects sections "
            "(case-only or retrieval-free mode). Default: 3."
        ),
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
        use_ipc_searcher=not args.disable_ipc_searcher,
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
        max_llm_sections=max(1, args.max_llm_sections),
    )


if __name__ == "__main__":
    main()
