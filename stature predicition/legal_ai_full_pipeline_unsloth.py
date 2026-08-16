#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Legal AI Full Pipeline

Pipeline:
Input case fact
   ↓
Hybrid IPC retrieval
   ↓
Reranker scores candidates
   ↓
Thresholding selects IPC labels
   ↓
Map IPC → BNS
   ↓
Retrieve statute text and similar cases
   ↓
SLM generates final structured answer, or prompt_only/deterministic JSON

Example:

python legal_ai_full_pipeline.py ^
  --fact "The accused deceived the complainant and dishonestly induced him to transfer money." ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --slm_mode prompt_only

With Ollama:

python legal_ai_full_pipeline.py ^
  --fact "The accused deceived the complainant and dishonestly induced him to transfer money." ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --slm_mode ollama ^
  --ollama_model qwen2.5:7b-instruct

With Unsloth:

python legal_ai_full_pipeline.py --fact "The accused deceived the complainant and dishonestly induced him to transfer money." --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --slm_mode unsloth --unsloth_model models/legal_slm_qwen3_4b_lora

Batch JSONL:

python legal_ai_full_pipeline.py ^
  --input_jsonl data/raw/test.jsonl ^
  --output_jsonl predictions/final_predictions.jsonl ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --slm_mode prompt_only
"""
import unsloth

import torch
from unsloth import FastLanguageModel
import argparse
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
UNSLOTH_MODEL = None
UNSLOTH_TOKENIZER = None

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

def load_unsloth_model(model_name_or_path, max_seq_length=4096, load_in_4bit=True):
    global UNSLOTH_MODEL, UNSLOTH_TOKENIZER

    if UNSLOTH_MODEL is None:
        UNSLOTH_MODEL, UNSLOTH_TOKENIZER = FastLanguageModel.from_pretrained(
            model_name=model_name_or_path,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=load_in_4bit,
        )

        #FastLanguageModel.for_inference(UNSLOTH_MODEL)

        UNSLOTH_MODEL.eval()
        UNSLOTH_MODEL.config.use_cache = True

    return UNSLOTH_MODEL, UNSLOTH_TOKENIZER
# ============================================================
# Basic IO
# ============================================================

def load_jsonl(path: str | Path) -> List[dict]:
    path = Path(path)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: List[dict], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False, default=str)
            f.write("\n")


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_case_text(row: dict) -> str:
    for key in ["fact", "facts", "case_facts", "text", "content", "judgment", "judgement", "body"]:
        if key in row and row[key]:
            return clean_text(row[key])
    return ""


def get_doc_id(row: dict, fallback: str) -> str:
    for key in ["doc_id", "document_id", "id", "case_id", "judgment_id", "judgement_id"]:
        if key in row and row[key]:
            return str(row[key])
    return fallback


# ============================================================
# IPC normalization and exact mentions
# ============================================================

def normalize_ipc_code(sec: Any) -> Optional[str]:
    if sec is None:
        return None

    s = str(sec).upper().strip()
    s = s.replace("SECTION", "")
    s = s.replace("SECTIONS", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("IPC", "")
    s = s.replace("I.P.C.", "")
    s = s.replace("I.P.C", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")

    m = re.match(r"^(\d{1,3})([A-Z]{0,2})$", s)
    if not m:
        return None

    n = int(m.group(1))
    if n < 1 or n > 511:
        return None

    return f"{n}{m.group(2)}"


def normalize_bns_code(sec: Any) -> Optional[str]:
    if sec is None:
        return None

    s = str(sec).upper().strip()
    s = s.replace("SECTION", "")
    s = s.replace("SECTIONS", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("BNS", "")
    s = s.replace("BHARATIYA NYAYA SANHITA", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")

    m = re.match(r"^(\d{1,3})(\([0-9A-Z]+\))*[A-Z]?$", s)
    if not m:
        return None

    return s


def extract_exact_ipc_mentions(text: str) -> List[str]:
    """
    Exact IPC mentions are used only as candidate hints, not as gold labels.
    """
    if not text:
        return []

    t = str(text).upper()
    candidates = set()

    patterns = [
        r"SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+(?:OF\s+)?(?:THE\s+)?INDIAN\s+PENAL\s+CODE",
        r"SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"IPC\s+SECTIONS?\s+([0-9A-Z,\-/\s]+)",
        r"UNDER\s+SECTIONS?\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"U/S\s+([0-9A-Z,\-/\s]+)\s+IPC",
        r"SECTION\s+(\d{1,3}[A-Z]?)\s+OF\s+(?:THE\s+)?INDIAN\s+PENAL\s+CODE",
    ]

    for pat in patterns:
        for block in re.findall(pat, t):
            block = block.replace("READ WITH", ",")
            block = block.replace("R/W", ",")
            block = block.replace("AND", ",")
            block = block.replace("&", ",")
            block = block.replace("/", ",")

            for part in re.split(r"[,;\s]+", block):
                sec = normalize_ipc_code(part)
                if sec:
                    candidates.add(sec)

    return sorted(candidates, key=lambda x: (int(re.match(r"\d+", x).group()), x))


IMPORTANT_WORDS = [
    "murder", "death", "kill", "homicide", "culpable homicide",
    "hurt", "grievous", "injury", "firearm", "gun", "knife", "assault",
    "rape", "sexual", "woman", "minor", "child",
    "dowry", "cruelty", "marriage", "husband",
    "cheat", "cheating", "deceive", "deception", "fraud", "fraudulent", "dishonest", "induce",
    "theft", "stolen", "robbery", "dacoity", "extortion",
    "trespass", "house", "shop", "lurking", "house-breaking",
    "rioting", "unlawful assembly", "common object",
    "forgery", "document", "false", "counterfeit", "fabricated",
    "criminal breach of trust", "entrusted", "misappropriation",
    "threat", "intimidation", "insult", "defamation",
    "abetment", "conspiracy", "attempt",
]


def extract_important_sentences(text: str, max_sentences: int = 8) -> str:
    if not text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", str(text))
    scored = []

    for sent in sentences:
        s_low = sent.lower()
        score = sum(1 for w in IMPORTANT_WORDS if w in s_low)

        if "accused" in s_low:
            score += 1
        if "injured" in s_low or "victim" in s_low or "deceased" in s_low:
            score += 1
        if "property" in s_low or "money" in s_low or "amount" in s_low:
            score += 1
        if "section" in s_low and ("ipc" in s_low or "indian penal code" in s_low):
            score += 1

        if score > 0:
            scored.append((score, sent))

    scored = sorted(scored, key=lambda x: x[0], reverse=True)
    selected = [s for _, s in scored[:max_sentences]]

    return " ".join(selected)


# ============================================================
# Hybrid Searcher: FAISS + BM25 over existing metadata
# ============================================================

def tokenize_for_bm25(text: str) -> List[str]:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return [t for t in text.split() if len(t) > 1]


def minmax_norm(values: List[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if abs(hi - lo) < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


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
        self.meta_path = self.vector_dir / f"{index_name}_metadata.jsonl"

        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {self.meta_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = load_jsonl(self.meta_path)

        self.embedding_model_name = embedding_model
        self.encoder = SentenceTransformer(embedding_model)

        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        self.texts = [clean_text(x.get("text", "")) for x in self.metadata]

        if BM25Okapi is not None:
            self.tokenized = [tokenize_for_bm25(t) for t in self.texts]
            self.bm25 = BM25Okapi(self.tokenized)
        else:
            self.tokenized = None
            self.bm25 = None
            print("[WARN] rank-bm25 is not installed. HybridSearcher will use vector-only search.")

    def search(
        self,
        query: str,
        top_k: int = 10,
        pool_k: int = 200,
        source_type: Optional[str] = None,
        law: Optional[str] = None,
        ipc_filter: Optional[str] = None,
        bns_filter: Optional[str] = None,
    ) -> List[dict]:
        query = clean_text(query)

        q_emb = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        pool_k = max(pool_k, top_k)
        pool_k = min(pool_k, len(self.metadata))

        vec_scores, vec_ids = self.index.search(q_emb, pool_k)
        vec_scores = vec_scores[0].tolist()
        vec_ids = vec_ids[0].tolist()

        candidates = {}
        for rank, (idx, score) in enumerate(zip(vec_ids, vec_scores)):
            if idx == -1:
                continue
            candidates[idx] = {
                "idx": idx,
                "vector_score": float(score),
                "vector_rank": rank + 1,
                "bm25_score": 0.0,
            }

        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(tokenize_for_bm25(query))
            # Take top pool_k BM25 docs
            bm25_top_ids = np.argsort(bm25_scores)[::-1][:pool_k]
            for rank, idx in enumerate(bm25_top_ids):
                idx = int(idx)
                if idx not in candidates:
                    candidates[idx] = {
                        "idx": idx,
                        "vector_score": 0.0,
                        "vector_rank": None,
                        "bm25_score": float(bm25_scores[idx]),
                    }
                else:
                    candidates[idx]["bm25_score"] = float(bm25_scores[idx])
                candidates[idx]["bm25_rank"] = rank + 1

        cand_list = list(candidates.values())
        vec_norm = minmax_norm([x["vector_score"] for x in cand_list])
        bm25_norm = minmax_norm([x["bm25_score"] for x in cand_list])

        results = []
        for item, vs, bs in zip(cand_list, vec_norm, bm25_norm):
            idx = item["idx"]
            meta = self.metadata[idx]

            if source_type and meta.get("source_type") != source_type:
                continue
            if law and meta.get("law") != law:
                continue
            if ipc_filter and ipc_filter not in meta.get("ipc_sections", []):
                continue
            if bns_filter and bns_filter not in meta.get("bns_sections", []):
                continue

            hybrid_score = self.vector_weight * vs + self.bm25_weight * bs

            out = dict(meta)
            out["_idx"] = idx
            out["vector_score"] = item["vector_score"]
            out["bm25_score"] = item["bm25_score"]
            out["hybrid_score"] = float(hybrid_score)
            results.append(out)

        results = sorted(results, key=lambda x: x["hybrid_score"], reverse=True)
        return results[:top_k]


# ============================================================
# Context stores
# ============================================================

def first_list_value(d: dict, key: str) -> List[str]:
    v = d.get(key, [])
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x)]
    return [str(v)]


class LegalContextStore:
    def __init__(self, vector_dir: str | Path):
        self.vector_dir = Path(vector_dir)
        self.ipc_meta = self._load_meta("ipc_statute")
        self.bns_meta = self._load_meta("bns_statute")
        self.map_meta = self._load_meta("ipc_bns_mapping")

        self.ipc_by_section = {}
        for row in self.ipc_meta:
            for sec in first_list_value(row, "ipc_sections"):
                self.ipc_by_section[sec] = row
            if row.get("section"):
                self.ipc_by_section[str(row["section"])] = row

        self.bns_by_section = {}
        for row in self.bns_meta:
            for sec in first_list_value(row, "bns_sections"):
                self.bns_by_section[sec] = row
            if row.get("section"):
                self.bns_by_section[str(row["section"])] = row

        self.ipc_to_bns = defaultdict(list)
        self.bns_to_ipc = defaultdict(list)
        for row in self.map_meta:
            ipcs = [normalize_ipc_code(x) for x in first_list_value(row, "ipc_sections")]
            bnss = [normalize_bns_code(x) for x in first_list_value(row, "bns_sections")]
            ipcs = [x for x in ipcs if x]
            bnss = [x for x in bnss if x]
            for ipc in ipcs:
                for bns in bnss:
                    if bns not in self.ipc_to_bns[ipc]:
                        self.ipc_to_bns[ipc].append(bns)
                    if ipc not in self.bns_to_ipc[bns]:
                        self.bns_to_ipc[bns].append(ipc)

    def _load_meta(self, index_name: str) -> List[dict]:
        path = self.vector_dir / f"{index_name}_metadata.jsonl"
        if not path.exists():
            print(f"[WARN] metadata not found: {path}")
            return []
        return load_jsonl(path)

    def get_ipc_statute(self, sec: str) -> dict:
        sec = normalize_ipc_code(sec) or str(sec)
        row = self.ipc_by_section.get(sec, {})
        return {
            "ipc_section": f"IPC {sec}",
            "title": row.get("title", ""),
            "chapter": row.get("metadata", {}).get("chapter", row.get("chapter", "")),
            "subheading": row.get("metadata", {}).get("subheading", row.get("subheading", "")),
            "text": row.get("text", ""),
        }

    def get_bns_statute(self, sec: str) -> dict:
        sec = normalize_bns_code(sec) or str(sec)
        row = self.bns_by_section.get(sec, {})
        return {
            "bns_section": f"BNS {sec}",
            "title": row.get("title", ""),
            "chapter": row.get("metadata", {}).get("chapter", row.get("chapter", "")),
            "subheading": row.get("metadata", {}).get("subheading", row.get("subheading", "")),
            "text": row.get("text", ""),
        }

    def map_ipc_to_bns(self, ipc_sections: List[str]) -> List[dict]:
        rows = []
        for sec in ipc_sections:
            ipc = normalize_ipc_code(sec)
            if not ipc:
                continue
            bnss = self.ipc_to_bns.get(ipc, [])
            if not bnss:
                rows.append({
                    "ipc_section": f"IPC {ipc}",
                    "bns_section": None,
                    "bns_title": "",
                    "relation": "not_found_in_mapping",
                })
                continue

            for bns in bnss:
                bns_row = self.get_bns_statute(bns)
                rows.append({
                    "ipc_section": f"IPC {ipc}",
                    "bns_section": f"BNS {bns}",
                    "bns_title": bns_row.get("title", ""),
                    "relation": "mapped",
                })
        return rows


# ============================================================
# Candidate generation + reranking + thresholding
# ============================================================

def generate_strong_ipc_candidates(
    fact: str,
    ipc_searcher: HybridSearcher,
    case_searcher: Optional[HybridSearcher] = None,
    top_k_statute: int = 100,
    top_k_focused: int = 100,
    top_k_cases: int = 20,
    max_candidates: int = 100,
) -> List[str]:
    candidate_scores = Counter()

    # 1. Exact IPC mentions from fact
    for sec in extract_exact_ipc_mentions(fact):
        candidate_scores[sec] += 5.0

    # 2. Hybrid search on full fact
    full_results = ipc_searcher.search(fact, top_k=top_k_statute, pool_k=max(300, top_k_statute * 3))
    for rank, r in enumerate(full_results):
        for sec in r.get("ipc_sections", []):
            sec = normalize_ipc_code(sec)
            if sec:
                candidate_scores[sec] += 2.0 / (rank + 1)

    # 3. Hybrid search on focused offence sentences
    focused_query = extract_important_sentences(fact)
    if focused_query:
        focused_results = ipc_searcher.search(focused_query, top_k=top_k_focused, pool_k=max(300, top_k_focused * 3))
        for rank, r in enumerate(focused_results):
            for sec in r.get("ipc_sections", []):
                sec = normalize_ipc_code(sec)
                if sec:
                    candidate_scores[sec] += 2.5 / (rank + 1)

    # 4. Similar cases: use their gold IPC labels if case KB is clean
    if case_searcher is not None:
        case_results = case_searcher.search(fact, top_k=top_k_cases, pool_k=max(100, top_k_cases * 5))
        for rank, r in enumerate(case_results):
            for sec in r.get("ipc_sections", []):
                sec = normalize_ipc_code(sec)
                if sec:
                    candidate_scores[sec] += 1.5 / (rank + 1)

    return [sec for sec, _ in candidate_scores.most_common(max_candidates)]


def load_threshold_config(path: str | Path) -> dict:
    cfg = load_json(path, default=None)
    if not cfg:
        return {
            "threshold": 0.50,
            "min_labels": 1,
            "max_labels": 5,
            "selection_rule": "score>=threshold, fallback to min_labels, cap at max_labels",
        }
    return cfg


def select_multilabel(scored_candidates: List[dict], cfg: dict) -> List[dict]:
    threshold = float(cfg.get("threshold", 0.50))
    min_labels = int(cfg.get("min_labels", 1))
    max_labels = int(cfg.get("max_labels", 5))

    ranked = sorted(scored_candidates, key=lambda x: x["reranker_score"], reverse=True)

    selected = [x for x in ranked if x["reranker_score"] >= threshold]

    if len(selected) < min_labels:
        selected = ranked[:min_labels]

    selected = selected[:max_labels]

    return selected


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
        self.embedding_model = embedding_model
        self.candidate_k = candidate_k

        self.context = LegalContextStore(self.vector_dir)

        print("[LOAD] IPC hybrid searcher")
        self.ipc_searcher = HybridSearcher(
            vector_dir=self.vector_dir,
            index_name="ipc_statute",
            embedding_model=embedding_model,
            vector_weight=0.55,
            bm25_weight=0.45,
        )

        self.case_searcher = None
        if use_case_searcher:
            try:
                print("[LOAD] Train-case hybrid searcher")
                self.case_searcher = HybridSearcher(
                    vector_dir=self.vector_dir,
                    index_name="train_cases",
                    embedding_model=embedding_model,
                    vector_weight=0.70,
                    bm25_weight=0.30,
                )
            except Exception as e:
                print(f"[WARN] train_cases searcher unavailable: {e}")

        print("[LOAD] CrossEncoder reranker")
        self.reranker = CrossEncoder(str(reranker_model))

        self.threshold_cfg = load_threshold_config(threshold_config)

    def score_candidates(self, fact: str, candidate_sections: List[str]) -> List[dict]:
        pairs = []
        candidate_rows = []

        for sec in candidate_sections:
            statute = self.context.get_ipc_statute(sec)
            candidate_text = statute.get("text", "")
            if not candidate_text:
                candidate_text = f"IPC Section {sec}: {statute.get('title', '')}"

            pairs.append([fact, candidate_text])
            candidate_rows.append({
                "ipc_section": sec,
                "ipc_label": f"IPC {sec}",
                "title": statute.get("title", ""),
                "statute_text": candidate_text,
            })

        if not pairs:
            return []

        scores = self.reranker.predict(pairs)
        scores = [float(x) for x in scores]

        for row, score in zip(candidate_rows, scores):
            row["reranker_score"] = score

        return sorted(candidate_rows, key=lambda x: x["reranker_score"], reverse=True)

    def retrieve_context(self, fact: str, selected: List[dict], similar_cases_k: int = 5) -> dict:
        selected_ipcs = [x["ipc_section"] for x in selected]

        ipc_statutes = [self.context.get_ipc_statute(sec) for sec in selected_ipcs]
        bns_mapping = self.context.map_ipc_to_bns(selected_ipcs)

        bns_sections = []
        for m in bns_mapping:
            if m.get("bns_section"):
                code = m["bns_section"].replace("BNS", "").strip()
                bns_sections.append(code)

        bns_statutes = [self.context.get_bns_statute(sec) for sec in sorted(set(bns_sections))]

        similar_cases = []
        if self.case_searcher is not None:
            case_results = self.case_searcher.search(fact, top_k=similar_cases_k, pool_k=50)
            for r in case_results:
                similar_cases.append({
                    "doc_id": r.get("doc_id", r.get("metadata", {}).get("doc_id", "")),
                    "case_id": r.get("case_id", r.get("metadata", {}).get("case_id", "")),
                    "ipc_sections": [f"IPC {s}" for s in r.get("ipc_sections", [])],
                    "hybrid_score": r.get("hybrid_score", 0.0),
                    "text_preview": clean_text(r.get("raw_case_text_chunk", r.get("text", "")))[:1000],
                })

        return {
            "selected_ipc_sections": [f"IPC {s}" for s in selected_ipcs],
            "ipc_statutes": ipc_statutes,
            "bns_mapping": bns_mapping,
            "bns_statutes": bns_statutes,
            "similar_cases": similar_cases,
        }

    def run(self, fact: str, top_candidates_for_context: int = 10) -> dict:
        candidate_sections = generate_strong_ipc_candidates(
            fact=fact,
            ipc_searcher=self.ipc_searcher,
            case_searcher=self.case_searcher,
            top_k_statute=max(100, self.candidate_k),
            top_k_focused=max(100, self.candidate_k),
            top_k_cases=20,
            max_candidates=self.candidate_k,
        )

        scored = self.score_candidates(fact, candidate_sections)
        selected = select_multilabel(scored, self.threshold_cfg)

        context = self.retrieve_context(fact, selected)

        return {
            "fact": fact,
            "candidate_sections": [f"IPC {s}" for s in candidate_sections],
            "scored_candidates": scored[:top_candidates_for_context],
            "selected": selected,
            "predicted_statute": [f"IPC {x['ipc_section']}" for x in selected],
            "context": context,
            "threshold_config": self.threshold_cfg,
        }


# ============================================================
# SLM prompt and generation
# ============================================================

def build_slm_prompt(pipeline_result: dict) -> str:
    fact = pipeline_result["fact"]
    selected = pipeline_result["selected"]
    context = pipeline_result["context"]
    top_candidates = pipeline_result["scored_candidates"]

    compact_ipc_statutes = []
    for s in context.get("ipc_statutes", []):
        compact_ipc_statutes.append({
            "ipc_section": s.get("ipc_section"),
            "title": s.get("title"),
            "chapter": s.get("chapter"),
            "subheading": s.get("subheading"),
            "text": clean_text(s.get("text", ""))[:1800],
        })

    compact_bns_statutes = []
    for s in context.get("bns_statutes", []):
        compact_bns_statutes.append({
            "bns_section": s.get("bns_section"),
            "title": s.get("title"),
            "chapter": s.get("chapter"),
            "subheading": s.get("subheading"),
            "text": clean_text(s.get("text", ""))[:1400],
        })

    prompt_payload = {
        "case_fact": fact,
        "reranker_selected_ipc": [
            {
                "ipc_section": f"IPC {x['ipc_section']}",
                "title": x.get("title", ""),
                "reranker_score": x.get("reranker_score"),
            }
            for x in selected
        ],
        "top_reranked_candidates": [
            {
                "ipc_section": f"IPC {x['ipc_section']}",
                "title": x.get("title", ""),
                "reranker_score": x.get("reranker_score"),
            }
            for x in top_candidates
        ],
        "ipc_statute_context": compact_ipc_statutes,
        "bns_mapping": context.get("bns_mapping", []),
        "bns_statute_context": compact_bns_statutes,
        "similar_cases": context.get("similar_cases", [])[:5],
    }

    return f"""
You are a legal AI assistant for Indian criminal law.

You must use ONLY the provided context.
Do not invent sections outside the provided reranker-selected IPC list unless you explicitly mark them as "not_selected_by_model".
Return ONLY valid JSON. No markdown.

Required JSON schema:
{{
  "ipc_sections": ["IPC ..."],
  "bns_sections": ["BNS ..."],
  "reasoning": {{
    "IPC ...": "Explain which facts satisfy the legal ingredients."
  }},
  "bns_mapping_explanation": {{
    "IPC ...": "Mapped to BNS ... if available."
  }},
  "similar_case_support": [
    {{
      "doc_id": "...",
      "why_relevant": "..."
    }}
  ],
  "rejected_top_candidates": [
    {{
      "ipc_section": "IPC ...",
      "reason": "Why not selected or lower confidence."
    }}
  ],
  "uncertainty": "Mention missing facts or legal uncertainty."
}}

Context JSON:
{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}
""".strip()


def deterministic_answer(pipeline_result: dict) -> dict:
    selected = pipeline_result["selected"]
    context = pipeline_result["context"]

    ipc_sections = [f"IPC {x['ipc_section']}" for x in selected]
    bns_sections = sorted({
        m["bns_section"] for m in context.get("bns_mapping", [])
        if m.get("bns_section")
    })

    reasoning = {}
    for x in selected:
        label = f"IPC {x['ipc_section']}"
        title = x.get("title", "")
        score = x.get("reranker_score")
        reasoning[label] = (
            f"Selected by the IPC reranker with score {score:.4f}. "
            f"Provision title: {title}. Review the cited statute text for final legal verification."
        )

    mapping_expl = {}
    for m in context.get("bns_mapping", []):
        ipc = m.get("ipc_section")
        bns = m.get("bns_section")
        if ipc and bns:
            mapping_expl[ipc] = f"Mapped to {bns} using the IPC-BNS mapping KB."

    return {
        "ipc_sections": ipc_sections,
        "bns_sections": bns_sections,
        "reasoning": reasoning,
        "bns_mapping_explanation": mapping_expl,
        "similar_case_support": [
            {
                "doc_id": c.get("doc_id"),
                "ipc_sections": c.get("ipc_sections"),
                "why_relevant": "Retrieved as a similar case from the case-example KB.",
            }
            for c in context.get("similar_cases", [])[:3]
        ],
        "rejected_top_candidates": [],
        "uncertainty": "This is model-assisted legal retrieval and ranking. Final legal use requires expert verification.",
    }


def generate_with_ollama(prompt: str, model: str, temperature: float = 0.1) -> str:
    """
    Requires Ollama installed and the model pulled locally.
    Example:
    ollama pull qwen2.5:7b-instruct
    """
    cmd = ["ollama", "run", model]
    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="ignore",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ollama failed:\nSTDERR:\n{proc.stderr}")
    return proc.stdout.strip()


def generate_with_transformers(prompt: str, model_name_or_path: str, max_new_tokens: int = 1024) -> str:
    """
    Optional local Hugging Face generation.
    This is intentionally simple. Use a small instruct model first.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        input_text = prompt

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )

    decoded = tokenizer.decode(out[0], skip_special_tokens=True)

    # Remove prompt prefix if present
    if input_text in decoded:
        decoded = decoded.split(input_text, 1)[-1].strip()

    return decoded.strip()



def generate_with_unsloth(
    prompt: str,
    model_name_or_path: str,
    max_new_tokens: int = 1024,
    max_seq_length: int = 4096,
    load_in_4bit: bool = True,
) -> str:
    """
    Local Unsloth inference for final SLM answer generation.
    This replaces only the final generation step, not FAISS/BM25/reranker.
    """
    #import torch
    #from unsloth import FastLanguageModel
    
    print(model_name_or_path)
    # model, tokenizer = FastLanguageModel.from_pretrained(
    #     model_name=model_name_or_path,
    #     max_seq_length=max_seq_length,
    #     dtype=None,
    #     load_in_4bit=load_in_4bit,
    # )

    # FastLanguageModel.for_inference(model)
    model, tokenizer = load_unsloth_model(
            model_name_or_path,
            max_seq_length,
            load_in_4bit,
        )
    model.eval()
    model.config.use_cache = True

    # Force generation config too
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = True
    messages = [
        {
            "role": "system",
            "content": "You are a legal AI assistant for Indian criminal law. Return only valid JSON."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        input_text = prompt

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_length,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return decoded.strip()


def try_parse_json(text: str) -> Any:
    text = text.strip()

    # Direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Extract first {...}
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return None


# ============================================================
# Main CLI
# ============================================================

def run_one(
    pipeline: LegalAIPipeline,
    fact: str,
    slm_mode: str,
    ollama_model: str,
    slm_model: str,
    max_new_tokens: int,
) -> dict:
    pipeline_result = pipeline.run(fact)
    prompt = build_slm_prompt(pipeline_result)

    base_answer = deterministic_answer(pipeline_result)

    if slm_mode == "none":
        return {
            "pipeline_result": pipeline_result,
            "final_answer": base_answer,
        }

    if slm_mode == "prompt_only":
        return {
            "pipeline_result": pipeline_result,
            "slm_prompt": prompt,
            "final_answer": base_answer,
        }

    if slm_mode == "ollama":
        raw = generate_with_ollama(prompt, model=ollama_model)
        parsed = try_parse_json(raw)
        return {
            "pipeline_result": pipeline_result,
            "slm_prompt": prompt,
            "slm_raw_output": raw,
            "final_answer": parsed if parsed is not None else {
                **base_answer,
                "slm_raw_output": raw,
                "parse_warning": "SLM output was not valid JSON; deterministic answer retained.",
            }
        }

    if slm_mode == "transformers":
        raw = generate_with_transformers(prompt, model_name_or_path=slm_model, max_new_tokens=max_new_tokens)
        parsed = try_parse_json(raw)
        return {
            "pipeline_result": pipeline_result,
            "slm_prompt": prompt,
            "slm_raw_output": raw,
            "final_answer": parsed if parsed is not None else {
                **base_answer,
                "slm_raw_output": raw,
                "parse_warning": "SLM output was not valid JSON; deterministic answer retained.",
            }
        }

    if slm_mode == "unsloth":
        raw = generate_with_unsloth(
            prompt,
            model_name_or_path=slm_model,
            max_new_tokens=max_new_tokens,
        )
        parsed = try_parse_json(raw)
        return {
            "pipeline_result": pipeline_result,
            "slm_prompt": prompt,
            "slm_raw_output": raw,
            "final_answer": parsed if parsed is not None else {
                **base_answer,
                "slm_raw_output": raw,
                "parse_warning": "Unsloth SLM output was not valid JSON; deterministic answer retained.",
            }
        }

    raise ValueError(f"Unknown slm_mode: {slm_mode}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--fact", type=str, default=None)
    parser.add_argument("--input_jsonl", type=str, default=None)
    parser.add_argument("--output_jsonl", type=str, default=None)

    parser.add_argument("--vector_dir", type=str, default="vector_store/legal_kb")
    parser.add_argument("--reranker_model", type=str, default="models/ipc_cross_encoder_v1")
    parser.add_argument("--threshold_config", type=str, default="models/ipc_cross_encoder_v1/threshold_config.json")
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--candidate_k", type=int, default=100)

    parser.add_argument("--slm_mode", type=str, default="prompt_only", choices=["none", "prompt_only", "ollama", "transformers", "unsloth"])
    parser.add_argument("--ollama_model", type=str, default="qwen2.5:7b-instruct")
    parser.add_argument("--slm_model", type=str, default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    parser.add_argument("--max_new_tokens", type=int, default=1024)

    args = parser.parse_args()

    pipeline = LegalAIPipeline(
        vector_dir=args.vector_dir,
        reranker_model=args.reranker_model,
        threshold_config=args.threshold_config,
        embedding_model=args.embedding_model,
        candidate_k=args.candidate_k,
    )

    if args.fact:
        out = run_one(
            pipeline=pipeline,
            fact=args.fact,
            slm_mode=args.slm_mode,
            ollama_model=args.ollama_model,
            slm_model=args.slm_model,
            max_new_tokens=args.max_new_tokens,
        )

        print(json.dumps(out["final_answer"], ensure_ascii=False, indent=2))

        if args.slm_mode == "prompt_only":
            print("\n" + "=" * 100)
            print("SLM PROMPT")
            print("=" * 100)
            print(out["slm_prompt"])

        return

    if args.input_jsonl:
        if not args.output_jsonl:
            raise ValueError("--output_jsonl is required when --input_jsonl is used.")

        rows = load_jsonl(args.input_jsonl)
        outputs = []

        for i, row in enumerate(rows):
            doc_id = get_doc_id(row, fallback=f"row_{i:06d}")
            fact = get_case_text(row)

            out = run_one(
                pipeline=pipeline,
                fact=fact,
                slm_mode=args.slm_mode,
                ollama_model=args.ollama_model,
                slm_model=args.slm_model,
                max_new_tokens=args.max_new_tokens,
            )

            final = out["final_answer"]
            outputs.append({
                "doc_id": doc_id,
                "predicted_statute": final.get("ipc_sections", []),
                "predicted_bns": final.get("bns_sections", []),
                "final_answer": final,
                "top_candidates": out["pipeline_result"].get("scored_candidates", []),
                "selected": out["pipeline_result"].get("selected", []),
            })

            print(f"[{i+1}/{len(rows)}] {doc_id} -> {outputs[-1]['predicted_statute']}")

        save_jsonl(outputs, args.output_jsonl)
        print("Saved:", args.output_jsonl)
        return

    raise ValueError("Provide either --fact or --input_jsonl.")


if __name__ == "__main__":
    main()
