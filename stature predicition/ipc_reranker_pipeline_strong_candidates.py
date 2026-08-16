"""
IPC candidate reranker pipeline for Legal AI.

Stages:
1. build_pairs  : create positive/negative IPC candidate pairs from train JSONL using hybrid retrieval
2. train        : train a CrossEncoder binary reranker
3. predict      : retrieve IPC candidates for one fact and rerank them

Expected case JSONL fields:
- doc_id
- fact
- statute: ["IPC 147", "IPC 302"] or "IPC 147"

Expected vector store files from KB builder:
- <vector_dir>/ipc_statute.faiss
- <vector_dir>/ipc_statute_metadata.jsonl

Install:
    pip install sentence-transformers faiss-cpu rank-bm25 scikit-learn pandas tqdm numpy torch

Example build pairs:
    python ipc_reranker_pipeline.py build_pairs ^
      --train_jsonl data/raw/train.jsonl ^
      --vector_dir vector_store/legal_kb ^
      --out_dir data/reranker_data

Example train:
    python ipc_reranker_pipeline.py train ^
      --pairs_dir data/reranker_data ^
      --model_out models/ipc_cross_encoder ^
      --epochs 2 ^
      --batch_size 8

Example predict:
    python ipc_reranker_pipeline.py predict ^
      --vector_dir vector_store/legal_kb ^
      --model_path models/ipc_cross_encoder ^
      --fact "The accused deceived the complainant and induced delivery of money." ^
      --top_k 10
"""

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from xml.parsers.expat import model

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, InputExample
from torch.utils.data import DataLoader


# ============================================================
# Basic IO
# ============================================================

def load_jsonl(path: str | Path) -> List[dict]:
    path = Path(path)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSON ERROR] {path} line {line_no}: {e}")
    return rows


def save_jsonl(rows: List[dict], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False, default=str)
            f.write("\n")


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\x00", " ").replace("\x0c", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# IPC label parsing
# ============================================================

def normalize_ipc_section(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).upper().strip()
    for w in ["IPC", "INDIAN PENAL CODE", "SECTION", "SECTIONS", "SEC.", "SEC"]:
        s = s.replace(w, "")
    s = s.replace(" ", "").replace("-", "")
    m = re.match(r"^(\d{1,3})([A-Z]{0,2})$", s)
    if not m:
        return None
    n = int(m.group(1))
    suffix = m.group(2)
    if n < 1 or n > 511:
        return None
    return f"{n}{suffix}"


def ipc_sort_key(sec: str):
    m = re.match(r"^(\d+)([A-Z]*)$", str(sec))
    if not m:
        return 9999, str(sec)
    return int(m.group(1)), m.group(2)


def extract_gold_ipc_from_statute(record: dict) -> List[str]:
    """
    Use only the dataset gold label field.
    Do not extract labels from fact text.
    """
    statute_value = None
    for key in ["statute", "statutes"]:
        if key in record and record[key] not in [None, "", []]:
            statute_value = record[key]
            break

    if statute_value is None:
        return ["NO_IPC_FOUND"]

    values = statute_value if isinstance(statute_value, list) else [statute_value]
    sections = []

    for value in values:
        text = str(value).upper()
        # Handles: IPC 147, IPC Section 147, Section 147 IPC, 147
        matches = re.findall(r"(?:IPC\s*)?(?:SECTION\s*)?(\d{1,3}[A-Z]{0,2})", text)
        for m in matches:
            sec = normalize_ipc_section(m)
            if sec:
                sections.append(sec)

    sections = sorted(set(sections), key=ipc_sort_key)
    return sections if sections else ["NO_IPC_FOUND"]


def get_case_text(record: dict) -> str:
    for key in ["fact", "facts", "case_facts", "text", "content", "judgment", "judgement"]:
        if key in record and record[key]:
            return clean_text(record[key])
    return ""


def get_doc_id(record: dict, fallback: str) -> str:
    for key in ["doc_id", "document_id", "id", "case_id", "judgment_id", "judgement_id"]:
        if key in record and record[key]:
            return str(record[key])
    return fallback


# ============================================================
# Strong candidate generation helpers
# ============================================================

IMPORTANT_WORDS = [
    "murder", "death", "kill", "homicide",
    "hurt", "grievous", "injury", "firearm", "gun", "pistol", "knife", "weapon",
    "rape", "sexual", "woman", "minor", "child",
    "dowry", "cruelty", "marriage", "husband", "wife",
    "cheat", "cheating", "deceive", "deception", "fraud", "fraudulent", "dishonest", "induce", "property", "money",
    "theft", "stolen", "robbery", "dacoity", "extortion",
    "trespass", "house", "shop", "lurking", "breaking",
    "rioting", "unlawful assembly", "common object", "common intention",
    "forgery", "document", "false", "counterfeit", "valuable security",
    "criminal breach of trust", "entrusted", "misappropriation",
    "threat", "intimidation", "insult", "annoyance",
]


def extract_exact_ipc_mentions(text: str) -> List[str]:
    """
    Extract IPC sections explicitly mentioned in fact text.
    This is used only as candidate generation, never as gold labels.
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
        r"SECTION\s+(\d{1,3}[A-Z]{0,2})\s+OF\s+(?:THE\s+)?INDIAN\s+PENAL\s+CODE",
        r"SECTION\s+(\d{1,3}[A-Z]{0,2})\s+IPC",
    ]

    for pat in patterns:
        for block in re.findall(pat, t):
            block = str(block)
            block = block.replace("READ WITH", ",")
            block = block.replace("R/W", ",")
            block = block.replace("AND", ",")
            block = block.replace("&", ",")
            block = block.replace("/", ",")
            block = block.replace("-", "")

            for part in re.split(r"[,;\s]+", block):
                sec = normalize_ipc_section(part)
                if sec:
                    candidates.add(sec)

    return sorted(candidates, key=ipc_sort_key)


def extract_important_sentences(text: str, max_sentences: int = 8) -> str:
    """
    Keep offence-heavy sentences for focused statute retrieval.
    This reduces noise from procedural history and long judgment discussion.
    """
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
        if "property" in s_low or "money" in s_low or "rs." in s_low:
            score += 1
        if "fire" in s_low or "shot" in s_low:
            score += 1

        if score > 0:
            scored.append((score, sent))

    scored = sorted(scored, key=lambda x: x[0], reverse=True)
    selected = [s for _, s in scored[:max_sentences]]
    return clean_text(" ".join(selected))


def generate_strong_ipc_candidates(
    fact: str,
    ipc_searcher,
    case_searcher=None,
    top_k_statute: int = 80,
    top_k_focused: int = 80,
    top_k_cases: int = 20,
    max_candidates: int = 100,
) -> List[str]:
    """
    Strong IPC candidate generator:
    1. exact IPC mentions from fact,
    2. hybrid search on full fact,
    3. hybrid search on focused offence-heavy sentences,
    4. similar case search using case gold labels.
    """
    candidate_scores = Counter()

    # 1. Exact IPC mentions from fact text
    exact = extract_exact_ipc_mentions(fact)
    for sec in exact:
        candidate_scores[sec] += 5.0

    # 2. Hybrid IPC statute search on full fact
    full_results = ipc_searcher.search(fact, top_k=top_k_statute, pool_k=max(200, top_k_statute * 3))
    for rank, r in enumerate(full_results):
        sections = r.get("ipc_sections") or [r.get("section")]
        for sec in sections:
            sec = normalize_ipc_section(sec)
            if sec:
                candidate_scores[sec] += 2.0 / (rank + 1)

    # 3. Hybrid IPC statute search on focused offence sentences
    focused_query = extract_important_sentences(fact)
    if focused_query:
        focused_results = ipc_searcher.search(focused_query, top_k=top_k_focused, pool_k=max(200, top_k_focused * 3))
        for rank, r in enumerate(focused_results):
            sections = r.get("ipc_sections") or [r.get("section")]
            for sec in sections:
                sec = normalize_ipc_section(sec)
                if sec:
                    candidate_scores[sec] += 2.5 / (rank + 1)

    # 4. Similar case retrieval: use gold IPC labels from retrieved case metadata
    if case_searcher is not None:
        try:
            case_results = case_searcher.search(fact, top_k=top_k_cases, pool_k=max(100, top_k_cases * 5))
            for rank, r in enumerate(case_results):
                sections = r.get("ipc_sections") or [r.get("section")]
                for sec in sections:
                    sec = normalize_ipc_section(sec)
                    if sec and sec != "NO_IPC_FOUND":
                        candidate_scores[sec] += 1.5 / (rank + 1)
        except Exception as e:
            print(f"[WARN] Similar-case candidate search failed: {e}")

    ranked = [sec for sec, _ in candidate_scores.most_common(max_candidates)]
    return ranked


# ============================================================
# Hybrid IPC statute search
# ============================================================

class HybridIPCRetriever:
    def __init__(
        self,
        vector_dir: str | Path,
        index_name: str = "ipc_statute",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        vector_weight: float = 0.55,
        bm25_weight: float = 0.45,
    ):
        self.vector_dir = Path(vector_dir)
        self.index_name = index_name
        self.index_path = self.vector_dir / f"{index_name}.faiss"
        self.meta_path = self.vector_dir / f"{index_name}_metadata.jsonl"

        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing metadata: {self.meta_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = load_jsonl(self.meta_path)
        self.model = SentenceTransformer(embedding_model)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        self.texts = [clean_text(x.get("text", "")) for x in self.metadata]
        self.tokenized = [self._tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized)

        # Section lookup, because candidates need full IPC text even when gold was not retrieved.
        self.section_to_item = {}
        for i, item in enumerate(self.metadata):
            for sec in item.get("ipc_sections", []) or []:
                sec_norm = normalize_ipc_section(sec)
                if sec_norm and sec_norm not in self.section_to_item:
                    self.section_to_item[sec_norm] = item

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return [t for t in text.split() if len(t) > 1]

    @staticmethod
    def _minmax(scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}
        vals = list(scores.values())
        lo, hi = min(vals), max(vals)
        if math.isclose(lo, hi):
            return {k: 1.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}

    def get_ipc_text(self, section: str) -> str:
        section = normalize_ipc_section(section) or str(section)
        item = self.section_to_item.get(section)
        if not item:
            return f"IPC Section {section}."
        return clean_text(item.get("text", f"IPC Section {section}."))

    def get_ipc_title(self, section: str) -> str:
        section = normalize_ipc_section(section) or str(section)
        item = self.section_to_item.get(section)
        if not item:
            return ""
        return clean_text(item.get("title", ""))

    def search(self, query: str, top_k: int = 30, pool_k: int = 100) -> List[dict]:
        query = clean_text(query)
        if not query:
            return []

        # Vector retrieval
        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        v_scores, v_ids = self.index.search(q_emb, min(pool_k, len(self.metadata)))
        vector_scores = {
            int(idx): float(score)
            for idx, score in zip(v_ids[0], v_scores[0])
            if int(idx) >= 0
        }

        # BM25 retrieval
        bm25_raw = self.bm25.get_scores(self._tokenize(query))
        bm25_top_ids = np.argsort(bm25_raw)[::-1][: min(pool_k, len(bm25_raw))]
        bm25_scores = {int(idx): float(bm25_raw[idx]) for idx in bm25_top_ids}

        vector_scores_n = self._minmax(vector_scores)
        bm25_scores_n = self._minmax(bm25_scores)

        all_ids = set(vector_scores_n) | set(bm25_scores_n)
        combined = []

        for idx in all_ids:
            item = self.metadata[idx]
            raw_ipc_sections = item.get("ipc_sections", []) or []
            ipc_sections = []
            for s in raw_ipc_sections:
                sec_norm = normalize_ipc_section(s)
                if sec_norm:
                    ipc_sections.append(sec_norm)
            ipc_sections = sorted(set(ipc_sections), key=ipc_sort_key)
            if not ipc_sections:
                continue
            section = ipc_sections[0]

            score = (
                self.vector_weight * vector_scores_n.get(idx, 0.0)
                + self.bm25_weight * bm25_scores_n.get(idx, 0.0)
            )
            combined.append({
                "idx": idx,
                "section": section,
                "ipc_sections": ipc_sections,
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "hybrid_score": float(score),
                "vector_score": float(vector_scores.get(idx, 0.0)),
                "bm25_score": float(bm25_scores.get(idx, 0.0)),
            })

        # Deduplicate by IPC section, keep best-scoring chunk.
        best_by_section = {}
        for r in combined:
            sec = r["section"]
            if sec not in best_by_section or r["hybrid_score"] > best_by_section[sec]["hybrid_score"]:
                best_by_section[sec] = r

        results = sorted(best_by_section.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return results[:top_k]


# ============================================================
# Dataset split and pair building
# ============================================================

def multilabel_train_val_split(cases: List[dict], val_ratio: float = 0.20, seed: int = 42):
    random.seed(seed)

    label_counter = Counter()
    case_labels = []
    for i, row in enumerate(cases):
        labels = [x for x in row["gold_ipc_sections"] if x != "NO_IPC_FOUND"]
        if not labels:
            labels = ["NO_IPC_FOUND"]
        case_labels.append(labels)
        label_counter.update(labels)

    rare_labels = {label for label, c in label_counter.items() if c <= 1}
    train_idx = set()
    candidates = []

    for i, labels in enumerate(case_labels):
        if any(label in rare_labels for label in labels):
            train_idx.add(i)
        else:
            candidates.append(i)

    n_val_target = round(len(cases) * val_ratio)
    target_val_by_label = {
        label: max(1, round(c * val_ratio)) if c > 1 else 0
        for label, c in label_counter.items()
    }

    val_idx = set()
    val_counter = Counter()

    def rarity_score(i):
        return sum(1.0 / label_counter[label] for label in case_labels[i])

    candidates = sorted(candidates, key=rarity_score, reverse=True)

    for i in candidates:
        if len(val_idx) >= n_val_target:
            break
        labels = case_labels[i]
        need = sum(max(target_val_by_label.get(label, 0) - val_counter[label], 0) for label in labels)
        if need > 0:
            val_idx.add(i)
            val_counter.update(labels)

    remaining = [i for i in candidates if i not in val_idx]
    random.shuffle(remaining)
    for i in remaining:
        if len(val_idx) >= n_val_target:
            break
        val_idx.add(i)
        val_counter.update(case_labels[i])

    for i in range(len(cases)):
        if i not in val_idx:
            train_idx.add(i)

    return sorted(train_idx), sorted(val_idx)


def prepare_cases(train_jsonl: str | Path) -> List[dict]:
    raw = load_jsonl(train_jsonl)
    cases = []
    for i, row in enumerate(raw):
        fact = get_case_text(row)
        if not fact:
            continue
        gold = extract_gold_ipc_from_statute(row)
        doc_id = get_doc_id(row, f"doc_{i:06d}")
        cases.append({
            "doc_id": doc_id,
            "fact": fact,
            "gold_ipc_sections": gold,
            "raw": row,
        })
    return cases


def build_pairs_for_case(
    case: dict,
    retriever: HybridIPCRetriever,
    case_searcher: Optional[HybridIPCRetriever] = None,
    retrieval_top_k: int = 100,
    negatives_per_positive: int = 8,
    random_negatives: int = 2,
) -> Tuple[List[dict], dict]:
    fact = case["fact"]
    gold = set([x for x in case["gold_ipc_sections"] if x != "NO_IPC_FOUND"])

    retrieved_sections = generate_strong_ipc_candidates(
        fact=fact,
        ipc_searcher=retriever,
        case_searcher=case_searcher,
        top_k_statute=max(80, retrieval_top_k),
        top_k_focused=max(80, retrieval_top_k),
        top_k_cases=20,
        max_candidates=retrieval_top_k,
    )
    retrieved_by_section = {sec: {"section": sec, "hybrid_score": 0.0} for sec in retrieved_sections}

    pairs = []

    # Positives: always include gold labels, even if retrieval missed them.
    for sec in sorted(gold, key=ipc_sort_key):
        r = retrieved_by_section.get(sec, {})
        pairs.append({
            "doc_id": case["doc_id"],
            "fact": fact,
            "ipc_section": sec,
            "candidate_title": retriever.get_ipc_title(sec),
            "candidate_text": retriever.get_ipc_text(sec),
            "label": 1,
            "retrieved_rank": retrieved_sections.index(sec) + 1 if sec in retrieved_sections else None,
            "retrieval_score": r.get("hybrid_score", 0.0),
            "gold_ipc_sections": sorted(gold, key=ipc_sort_key),
        })

    # Hard negatives from strong candidate list.
    max_hard_negatives = max(negatives_per_positive * max(1, len(gold)), negatives_per_positive)
    hard_negatives = [sec for sec in retrieved_sections if sec not in gold][:max_hard_negatives]

    for sec in hard_negatives:
        pairs.append({
            "doc_id": case["doc_id"],
            "fact": fact,
            "ipc_section": sec,
            "candidate_title": retriever.get_ipc_title(sec),
            "candidate_text": retriever.get_ipc_text(sec),
            "label": 0,
            "retrieved_rank": retrieved_sections.index(sec) + 1 if sec in retrieved_sections else None,
            "retrieval_score": retrieved_by_section.get(sec, {}).get("hybrid_score", 0.0),
            "gold_ipc_sections": sorted(gold, key=ipc_sort_key),
        })

    # Random negatives from IPC universe for diversity.
    all_sections = list(retriever.section_to_item.keys())
    random.shuffle(all_sections)
    added = 0
    existing = {p["ipc_section"] for p in pairs}
    for sec in all_sections:
        if added >= random_negatives:
            break
        if sec in gold or sec in existing:
            continue
        pairs.append({
            "doc_id": case["doc_id"],
            "fact": fact,
            "ipc_section": sec,
            "candidate_title": retriever.get_ipc_title(sec),
            "candidate_text": retriever.get_ipc_text(sec),
            "label": 0,
            "retrieved_rank": None,
            "retrieval_score": 0.0,
            "gold_ipc_sections": sorted(gold, key=ipc_sort_key),
        })
        added += 1

    report = {
        "doc_id": case["doc_id"],
        "num_gold": len(gold),
        "gold_ipc_sections": sorted(gold, key=ipc_sort_key),
        "retrieved_sections": retrieved_sections,
        "gold_in_top_5": len(gold & set(retrieved_sections[:5])),
        "gold_in_top_10": len(gold & set(retrieved_sections[:10])),
        "gold_in_top_20": len(gold & set(retrieved_sections[:20])),
        "gold_in_top_50": len(gold & set(retrieved_sections[:50])),
        "gold_in_top_100": len(gold & set(retrieved_sections[:100])),
    }

    return pairs, report


def build_pairs(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = prepare_cases(args.train_jsonl)
    print(f"Cases loaded: {len(cases)}")

    train_idx, val_idx = multilabel_train_val_split(cases, val_ratio=args.val_ratio, seed=args.seed)
    print(f"Train cases: {len(train_idx)}")
    print(f"Validation cases: {len(val_idx)}")

    retriever = HybridIPCRetriever(
        vector_dir=args.vector_dir,
        index_name="ipc_statute",
        embedding_model=args.embedding_model,
        vector_weight=args.vector_weight,
        bm25_weight=args.bm25_weight,
    )

    case_searcher = None
    try:
        case_searcher = HybridIPCRetriever(
            vector_dir=args.vector_dir,
            index_name="train_cases",
            embedding_model=args.embedding_model,
            vector_weight=0.70,
            bm25_weight=0.30,
        )
        print("Similar-case searcher loaded: train_cases")
    except Exception as e:
        print(f"[WARN] train_cases searcher not available; continuing without similar-case candidates: {e}")

    split_to_indices = {"train": train_idx, "validation": val_idx}
    all_reports = []

    for split, indices in split_to_indices.items():
        all_pairs = []
        split_reports = []
        for i in tqdm(indices, desc=f"Building {split} pairs"):
            pairs, report = build_pairs_for_case(
                cases[i],
                retriever,
                case_searcher=case_searcher,
                retrieval_top_k=args.retrieval_top_k,
                negatives_per_positive=args.negatives_per_positive,
                random_negatives=args.random_negatives,
            )
            all_pairs.extend(pairs)
            split_reports.append(report)

        save_jsonl(all_pairs, out_dir / f"{split}_pairs.jsonl")
        save_jsonl(split_reports, out_dir / f"{split}_retrieval_report.jsonl")
        all_reports.extend([{**r, "split": split} for r in split_reports])
        print(f"{split} pairs saved: {len(all_pairs)}")

    # Summary
    summary = {}
    for split in ["train", "validation"]:
        reps = [r for r in all_reports if r["split"] == split]
        denom = sum(max(1, r["num_gold"]) for r in reps)
        summary[split] = {
            "cases": len(reps),
            "gold_label_instances": denom,
            "recall_at_5": sum(r["gold_in_top_5"] for r in reps) / denom if denom else 0,
            "recall_at_10": sum(r["gold_in_top_10"] for r in reps) / denom if denom else 0,
            "recall_at_20": sum(r["gold_in_top_20"] for r in reps) / denom if denom else 0,
            "recall_at_50": sum(r["gold_in_top_50"] for r in reps) / denom if denom else 0,
            "recall_at_100": sum(r.get("gold_in_top_100", 0) for r in reps) / denom if denom else 0,
        }

    with open(out_dir / "candidate_retrieval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nCandidate retrieval summary:")
    print(json.dumps(summary, indent=2))
    print(f"Saved pairs and reports to: {out_dir}")


# ============================================================
# Train and evaluate reranker
# ============================================================

def make_pair_text(candidate_text: str, max_candidate_chars: int = 2500) -> str:
    candidate_text = clean_text(candidate_text)
    if len(candidate_text) > max_candidate_chars:
        candidate_text = candidate_text[:max_candidate_chars]
    return candidate_text


def load_pair_examples(path: str | Path, max_fact_chars: int = 3500) -> List[InputExample]:
    rows = load_jsonl(path)
    examples = []
    for r in rows:
        fact = clean_text(r.get("fact", ""))[:max_fact_chars]
        candidate = make_pair_text(r.get("candidate_text", ""))
        label = float(r.get("label", 0))
        if fact and candidate:
            examples.append(InputExample(texts=[fact, candidate], label=label))
    return examples


def score_validation_pairs(model: CrossEncoder, val_pairs_path: Path, batch_size: int = 16, top_k_values=(1, 3, 5, 10, 20)):
    rows = load_jsonl(val_pairs_path)
    inputs = []
    for r in rows:
        fact = clean_text(r.get("fact", ""))[:3500]
        candidate = make_pair_text(r.get("candidate_text", ""))
        inputs.append([fact, candidate])

    scores = model.predict(inputs, batch_size=batch_size, show_progress_bar=True)
    for r, s in zip(rows, scores):
        r["reranker_score"] = float(s)

    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)

    metrics = {}
    for k in top_k_values:
        total_gold = 0
        hit_gold = 0
        any_hit = 0
        exact_all = 0
        for doc_id, group in by_doc.items():
            gold = set(group[0].get("gold_ipc_sections", []))
            gold = {g for g in gold if g != "NO_IPC_FOUND"}
            ranked = sorted(group, key=lambda x: x.get("reranker_score", 0.0), reverse=True)
            pred = {r["ipc_section"] for r in ranked[:k]}
            total_gold += max(1, len(gold))
            hit_gold += len(gold & pred)
            any_hit += 1 if gold & pred else 0
            exact_all += 1 if gold and gold.issubset(pred) else 0

        n_docs = len(by_doc)
        metrics[f"recall_at_{k}"] = hit_gold / total_gold if total_gold else 0.0
        metrics[f"any_hit_at_{k}"] = any_hit / n_docs if n_docs else 0.0
        metrics[f"all_gold_found_at_{k}"] = exact_all / n_docs if n_docs else 0.0

    return metrics, rows


def train_reranker(args):
    pairs_dir = Path(args.pairs_dir)
    train_pairs = pairs_dir / "train_pairs.jsonl"
    val_pairs = pairs_dir / "validation_pairs.jsonl"

    if not train_pairs.exists():
        raise FileNotFoundError(f"Missing {train_pairs}. Run build_pairs first.")
    if not val_pairs.exists():
        raise FileNotFoundError(f"Missing {val_pairs}. Run build_pairs first.")

    print(f"Loading CrossEncoder: {args.base_model}")
    model = CrossEncoder(args.base_model, num_labels=1, max_length=args.max_length)

    train_examples = load_pair_examples(train_pairs)
    print(f"Training pair examples: {len(train_examples)}")

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size,
    )

    warmup_steps = math.ceil(len(train_dataloader) * args.epochs * 0.1)
    print(f"Warmup steps: {warmup_steps}")

    model.fit(
        train_dataloader=train_dataloader,
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        output_path=args.model_out,
        show_progress_bar=True,
    )
    print("Exists:", os.path.exists(args.model_out))

    if os.path.exists(args.model_out):
        print(os.listdir(args.model_out))
    else:
        print("Directory not created!")
    os.makedirs(args.model_out, exist_ok=True)
    model.save_pretrained(args.model_out)
    print(f"Saved model to: {args.model_out}")

    print("Evaluating reranker on validation pairs...")
    trained = CrossEncoder(args.model_out, max_length=args.max_length)
    metrics, scored_rows = score_validation_pairs(trained, val_pairs, batch_size=args.batch_size)

    eval_dir = Path(args.model_out) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / "validation_reranker_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    save_jsonl(scored_rows, eval_dir / "validation_scored_pairs.jsonl")

    print("\nValidation reranker metrics:")
    print(json.dumps(metrics, indent=2))


# ============================================================
# Predict
# ============================================================

def predict(args):
    retriever = HybridIPCRetriever(
        vector_dir=args.vector_dir,
        index_name="ipc_statute",
        embedding_model=args.embedding_model,
        vector_weight=args.vector_weight,
        bm25_weight=args.bm25_weight,
    )

    case_searcher = None
    try:
        case_searcher = HybridIPCRetriever(
            vector_dir=args.vector_dir,
            index_name="train_cases",
            embedding_model=args.embedding_model,
            vector_weight=0.70,
            bm25_weight=0.30,
        )
    except Exception:
        case_searcher = None

    model = CrossEncoder(args.model_path, max_length=args.max_length)

    candidate_sections = generate_strong_ipc_candidates(
        fact=args.fact,
        ipc_searcher=retriever,
        case_searcher=case_searcher,
        top_k_statute=max(80, args.candidate_k),
        top_k_focused=max(80, args.candidate_k),
        top_k_cases=20,
        max_candidates=args.candidate_k,
    )
    if not candidate_sections:
        print("No candidates found.")
        return

    pair_inputs = []
    for sec in candidate_sections:
        pair_inputs.append([clean_text(args.fact)[:3500], make_pair_text(retriever.get_ipc_text(sec))])

    scores = model.predict(pair_inputs, batch_size=args.batch_size, show_progress_bar=False)

    results = []
    for sec, s in zip(candidate_sections, scores):
        results.append({
            "ipc_section": sec,
            "title": retriever.get_ipc_title(sec),
            "hybrid_score": 0.0,
            "reranker_score": float(s),
            "text": clean_text(retriever.get_ipc_text(sec))[:1000],
        })

    results = sorted(results, key=lambda x: x["reranker_score"], reverse=True)
    top = results[: args.top_k]

    print("\nPredicted IPC candidates:")
    for i, r in enumerate(top, start=1):
        print("=" * 100)
        print(f"Rank: {i}")
        print(f"IPC: {r['ipc_section']} - {r['title']}")
        print(f"Reranker score: {r['reranker_score']:.4f}")
        print(f"Hybrid retrieval score: {r['hybrid_score']:.4f}")
        print(r["text"])

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(top, f, ensure_ascii=False, indent=2)
        print(f"Saved: {args.out_json}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build_pairs")
    p_build.add_argument("--train_jsonl", required=True)
    p_build.add_argument("--vector_dir", default="vector_store/legal_kb")
    p_build.add_argument("--out_dir", default="data/reranker_data")
    p_build.add_argument("--embedding_model", default="BAAI/bge-small-en-v1.5")
    p_build.add_argument("--val_ratio", type=float, default=0.20)
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--retrieval_top_k", type=int, default=100)
    p_build.add_argument("--negatives_per_positive", type=int, default=8)
    p_build.add_argument("--random_negatives", type=int, default=2)
    p_build.add_argument("--vector_weight", type=float, default=0.55)
    p_build.add_argument("--bm25_weight", type=float, default=0.45)

    p_train = sub.add_parser("train")
    p_train.add_argument("--pairs_dir", default="data/reranker_data")
    p_train.add_argument("--model_out", default="models/ipc_cross_encoder")
    p_train.add_argument("--base_model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p_train.add_argument("--epochs", type=int, default=2)
    p_train.add_argument("--batch_size", type=int, default=8)
    p_train.add_argument("--max_length", type=int, default=512)

    p_predict = sub.add_parser("predict")
    p_predict.add_argument("--vector_dir", default="vector_store/legal_kb")
    p_predict.add_argument("--model_path", default="models/ipc_cross_encoder")
    p_predict.add_argument("--embedding_model", default="BAAI/bge-small-en-v1.5")
    p_predict.add_argument("--fact", required=True)
    p_predict.add_argument("--candidate_k", type=int, default=50)
    p_predict.add_argument("--top_k", type=int, default=10)
    p_predict.add_argument("--batch_size", type=int, default=8)
    p_predict.add_argument("--max_length", type=int, default=512)
    p_predict.add_argument("--vector_weight", type=float, default=0.55)
    p_predict.add_argument("--bm25_weight", type=float, default=0.45)
    p_predict.add_argument("--out_json", default=None)

    args = parser.parse_args()

    if args.command == "build_pairs":
        build_pairs(args)
    elif args.command == "train":
        train_reranker(args)
    elif args.command == "predict":
        predict(args)


if __name__ == "__main__":
    main()
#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  
#python ipc_reranker_pipeline_strong_candidates.py train --pairs_dir data/reranker_data --model_out models/ipc_cross_encoder_v1 --base_model cross-encoder/ms-marco-MiniLM-L-6-v2 --epochs 3 --batch_size 8 --max_length 512