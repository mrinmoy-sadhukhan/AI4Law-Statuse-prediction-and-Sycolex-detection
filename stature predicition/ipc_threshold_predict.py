"""
Threshold tuning + multi-label IPC prediction for the Legal AI IPC reranker.

Use after training ipc_reranker_pipeline_strong_candidates.py.

Main commands:
1) tune threshold from validation scored pairs:
   python ipc_threshold_predict.py tune ^
     --scored_pairs models/ipc_cross_encoder_v1/eval/validation_scored_pairs.jsonl ^
     --out_config models/ipc_cross_encoder_v1/threshold_config.json ^
     --out_report models/ipc_cross_encoder_v1/eval/threshold_tuning_report.json

2) batch predict JSONL cases:
python ipc_threshold_predict.py predict_jsonl --input_jsonl output_ipc_split/validation_20.jsonl --output_jsonl predictions/ipc_predictions.jsonl --vector_dir vector_store --model_path models/ipc_cross_encoder_v1  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json

3) evaluate predicted JSONL if gold statute exists:
python ipc_threshold_predict.py evaluate --pred_jsonl predictions/ipc_predictions.jsonl --out_report predictions/ipc_eval_report.json

Expected scored pair fields from reranker training:
- doc_id
- ipc_section
- gold_ipc_sections
- reranker_score
- label

Expected prediction input fields:
- doc_id
- fact
- statute optional, if available for evaluation
"""

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm import tqdm


# ============================================================
# IO + text helpers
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


def save_json(obj: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\x00", " ").replace("\x0c", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# IPC parsing
# ============================================================

def normalize_ipc_section(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).upper().strip()
    for w in ["IPC", "I.P.C.", "I.P.C", "INDIAN PENAL CODE", "SECTION", "SECTIONS", "SEC.", "SEC"]:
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
    """Use only dataset gold label field; do not extract from fact body."""
    statute_value = None
    for key in ["statute", "statutes"]:
        if key in record and record[key] not in [None, "", []]:
            statute_value = record[key]
            break

    if statute_value is None:
        return []

    values = statute_value if isinstance(statute_value, list) else [statute_value]
    sections = []
    for value in values:
        text = str(value).upper()
        matches = re.findall(r"(?:IPC\s*)?(?:SECTION\s*)?(\d{1,3}[A-Z]{0,2})", text)
        for m in matches:
            sec = normalize_ipc_section(m)
            if sec:
                sections.append(sec)
    return sorted(set(sections), key=ipc_sort_key)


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
# Strong candidate generation, same logic as current reranker pipeline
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
    return clean_text(" ".join(s for _, s in scored[:max_sentences]))


# ============================================================
# Hybrid retriever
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

        self.section_to_item = {}
        for item in self.metadata:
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

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        v_scores, v_ids = self.index.search(q_emb, min(pool_k, len(self.metadata)))
        vector_scores = {int(idx): float(score) for idx, score in zip(v_ids[0], v_scores[0]) if int(idx) >= 0}

        bm25_raw = self.bm25.get_scores(self._tokenize(query))
        bm25_top_ids = np.argsort(bm25_raw)[::-1][: min(pool_k, len(bm25_raw))]
        bm25_scores = {int(idx): float(bm25_raw[idx]) for idx in bm25_top_ids}

        vector_scores_n = self._minmax(vector_scores)
        bm25_scores_n = self._minmax(bm25_scores)
        all_ids = set(vector_scores_n) | set(bm25_scores_n)
        combined = []

        for idx in all_ids:
            item = self.metadata[idx]
            ipc_sections = []
            for s in item.get("ipc_sections", []) or []:
                sec_norm = normalize_ipc_section(s)
                if sec_norm:
                    ipc_sections.append(sec_norm)
            ipc_sections = sorted(set(ipc_sections), key=ipc_sort_key)
            if not ipc_sections:
                continue
            section = ipc_sections[0]
            score = self.vector_weight * vector_scores_n.get(idx, 0.0) + self.bm25_weight * bm25_scores_n.get(idx, 0.0)
            combined.append({
                "idx": idx,
                "section": section,
                "ipc_sections": ipc_sections,
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "hybrid_score": float(score),
            })

        best_by_section = {}
        for r in combined:
            sec = r["section"]
            if sec not in best_by_section or r["hybrid_score"] > best_by_section[sec]["hybrid_score"]:
                best_by_section[sec] = r
        return sorted(best_by_section.values(), key=lambda x: x["hybrid_score"], reverse=True)[:top_k]


def generate_strong_ipc_candidates(
    fact: str,
    ipc_searcher: HybridIPCRetriever,
    case_searcher: Optional[HybridIPCRetriever] = None,
    top_k_statute: int = 80,
    top_k_focused: int = 80,
    top_k_cases: int = 20,
    max_candidates: int = 100,
) -> List[str]:
    candidate_scores = Counter()

    exact = extract_exact_ipc_mentions(fact)
    for sec in exact:
        candidate_scores[sec] += 5.0

    full_results = ipc_searcher.search(fact, top_k=top_k_statute, pool_k=max(200, top_k_statute * 3))
    for rank, r in enumerate(full_results):
        for sec in r.get("ipc_sections") or [r.get("section")]:
            sec = normalize_ipc_section(sec)
            if sec:
                candidate_scores[sec] += 2.0 / (rank + 1)

    focused_query = extract_important_sentences(fact)
    if focused_query:
        focused_results = ipc_searcher.search(focused_query, top_k=top_k_focused, pool_k=max(200, top_k_focused * 3))
        for rank, r in enumerate(focused_results):
            for sec in r.get("ipc_sections") or [r.get("section")]:
                sec = normalize_ipc_section(sec)
                if sec:
                    candidate_scores[sec] += 2.5 / (rank + 1)

    if case_searcher is not None:
        try:
            case_results = case_searcher.search(fact, top_k=top_k_cases, pool_k=max(100, top_k_cases * 5))
            for rank, r in enumerate(case_results):
                for sec in r.get("ipc_sections") or [r.get("section")]:
                    sec = normalize_ipc_section(sec)
                    if sec:
                        candidate_scores[sec] += 1.5 / (rank + 1)
        except Exception as e:
            print(f"[WARN] Similar-case candidate search failed: {e}")

    return [sec for sec, _ in candidate_scores.most_common(max_candidates)]


# ============================================================
# Threshold tuning metrics
# ============================================================

def group_scored_pairs(rows: List[dict]) -> Dict[str, List[dict]]:
    by_doc = defaultdict(list)
    for r in rows:
        doc_id = str(r.get("doc_id", "UNKNOWN"))
        sec = normalize_ipc_section(r.get("ipc_section"))
        if not sec:
            continue
        r = dict(r)
        r["ipc_section"] = sec
        r["reranker_score"] = float(r.get("reranker_score", 0.0))
        by_doc[doc_id].append(r)
    return by_doc


def get_gold_from_group(group: List[dict]) -> set:
    if not group:
        return set()
    gold = group[0].get("gold_ipc_sections", [])
    if not isinstance(gold, list):
        gold = [gold]
    out = set()
    for g in gold:
        sec = normalize_ipc_section(g)
        if sec:
            out.add(sec)
    return out


def predict_group_labels(
    group: List[dict],
    threshold: float,
    min_labels: int = 1,
    max_labels: Optional[int] = 5,
    margin_delta: Optional[float] = None,
) -> List[str]:
    ranked = sorted(group, key=lambda x: x.get("reranker_score", 0.0), reverse=True)
    if not ranked:
        return []

    selected = [r for r in ranked if float(r.get("reranker_score", 0.0)) >= threshold]

    # Optional margin rule: include labels close to top score.
    if margin_delta is not None and ranked:
        top_score = float(ranked[0].get("reranker_score", 0.0))
        close = [r for r in ranked if top_score - float(r.get("reranker_score", 0.0)) <= margin_delta]
        selected_map = {r["ipc_section"]: r for r in selected}
        for r in close:
            selected_map[r["ipc_section"]] = r
        selected = list(selected_map.values())

    # Fallback: always predict at least min_labels.
    if len(selected) < min_labels:
        selected = ranked[:min_labels]

    selected = sorted(selected, key=lambda x: x.get("reranker_score", 0.0), reverse=True)
    if max_labels is not None and max_labels > 0:
        selected = selected[:max_labels]

    seen = set()
    preds = []
    for r in selected:
        sec = normalize_ipc_section(r.get("ipc_section"))
        if sec and sec not in seen:
            preds.append(sec)
            seen.add(sec)
    return preds


def compute_multilabel_metrics(
    by_doc: Dict[str, List[dict]],
    threshold: float,
    min_labels: int = 1,
    max_labels: Optional[int] = 5,
    margin_delta: Optional[float] = None,
) -> dict:
    tp = fp = fn = 0
    doc_f1s = []
    exact = 0
    any_hit = 0
    total_docs = 0
    total_gold = 0
    total_pred = 0

    for doc_id, group in by_doc.items():
        gold = get_gold_from_group(group)
        if not gold:
            continue
        pred = set(predict_group_labels(group, threshold, min_labels=min_labels, max_labels=max_labels, margin_delta=margin_delta))
        total_docs += 1
        total_gold += len(gold)
        total_pred += len(pred)
        tp_i = len(gold & pred)
        fp_i = len(pred - gold)
        fn_i = len(gold - pred)
        tp += tp_i
        fp += fp_i
        fn += fn_i
        p_i = tp_i / (tp_i + fp_i) if tp_i + fp_i else 0.0
        r_i = tp_i / (tp_i + fn_i) if tp_i + fn_i else 0.0
        f_i = 2 * p_i * r_i / (p_i + r_i) if p_i + r_i else 0.0
        doc_f1s.append(f_i)
        exact += 1 if pred == gold else 0
        any_hit += 1 if gold & pred else 0

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "threshold": float(threshold),
        "min_labels": int(min_labels),
        "max_labels": max_labels,
        "margin_delta": margin_delta,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "macro_doc_f1": float(np.mean(doc_f1s)) if doc_f1s else 0.0,
        "exact_match": exact / total_docs if total_docs else 0.0,
        "any_hit": any_hit / total_docs if total_docs else 0.0,
        "total_docs": total_docs,
        "total_gold_labels": total_gold,
        "total_pred_labels": total_pred,
        "avg_gold_per_doc": total_gold / total_docs if total_docs else 0.0,
        "avg_pred_per_doc": total_pred / total_docs if total_docs else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def make_threshold_grid(scores: List[float], num_grid: int = 200) -> List[float]:
    if not scores:
        return [0.0]
    scores = sorted(set(float(s) for s in scores))
    if len(scores) <= num_grid:
        candidates = scores
    else:
        qs = np.linspace(0, 1, num_grid)
        candidates = sorted(set(float(np.quantile(scores, q)) for q in qs))
    # Add slightly below minimum and above maximum to test top-k fallback behavior.
    candidates = [min(scores) - 1e-6] + candidates + [max(scores) + 1e-6]
    return sorted(set(candidates))


def tune_threshold(args):
    rows = load_jsonl(args.scored_pairs)
    by_doc = group_scored_pairs(rows)
    scores = [float(r.get("reranker_score", 0.0)) for r in rows]
    thresholds = make_threshold_grid(scores, num_grid=args.num_thresholds)

    max_label_options = [int(x) for x in str(args.max_labels_options).split(",") if str(x).strip()]
    min_label_options = [int(x) for x in str(args.min_labels_options).split(",") if str(x).strip()]
    margin_options = []
    for x in str(args.margin_delta_options).split(","):
        x = x.strip()
        if not x or x.lower() == "none":
            margin_options.append(None)
        else:
            margin_options.append(float(x))

    all_results = []
    best = None

    for min_labels in min_label_options:
        for max_labels in max_label_options:
            if max_labels < min_labels:
                continue
            for margin_delta in margin_options:
                for th in thresholds:
                    m = compute_multilabel_metrics(
                        by_doc,
                        threshold=th,
                        min_labels=min_labels,
                        max_labels=max_labels,
                        margin_delta=margin_delta,
                    )
                    all_results.append(m)
                    # Primary objective: micro F1. Tie-break: recall, then precision, then exact.
                    key = (m["micro_f1"], m["micro_recall"], m["micro_precision"], m["exact_match"])
                    if best is None or key > best[0]:
                        best = (key, m)

    best_metrics = best[1]
    config = {
        "threshold": best_metrics["threshold"],
        "min_labels": best_metrics["min_labels"],
        "max_labels": best_metrics["max_labels"],
        "margin_delta": best_metrics["margin_delta"],
        "selection_rule": "score>=threshold, fallback to min_labels, cap at max_labels",
        "tuned_on": str(args.scored_pairs),
        "objective": "maximize micro_f1; tie-break recall, precision, exact_match",
        "metrics": best_metrics,
    }

    all_results_sorted = sorted(
        all_results,
        key=lambda x: (x["micro_f1"], x["micro_recall"], x["micro_precision"], x["exact_match"]),
        reverse=True,
    )

    report = {
        "best_config": config,
        "top_20_settings": all_results_sorted[:20],
        "score_range": {
            "min_score": float(min(scores)) if scores else None,
            "max_score": float(max(scores)) if scores else None,
            "mean_score": float(np.mean(scores)) if scores else None,
        },
    }

    save_json(config, args.out_config)
    save_json(report, args.out_report)

    print("\nBest threshold config:")
    print(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Saved config: {args.out_config}")
    print(f"Saved report: {args.out_report}")


# ============================================================
# Batch prediction
# ============================================================

def build_retrievers(vector_dir: str, embedding_model: str, vector_weight: float, bm25_weight: float):
    ipc_searcher = HybridIPCRetriever(
        vector_dir=vector_dir,
        index_name="ipc_statute",
        embedding_model=embedding_model,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
    )
    case_searcher = None
    try:
        case_searcher = HybridIPCRetriever(
            vector_dir=vector_dir,
            index_name="train_cases",
            embedding_model=embedding_model,
            vector_weight=0.70,
            bm25_weight=0.30,
        )
    except Exception as e:
        print(f"[WARN] train_cases searcher not available: {e}")
    return ipc_searcher, case_searcher


def score_one_fact(
    fact: str,
    model: CrossEncoder,
    ipc_searcher: HybridIPCRetriever,
    case_searcher: Optional[HybridIPCRetriever],
    candidate_k: int,
    batch_size: int,
    max_fact_chars: int = 3500,
    max_candidate_chars: int = 2500,
) -> List[dict]:
    candidate_sections = generate_strong_ipc_candidates(
        fact=fact,
        ipc_searcher=ipc_searcher,
        case_searcher=case_searcher,
        top_k_statute=max(80, candidate_k),
        top_k_focused=max(80, candidate_k),
        top_k_cases=20,
        max_candidates=candidate_k,
    )
    if not candidate_sections:
        return []

    inputs = []
    fact_short = clean_text(fact)[:max_fact_chars]
    for sec in candidate_sections:
        cand_text = clean_text(ipc_searcher.get_ipc_text(sec))[:max_candidate_chars]
        inputs.append([fact_short, cand_text])

    scores = model.predict(inputs, batch_size=batch_size, show_progress_bar=False)
    rows = []
    for rank, (sec, score) in enumerate(zip(candidate_sections, scores), start=1):
        rows.append({
            "ipc_section": sec,
            "candidate_rank": rank,
            "title": ipc_searcher.get_ipc_title(sec),
            "reranker_score": float(score),
            "candidate_text_preview": clean_text(ipc_searcher.get_ipc_text(sec))[:600],
        })
    rows = sorted(rows, key=lambda x: x["reranker_score"], reverse=True)
    return rows


def predict_jsonl(args):
    config = load_json(args.threshold_config)
    threshold = float(config["threshold"])
    min_labels = int(config.get("min_labels", 1))
    max_labels = config.get("max_labels", 5)
    if max_labels is not None:
        max_labels = int(max_labels)
    margin_delta = config.get("margin_delta", None)
    if margin_delta is not None:
        margin_delta = float(margin_delta)

    ipc_searcher, case_searcher = build_retrievers(args.vector_dir, args.embedding_model, args.vector_weight, args.bm25_weight)
    model = CrossEncoder(args.model_path, max_length=args.max_length)

    records = load_jsonl(args.input_jsonl)
    outputs = []

    for i, rec in enumerate(tqdm(records, desc="Predicting IPC labels")):
        fact = get_case_text(rec)
        doc_id = get_doc_id(rec, f"doc_{i:06d}")
        gold = extract_gold_ipc_from_statute(rec)

        scored = score_one_fact(
            fact=fact,
            model=model,
            ipc_searcher=ipc_searcher,
            case_searcher=case_searcher,
            candidate_k=args.candidate_k,
            batch_size=args.batch_size,
            max_fact_chars=args.max_fact_chars,
            max_candidate_chars=args.max_candidate_chars,
        )

        pred_sections = predict_group_labels(
            scored,
            threshold=threshold,
            min_labels=min_labels,
            max_labels=max_labels,
            margin_delta=margin_delta,
        )

        outputs.append({
            "doc_id": doc_id,
            "predicted_statute": [f"IPC {s}" for s in pred_sections],
            "predicted_ipc_sections": pred_sections,
            "gold_ipc_sections": gold,
            "threshold_used": threshold,
            "min_labels": min_labels,
            "max_labels": max_labels,
            "margin_delta": margin_delta,
            "top_candidates": scored[: args.save_top_candidates],
        })

    save_jsonl(outputs, args.output_jsonl)
    print(f"Saved predictions: {args.output_jsonl}")

    # If gold exists, also write an eval report.
    if any(o.get("gold_ipc_sections") for o in outputs):
        report = evaluate_prediction_rows(outputs)
        eval_path = Path(args.output_jsonl).with_suffix(".eval.json")
        save_json(report, eval_path)
        print("\nEvaluation from gold labels in input:")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Saved eval report: {eval_path}")


def evaluate_prediction_rows(rows: List[dict]) -> dict:
    tp = fp = fn = 0
    exact = 0
    any_hit = 0
    n = 0
    per_doc = []
    for r in rows:
        gold = set(normalize_ipc_section(x) for x in r.get("gold_ipc_sections", []) if normalize_ipc_section(x))
        pred = set(normalize_ipc_section(x) for x in r.get("predicted_ipc_sections", []) if normalize_ipc_section(x))
        if not gold:
            continue
        n += 1
        tp_i = len(gold & pred)
        fp_i = len(pred - gold)
        fn_i = len(gold - pred)
        tp += tp_i
        fp += fp_i
        fn += fn_i
        p_i = tp_i / (tp_i + fp_i) if tp_i + fp_i else 0.0
        r_i = tp_i / (tp_i + fn_i) if tp_i + fn_i else 0.0
        f_i = 2 * p_i * r_i / (p_i + r_i) if p_i + r_i else 0.0
        exact += 1 if pred == gold else 0
        any_hit += 1 if gold & pred else 0
        per_doc.append({
            "doc_id": r.get("doc_id"),
            "gold": sorted(gold, key=ipc_sort_key),
            "pred": sorted(pred, key=ipc_sort_key),
            "precision": p_i,
            "recall": r_i,
            "f1": f_i,
        })
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "num_docs_with_gold": n,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "exact_match": exact / n if n else 0.0,
        "any_hit": any_hit / n if n else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "worst_20_docs": sorted(per_doc, key=lambda x: x["f1"])[:20],
    }


def evaluate_predictions(args):
    rows = load_jsonl(args.pred_jsonl)
    report = evaluate_prediction_rows(rows)
    save_json(report, args.out_report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {args.out_report}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_tune = sub.add_parser("tune")
    p_tune.add_argument("--scored_pairs", required=True)
    p_tune.add_argument("--out_config", required=True)
    p_tune.add_argument("--out_report", required=True)
    p_tune.add_argument("--num_thresholds", type=int, default=200)
    p_tune.add_argument("--min_labels_options", default="1")
    p_tune.add_argument("--max_labels_options", default="1,2,3,4,5,8,10")
    p_tune.add_argument("--margin_delta_options", default="none")

    p_pred = sub.add_parser("predict_jsonl")
    p_pred.add_argument("--input_jsonl", required=True)
    p_pred.add_argument("--output_jsonl", required=True)
    p_pred.add_argument("--vector_dir", default="vector_store/legal_kb")
    p_pred.add_argument("--model_path", required=True)
    p_pred.add_argument("--threshold_config", required=True)
    p_pred.add_argument("--embedding_model", default="BAAI/bge-small-en-v1.5")
    p_pred.add_argument("--candidate_k", type=int, default=100)
    p_pred.add_argument("--batch_size", type=int, default=8)
    p_pred.add_argument("--max_length", type=int, default=512)
    p_pred.add_argument("--vector_weight", type=float, default=0.55)
    p_pred.add_argument("--bm25_weight", type=float, default=0.45)
    p_pred.add_argument("--max_fact_chars", type=int, default=3500)
    p_pred.add_argument("--max_candidate_chars", type=int, default=2500)
    p_pred.add_argument("--save_top_candidates", type=int, default=20)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--pred_jsonl", required=True)
    p_eval.add_argument("--out_report", required=True)

    args = parser.parse_args()
    if args.command == "tune":
        tune_threshold(args)
    elif args.command == "predict_jsonl":
        predict_jsonl(args)
    elif args.command == "evaluate":
        evaluate_predictions(args)


if __name__ == "__main__":
    main()
