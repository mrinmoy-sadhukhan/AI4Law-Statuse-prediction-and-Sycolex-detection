import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None


# ============================================================
# Helpers
# ============================================================


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean_text(text: Any) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\x00", " ").replace("\x0c", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_ipc_section(value: str) -> Optional[str]:
    if value is None:
        return None
    s = str(value).upper().strip()
    s = s.replace("IPC", "")
    s = s.replace("SECTION", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")
    m = re.match(r"^(\d{1,3})([A-Z]{0,2})$", s)
    if not m:
        return None
    n = int(m.group(1))
    if n < 1 or n > 511:
        return None
    return f"{n}{m.group(2)}"


def normalize_bns_section(value: str) -> Optional[str]:
    if value is None:
        return None
    s = str(value).upper().strip()
    s = s.replace("BNS", "")
    s = s.replace("SECTION", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")
    m = re.match(r"^(\d{1,3})(?:\([0-9A-Z]+\))*[A-Z]?$", s)
    if not m:
        return None
    return s


def tokenize_legal(text: str) -> List[str]:
    """
    BM25 tokenizer tuned for legal text.
    Keeps section-like tokens such as 302, 498a, 120b, 3(5).
    Also adds normalized phrase terms for common expressions.
    """
    text = clean_text(text).lower()

    replacements = {
        "indian penal code": " ipc ",
        "bharatiya nyaya sanhita": " bns ",
        "criminal procedure code": " crpc ",
        "code of criminal procedure": " crpc ",
        "negotiable instruments act": " niact ",
        "common intention": " common_intention ",
        "unlawful assembly": " unlawful_assembly ",
        "criminal breach of trust": " criminal_breach_of_trust ",
        "grievous hurt": " grievous_hurt ",
        "dowry death": " dowry_death ",
        "attempt to murder": " attempt_to_murder ",
        "dishonestly induces": " dishonest_inducement ",
        "dishonest inducement": " dishonest_inducement ",
        "valuable security": " valuable_security ",
    }
    for k, v in replacements.items():
        text = text.replace(k, f" {v} ")

    # Keep section numbers, words, and section forms with parentheses.
    tokens = re.findall(r"\b\d{1,3}[a-z]{0,2}(?:\([0-9a-z]+\))*\b|\b[a-z_]{2,}\b", text)

    stop = {
        "the", "and", "or", "of", "to", "in", "for", "on", "by", "with", "a", "an",
        "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
        "those", "from", "as", "at", "it", "he", "she", "his", "her", "their", "they",
        "under", "section", "sections", "act", "code", "court", "case", "said",
    }

    return [t for t in tokens if t not in stop]


def minmax_normalize(score_map: Dict[int, float]) -> Dict[int, float]:
    if not score_map:
        return {}
    vals = list(score_map.values())
    lo, hi = min(vals), max(vals)
    if math.isclose(lo, hi):
        return {k: 1.0 for k in score_map}
    return {k: (v - lo) / (hi - lo) for k, v in score_map.items()}


# ============================================================
# Hybrid searcher
# ============================================================


class HybridLegalSearcher:
    def __init__(
        self,
        vector_dir: str = "vector_store/legal_kb",
        index_name: str = "combined",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        build_bm25: bool = True,
    ):
        self.vector_dir = Path(vector_dir)
        self.index_name = index_name
        self.index_path = self.vector_dir / f"{index_name}.faiss"
        self.meta_path = self.vector_dir / f"{index_name}_metadata.jsonl"

        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.meta_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = load_jsonl(self.meta_path)
        self.model = SentenceTransformer(embedding_model)

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                f"Index/metadata mismatch: index has {self.index.ntotal}, metadata has {len(self.metadata)}"
            )

        self.bm25 = None
        self.tokenized_corpus = None
        if build_bm25:
            if BM25Okapi is None:
                raise ImportError(
                    "rank-bm25 is not installed. Run: pip install rank-bm25"
                )
            texts = [self._bm25_document_text(item) for item in self.metadata]
            self.tokenized_corpus = [tokenize_legal(t) for t in texts]
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _bm25_document_text(self, item: dict) -> str:
        parts = [
            item.get("source_type", ""),
            item.get("law", ""),
            item.get("section", ""),
            item.get("title", ""),
            item.get("category", ""),
            " ".join(item.get("ipc_sections", []) or []),
            " ".join(item.get("bns_sections", []) or []),
            item.get("text", ""),
        ]
        meta = item.get("metadata", {}) or {}
        if isinstance(meta, dict):
            parts.extend([
                str(meta.get("chapter", "")),
                str(meta.get("subheading", "")),
                str(meta.get("ipc_section", "")),
                str(meta.get("bns_section", "")),
            ])
        return "\n".join(clean_text(x) for x in parts if x)

    def _passes_filters(
        self,
        item: dict,
        source_type: Optional[str] = None,
        law: Optional[str] = None,
        ipc_filter: Optional[str] = None,
        bns_filter: Optional[str] = None,
    ) -> bool:
        if source_type and item.get("source_type") != source_type:
            return False
        if law and item.get("law") != law:
            return False
        if ipc_filter:
            ipc_norm = normalize_ipc_section(ipc_filter)
            if ipc_norm not in (item.get("ipc_sections", []) or []):
                return False
        if bns_filter:
            bns_norm = normalize_bns_section(bns_filter)
            if bns_norm not in (item.get("bns_sections", []) or []):
                return False
        return True

    def vector_scores(self, query: str, fetch_k: int = 100) -> Dict[int, float]:
        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        fetch_k = min(fetch_k, self.index.ntotal)
        scores, ids = self.index.search(q_emb, fetch_k)

        out = {}
        for idx, score in zip(ids[0], scores[0]):
            if idx == -1:
                continue
            out[int(idx)] = float(score)
        return out

    def bm25_scores(self, query: str, fetch_k: int = 100) -> Dict[int, float]:
        if self.bm25 is None:
            return {}

        q_tokens = tokenize_legal(query)
        scores = self.bm25.get_scores(q_tokens)
        if len(scores) == 0:
            return {}

        fetch_k = min(fetch_k, len(scores))
        top_ids = np.argsort(scores)[::-1][:fetch_k]

        out = {}
        for idx in top_ids:
            score = float(scores[idx])
            if score > 0:
                out[int(idx)] = score
        return out

    def search(
        self,
        query: str,
        top_k: int = 10,
        fetch_k: int = 100,
        vector_weight: float = 0.60,
        bm25_weight: float = 0.40,
        source_type: Optional[str] = None,
        law: Optional[str] = None,
        ipc_filter: Optional[str] = None,
        bns_filter: Optional[str] = None,
    ) -> List[dict]:
        v_raw = self.vector_scores(query, fetch_k=fetch_k)
        b_raw = self.bm25_scores(query, fetch_k=fetch_k)

        v_norm = minmax_normalize(v_raw)
        b_norm = minmax_normalize(b_raw)

        candidate_ids = set(v_norm.keys()) | set(b_norm.keys())
        ranked = []

        for idx in candidate_ids:
            item = self.metadata[idx]
            if not self._passes_filters(
                item,
                source_type=source_type,
                law=law,
                ipc_filter=ipc_filter,
                bns_filter=bns_filter,
            ):
                continue

            hybrid = vector_weight * v_norm.get(idx, 0.0) + bm25_weight * b_norm.get(idx, 0.0)
            ranked.append((hybrid, idx))

        ranked.sort(key=lambda x: x[0], reverse=True)
        ranked = ranked[:top_k]

        results = []
        for rank, (hybrid_score, idx) in enumerate(ranked, start=1):
            item = self.metadata[idx]
            results.append({
                "rank": rank,
                "hybrid_score": float(hybrid_score),
                "vector_score_raw": float(v_raw.get(idx, 0.0)),
                "bm25_score_raw": float(b_raw.get(idx, 0.0)),
                "chunk_id": item.get("chunk_id"),
                "source_type": item.get("source_type"),
                "law": item.get("law"),
                "section": item.get("section"),
                "title": item.get("title", ""),
                "ipc_sections": item.get("ipc_sections", []) or [],
                "bns_sections": item.get("bns_sections", []) or [],
                "text": item.get("text", ""),
                "metadata": item.get("metadata", {}),
            })

        return results

    def search_ipc_candidates(self, query: str, top_k: int = 20) -> List[dict]:
        return self.search(
            query=query,
            top_k=top_k,
            fetch_k=max(100, top_k * 5),
            vector_weight=0.55,
            bm25_weight=0.45,
            source_type="ipc_statute",
            law="IPC",
        )

    def search_bns_candidates(self, query: str, top_k: int = 20) -> List[dict]:
        return self.search(
            query=query,
            top_k=top_k,
            fetch_k=max(100, top_k * 5),
            vector_weight=0.55,
            bm25_weight=0.45,
            source_type="bns_statute",
            law="BNS",
        )

    def search_similar_cases(self, query: str, top_k: int = 10) -> List[dict]:
        return self.search(
            query=query,
            top_k=top_k,
            fetch_k=max(100, top_k * 5),
            vector_weight=0.70,
            bm25_weight=0.30,
            source_type="case_example",
            law="CASE_DATA",
        )


# ============================================================
# Printing
# ============================================================


def print_results(results: List[dict], text_chars: int = 1200):
    for r in results:
        print("=" * 100)
        print("Rank:", r["rank"])
        print("Hybrid:", round(r["hybrid_score"], 4), "Vector:", round(r["vector_score_raw"], 4), "BM25:", round(r["bm25_score_raw"], 4))
        print("Source:", r["source_type"], "Law:", r["law"])
        print("IPC:", r["ipc_sections"], "BNS:", r["bns_sections"])
        if r.get("title"):
            print("Title:", r["title"])
        text = clean_text(r.get("text", ""))
        print(text[:text_chars])


# ============================================================
# CLI
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="Hybrid legal KB search: FAISS vector + BM25.")
    parser.add_argument("--vector_dir", type=str, default="vector_store/legal_kb")
    parser.add_argument("--index_name", type=str, default="combined")
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--fetch_k", type=int, default=100)
    parser.add_argument("--vector_weight", type=float, default=0.60)
    parser.add_argument("--bm25_weight", type=float, default=0.40)
    parser.add_argument("--source_type", type=str, default=None)
    parser.add_argument("--law", type=str, default=None)
    parser.add_argument("--mode", type=str, default="combined", choices=["combined", "ipc", "bns", "cases"])

    args = parser.parse_args()

    query = args.query or """
    The accused deceived the complainant and dishonestly induced him to transfer money.
    After receiving the money, the accused did not perform the promised act.
    """

    searcher = HybridLegalSearcher(
        vector_dir=args.vector_dir,
        index_name=args.index_name,
        embedding_model=args.embedding_model,
        build_bm25=True,
    )

    if args.mode == "ipc":
        results = searcher.search_ipc_candidates(query, top_k=args.top_k)
    elif args.mode == "bns":
        results = searcher.search_bns_candidates(query, top_k=args.top_k)
    elif args.mode == "cases":
        results = searcher.search_similar_cases(query, top_k=args.top_k)
    else:
        results = searcher.search(
            query=query,
            top_k=args.top_k,
            fetch_k=args.fetch_k,
            vector_weight=args.vector_weight,
            bm25_weight=args.bm25_weight,
            source_type=args.source_type,
            law=args.law,
        )

    print_results(results)


if __name__ == "__main__":
    main()


# Run combined hybrid search
# python hybrid_legal_search.py ^
#   --vector_dir vector_store/legal_kb ^
#   --index_name combined ^
#   --query "The accused deceived the complainant and dishonestly induced him to transfer money" ^
#   --top_k 10
# Search only IPC statute candidates

# This is most important for IPC prediction:

# python hybrid_legal_search.py ^
#   --vector_dir vector_store/legal_kb ^
#   --index_name ipc_statute ^
#   --mode ipc ^
#   --query "The accused deceived the complainant and dishonestly induced him to deliver money" ^
#   --top_k 20

# Expected good results should include:

# IPC 415 — Cheating
# IPC 420 — Cheating and dishonestly inducing delivery of property
# Search only similar training cases
# python hybrid_legal_search.py ^
#   --vector_dir vector_store/legal_kb ^
#   --index_name train_cases ^
#   --mode cases ^
#   --query "The accused deceived the complainant and dishonestly induced him to deliver money" ^
#   --top_k 10