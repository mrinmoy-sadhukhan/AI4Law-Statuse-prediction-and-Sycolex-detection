#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Build SLM SFT dataset for Legal AI final answer generation.

This script creates chat-style JSONL data for supervised fine-tuning.

Input:
  1. Raw train JSONL with fields like:
     - doc_id
     - fact
     - statute
     - explanation

  2. Optional pipeline prediction JSONL from legal_ai_full_pipeline_unsloth.py:
python legal_ai_full_pipeline_unsloth.py --input_jsonl output_ipc_split/train_80.jsonl --output_jsonl predictions/train_pipeline_context.jsonl --vector_dir vector_store/legal_kb --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --slm_mode none

  3. Existing vector_store/legal_kb metadata:
     - ipc_statute_metadata.jsonl
     - bns_statute_metadata.jsonl
     - ipc_bns_mapping_metadata.jsonl

Output:
  - train_slm_messages.jsonl
  - valid_slm_messages.jsonl

Each row:
{
  "messages": [
    {"role":"system","content":"..."},
    {"role":"user","content":"..."},
    {"role":"assistant","content":"{...valid JSON...}"}
  ]
}
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================
# IO
# ============================================================

def load_jsonl(path: str | Path) -> List[dict]:
    path = Path(path)
    rows = []
    if not path.exists():
        return rows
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
            json.dump(row, f, ensure_ascii=False)
            f.write("\n")


def clean_text(x: Any) -> str:
    if x is None:
        return ""
    x = str(x)
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def get_doc_id(row: dict, fallback: str) -> str:
    for key in ["doc_id", "document_id", "id", "case_id", "judgment_id", "judgement_id"]:
        if row.get(key):
            return str(row[key])
    return fallback


def get_fact(row: dict) -> str:
    for key in ["fact", "facts", "case_facts", "text", "content", "judgment", "judgement", "body"]:
        if row.get(key):
            return clean_text(row[key])
    return ""


# ============================================================
# Normalization
# ============================================================

def normalize_ipc_code(sec: Any) -> Optional[str]:
    if sec is None:
        return None

    s = str(sec).upper().strip()
    s = s.replace("INDIAN PENAL CODE", "IPC")
    s = s.replace("I.P.C.", "IPC")
    s = s.replace("I.P.C", "IPC")
    s = s.replace("SECTION", "")
    s = s.replace("SECTIONS", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("IPC", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")

    m = re.search(r"(\d{1,3})([A-Z]{0,2})", s)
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
    s = s.replace("BHARATIYA NYAYA SANHITA", "BNS")
    s = s.replace("SECTION", "")
    s = s.replace("SECTIONS", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace("BNS", "")
    s = s.replace("-", "")
    s = s.replace(" ", "")

    m = re.search(r"(\d{1,3}(?:\([0-9A-Z]+\))?[A-Z]?)", s)
    if not m:
        return None

    return m.group(1)


def extract_gold_ipc_sections(statute_value: Any) -> List[str]:
    """
    Gold labels come ONLY from row['statute'], not from fact text.
    """
    if statute_value in [None, "", []]:
        return []

    if isinstance(statute_value, list):
        values = statute_value
    else:
        values = [statute_value]

    out = set()
    for v in values:
        text = str(v).upper()

        # Works for "IPC 420", "Section 420 IPC", "420", etc.
        matches = re.findall(r"(?:IPC\s*)?(?:SECTION\s*)?(\d{1,3}[A-Z]{0,2})", text)
        for m in matches:
            sec = normalize_ipc_code(m)
            if sec:
                out.add(sec)

    return sorted(out, key=lambda x: (int(re.match(r"\d+", x).group()), x))


# ============================================================
# Metadata / statute / mapping
# ============================================================

def first_list_value(row: dict, key: str) -> List[str]:
    v = row.get(key, [])
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    return [str(v)]


class LegalMetadata:
    def __init__(self, vector_dir: str | Path):
        self.vector_dir = Path(vector_dir)
        self.ipc_rows = load_jsonl(self.vector_dir / "ipc_statute_metadata.jsonl")
        self.bns_rows = load_jsonl(self.vector_dir / "bns_statute_metadata.jsonl")
        self.map_rows = load_jsonl(self.vector_dir / "ipc_bns_mapping_metadata.jsonl")

        self.ipc_by_sec = {}
        for row in self.ipc_rows:
            sections = first_list_value(row, "ipc_sections")
            if row.get("section"):
                sections.append(str(row["section"]))
            for sec in sections:
                n = normalize_ipc_code(sec)
                if n:
                    self.ipc_by_sec[n] = row

        self.bns_by_sec = {}
        for row in self.bns_rows:
            sections = first_list_value(row, "bns_sections")
            if row.get("section"):
                sections.append(str(row["section"]))
            for sec in sections:
                n = normalize_bns_code(sec)
                if n:
                    self.bns_by_sec[n] = row

        self.ipc_to_bns = defaultdict(list)
        for row in self.map_rows:
            ipcs = [normalize_ipc_code(x) for x in first_list_value(row, "ipc_sections")]
            bnss = [normalize_bns_code(x) for x in first_list_value(row, "bns_sections")]
            ipcs = [x for x in ipcs if x]
            bnss = [x for x in bnss if x]

            for ipc in ipcs:
                for bns in bnss:
                    if bns not in self.ipc_to_bns[ipc]:
                        self.ipc_to_bns[ipc].append(bns)

    def ipc_statute_context(self, sections: List[str], max_text_chars: int = 1600) -> List[dict]:
        out = []
        seen = set()
        for sec in sections:
            n = normalize_ipc_code(sec)
            if not n or n in seen:
                continue
            seen.add(n)
            row = self.ipc_by_sec.get(n, {})
            out.append({
                "ipc_section": f"IPC {n}",
                "title": clean_text(row.get("title", "")),
                "chapter": clean_text(row.get("chapter", row.get("metadata", {}).get("chapter", ""))),
                "subheading": clean_text(row.get("subheading", row.get("metadata", {}).get("subheading", ""))),
                "text": clean_text(row.get("text", ""))[:max_text_chars],
            })
        return out

    def bns_mapping_context(self, ipc_sections: List[str]) -> List[dict]:
        out = []
        for sec in ipc_sections:
            ipc = normalize_ipc_code(sec)
            if not ipc:
                continue
            mapped = self.ipc_to_bns.get(ipc, [])
            if not mapped:
                out.append({
                    "ipc_section": f"IPC {ipc}",
                    "bns_section": None,
                    "bns_title": "",
                    "relation": "not_found_in_mapping",
                })
                continue

            for bns in mapped:
                bns_row = self.bns_by_sec.get(bns, {})
                out.append({
                    "ipc_section": f"IPC {ipc}",
                    "bns_section": f"BNS {bns}",
                    "bns_title": clean_text(bns_row.get("title", "")),
                    "relation": "mapped",
                })
        return out

    def bns_sections_from_mapping(self, ipc_sections: List[str]) -> List[str]:
        out = set()
        for sec in ipc_sections:
            ipc = normalize_ipc_code(sec)
            if ipc:
                for bns in self.ipc_to_bns.get(ipc, []):
                    out.add(f"BNS {bns}")
        return sorted(out, key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 9999)


# ============================================================
# Build prompt + assistant JSON
# ============================================================

SYSTEM_PROMPT = (
    "You are a legal AI assistant for Indian criminal law. "
    "Use only the provided legal context. "
    "Return only valid JSON. "
    "Do not add markdown, commentary, or extra text."
)


def compact_pipeline_context(pipeline_row: dict, max_top_candidates: int = 12) -> dict:
    top = pipeline_row.get("top_candidates", []) or pipeline_row.get("scored_candidates", [])
    selected = pipeline_row.get("selected", [])
    predicted = pipeline_row.get("predicted_statute", [])

    compact_top = []
    for c in top[:max_top_candidates]:
        sec = c.get("ipc_section", "")
        if sec and not str(sec).upper().startswith("IPC"):
            sec = f"IPC {sec}"
        compact_top.append({
            "ipc_section": sec,
            "title": clean_text(c.get("title", "")),
            "reranker_score": c.get("reranker_score", c.get("score", None)),
        })

    compact_selected = []
    for c in selected:
        sec = c.get("ipc_section", "")
        if sec and not str(sec).upper().startswith("IPC"):
            sec = f"IPC {sec}"
        compact_selected.append({
            "ipc_section": sec,
            "title": clean_text(c.get("title", "")),
            "reranker_score": c.get("reranker_score", c.get("score", None)),
        })

    return {
        "reranker_selected_ipc": compact_selected,
        "top_reranked_candidates": compact_top,
        "pipeline_predicted_statute": predicted,
        "pipeline_predicted_bns": pipeline_row.get("predicted_bns", []),
    }


def build_user_content(
    fact: str,
    pipeline_context: dict,
    ipc_statutes: List[dict],
    bns_mapping: List[dict],
    similar_cases: Optional[List[dict]] = None,
) -> str:
    payload = {
        "case_fact": fact,
        "reranker_selected_ipc": pipeline_context.get("reranker_selected_ipc", []),
        "top_reranked_candidates": pipeline_context.get("top_reranked_candidates", []),
        "ipc_statute_context": ipc_statutes,
        "bns_mapping": bns_mapping,
        "similar_cases": similar_cases or [],
    }

    required_schema = {
        "ipc_sections": ["IPC ..."],
        "bns_sections": ["BNS ..."],
        "reasoning": {
            "IPC ...": "Explain which facts satisfy the legal ingredients."
        },
        "bns_mapping_explanation": {
            "IPC ...": "Mapped to BNS ... if available."
        },
        "rejected_top_candidates": [
            {
                "ipc_section": "IPC ...",
                "reason": "Why this candidate is not finally selected."
            }
        ],
        "uncertainty": "Mention missing facts or uncertainty."
    }

    return (
        "Task:\n"
        "Select the applicable IPC sections from the provided legal context and explain briefly.\n"
        "Then provide mapped BNS sections if available.\n"
        "Return ONLY valid JSON matching this schema:\n"
        f"{json.dumps(required_schema, ensure_ascii=False, indent=2)}\n\n"
        "Context JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_assistant_output(
    gold_ipc_sections: List[str],
    gold_bns_sections: List[str],
    bns_mapping: List[dict],
    top_candidates: List[dict],
    source_explanation: str = "",
) -> str:
    gold_ipc_labels = [f"IPC {s}" for s in gold_ipc_sections]

    reasoning = {}
    for sec in gold_ipc_sections:
        label = f"IPC {sec}"
        if source_explanation:
            reasoning[label] = clean_text(source_explanation)[:1200]
        else:
            reasoning[label] = (
                "This section is applicable based on the labelled training data and the legal ingredients "
                "supported by the provided fact pattern and statute context."
            )

    mapping_expl = {}
    for m in bns_mapping:
        ipc = m.get("ipc_section")
        bns = m.get("bns_section")
        if ipc in gold_ipc_labels:
            if bns:
                mapping_expl[ipc] = f"Mapped to {bns} using the IPC-BNS mapping context."
            else:
                mapping_expl[ipc] = "No BNS mapping was found in the provided mapping context."

    rejected = []
    gold_set = set(gold_ipc_labels)
    for c in top_candidates[:8]:
        sec = c.get("ipc_section", "")
        if sec and not str(sec).upper().startswith("IPC"):
            sec = f"IPC {sec}"
        if sec and sec not in gold_set:
            rejected.append({
                "ipc_section": sec,
                "reason": "This candidate was retrieved but is not part of the gold statute label for this training example."
            })

    out = {
        "ipc_sections": gold_ipc_labels,
        "bns_sections": gold_bns_sections,
        "reasoning": reasoning,
        "bns_mapping_explanation": mapping_expl,
        "rejected_top_candidates": rejected,
        "uncertainty": ""
    }

    return json.dumps(out, ensure_ascii=False, indent=2)


def build_sft_rows(
    raw_rows: List[dict],
    pipeline_rows: List[dict],
    meta: LegalMetadata,
    max_top_candidates: int = 12,
    include_gold_in_context: bool = True,
    skip_no_gold: bool = True,
) -> List[dict]:
    pipe_by_doc = {}
    for i, row in enumerate(pipeline_rows):
        doc_id = get_doc_id(row, fallback=f"row_{i:06d}")
        pipe_by_doc[doc_id] = row

    sft_rows = []
    skipped_no_gold = 0

    for i, row in enumerate(raw_rows):
        doc_id = get_doc_id(row, fallback=f"row_{i:06d}")
        fact = get_fact(row)
        gold_ipc = extract_gold_ipc_sections(row.get("statute", []))

        if skip_no_gold and not gold_ipc:
            skipped_no_gold += 1
            continue

        pipe = pipe_by_doc.get(doc_id, {})
        pipe_ctx = compact_pipeline_context(pipe, max_top_candidates=max_top_candidates)

        # Candidate sections from reranker top list
        candidate_secs = []
        for c in pipe_ctx.get("top_reranked_candidates", []):
            sec = normalize_ipc_code(c.get("ipc_section", ""))
            if sec:
                candidate_secs.append(sec)

        # Add selected sections too
        for c in pipe_ctx.get("reranker_selected_ipc", []):
            sec = normalize_ipc_code(c.get("ipc_section", ""))
            if sec:
                candidate_secs.append(sec)

        # During SFT, keep gold labels in context so the SLM learns explanation/JSON formatting,
        # not impossible hallucination from missing candidates.
        if include_gold_in_context:
            candidate_secs.extend(gold_ipc)

        # Deduplicate while preserving order
        seen = set()
        all_context_secs = []
        for sec in candidate_secs:
            if sec and sec not in seen:
                seen.add(sec)
                all_context_secs.append(sec)

        ipc_statutes = meta.ipc_statute_context(all_context_secs)
        bns_mapping = meta.bns_mapping_context(gold_ipc)
        gold_bns = meta.bns_sections_from_mapping(gold_ipc)

        user_content = build_user_content(
            fact=fact,
            pipeline_context=pipe_ctx,
            ipc_statutes=ipc_statutes,
            bns_mapping=bns_mapping,
            similar_cases=[],
        )

        assistant_content = build_assistant_output(
            gold_ipc_sections=gold_ipc,
            gold_bns_sections=gold_bns,
            bns_mapping=bns_mapping,
            top_candidates=pipe_ctx.get("top_reranked_candidates", []),
            source_explanation=row.get("explanation", ""),
        )

        sft_rows.append({
            "doc_id": doc_id,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
            "gold_ipc_sections": [f"IPC {x}" for x in gold_ipc],
            "gold_bns_sections": gold_bns,
        })

    print(f"SFT rows: {len(sft_rows)}")
    print(f"Skipped no-gold rows: {skipped_no_gold}")
    return sft_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--pipeline_jsonl", type=str, default="")
    parser.add_argument("--vector_dir", type=str, default="vector_store/legal_kb")
    parser.add_argument("--out_dir", type=str, default="data/slm_sft")
    parser.add_argument("--valid_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max_top_candidates", type=int, default=12)
    parser.add_argument("--no_include_gold_in_context", action="store_true")
    parser.add_argument("--keep_no_gold", action="store_true")
    args = parser.parse_args()

    raw_rows = load_jsonl(args.train_jsonl)
    pipeline_rows = load_jsonl(args.pipeline_jsonl) if args.pipeline_jsonl else []

    print("Raw train rows:", len(raw_rows))
    print("Pipeline context rows:", len(pipeline_rows))

    meta = LegalMetadata(args.vector_dir)

    rows = build_sft_rows(
        raw_rows=raw_rows,
        pipeline_rows=pipeline_rows,
        meta=meta,
        max_top_candidates=args.max_top_candidates,
        include_gold_in_context=not args.no_include_gold_in_context,
        skip_no_gold=not args.keep_no_gold,
    )

    random.seed(args.seed)
    random.shuffle(rows)

    n_valid = int(round(len(rows) * args.valid_ratio))
    valid_rows = rows[:n_valid]
    train_rows = rows[n_valid:]

    out_dir = Path(args.out_dir)
    save_jsonl(train_rows, out_dir / "train_slm_messages.jsonl")
    save_jsonl(valid_rows, out_dir / "valid_slm_messages.jsonl")
    save_jsonl(rows, out_dir / "all_slm_messages.jsonl")

    report = {
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "valid_ratio": args.valid_ratio,
        "include_gold_in_context": not args.no_include_gold_in_context,
        "max_top_candidates": args.max_top_candidates,
    }
    (out_dir / "sft_dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved:", out_dir / "train_slm_messages.jsonl")
    print("Saved:", out_dir / "valid_slm_messages.jsonl")
    print("Saved:", out_dir / "sft_dataset_report.json")


if __name__ == "__main__":
    main()
