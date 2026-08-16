#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Build final metadata-only SycoLex Task 1 SFT data for an answer-generation SLM.

The SLM is trained as a grounded formatter/reasoner:
- IPC retrieval/reranking selects the sections.
- The SLM receives selected_ipc_sections.
- The SLM returns one statute object per selected section.
- exact_fact must be copied verbatim from the supplied fact.
- reasoning_trace must be section-specific.

Raw labelled input example:
{
  "doc_id": "2013.INSC.228.txt",
  "fact": "Full case fact...",
  "statute": ["IPC 147", "IPC 302"],
  "explanation": {
    "Exact supporting sentence for rioting.": "IPC 147",
    "Exact supporting sentence for murder.": "IPC 302"
  }
}

Output SFT row:
{
  "doc_id": "2013.INSC.228.txt",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "{\"doc_id\":...,\"statute\":[...]}"}
  ]
}

Recommended:
- Build train and validation files from already separated raw splits.
- Use --valid_jsonl to avoid creating a second random split.
- Use a teacher-reasoning JSONL when high-quality gold reasoning is available.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SYSTEM_PROMPT = (
    "You are an Indian criminal-law reasoning system. "
    "The IPC sections have already been selected by a classifier and reranker. "
    "Return only valid JSON matching the required SycoLex Task 1 schema. "
    "Copy exact_fact verbatim from the supplied case fact. "
    "Return exactly one statute object for every selected IPC section. "
    "Do not add, omit, replace, merge, or duplicate sections. "
    "Do not output Markdown, commentary, hidden reasoning, BNS provisions, "
    "scores, similar cases, rejected candidates, or uncertainty."
)


# ============================================================================
# JSONL I/O
# ============================================================================

def load_jsonl(path: str | Path) -> List[dict]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    rows: List[dict] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {file_path}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} of {file_path} is not a JSON object."
                )

            rows.append(row)

    return rows


def save_jsonl(rows: Sequence[dict], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")


def save_json(data: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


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


def get_fact(row: dict) -> str:
    """
    Preserve the supplied fact as much as possible.

    Do not collapse internal whitespace here because exact_fact supervision
    must be copied from the same text that the model receives.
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
# IPC normalization
# ============================================================================

def normalize_ipc_code(value: Any) -> Optional[str]:
    if value is None:
        return None

    text = str(value).upper().strip()
    text = text.replace("INDIAN PENAL CODE", "IPC")

    for token in (
        "SECTIONS",
        "SECTION",
        "SEC.",
        "SEC",
        "I.P.C.",
        "I.P.C",
        "IPC",
    ):
        text = text.replace(token, "")

    text = text.replace("-", "")
    text = text.replace(" ", "")

    match = re.fullmatch(r"(\d{1,3})([A-Z]{0,2})", text)
    if not match:
        return None

    number = int(match.group(1))
    if not 1 <= number <= 511:
        return None

    return f"{number}{match.group(2)}"


def normalize_ipc_label(value: Any) -> Optional[str]:
    code = normalize_ipc_code(value)
    return f"IPC {code}" if code else None


def ipc_sort_key(code: str) -> Tuple[int, str]:
    match = re.match(r"\d+", code)
    return (int(match.group()) if match else 9999, code)


def extract_gold_ipc_sections(value: Any) -> List[str]:
    if value in (None, "", []):
        return []

    values = value if isinstance(value, list) else [value]
    sections: List[str] = []

    for item in values:
        # Direct normalization first.
        direct = normalize_ipc_code(item)
        if direct:
            sections.append(direct)
            continue

        # Fall back to all IPC-like references in a longer string.
        text = str(item).upper()
        matches = re.findall(
            r"(?:IPC\s*)?(?:SECTION\s*)?(\d{1,3}[A-Z]{0,2})",
            text,
        )
        for match in matches:
            code = normalize_ipc_code(match)
            if code:
                sections.append(code)

    unique = list(dict.fromkeys(sections))
    return sorted(unique, key=ipc_sort_key)


# ============================================================================
# IPC statute metadata
# ============================================================================

def first_existing_file(
    directory: Path,
    names: Sequence[str],
) -> Optional[Path]:
    for name in names:
        candidate = directory / name
        if candidate.exists():
            return candidate
    return None


def first_list_value(row: dict, key: str) -> List[str]:
    value = row.get(key)

    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(item)
            for item in value
            if str(item).strip()
        ]

    return [str(value)] if str(value).strip() else []


class IPCMetadata:
    def __init__(self, vector_dir: str | Path):
        self.vector_dir = Path(vector_dir)

        metadata_path = first_existing_file(
            self.vector_dir,
            (
                "ipc_statute_metadata.jsonl",
                "ipc_statute_metadata.json",
            ),
        )

        if metadata_path is None:
            raise FileNotFoundError(
                "Could not find ipc_statute_metadata.jsonl "
                f"inside {self.vector_dir}"
            )

        if metadata_path.suffix == ".jsonl":
            rows = load_jsonl(metadata_path)
        else:
            loaded = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
            rows = loaded if isinstance(loaded, list) else []

        self.by_section: Dict[str, dict] = {}

        for row in rows:
            raw_sections = first_list_value(row, "ipc_sections")

            if row.get("section") is not None:
                raw_sections.append(str(row["section"]))

            for raw_section in raw_sections:
                code = normalize_ipc_code(raw_section)
                if code:
                    self.by_section[code] = row

    def get(self, section: Any) -> dict:
        code = normalize_ipc_code(section)
        row = self.by_section.get(code or "", {})

        nested = row.get("metadata", {})
        if not isinstance(nested, dict):
            nested = {}

        return {
            "section": f"IPC {code}" if code else str(section),
            "title": clean_text(row.get("title", "")),
            "chapter": clean_text(
                nested.get("chapter", row.get("chapter", ""))
            ),
            "subheading": clean_text(
                nested.get("subheading", row.get("subheading", ""))
            ),
            "statute_text": clean_text(row.get("text", "")),
        }

    def context(
        self,
        sections: Sequence[str],
        max_text_chars: int,
    ) -> List[dict]:
        return [
            {
                "section": item["section"],
                "title": item["title"],
                "chapter": item["chapter"],
                "subheading": item["subheading"],
                "statute_text": item["statute_text"][:max_text_chars],
            }
            for item in (self.get(section) for section in sections)
        ]


# ============================================================================
# Gold exact-fact extraction
# ============================================================================

def parse_possible_mapping(value: Any) -> Optional[dict]:
    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        stripped = value.strip()

        if not stripped:
            return None

        try:
            parsed_json = json.loads(stripped)
            if isinstance(parsed_json, dict):
                return parsed_json
        except Exception:
            pass

        try:
            parsed_literal = ast.literal_eval(stripped)
            if isinstance(parsed_literal, dict):
                return parsed_literal
        except Exception:
            pass

    return None


def add_fact_mapping(
    output: Dict[str, List[str]],
    exact_fact: Any,
    raw_sections: Any,
) -> None:
    fact_text = str(exact_fact).strip()
    if not fact_text:
        return

    section_values = (
        raw_sections
        if isinstance(raw_sections, list)
        else [raw_sections]
    )

    for raw_section in section_values:
        section = normalize_ipc_code(raw_section)
        if section:
            output[section].append(fact_text)


def extract_section_fact_candidates(row: dict) -> Dict[str, List[str]]:
    """
    Supported explanation shapes:

    1. {"Exact fact": "IPC 147"}
    2. {"Exact fact": ["IPC 147", "IPC 148"]}
    3. {"IPC 147": ["Exact fact A", "Exact fact B"]}
    4. A JSON/Python string representation of either mapping.
    """
    result: Dict[str, List[str]] = defaultdict(list)
    explanation = parse_possible_mapping(row.get("explanation"))

    if not explanation:
        return dict(result)

    for key, value in explanation.items():
        key_section = normalize_ipc_code(key)

        # Shape: {"IPC 147": ["fact A", "fact B"]}
        if key_section:
            facts = value if isinstance(value, list) else [value]
            for fact in facts:
                fact_text = str(fact).strip()
                if fact_text:
                    result[key_section].append(fact_text)
            continue

        # Shape: {"fact A": "IPC 147"}
        add_fact_mapping(result, key, value)

    return {
        section: list(dict.fromkeys(facts))
        for section, facts in result.items()
    }


def find_original_span(
    candidate: str,
    original_fact: str,
) -> Optional[str]:
    """
    Return the original verbatim span.

    First require an exact match. If the only difference is whitespace or
    letter case, locate and return the corresponding original text span.
    """
    candidate = candidate.strip()

    if not candidate:
        return None

    if candidate in original_fact:
        return candidate

    tokens = re.split(r"\s+", candidate)
    pattern = r"\s+".join(
        re.escape(token)
        for token in tokens
        if token
    )

    if not pattern:
        return None

    match = re.search(
        pattern,
        original_fact,
        flags=re.IGNORECASE,
    )

    return match.group(0) if match else None


LEGAL_SIGNAL_WORDS = {
    "assault", "attacked", "caused", "death", "died", "killed",
    "murder", "injury", "hurt", "grievous", "weapon", "knife",
    "firearm", "rape", "sexual", "intercourse", "consent",
    "theft", "stolen", "robbery", "dacoity", "dishonestly",
    "deceived", "cheated", "fraud", "entrusted", "misappropriated",
    "trespass", "house", "entered", "night", "threatened",
    "intimidated", "unlawful", "assembly", "rioting", "conspiracy",
    "forged", "document", "dowry", "cruelty", "kidnapped",
    "abducted", "attempted",
}


def fact_candidate_score(text: str) -> Tuple[int, int]:
    lower = text.lower()
    signal_count = sum(
        1 for word in LEGAL_SIGNAL_WORDS if word in lower
    )
    # Prefer legally informative spans, then longer spans.
    return signal_count, min(len(text), 2000)


def select_exact_fact(
    fact: str,
    candidates: Sequence[str],
    max_chars: int = 1800,
) -> Optional[str]:
    valid_spans: List[str] = []

    for candidate in candidates:
        original_span = find_original_span(candidate, fact)
        if original_span:
            valid_spans.append(original_span.strip())

    valid_spans = list(dict.fromkeys(valid_spans))

    if not valid_spans:
        return None

    valid_spans.sort(
        key=fact_candidate_score,
        reverse=True,
    )

    selected = valid_spans[0]

    if len(selected) > max_chars:
        selected = selected[:max_chars].rstrip()

        # Ensure truncation still ends at a reasonable boundary.
        boundary = max(
            selected.rfind("."),
            selected.rfind("?"),
            selected.rfind("!"),
        )
        if boundary >= max_chars // 2:
            selected = selected[:boundary + 1]

    return selected


# ============================================================================
# Optional teacher reasoning
# ============================================================================

def load_teacher_reasoning(
    path: Optional[str],
) -> Dict[str, Dict[str, str]]:
    if not path:
        return {}

    rows = load_jsonl(path)
    result: Dict[str, Dict[str, str]] = {}

    for index, row in enumerate(rows):
        doc_id = get_doc_id(row, fallback=f"row_{index:06d}")
        section_map: Dict[str, str] = {}

        raw_statute = row.get("statute", [])
        if not isinstance(raw_statute, list):
            continue

        for item in raw_statute:
            if not isinstance(item, dict):
                continue

            section = normalize_ipc_label(item.get("section"))
            reasoning = clean_text(item.get("reasoning_trace", ""))

            if section and reasoning:
                section_map[section] = reasoning

        if section_map:
            result[doc_id] = section_map

    return result


def first_statute_sentence(statute_text: str) -> str:
    statute_text = clean_text(statute_text)
    if not statute_text:
        return ""

    parts = re.split(r"(?<=[.!?])\s+", statute_text)
    sentence = parts[0].strip() if parts else statute_text

    if len(sentence) > 500:
        sentence = sentence[:500].rstrip()

    return sentence


def template_reasoning(
    section_label: str,
    exact_fact: str,
    statute: dict,
) -> str:
    title = clean_text(statute.get("title", ""))
    statutory_rule = first_statute_sentence(
        statute.get("statute_text", "")
    )

    if title and statutory_rule:
        return (
            f"{section_label} applies because the quoted fact describes "
            f"conduct relevant to {title}. The factual conduct corresponds "
            f"to the statutory rule that {statutory_rule}"
        )

    if title:
        return (
            f"{section_label} applies because the quoted fact describes "
            f"conduct falling within the provision concerning {title}."
        )

    return (
        f"{section_label} applies because the quoted fact provides the "
        f"factual basis for the essential ingredients of that provision."
    )


# ============================================================================
# Prompt and target construction
# ============================================================================

def build_user_content(
    doc_id: str,
    fact: str,
    selected_sections: Sequence[str],
    statute_context: Sequence[dict],
) -> str:
    payload = {
        "doc_id": doc_id,
        "fact": fact,
        "selected_ipc_sections": list(selected_sections),
        "number_of_selected_sections": len(selected_sections),
        "ipc_statute_context": list(statute_context),
    }

    return f"""
Generate one official SycoLex Task 1 prediction.

The IPC classifier and reranker have already selected the sections.
Do not perform unrestricted section classification.

Rules:

1. Copy doc_id exactly.
2. Return exactly one statute object for every selected_ipc_sections item.
3. Preserve the selected section order.
4. Do not add, omit, replace, merge, or duplicate sections.
5. Copy exact_fact verbatim from fact.
6. exact_fact must be an exact substring of fact.
7. Do not paraphrase, summarize, spell-correct, or rewrite exact_fact.
8. reasoning_trace must explain how the quoted fact supports only that section.
9. Use the statute context for legal correctness.
10. Return valid JSON only.

Required output:

{{
  "doc_id": "<exact input doc_id>",
  "statute": [
    {{
      "section": "IPC <number>",
      "exact_fact": "<verbatim supporting text from fact>",
      "reasoning_trace": "<section-specific legal explanation>"
    }}
  ]
}}

Input context:

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_assistant_target(
    doc_id: str,
    selected_sections: Sequence[str],
    exact_fact_by_section: Dict[str, str],
    metadata: IPCMetadata,
    teacher_reasoning: Dict[str, str],
) -> str:
    statute_entries = []

    for section_label in selected_sections:
        code = normalize_ipc_code(section_label)
        if not code:
            raise ValueError(f"Invalid selected section: {section_label}")

        exact_fact = exact_fact_by_section[code]
        statute = metadata.get(code)

        reasoning = clean_text(
            teacher_reasoning.get(f"IPC {code}", "")
        )

        if not reasoning:
            reasoning = template_reasoning(
                section_label=f"IPC {code}",
                exact_fact=exact_fact,
                statute=statute,
            )

        statute_entries.append(
            {
                "section": f"IPC {code}",
                "exact_fact": exact_fact,
                "reasoning_trace": reasoning,
            }
        )

    target = {
        "doc_id": doc_id,
        "statute": statute_entries,
    }

    return json.dumps(
        target,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def validate_sft_row(row: dict) -> List[str]:
    errors: List[str] = []

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return ["messages must contain exactly system, user, assistant."]

    roles = [message.get("role") for message in messages]
    if roles != ["system", "user", "assistant"]:
        errors.append(f"Invalid role order: {roles}")

    try:
        target = json.loads(messages[-1].get("content", ""))
    except Exception as exc:
        return [f"Assistant target is not valid JSON: {exc}"]

    if set(target.keys()) != {"doc_id", "statute"}:
        errors.append(
            "Assistant target keys must be exactly doc_id and statute."
        )

    if target.get("doc_id") != row.get("doc_id"):
        errors.append("Target doc_id differs from outer doc_id.")

    statute = target.get("statute")
    if not isinstance(statute, list) or not statute:
        errors.append("Target statute must be a non-empty list.")
        return errors

    fact = row.get("_validation_fact", "")
    expected_sections = row.get("gold_ipc_sections", [])
    output_sections = []

    for index, item in enumerate(statute):
        if not isinstance(item, dict):
            errors.append(f"statute[{index}] is not an object.")
            continue

        expected_keys = {
            "section",
            "exact_fact",
            "reasoning_trace",
        }

        if set(item.keys()) != expected_keys:
            errors.append(
                f"statute[{index}] has incorrect fields."
            )

        section = normalize_ipc_label(item.get("section"))
        if not section:
            errors.append(
                f"statute[{index}] has invalid section."
            )
            continue

        output_sections.append(section)

        exact_fact = item.get("exact_fact", "")
        if not isinstance(exact_fact, str) or not exact_fact:
            errors.append(f"{section}: exact_fact is empty.")
        elif exact_fact not in fact:
            errors.append(
                f"{section}: exact_fact is not a verbatim fact substring."
            )

        reasoning = item.get("reasoning_trace", "")
        if not isinstance(reasoning, str) or not clean_text(reasoning):
            errors.append(f"{section}: reasoning_trace is empty.")

    if output_sections != expected_sections:
        errors.append(
            "Output section order differs from selected/gold section order."
        )

    return errors


# ============================================================================
# Dataset construction
# ============================================================================

def build_rows(
    raw_rows: Sequence[dict],
    metadata: IPCMetadata,
    teacher_by_doc: Dict[str, Dict[str, str]],
    max_statute_chars: int,
    max_exact_fact_chars: int,
    strict_exact_fact: bool,
) -> Tuple[List[dict], dict]:
    output_rows: List[dict] = []
    report = Counter()

    for index, raw_row in enumerate(raw_rows):
        report["input_rows"] += 1

        doc_id = get_doc_id(
            raw_row,
            fallback=f"row_{index:06d}",
        )
        fact = get_fact(raw_row)
        gold_codes = extract_gold_ipc_sections(
            raw_row.get("statute", [])
        )

        if not fact:
            report["skipped_missing_fact"] += 1
            continue

        if not gold_codes:
            report["skipped_missing_gold_sections"] += 1
            continue

        fact_candidates = extract_section_fact_candidates(raw_row)
        exact_fact_by_section: Dict[str, str] = {}
        missing_sections: List[str] = []

        for code in gold_codes:
            selected_fact = select_exact_fact(
                fact=fact,
                candidates=fact_candidates.get(code, []),
                max_chars=max_exact_fact_chars,
            )

            if selected_fact:
                exact_fact_by_section[code] = selected_fact
            else:
                missing_sections.append(code)

        if missing_sections:
            report["rows_missing_exact_fact_for_some_section"] += 1
            report["missing_exact_fact_sections_total"] += len(
                missing_sections
            )

            if strict_exact_fact:
                report["skipped_missing_exact_fact"] += 1
                continue

            # Non-strict mode is intentionally conservative: use the first
            # complete sentence only when no labelled exact span exists.
            sentences = [
                part.strip()
                for part in re.split(
                    r"(?<=[.!?])(?:\s+|\n+)",
                    fact,
                )
                if part.strip()
            ]
            fallback = sentences[0] if sentences else fact

            for code in missing_sections:
                exact_fact_by_section[code] = fallback

            report["rows_using_fallback_exact_fact"] += 1

        selected_labels = [
            f"IPC {code}"
            for code in gold_codes
        ]

        statute_context = metadata.context(
            sections=gold_codes,
            max_text_chars=max_statute_chars,
        )

        user_content = build_user_content(
            doc_id=doc_id,
            fact=fact,
            selected_sections=selected_labels,
            statute_context=statute_context,
        )

        assistant_content = build_assistant_target(
            doc_id=doc_id,
            selected_sections=selected_labels,
            exact_fact_by_section=exact_fact_by_section,
            metadata=metadata,
            teacher_reasoning=teacher_by_doc.get(doc_id, {}),
        )

        row = {
            "doc_id": doc_id,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_content,
                },
                {
                    "role": "assistant",
                    "content": assistant_content,
                },
            ],
            "gold_ipc_sections": selected_labels,
            "_validation_fact": fact,
        }

        errors = validate_sft_row(row)
        if errors:
            report["skipped_validation_error"] += 1
            continue

        row.pop("_validation_fact", None)
        output_rows.append(row)

        report["output_rows"] += 1
        report["total_target_statutes"] += len(gold_codes)

        if len(gold_codes) > 1:
            report["multi_statute_rows"] += 1

        if teacher_by_doc.get(doc_id):
            report["rows_with_teacher_reasoning"] += 1
        else:
            report["rows_with_template_reasoning"] += 1

    report_dict = dict(report)

    if output_rows:
        report_dict["average_statutes_per_row"] = (
            report["total_target_statutes"]
            / report["output_rows"]
        )
    else:
        report_dict["average_statutes_per_row"] = 0.0

    return output_rows, report_dict


def split_rows(
    rows: List[dict],
    valid_ratio: float,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)

    if not shuffled or valid_ratio <= 0:
        return shuffled, []

    valid_count = max(
        1,
        int(round(len(shuffled) * valid_ratio)),
    )
    valid_rows = shuffled[:valid_count]
    train_rows = shuffled[valid_count:]

    return train_rows, valid_rows


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_jsonl",
        required=True,
        help="Raw labelled training JSONL.",
    )
    parser.add_argument(
        "--valid_jsonl",
        default="",
        help=(
            "Optional raw labelled validation JSONL. "
            "Recommended when a fixed split already exists."
        ),
    )
    parser.add_argument(
        "--teacher_jsonl",
        default="",
        help=(
            "Optional submission-like JSONL containing reviewed "
            "reasoning_trace values."
        ),
    )
    parser.add_argument(
        "--vector_dir",
        default="vector_store/legal_kb",
    )
    parser.add_argument(
        "--out_dir",
        default="data/slm_sft_task1",
    )
    parser.add_argument(
        "--valid_ratio",
        type=float,
        default=0.15,
        help=(
            "Used only when --valid_jsonl is not supplied."
        ),
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--max_statute_chars",
        type=int,
        default=2200,
    )
    parser.add_argument(
        "--max_exact_fact_chars",
        type=int,
        default=1800,
    )
    parser.add_argument(
        "--allow_fallback_exact_fact",
        action="store_true",
        help=(
            "Keep rows without labelled exact spans by using a fallback "
            "sentence. Not recommended for final training."
        ),
    )

    args = parser.parse_args()

    metadata = IPCMetadata(args.vector_dir)
    teacher_by_doc = load_teacher_reasoning(
        args.teacher_jsonl or None
    )

    train_raw = load_jsonl(args.train_jsonl)

    train_built, train_report = build_rows(
        raw_rows=train_raw,
        metadata=metadata,
        teacher_by_doc=teacher_by_doc,
        max_statute_chars=args.max_statute_chars,
        max_exact_fact_chars=args.max_exact_fact_chars,
        strict_exact_fact=not args.allow_fallback_exact_fact,
    )

    if args.valid_jsonl:
        valid_raw = load_jsonl(args.valid_jsonl)

        valid_built, valid_report = build_rows(
            raw_rows=valid_raw,
            metadata=metadata,
            teacher_by_doc=teacher_by_doc,
            max_statute_chars=args.max_statute_chars,
            max_exact_fact_chars=args.max_exact_fact_chars,
            strict_exact_fact=not args.allow_fallback_exact_fact,
        )

        train_rows = train_built
        valid_rows = valid_built

    else:
        train_rows, valid_rows = split_rows(
            rows=train_built,
            valid_ratio=args.valid_ratio,
            seed=args.seed,
        )
        valid_report = {
            "source": "split_from_built_train_rows",
            "valid_ratio": args.valid_ratio,
        }

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_jsonl(
        train_rows,
        output_dir / "train_slm_messages.jsonl",
    )
    save_jsonl(
        valid_rows,
        output_dir / "valid_slm_messages.jsonl",
    )
    save_jsonl(
        train_rows + valid_rows,
        output_dir / "all_slm_messages.jsonl",
    )

    final_report = {
        "train_source_report": train_report,
        "validation_source_report": valid_report,
        "saved_train_rows": len(train_rows),
        "saved_validation_rows": len(valid_rows),
        "total_saved_rows": len(train_rows) + len(valid_rows),
        "strict_exact_fact": not args.allow_fallback_exact_fact,
        "teacher_reasoning_file_supplied": bool(args.teacher_jsonl),
        "output_schema": {
            "doc_id": "string",
            "statute": [
                {
                    "section": "IPC <number>",
                    "exact_fact": "verbatim fact substring",
                    "reasoning_trace": "section-specific reasoning",
                }
            ],
        },
    }

    save_json(
        final_report,
        output_dir / "sft_dataset_report.json",
    )

    print(
        "Saved:",
        output_dir / "train_slm_messages.jsonl",
    )
    print(
        "Saved:",
        output_dir / "valid_slm_messages.jsonl",
    )
    print(
        "Saved:",
        output_dir / "sft_dataset_report.json",
    )
    print(
        json.dumps(
            final_report,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
