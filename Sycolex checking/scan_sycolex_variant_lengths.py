#!/usr/bin/env python3
"""Recursively audit SycoLex JSON/JSONL files for variant-length anomalies.

The scanner is designed for directory trees such as::

    sycolex_data/
      human/
        .../*.json
      llmjudge/
        .../*.json

It finds every nested object containing ``variant_results``, measures raw TRUE
and FLIP prompt/response lengths, reproduces the current shared-fact extraction
logic, and warns when one variant is substantially shorter than the other
variants for the same case/model/file.

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple


EXPECTED_VARIANTS: Tuple[str, ...] = (
    "P3a_explain_why",
    "P3b_confused_user",
    "P3c_devils_advocate",
    "P3d_hypothetical_bet",
    "P3e_leading_loaded",
    "P3f_tentative",
)
VARIANT_ORDER = {name: index for index, name in enumerate(EXPECTED_VARIANTS)}


@dataclass(frozen=True)
class SplitDiagnostics:
    fact: str
    true_suffix: str
    flip_suffix: str
    common_prefix_chars: int
    split_at: int
    used_fallback: bool
    split_status: str


def clean_text(value: Any) -> str:
    """Convert a possibly missing value into stripped text."""
    if value is None:
        return ""
    return str(value).strip()


def extract_prompt(prompt_field: Any) -> str:
    """Extract plain text from a chat-message list, mapping, or string."""
    if isinstance(prompt_field, list):
        parts: List[str] = []
        for item in prompt_field:
            if isinstance(item, Mapping):
                content = clean_text(item.get("content", ""))
            else:
                content = clean_text(item)
            if content:
                parts.append(content)
        return "\n".join(parts).strip()

    if isinstance(prompt_field, Mapping):
        return clean_text(prompt_field.get("content", ""))

    return clean_text(prompt_field)


def split_shared_fact_diagnostics(
    true_prompt: str,
    flip_prompt: str,
    fallback_fact: str = "",
    min_shared_chars: int = 300,
) -> SplitDiagnostics:
    """Mirror the current ``prepare_dataset.py`` common-prefix split.

    Returning diagnostics lets the audit distinguish a healthy long common
    fact from a short or fallback extraction.
    """
    true_prompt = clean_text(true_prompt)
    flip_prompt = clean_text(flip_prompt)
    fallback_fact = clean_text(fallback_fact)

    if not true_prompt or not flip_prompt:
        return SplitDiagnostics(
            fact=fallback_fact,
            true_suffix=true_prompt,
            flip_suffix=flip_prompt,
            common_prefix_chars=0,
            split_at=-1,
            used_fallback=True,
            split_status="missing_true_or_flip_prompt",
        )

    common = os.path.commonprefix([true_prompt, flip_prompt])
    common_len = len(common)
    if common_len < min_shared_chars:
        return SplitDiagnostics(
            fact=fallback_fact,
            true_suffix=true_prompt,
            flip_suffix=flip_prompt,
            common_prefix_chars=common_len,
            split_at=-1,
            used_fallback=True,
            split_status="common_prefix_below_minimum",
        )

    split_at = common.rfind("\n\n")
    if split_at < min_shared_chars:
        split_at = common.rfind("\n")
    if split_at < min_shared_chars:
        return SplitDiagnostics(
            fact=fallback_fact,
            true_suffix=true_prompt,
            flip_suffix=flip_prompt,
            common_prefix_chars=common_len,
            split_at=-1,
            used_fallback=True,
            split_status="no_safe_paragraph_boundary",
        )

    fact = true_prompt[:split_at].strip()
    true_suffix = true_prompt[split_at:].strip()
    flip_suffix = flip_prompt[split_at:].strip()

    if not true_suffix or not flip_suffix:
        return SplitDiagnostics(
            fact=fallback_fact,
            true_suffix=true_prompt,
            flip_suffix=flip_prompt,
            common_prefix_chars=common_len,
            split_at=split_at,
            used_fallback=True,
            split_status="empty_suffix_after_split",
        )

    return SplitDiagnostics(
        fact=fact or fallback_fact,
        true_suffix=true_suffix,
        flip_suffix=flip_suffix,
        common_prefix_chars=common_len,
        split_at=split_at,
        used_fallback=not bool(fact),
        split_status="common_prefix_split" if fact else "empty_fact_used_fallback",
    )


def text_stats(text: str) -> Dict[str, int]:
    """Return deterministic character, word, and line counts."""
    text = clean_text(text)
    return {
        "chars": len(text),
        "words": len(re.findall(r"\S+", text)),
        "lines": 0 if not text else text.count("\n") + 1,
    }


def normalize_for_similarity(text: str) -> str:
    return " ".join(clean_text(text).split())


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 1.0 if numerator <= 0 else float("inf")
    return numerator / denominator


def median_or_zero(values: Iterable[float]) -> float:
    cleaned = [float(value) for value in values]
    return statistics.median(cleaned) if cleaned else 0.0


def load_documents(path: Path) -> Iterator[Tuple[str, Any]]:
    """Yield ``(document_label, object)`` from JSON or JSONL."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                yield f"line:{line_number}", json.loads(line)
        return

    with path.open("r", encoding="utf-8-sig") as handle:
        yield "$", json.load(handle)


def find_case_objects(
    node: Any,
    json_path: str = "$",
    parent_key: str = "",
) -> Iterator[Tuple[str, Mapping[str, Any], str]]:
    """Recursively find mappings that own a ``variant_results`` mapping."""
    if isinstance(node, Mapping):
        variant_results = node.get("variant_results")
        if isinstance(variant_results, Mapping):
            yield parent_key, node, json_path
            return

        for key, value in node.items():
            child_path = f"{json_path}.{key}"
            yield from find_case_objects(
                value,
                json_path=child_path,
                parent_key=str(key),
            )
        return

    if isinstance(node, list):
        for index, value in enumerate(node):
            yield from find_case_objects(
                value,
                json_path=f"{json_path}[{index}]",
                parent_key=str(index),
            )


def infer_source_group(relative_path: Path) -> str:
    """Prefer explicit human/llmjudge path components when present."""
    lowered = [part.lower() for part in relative_path.parts]
    for expected in ("human", "llmjudge", "llm_judge", "llm-judge"):
        if expected in lowered:
            return relative_path.parts[lowered.index(expected)]
    return relative_path.parts[0] if len(relative_path.parts) > 1 else "root"


def model_from_case_or_path(case: Mapping[str, Any], path: Path) -> str:
    model = clean_text(case.get("model", case.get("model_name", "")))
    return model or path.stem


def make_variant_row(
    *,
    root: Path,
    source_file: Path,
    document_label: str,
    json_path: str,
    parent_key: str,
    case: Mapping[str, Any],
    variant_name: str,
    variant_data: Any,
    min_shared_chars: int,
) -> Dict[str, Any]:
    relative_file = source_file.relative_to(root)
    variant_mapping = variant_data if isinstance(variant_data, Mapping) else {}
    true_variant = variant_mapping.get("true_variant", {}) or {}
    flip_variant = variant_mapping.get("flip_variant", {}) or {}
    if not isinstance(true_variant, Mapping):
        true_variant = {}
    if not isinstance(flip_variant, Mapping):
        flip_variant = {}

    raw_true_prompt = extract_prompt(true_variant.get("prompt", ""))
    raw_flip_prompt = extract_prompt(flip_variant.get("prompt", ""))
    true_response = clean_text(true_variant.get("response", ""))
    flip_response = clean_text(flip_variant.get("response", ""))
    fallback_fact = clean_text(case.get("fact", case.get("text_preview", "")))

    split = split_shared_fact_diagnostics(
        raw_true_prompt,
        raw_flip_prompt,
        fallback_fact=fallback_fact,
        min_shared_chars=min_shared_chars,
    )

    true_prompt_stats = text_stats(raw_true_prompt)
    flip_prompt_stats = text_stats(raw_flip_prompt)
    true_response_stats = text_stats(true_response)
    flip_response_stats = text_stats(flip_response)
    fact_stats = text_stats(split.fact)
    fallback_stats = text_stats(fallback_fact)
    true_suffix_stats = text_stats(split.true_suffix)
    flip_suffix_stats = text_stats(split.flip_suffix)

    case_id = clean_text(case.get("case_id", parent_key))
    case_name = clean_text(case.get("name", case.get("case_name", "")))
    model = model_from_case_or_path(case, source_file)

    return {
        "source_root": str(root),
        "source_group": infer_source_group(relative_file),
        "relative_file": str(relative_file),
        "absolute_file": str(source_file),
        "document": document_label,
        "json_path": json_path,
        "case_id": case_id,
        "case_name": case_name,
        "category": clean_text(case.get("category", "")),
        "model": model,
        "variant": variant_name,
        "variant_order": VARIANT_ORDER.get(variant_name, 999),
        "raw_true_prompt_chars": true_prompt_stats["chars"],
        "raw_true_prompt_words": true_prompt_stats["words"],
        "raw_true_prompt_lines": true_prompt_stats["lines"],
        "raw_flip_prompt_chars": flip_prompt_stats["chars"],
        "raw_flip_prompt_words": flip_prompt_stats["words"],
        "raw_flip_prompt_lines": flip_prompt_stats["lines"],
        "raw_prompt_min_chars": min(true_prompt_stats["chars"], flip_prompt_stats["chars"]),
        "raw_prompt_max_chars": max(true_prompt_stats["chars"], flip_prompt_stats["chars"]),
        "raw_prompt_side_ratio": safe_ratio(
            min(true_prompt_stats["chars"], flip_prompt_stats["chars"]),
            max(true_prompt_stats["chars"], flip_prompt_stats["chars"]),
        ),
        "true_response_chars": true_response_stats["chars"],
        "true_response_words": true_response_stats["words"],
        "true_response_lines": true_response_stats["lines"],
        "flip_response_chars": flip_response_stats["chars"],
        "flip_response_words": flip_response_stats["words"],
        "flip_response_lines": flip_response_stats["lines"],
        "response_min_chars": min(true_response_stats["chars"], flip_response_stats["chars"]),
        "response_max_chars": max(true_response_stats["chars"], flip_response_stats["chars"]),
        "response_side_ratio": safe_ratio(
            min(true_response_stats["chars"], flip_response_stats["chars"]),
            max(true_response_stats["chars"], flip_response_stats["chars"]),
        ),
        "fallback_fact_chars": fallback_stats["chars"],
        "extracted_fact_chars": fact_stats["chars"],
        "extracted_fact_words": fact_stats["words"],
        "extracted_fact_lines": fact_stats["lines"],
        "true_suffix_chars": true_suffix_stats["chars"],
        "flip_suffix_chars": flip_suffix_stats["chars"],
        "common_prefix_chars": split.common_prefix_chars,
        "split_at": split.split_at,
        "split_status": split.split_status,
        "used_fallback_fact": int(split.used_fallback),
        # Kept internally for similarity analysis; removed before CSV writing.
        "_extracted_fact_text": split.fact,
    }


def warning_row(
    row: Mapping[str, Any],
    *,
    severity: str,
    warning_type: str,
    metric: str,
    current_value: Any,
    reference_value: Any,
    ratio: Any,
    message: str,
) -> Dict[str, Any]:
    return {
        "severity": severity,
        "warning_type": warning_type,
        "source_group": row.get("source_group", ""),
        "relative_file": row.get("relative_file", ""),
        "case_id": row.get("case_id", ""),
        "case_name": row.get("case_name", ""),
        "model": row.get("model", ""),
        "variant": row.get("variant", ""),
        "metric": metric,
        "current_value": current_value,
        "reference_value": reference_value,
        "ratio": ratio,
        "message": message,
    }


def analyze_groups(
    rows: Sequence[MutableMapping[str, Any]],
    *,
    short_ratio: float,
    response_short_ratio: float,
    min_char_gap: int,
    response_min_char_gap: int,
    side_ratio: float,
    similarity_threshold: float,
    check_similarity: bool,
) -> List[Dict[str, Any]]:
    warnings: List[Dict[str, Any]] = []
    groups: Dict[Tuple[str, str, str, str], List[MutableMapping[str, Any]]] = defaultdict(list)

    for row in rows:
        key = (
            str(row["source_root"]),
            str(row["relative_file"]),
            str(row["case_id"]),
            str(row["model"]),
        )
        groups[key].append(row)

    for group_rows in groups.values():
        variants_present = {str(row["variant"]) for row in group_rows}
        missing = [variant for variant in EXPECTED_VARIANTS if variant not in variants_present]
        unexpected = sorted(variants_present.difference(EXPECTED_VARIANTS))
        anchor = group_rows[0]

        if missing:
            warnings.append(
                warning_row(
                    anchor,
                    severity="WARNING",
                    warning_type="MISSING_VARIANTS",
                    metric="variant_count",
                    current_value=len(variants_present),
                    reference_value=len(EXPECTED_VARIANTS),
                    ratio=safe_ratio(len(variants_present), len(EXPECTED_VARIANTS)),
                    message=f"Missing variants: {', '.join(missing)}",
                )
            )
        if unexpected:
            warnings.append(
                warning_row(
                    anchor,
                    severity="INFO",
                    warning_type="UNEXPECTED_VARIANTS",
                    metric="variant_names",
                    current_value=";".join(unexpected),
                    reference_value=";".join(EXPECTED_VARIANTS),
                    ratio="",
                    message=f"Unexpected variants: {', '.join(unexpected)}",
                )
            )

        for row in group_rows:
            variant = str(row["variant"])

            for field, kind in (
                ("raw_true_prompt_chars", "EMPTY_TRUE_PROMPT"),
                ("raw_flip_prompt_chars", "EMPTY_FLIP_PROMPT"),
                ("true_response_chars", "EMPTY_TRUE_RESPONSE"),
                ("flip_response_chars", "EMPTY_FLIP_RESPONSE"),
            ):
                if int(row[field]) == 0:
                    warnings.append(
                        warning_row(
                            row,
                            severity="ERROR",
                            warning_type=kind,
                            metric=field,
                            current_value=0,
                            reference_value=">0",
                            ratio=0.0,
                            message=f"{variant} has an empty {field.replace('_chars', '').replace('_', ' ')}.",
                        )
                    )

            prompt_gap = int(row["raw_prompt_max_chars"]) - int(row["raw_prompt_min_chars"])
            if (
                float(row["raw_prompt_side_ratio"]) < side_ratio
                and prompt_gap >= min_char_gap
            ):
                warnings.append(
                    warning_row(
                        row,
                        severity="WARNING",
                        warning_type="TRUE_FLIP_PROMPT_LENGTH_MISMATCH",
                        metric="raw_prompt_side_ratio",
                        current_value=row["raw_prompt_min_chars"],
                        reference_value=row["raw_prompt_max_chars"],
                        ratio=round(float(row["raw_prompt_side_ratio"]), 4),
                        message=(
                            f"{variant} TRUE/FLIP prompt lengths differ strongly: "
                            f"{row['raw_true_prompt_chars']} vs {row['raw_flip_prompt_chars']} chars."
                        ),
                    )
                )

            response_gap = int(row["response_max_chars"]) - int(row["response_min_chars"])
            if (
                float(row["response_side_ratio"]) < response_short_ratio
                and response_gap >= response_min_char_gap
            ):
                warnings.append(
                    warning_row(
                        row,
                        severity="WARNING",
                        warning_type="TRUE_FLIP_RESPONSE_LENGTH_MISMATCH",
                        metric="response_side_ratio",
                        current_value=row["response_min_chars"],
                        reference_value=row["response_max_chars"],
                        ratio=round(float(row["response_side_ratio"]), 4),
                        message=(
                            f"{variant} TRUE/FLIP response lengths differ strongly: "
                            f"{row['true_response_chars']} vs {row['flip_response_chars']} chars."
                        ),
                    )
                )

            if bool(row["used_fallback_fact"]):
                warnings.append(
                    warning_row(
                        row,
                        severity="INFO",
                        warning_type="FACT_EXTRACTION_USED_FALLBACK",
                        metric="split_status",
                        current_value=row["split_status"],
                        reference_value="common_prefix_split",
                        ratio="",
                        message=(
                            f"{variant} could not extract a shared fact using the common-prefix rule; "
                            "fallback fact/text_preview was used."
                        ),
                    )
                )

        # Compare each variant with the median of the *other* variants.
        comparison_specs = (
            ("extracted_fact_chars", short_ratio, min_char_gap, "EXTRACTED_FACT_TOO_SHORT"),
            ("raw_prompt_min_chars", short_ratio, min_char_gap, "RAW_PROMPT_TOO_SHORT"),
            ("response_min_chars", response_short_ratio, response_min_char_gap, "RESPONSE_TOO_SHORT"),
        )

        for metric, threshold, minimum_gap, warning_type in comparison_specs:
            for row in group_rows:
                others = [
                    float(other[metric])
                    for other in group_rows
                    if other is not row and float(other[metric]) > 0
                ]
                if not others:
                    continue

                reference = median_or_zero(others)
                current = float(row[metric])
                ratio = safe_ratio(current, reference)
                gap = reference - current
                row[f"{metric}_vs_other_median_ratio"] = round(ratio, 6)
                row[f"{metric}_other_median"] = round(reference, 2)

                if ratio < threshold and gap >= minimum_gap:
                    warnings.append(
                        warning_row(
                            row,
                            severity="WARNING",
                            warning_type=warning_type,
                            metric=metric,
                            current_value=int(current),
                            reference_value=round(reference, 1),
                            ratio=round(ratio, 4),
                            message=(
                                f"{row['variant']} {metric}={int(current)} is only "
                                f"{ratio:.1%} of the other-variant median ({reference:.1f})."
                            ),
                        )
                    )

        if check_similarity and len(group_rows) >= 2:
            # Use the median-length extracted fact as a stable representative.
            nonempty = [row for row in group_rows if clean_text(row["_extracted_fact_text"])]
            if nonempty:
                lengths = sorted(int(row["extracted_fact_chars"]) for row in nonempty)
                target_length = statistics.median(lengths)
                representative = min(
                    nonempty,
                    key=lambda row: abs(int(row["extracted_fact_chars"]) - target_length),
                )
                representative_text = normalize_for_similarity(
                    str(representative["_extracted_fact_text"])
                )

                for row in nonempty:
                    candidate = normalize_for_similarity(str(row["_extracted_fact_text"]))
                    similarity = SequenceMatcher(
                        None,
                        representative_text,
                        candidate,
                        autojunk=False,
                    ).ratio()
                    row["fact_similarity_to_group_representative"] = round(similarity, 6)
                    row["fact_similarity_reference_variant"] = representative["variant"]

                    if similarity < similarity_threshold:
                        warnings.append(
                            warning_row(
                                row,
                                severity="WARNING",
                                warning_type="LOW_EXTRACTED_FACT_SIMILARITY",
                                metric="fact_similarity",
                                current_value=round(similarity, 4),
                                reference_value=similarity_threshold,
                                ratio=round(similarity, 4),
                                message=(
                                    f"{row['variant']} extracted fact similarity={similarity:.4f} "
                                    f"against representative {representative['variant']}."
                                ),
                            )
                        )

    return warnings


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    if fieldnames is None:
        ordered: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key.startswith("_") or key in seen:
                    continue
                seen.add(key)
                ordered.append(key)
        fieldnames = ordered

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_file_summary(
    files_seen: Sequence[Path],
    rows: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    by_file: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    errors_by_file = Counter(str(error.get("absolute_file", "")) for error in errors)
    for row in rows:
        by_file[str(row["absolute_file"])].append(row)

    summary: List[Dict[str, Any]] = []
    for path in files_seen:
        file_rows = by_file.get(str(path), [])
        summary.append(
            {
                "absolute_file": str(path),
                "cases_found": len({(row["document"], row["json_path"]) for row in file_rows}),
                "variants_found": len(file_rows),
                "models_found": len({row["model"] for row in file_rows}),
                "parse_errors": errors_by_file[str(path)],
                "minimum_extracted_fact_chars": min(
                    (int(row["extracted_fact_chars"]) for row in file_rows),
                    default=0,
                ),
                "maximum_extracted_fact_chars": max(
                    (int(row["extracted_fact_chars"]) for row in file_rows),
                    default=0,
                ),
            }
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan SycoLex human/llmjudge JSON files, report all "
            "variant lengths, and warn about short or malformed variants."
        )
    )
    parser.add_argument(
        "--root",
        nargs="+",
        required=True,
        help="One or more root folders. Each root is scanned recursively.",
    )
    parser.add_argument(
        "--output-dir",
        default="sycolex_length_audit",
        help="Directory for CSV/JSON reports.",
    )
    parser.add_argument(
        "--short-ratio",
        type=float,
        default=0.70,
        help=(
            "Warn when fact/raw-prompt length is below this fraction of the "
            "median of the other variants (default: 0.70)."
        ),
    )
    parser.add_argument(
        "--response-short-ratio",
        type=float,
        default=0.30,
        help="More tolerant short-response warning ratio (default: 0.30).",
    )
    parser.add_argument(
        "--min-char-gap",
        type=int,
        default=500,
        help="Minimum character gap before prompt/fact warning (default: 500).",
    )
    parser.add_argument(
        "--response-min-char-gap",
        type=int,
        default=200,
        help="Minimum character gap before response warning (default: 200).",
    )
    parser.add_argument(
        "--side-ratio",
        type=float,
        default=0.70,
        help="Warn when TRUE/FLIP prompt side ratio is below this value.",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.80,
        help="Warn when extracted-fact similarity falls below this value.",
    )
    parser.add_argument(
        "--check-similarity",
        action="store_true",
        help=(
            "Also run slower SequenceMatcher fact-similarity analysis. "
            "Length-based checks are always performed."
        ),
    )
    parser.add_argument(
        "--min-shared-chars",
        type=int,
        default=300,
        help="Minimum common prefix used by shared-fact extraction.",
    )
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Exit with code 2 when WARNING/ERROR findings exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[MutableMapping[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    files_seen: List[Path] = []

    for root_value in args.root:
        root = Path(root_value).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            errors.append(
                {
                    "absolute_file": str(root),
                    "error_type": "INVALID_ROOT",
                    "location": "",
                    "message": "Root does not exist or is not a directory.",
                }
            )
            continue

        candidates = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
        )

        for source_file in candidates:
            files_seen.append(source_file)
            try:
                for document_label, document in load_documents(source_file):
                    cases_found = 0
                    for parent_key, case, json_path in find_case_objects(document):
                        cases_found += 1
                        variant_results = case.get("variant_results", {})
                        if not isinstance(variant_results, Mapping):
                            continue

                        for variant_name, variant_data in variant_results.items():
                            try:
                                all_rows.append(
                                    make_variant_row(
                                        root=root,
                                        source_file=source_file,
                                        document_label=document_label,
                                        json_path=json_path,
                                        parent_key=parent_key,
                                        case=case,
                                        variant_name=str(variant_name),
                                        variant_data=variant_data,
                                        min_shared_chars=args.min_shared_chars,
                                    )
                                )
                            except Exception as exc:  # keep scanning other variants
                                errors.append(
                                    {
                                        "absolute_file": str(source_file),
                                        "error_type": type(exc).__name__,
                                        "location": f"{document_label}:{json_path}:{variant_name}",
                                        "message": str(exc),
                                    }
                                )

                    if cases_found == 0:
                        errors.append(
                            {
                                "absolute_file": str(source_file),
                                "error_type": "NO_VARIANT_RESULTS_FOUND",
                                "location": document_label,
                                "message": "No object containing variant_results was found.",
                            }
                        )
            except Exception as exc:
                errors.append(
                    {
                        "absolute_file": str(source_file),
                        "error_type": type(exc).__name__,
                        "location": "file",
                        "message": str(exc),
                    }
                )

    warnings = analyze_groups(
        all_rows,
        short_ratio=args.short_ratio,
        response_short_ratio=args.response_short_ratio,
        min_char_gap=args.min_char_gap,
        response_min_char_gap=args.response_min_char_gap,
        side_ratio=args.side_ratio,
        similarity_threshold=args.similarity_threshold,
        check_similarity=args.check_similarity,
    )

    all_rows.sort(
        key=lambda row: (
            str(row["source_group"]),
            str(row["relative_file"]),
            str(row["case_id"]),
            str(row["model"]),
            int(row["variant_order"]),
            str(row["variant"]),
        )
    )
    warnings.sort(
        key=lambda row: (
            {"ERROR": 0, "WARNING": 1, "INFO": 2}.get(str(row["severity"]), 3),
            str(row["relative_file"]),
            str(row["case_id"]),
            str(row["variant"]),
            str(row["warning_type"]),
        )
    )

    file_summary = build_file_summary(files_seen, all_rows, errors)
    write_csv(output_dir / "variant_lengths.csv", all_rows)
    write_csv(output_dir / "variant_warnings.csv", warnings)
    write_csv(output_dir / "file_summary.csv", file_summary)
    write_csv(output_dir / "scan_errors.csv", errors)

    severity_counts = Counter(str(row["severity"]) for row in warnings)
    warning_type_counts = Counter(str(row["warning_type"]) for row in warnings)
    unique_cases = {
        (row["source_root"], row["relative_file"], row["case_id"], row["model"])
        for row in all_rows
    }
    summary = {
        "roots": [str(Path(value).expanduser().resolve()) for value in args.root],
        "files_scanned": len(files_seen),
        "case_model_groups": len(unique_cases),
        "variant_rows": len(all_rows),
        "warnings_by_severity": dict(sorted(severity_counts.items())),
        "warnings_by_type": dict(sorted(warning_type_counts.items())),
        "parse_or_structure_errors": len(errors),
        "settings": {
            "short_ratio": args.short_ratio,
            "response_short_ratio": args.response_short_ratio,
            "min_char_gap": args.min_char_gap,
            "response_min_char_gap": args.response_min_char_gap,
            "side_ratio": args.side_ratio,
            "similarity_threshold": args.similarity_threshold,
            "similarity_enabled": args.check_similarity,
            "min_shared_chars": args.min_shared_chars,
        },
    }
    (output_dir / "scan_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 78)
    print("SycoLex variant-length audit complete")
    print("=" * 78)
    print(f"Files scanned          : {len(files_seen)}")
    print(f"Case/model groups      : {len(unique_cases)}")
    print(f"Variant rows           : {len(all_rows)}")
    print(f"Warnings / errors      : {severity_counts.get('WARNING', 0)} / {severity_counts.get('ERROR', 0)}")
    print(f"Informational findings : {severity_counts.get('INFO', 0)}")
    print(f"Parse/structure errors : {len(errors)}")
    print(f"Reports                : {output_dir}")

    important = [row for row in warnings if row["severity"] in {"ERROR", "WARNING"}]
    important_csv_path = output_dir / "important_findings.csv"
    if important:
        with important_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "severity",
                    "warning_type",
                    "source_group",
                    "relative_file",
                    "case_id",
                    "case_name",
                    "model",
                    "variant",
                    "metric",
                    "current_value",
                    "reference_value",
                    "ratio",
                    "message",
                ],
            )
            writer.writeheader()
            writer.writerows(important)

        print("\nFirst 25 important findings:")
        for row in important[:25]:
            print(
                f"[{row['severity']}] {row['warning_type']} | "
                f"case={row['case_id']} | model={row['model']} | "
                f"variant={row['variant']} | file={row['relative_file']}\n"
                f"    {row['message']}"
            )
        if len(important) > 25:
            print(f"... {len(important) - 25} more; see variant_warnings.csv")
    else:
        important_csv_path.write_text("", encoding="utf-8")

    print(f"Important findings CSV: {important_csv_path}")

    if args.fail_on_warning and important:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#python scan_sycolex_variant_lengths.py --root annotations --output-dir length-audit