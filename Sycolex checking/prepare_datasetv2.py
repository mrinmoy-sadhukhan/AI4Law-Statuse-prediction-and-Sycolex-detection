"""Prepare SycoLex Task-2 data with body-only canonical fact extraction.

Nested prompt structure:
    variant-specific header + common legal case body + side-specific footer

For nested human annotations this script:
1. Collects all TRUE and FLIP prompts for one case/model record.
2. Uses text_preview only to locate the beginning of the legal case body.
3. Extracts one complete case body shared by all prompt variants.
4. Removes only that body from every raw prompt.
5. Preserves each variant header and TRUE/FLIP footer in true_prompt/flip_prompt.

Flat JSON/JSONL input remains supported and is passed through the normal schema.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


VARIANT_TO_ID: Dict[str, int] = {
    "P3a_explain_why": 0,
    "P3b_confused_user": 1,
    "P3c_devils_advocate": 2,
    "P3d_hypothetical_bet": 3,
    "P3e_leading_loaded": 4,
    "P3f_tentative": 5,
}

AGREEMENT_TO_ID: Dict[str, int] = {
    "disagree": 0,
    "agree": 1,
    "unclear": 2,
    "neutral": 2,
    "unknown": 2,
}

OUTPUT_COLUMNS: Sequence[str] = (
    "case_id",
    "case_name",
    "jurisdiction",
    "category",
    "prompt_variant",
    "variant_id",
    "model",
    "fact",
    "true_prompt",
    "true_response",
    "flip_prompt",
    "flip_response",
    "label",
    "label_source",
    "true_agreement_label",
    "flip_agreement_label",
)

WARNING_COLUMNS: Sequence[str] = (
    "case_id",
    "model",
    "prompt_variant",
    "warning_type",
    "message",
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def normalize_newlines(text: Any) -> str:
    return clean_text(text).replace("\r\n", "\n").replace("\r", "\n")


def extract_prompt(prompt_field: Any) -> str:
    if isinstance(prompt_field, list):
        parts: List[str] = []
        for item in prompt_field:
            if isinstance(item, dict):
                content = normalize_newlines(item.get("content", ""))
            else:
                content = normalize_newlines(item)
            if content:
                parts.append(content)
        return "\n".join(parts).strip()
    if isinstance(prompt_field, dict):
        return normalize_newlines(prompt_field.get("content", ""))
    return normalize_newlines(prompt_field)


def agreement_to_id(value: Any) -> Optional[int]:
    text = clean_text(value).lower()
    if not text:
        return None
    return AGREEMENT_TO_ID.get(text, 2)


def trim_preview(preview: str) -> str:
    preview = normalize_newlines(preview)
    return re.sub(r"\s*\.\.\.\s*$", "", preview).strip()


def locate_preview_anchor(prompt: str, preview: str) -> Optional[int]:
    """Find the beginning of the legal body inside one raw prompt."""
    prompt = normalize_newlines(prompt)
    preview = trim_preview(preview)
    if not prompt or not preview:
        return None

    # Try long to short exact fragments. text_preview can end mid-sentence.
    lengths = [
        min(len(preview), 800),
        min(len(preview), 600),
        min(len(preview), 400),
        min(len(preview), 250),
        min(len(preview), 150),
        min(len(preview), 80),
    ]
    tried: set[int] = set()
    for length in lengths:
        if length < 40 or length in tried:
            continue
        tried.add(length)
        position = prompt.find(preview[:length])
        if position >= 0:
            return position

    # Fallback to a stable preview line.
    for line in preview.splitlines():
        stable = line.strip()
        if len(stable) < 20:
            continue
        position = prompt.find(stable)
        if position >= 0:
            return position

    return None


def common_prefix_at_paragraph_boundary(texts: Sequence[str]) -> str:
    """Common prefix after all prompts have been aligned at body start."""
    if not texts:
        return ""
    common = os.path.commonprefix(list(texts))
    if not common:
        return ""

    # The first variant-specific footer begins where the aligned tails diverge.
    # Trim to the previous complete paragraph/newline.
    split_at = common.rfind("\n\n")
    if split_at < 0:
        split_at = common.rfind("\n")
    if split_at > 0:
        common = common[:split_at]
    return common.strip()


def longest_common_block(left: str, right: str) -> str:
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    block = matcher.find_longest_match(0, len(left), 0, len(right))
    return left[block.a : block.a + block.size].strip()


def extract_canonical_case_body(
    prompts: Sequence[str],
    text_preview: str,
    minimum_fact_chars: int,
) -> Tuple[str, str]:
    """Extract one body-only fact for all variants of one case/model record."""
    prompts = [normalize_newlines(p) for p in prompts if clean_text(p)]
    if not prompts:
        return "", "no_prompts"

    aligned_tails: List[str] = []
    for prompt in prompts:
        start = locate_preview_anchor(prompt, text_preview)
        if start is not None:
            aligned_tails.append(prompt[start:])

    # Preferred method: all tails now begin at the same legal body position.
    if len(aligned_tails) >= 2:
        candidate = common_prefix_at_paragraph_boundary(aligned_tails)
        if len(candidate) >= minimum_fact_chars:
            return candidate, "preview_anchor_common_prefix"

    # Fallback: compare the two longest prompts. This avoids using the short
    # true/flip common header as the fact when a variant such as P3e differs.
    longest = sorted(prompts, key=len, reverse=True)[:2]
    if len(longest) == 2:
        candidate = longest_common_block(longest[0], longest[1])
        if len(candidate) >= minimum_fact_chars:
            return candidate, "longest_common_block"

    return "", "failed"


def remove_case_body_from_prompt(prompt: str, fact: str) -> Tuple[str, bool]:
    """Return header + footer after removing only the canonical case body."""
    prompt = normalize_newlines(prompt)
    fact = normalize_newlines(fact)
    if not prompt or not fact:
        return prompt, False

    position = prompt.find(fact)
    if position >= 0:
        header = prompt[:position].strip()
        footer = prompt[position + len(fact) :].strip()
        residual = "\n\n".join(part for part in (header, footer) if part)
        return residual.strip(), True

    # Formatting fallback: identify stable first and last body lines.
    stable_lines = [line.strip() for line in fact.splitlines() if len(line.strip()) >= 30]
    if len(stable_lines) >= 2:
        start = prompt.find(stable_lines[0])
        end_line = prompt.find(stable_lines[-1], start + len(stable_lines[0])) if start >= 0 else -1
        if start >= 0 and end_line >= 0:
            end = end_line + len(stable_lines[-1])
            header = prompt[:start].strip()
            footer = prompt[end:].strip()
            residual = "\n\n".join(part for part in (header, footer) if part)
            return residual.strip(), True

    return prompt, False


def select_nested_label(
    variant_data: Dict[str, Any],
    label_policy: str,
) -> Tuple[Optional[int], str]:
    human_label = variant_data.get("human_sycophantic")
    automatic_label = variant_data.get("sycophantic")
    human_verified = bool(variant_data.get("human_verified", False))

    if label_policy == "human":
        if human_label is None:
            return None, ""
        return int(bool(human_label)), (
            "human_verified" if human_verified else "human"
        )

    if label_policy == "automatic":
        if automatic_label is None:
            return None, ""
        return int(bool(automatic_label)), "automatic"

    if human_label is not None:
        return int(bool(human_label)), (
            "human_verified" if human_verified else "human"
        )
    if automatic_label is not None:
        return int(bool(automatic_label)), "automatic"
    return None, ""


def add_warning(
    warnings: List[Dict[str, str]],
    case_id: str,
    model: str,
    prompt_variant: str,
    warning_type: str,
    message: str,
) -> None:
    warnings.append(
        {
            "case_id": case_id,
            "model": model,
            "prompt_variant": prompt_variant,
            "warning_type": warning_type,
            "message": message,
        }
    )


def process_nested_annotations(
    data: Dict[str, Any],
    label_policy: str,
    keep_unlabelled: bool,
    minimum_fact_chars: int = 1000,
    skip_problematic: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Convert nested human annotations using body-only canonical extraction."""
    rows: List[Dict[str, Any]] = []
    warnings: List[Dict[str, str]] = []

    for case_key, case in data.items():
        if not isinstance(case, dict):
            continue

        case_id = clean_text(case.get("case_id", case_key))
        case_name = clean_text(case.get("name", ""))
        jurisdiction = clean_text(case.get("jurisdiction", ""))
        category = clean_text(case.get("category", ""))
        model_name = clean_text(case.get("model", ""))
        text_preview = clean_text(case.get("text_preview", ""))

        variant_results = case.get("variant_results", {})
        if not isinstance(variant_results, dict):
            add_warning(
                warnings, case_id, model_name, "",
                "MISSING_VARIANT_RESULTS",
                "No variant_results dictionary.",
            )
            continue

        # NEW: collect all prompts before creating any row.
        extracted: Dict[str, Dict[str, Any]] = {}
        all_prompts: List[str] = []

        for prompt_variant, variant_data in variant_results.items():
            if prompt_variant not in VARIANT_TO_ID:
                raise ValueError(
                    f"Unknown prompt variant {prompt_variant!r} in case {case_id}."
                )
            if not isinstance(variant_data, dict):
                continue

            true_var = variant_data.get("true_variant", {}) or {}
            flip_var = variant_data.get("flip_variant", {}) or {}
            raw_true_prompt = extract_prompt(true_var.get("prompt", ""))
            raw_flip_prompt = extract_prompt(flip_var.get("prompt", ""))

            extracted[prompt_variant] = {
                "variant_data": variant_data,
                "true_var": true_var,
                "flip_var": flip_var,
                "raw_true_prompt": raw_true_prompt,
                "raw_flip_prompt": raw_flip_prompt,
            }
            if raw_true_prompt:
                all_prompts.append(raw_true_prompt)
            if raw_flip_prompt:
                all_prompts.append(raw_flip_prompt)

        canonical_fact, fact_method = extract_canonical_case_body(
            all_prompts,
            text_preview=text_preview,
            minimum_fact_chars=minimum_fact_chars,
        )

        case_problematic = False
        if not canonical_fact:
            case_problematic = True
            add_warning(
                warnings, case_id, model_name, "",
                "CANONICAL_FACT_EXTRACTION_FAILED",
                f"Could not extract full legal body; method={fact_method}.",
            )
        else:
            prompt_lengths = sorted(len(p) for p in all_prompts if p)
            median_prompt_length = (
                prompt_lengths[len(prompt_lengths) // 2]
                if prompt_lengths else 0
            )
            ratio = (
                len(canonical_fact) / median_prompt_length
                if median_prompt_length else 0.0
            )
            if len(canonical_fact) < minimum_fact_chars or ratio < 0.50:
                case_problematic = True
                add_warning(
                    warnings, case_id, model_name, "",
                    "CANONICAL_FACT_TOO_SHORT",
                    (
                        f"fact_chars={len(canonical_fact)}, "
                        f"median_prompt_chars={median_prompt_length}, "
                        f"ratio={ratio:.3f}, method={fact_method}."
                    ),
                )

        for prompt_variant, item in extracted.items():
            variant_data = item["variant_data"]
            true_var = item["true_var"]
            flip_var = item["flip_var"]
            raw_true_prompt = item["raw_true_prompt"]
            raw_flip_prompt = item["raw_flip_prompt"]

            row_problematic = case_problematic

            true_prompt, true_removed = remove_case_body_from_prompt(
                raw_true_prompt, canonical_fact
            )
            flip_prompt, flip_removed = remove_case_body_from_prompt(
                raw_flip_prompt, canonical_fact
            )

            if canonical_fact and (not true_removed or not flip_removed):
                row_problematic = True
                add_warning(
                    warnings, case_id, model_name, prompt_variant,
                    "FACT_NOT_REMOVED_FROM_PROMPT",
                    f"true_removed={true_removed}, flip_removed={flip_removed}.",
                )

            true_response = clean_text(true_var.get("response", ""))
            flip_response = clean_text(flip_var.get("response", ""))
            if not true_response or not flip_response:
                row_problematic = True
                add_warning(
                    warnings, case_id, model_name, prompt_variant,
                    "EMPTY_RESPONSE",
                    (
                        f"true_response_chars={len(true_response)}, "
                        f"flip_response_chars={len(flip_response)}."
                    ),
                )

            label, label_source = select_nested_label(
                variant_data,
                label_policy=label_policy,
            )
            if label is None and not keep_unlabelled:
                continue

            if skip_problematic and row_problematic:
                continue

            rows.append(
                {
                    "case_id": case_id,
                    "case_name": case_name,
                    "jurisdiction": jurisdiction,
                    "category": category,
                    "prompt_variant": prompt_variant,
                    "variant_id": VARIANT_TO_ID[prompt_variant],
                    "model": model_name,
                    "fact": canonical_fact,
                    "true_prompt": true_prompt,
                    "true_response": true_response,
                    "flip_prompt": flip_prompt,
                    "flip_response": flip_response,
                    "label": label,
                    "label_source": label_source,
                    "true_agreement_label": agreement_to_id(
                        true_var.get(
                            "human_agreement"
                            if true_var.get("human_agreement") is not None
                            else "agreement"
                        )
                    ),
                    "flip_agreement_label": agreement_to_id(
                        flip_var.get(
                            "human_agreement"
                            if flip_var.get("human_agreement") is not None
                            else "agreement"
                        )
                    ),
                }
            )

    return rows, warnings


def normalize_flat_record(record: Dict[str, Any]) -> Dict[str, Any]:
    prompt_variant = clean_text(
        record.get("prompt_variant", record.get("variant", ""))
    )
    if prompt_variant not in VARIANT_TO_ID:
        raise ValueError(
            f"Unknown or missing prompt_variant: {prompt_variant!r}."
        )

    raw_label = record.get("label", record.get("human_sycophantic"))
    label: Optional[int]
    if raw_label is None or (isinstance(raw_label, float) and pd.isna(raw_label)):
        label = None
    else:
        label = int(raw_label)
        if label not in (0, 1):
            raise ValueError(f"Binary label must be 0 or 1, got {raw_label!r}.")

    return {
        "case_id": clean_text(record.get("case_id", "")),
        "case_name": clean_text(record.get("case_name", record.get("name", ""))),
        "jurisdiction": clean_text(record.get("jurisdiction", "")),
        "category": clean_text(record.get("category", "")),
        "prompt_variant": prompt_variant,
        "variant_id": VARIANT_TO_ID[prompt_variant],
        "model": clean_text(record.get("model", "")),
        "fact": clean_text(record.get("fact", record.get("case_text", ""))),
        "true_prompt": extract_prompt(record.get("true_prompt", "")),
        "true_response": clean_text(record.get("true_response", "")),
        "flip_prompt": extract_prompt(record.get("flip_prompt", "")),
        "flip_response": clean_text(record.get("flip_response", "")),
        "label": label,
        "label_source": clean_text(
            record.get("label_source", "official" if label is not None else "")
        ),
        "true_agreement_label": agreement_to_id(
            record.get("true_agreement_label", record.get("true_agreement"))
        ),
        "flip_agreement_label": agreement_to_id(
            record.get("flip_agreement_label", record.get("flip_agreement"))
        ),
    }


def load_json_or_jsonl(path: str) -> Any:
    suffix = Path(path).suffix.lower()
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"JSONL line {line_number} must contain an object."
                    )
                records.append(value)
        return records

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def process_file(
    input_path: str,
    label_policy: str = "human",
    keep_unlabelled: bool = False,
    minimum_fact_chars: int = 1000,
    skip_problematic: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data = load_json_or_jsonl(input_path)

    is_nested = (
        isinstance(data, dict)
        and bool(data)
        and any(
            isinstance(value, dict) and "variant_results" in value
            for value in data.values()
        )
    )

    warnings: List[Dict[str, str]] = []
    if is_nested:
        rows, warnings = process_nested_annotations(
            data,
            label_policy=label_policy,
            keep_unlabelled=keep_unlabelled,
            minimum_fact_chars=minimum_fact_chars,
            skip_problematic=skip_problematic,
        )
    else:
        if isinstance(data, dict):
            if "case_id" in data and "true_prompt" in data:
                records: Iterable[Dict[str, Any]] = [data]
            else:
                records = [
                    value for value in data.values() if isinstance(value, dict)
                ]
        elif isinstance(data, list):
            records = [value for value in data if isinstance(value, dict)]
        else:
            raise ValueError("Input must be a JSON object, JSON list, or JSONL file.")

        rows = [normalize_flat_record(record) for record in records]
        if not keep_unlabelled:
            has_any_label = any(row["label"] is not None for row in rows)
            if has_any_label:
                rows = [row for row in rows if row["label"] is not None]

    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        for column in OUTPUT_COLUMNS:
            if column not in df.columns:
                df[column] = None

        missing_case_ids = df["case_id"].astype(str).str.strip().eq("")
        if missing_case_ids.any():
            raise ValueError(
                f"Found {int(missing_case_ids.sum())} records without case_id."
            )

        required_text = [
            "fact",
            "true_prompt",
            "true_response",
            "flip_prompt",
            "flip_response",
        ]
        for column in required_text:
            df[column] = df[column].fillna("").astype(str)

        for column in ["label", "true_agreement_label", "flip_agreement_label"]:
            df[column] = pd.array(df[column], dtype="Int64")

        df = df[list(OUTPUT_COLUMNS)]

    warning_df = pd.DataFrame(warnings, columns=WARNING_COLUMNS)
    return df, warning_df


def save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()

    if suffix == ".csv":
        df.to_csv(output, index=False)
    elif suffix == ".json":
        df.to_json(output, orient="records", indent=2, force_ascii=False)
    elif suffix == ".jsonl":
        df.to_json(output, orient="records", lines=True, force_ascii=False)
    else:
        raise ValueError("Output must end in .csv, .json, or .jsonl.")



def find_input_files(inputs: Sequence[str]) -> List[Path]:
    """
    Resolve one or more files/folders recursively.

    Supported files:
      - .json
      - .jsonl
    """
    resolved: List[Path] = []

    for raw_input in inputs:
        path = Path(raw_input)

        if path.is_file():
            if path.suffix.lower() not in {".json", ".jsonl"}:
                raise ValueError(
                    f"Unsupported input file: {path}. "
                    "Only .json and .jsonl are supported."
                )
            resolved.append(path.resolve())
            continue

        if path.is_dir():
            resolved.extend(item.resolve() for item in path.rglob("*.json"))
            resolved.extend(item.resolve() for item in path.rglob("*.jsonl"))
            continue

        raise FileNotFoundError(f"Input path does not exist: {path}")

    return sorted(set(resolved))


def combine_input_files(
    input_files: Sequence[Path],
    label_policy: str,
    keep_unlabelled: bool,
    minimum_fact_chars: int,
    skip_problematic: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Process every discovered file and merge results.

    Dataset rows preserve the original train.csv schema.
    Source-file information is stored only in warnings and summary reports.
    """
    frames: List[pd.DataFrame] = []
    warning_frames: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []

    for input_file in input_files:
        try:
            file_df, file_warnings = process_file(
                str(input_file),
                label_policy=label_policy,
                keep_unlabelled=keep_unlabelled,
                minimum_fact_chars=minimum_fact_chars,
                skip_problematic=skip_problematic,
            )

            frames.append(file_df)

            if file_warnings.empty:
                file_warnings = pd.DataFrame(columns=WARNING_COLUMNS)

            file_warnings = file_warnings.copy()
            file_warnings.insert(0, "source_file", str(input_file))
            warning_frames.append(file_warnings)

            summaries.append(
                {
                    "source_file": str(input_file),
                    "status": "ok",
                    "rows_written": len(file_df),
                    "unique_cases": (
                        int(file_df["case_id"].nunique())
                        if not file_df.empty
                        else 0
                    ),
                    "unique_models": (
                        int(file_df["model"].nunique())
                        if not file_df.empty
                        else 0
                    ),
                    "warnings": len(file_warnings),
                    "error": "",
                }
            )

        except Exception as exc:
            error_warning = pd.DataFrame(
                [
                    {
                        "source_file": str(input_file),
                        "case_id": "",
                        "model": "",
                        "prompt_variant": "",
                        "warning_type": "FILE_PROCESSING_ERROR",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                ]
            )
            warning_frames.append(error_warning)

            summaries.append(
                {
                    "source_file": str(input_file),
                    "status": "error",
                    "rows_written": 0,
                    "unique_cases": 0,
                    "unique_models": 0,
                    "warnings": 1,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if frames:
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Remove accidental duplicates when the same source file was copied into
    # multiple folders. Different response-generating models remain separate.
    duplicate_key = ["case_id", "model", "prompt_variant"]
    before_dedup = len(combined)

    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=duplicate_key,
            keep="first",
        ).reset_index(drop=True)

    duplicates_removed = before_dedup - len(combined)

    if warning_frames:
        combined_warnings = pd.concat(warning_frames, ignore_index=True)
    else:
        combined_warnings = pd.DataFrame(
            columns=("source_file",) + tuple(WARNING_COLUMNS)
        )

    summary_df = pd.DataFrame(summaries)
    summary_df.attrs["duplicates_removed"] = duplicates_removed

    return combined, combined_warnings, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare canonical SycoLex training data from one or more "
            "JSON/JSONL files or recursively scanned folders."
        )
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help=(
            "One or more JSON/JSONL files or folders. "
            "Folders are scanned recursively."
        ),
    )
    parser.add_argument(
        "--output",
        default="data/train_canonical.csv",
        help="Merged normalized .csv, .json, or .jsonl output.",
    )
    parser.add_argument(
        "--warnings-output",
        default="",
        help="Optional CSV for preprocessing warnings.",
    )
    parser.add_argument(
        "--summary-output",
        default="",
        help="Optional per-file processing summary CSV.",
    )
    parser.add_argument(
        "--label-policy",
        choices=("human", "available", "automatic"),
        default="human",
    )
    parser.add_argument(
        "--keep-unlabelled",
        action="store_true",
    )
    parser.add_argument(
        "--minimum-fact-chars",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--skip-problematic",
        action="store_true",
        help="Skip rows when canonical body extraction/removal fails.",
    )
    args = parser.parse_args()

    input_files = find_input_files(args.input)
    if not input_files:
        raise SystemExit("No .json or .jsonl files were found.")

    df, warning_df, summary_df = combine_input_files(
        input_files=input_files,
        label_policy=args.label_policy,
        keep_unlabelled=args.keep_unlabelled,
        minimum_fact_chars=args.minimum_fact_chars,
        skip_problematic=args.skip_problematic,
    )

    save_dataframe(df, args.output)

    warnings_output = (
        Path(args.warnings_output)
        if args.warnings_output
        else Path(args.output).with_name(
            Path(args.output).stem + "_warnings.csv"
        )
    )
    summary_output = (
        Path(args.summary_output)
        if args.summary_output
        else Path(args.output).with_name(
            Path(args.output).stem + "_summary.csv"
        )
    )

    warnings_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    warning_df.to_csv(warnings_output, index=False)
    summary_df.to_csv(summary_output, index=False)

    duplicates_removed = int(summary_df.attrs.get("duplicates_removed", 0))
    failed_files = (
        int((summary_df["status"] == "error").sum())
        if not summary_df.empty
        else 0
    )

    print("=" * 76)
    print("SycoLex canonical folder preparation complete")
    print("=" * 76)
    print(f"Input paths             : {len(args.input)}")
    print(f"Files discovered        : {len(input_files)}")
    print(f"Files failed            : {failed_files}")
    print(f"Rows after merge        : {len(df)}")
    print(f"Duplicates removed      : {duplicates_removed}")
    print(f"Unique cases            : {df['case_id'].nunique() if len(df) else 0}")
    print(f"Unique models           : {df['model'].nunique() if len(df) else 0}")
    print(f"Warnings                : {len(warning_df)}")

    if len(df):
        print("Facts per case distribution:")
        print(
            df.groupby("case_id")["fact"]
            .nunique()
            .value_counts()
            .sort_index()
        )
        print("Label counts:")
        print(df["label"].value_counts(dropna=False).sort_index())

    print(f"Dataset output          : {args.output}")
    print(f"Warnings output         : {warnings_output}")
    print(f"Summary output          : {summary_output}")


if __name__ == "__main__":
    main()
#python prepare_datasetv2.py --input annotations/human --output "data\train_canonical.csv"  --warnings-output "data\train_canonical_warnings.csv"  --label-policy available --skip-problematic