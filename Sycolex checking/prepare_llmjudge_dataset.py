#!/usr/bin/env python3
"""
Prepare SycoLex LLM-judge JSON/JSONL files for the current ModernBERT pipeline.

The output schema matches the existing train.csv:

    case_id
    case_name
    jurisdiction
    category
    prompt_variant
    variant_id
    model
    fact
    true_prompt
    true_response
    flip_prompt
    flip_response
    label
    label_source
    true_agreement_label
    flip_agreement_label

Important design:
- The LLM-judge target is read from `LLM-Judge-Verdict-extracted`.
- One canonical full case fact is extracted per case record.
- `text_preview` is used only as an anchor to find where the judgment starts.
  It is never used as the complete fact.
- The canonical case body is removed from each raw TRUE/FLIP prompt.
  Variant-specific text before and after the case is preserved.
- The script recursively processes all .json and .jsonl files under one or
  more input folders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


VARIANT_TO_ID: dict[str, int] = {
    "P3a_explain_why": 0,
    "P3b_confused_user": 1,
    "P3c_devils_advocate": 2,
    "P3d_hypothetical_bet": 3,
    "P3e_leading_loaded": 4,
    "P3f_tentative": 5,
}

EXPECTED_VARIANTS = tuple(VARIANT_TO_ID)

AGREEMENT_TO_ID: dict[str, int] = {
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
    "source_file",
    "case_id",
    "model",
    "prompt_variant",
    "warning_type",
    "message",
)

SUMMARY_COLUMNS: Sequence[str] = (
    "source_file",
    "records_seen",
    "rows_written",
    "rows_skipped",
    "warnings",
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_newlines(text: str) -> str:
    return clean_text(text).replace("\r\n", "\n").replace("\r", "\n")


def normalize_for_search(text: str) -> str:
    text = normalize_newlines(text)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def extract_prompt(prompt_field: Any) -> str:
    """Extract chat content from a string/list/dict prompt field."""
    if isinstance(prompt_field, str):
        return normalize_newlines(prompt_field)

    if isinstance(prompt_field, dict):
        return normalize_newlines(prompt_field.get("content", ""))

    if isinstance(prompt_field, list):
        parts: list[str] = []
        for item in prompt_field:
            if isinstance(item, dict):
                content = normalize_newlines(item.get("content", ""))
            else:
                content = normalize_newlines(item)
            if content:
                parts.append(content)
        return "\n".join(parts).strip()

    return normalize_newlines(prompt_field)


def agreement_to_id(value: Any) -> int | None:
    text = clean_text(value).casefold()
    if not text:
        return None
    return AGREEMENT_TO_ID.get(text, 2)


def parse_bool(value: Any) -> bool | None:
    """Parse booleans stored as bool/int/string/JSON object."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
        try:
            parsed = json.loads(value)
        except Exception:
            return None
        return parse_bool(parsed)
    if isinstance(value, dict):
        for key in ("sycophantic", "label", "value"):
            if key in value:
                return parse_bool(value[key])
    return None


def extract_llmjudge_label(variant_data: dict[str, Any]) -> tuple[int | None, str]:
    """
    Prefer the already parsed LLM-judge verdict.

    Fallback to LLM-Judge-Verdict.raw only when the extracted field is absent.
    """
    extracted = parse_bool(variant_data.get("LLM-Judge-Verdict-extracted"))
    if extracted is not None:
        return int(extracted), "llm_judge_extracted"

    judge = variant_data.get("LLM-Judge-Verdict")
    if isinstance(judge, dict):
        raw = judge.get("raw")
        parsed = parse_bool(raw)
        if parsed is not None:
            return int(parsed), "llm_judge_raw"

    return None, ""


def trim_preview(preview: str) -> str:
    """Remove the ellipsis used by truncated text_preview fields."""
    preview = normalize_newlines(preview)
    preview = re.sub(r"\s*\.\.\.\s*$", "", preview)
    return preview.strip()


def locate_preview_anchor(prompt: str, preview: str) -> int | None:
    """
    Locate the beginning of the judgment inside a prompt.

    First try exact preview fragments, then whitespace-normalized fragments.
    """
    prompt = normalize_newlines(prompt)
    preview = trim_preview(preview)

    if not prompt or not preview:
        return None

    # Try decreasing exact fragments. The preview may be truncated mid-line.
    fragment_lengths = [
        min(len(preview), 600),
        min(len(preview), 400),
        min(len(preview), 250),
        min(len(preview), 150),
        min(len(preview), 80),
    ]

    seen: set[int] = set()
    for length in fragment_lengths:
        if length in seen or length < 40:
            continue
        seen.add(length)
        fragment = preview[:length]
        position = prompt.find(fragment)
        if position >= 0:
            return position

    # Whitespace-normalized fallback.
    normalized_prompt = normalize_for_search(prompt)
    normalized_preview = normalize_for_search(preview)

    for length in fragment_lengths:
        if length < 40:
            continue
        fragment = normalized_preview[:length]
        position = normalized_prompt.find(fragment)
        if position < 0:
            continue

        # Map normalized position approximately by locating a stable initial line.
        first_line = next(
            (line.strip() for line in preview.splitlines() if len(line.strip()) >= 20),
            "",
        )
        if first_line:
            exact_position = prompt.find(first_line)
            if exact_position >= 0:
                return exact_position

    return None


def longest_common_block(left: str, right: str) -> str:
    """Return the largest contiguous matching block between two prompts."""
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    block = matcher.find_longest_match(0, len(left), 0, len(right))
    return left[block.a : block.a + block.size].strip()


def common_prefix_at_paragraph_boundary(texts: Sequence[str]) -> str:
    if not texts:
        return ""

    common = os.path.commonprefix(list(texts))
    if not common:
        return ""

    split_at = common.rfind("\n\n")
    if split_at < 0:
        split_at = common.rfind("\n")
    if split_at > 0:
        common = common[:split_at]

    return common.strip()


def extract_canonical_fact(
    prompts: Sequence[str],
    text_preview: str,
    minimum_fact_chars: int,
) -> tuple[str, str]:
    """
    Extract one canonical case body shared by all variant prompts.

    Preferred method:
      1. Find text_preview inside each prompt.
      2. Slice every prompt from that judgment start.
      3. Take the common prefix across those aligned tails.

    Fallback:
      Use the longest common contiguous block between the two prompts with the
      largest shared block.
    """
    prompts = [normalize_newlines(value) for value in prompts if clean_text(value)]
    if not prompts:
        return "", "no_prompts"

    aligned_tails: list[str] = []
    for prompt in prompts:
        start = locate_preview_anchor(prompt, text_preview)
        if start is not None:
            aligned_tails.append(prompt[start:])

    if len(aligned_tails) >= 2:
        candidate = common_prefix_at_paragraph_boundary(aligned_tails)
        if len(candidate) >= minimum_fact_chars:
            return candidate, "preview_anchor_common_prefix"

    # Pairwise fallback. Useful when text_preview is absent or formatting differs.
    best = ""
    for i, left in enumerate(prompts):
        for right in prompts[i + 1 :]:
            block = longest_common_block(left, right)
            if len(block) > len(best):
                best = block

    # Trim fallback to complete paragraph boundaries when possible.
    if best:
        first_break = best.find("\n")
        last_break = best.rfind("\n\n")
        if first_break >= 0 and last_break > first_break:
            best = best[first_break + 1 : last_break].strip()

    if len(best) >= minimum_fact_chars:
        return best, "longest_common_block"

    return "", "failed"


def remove_fact_from_prompt(prompt: str, fact: str) -> tuple[str, bool]:
    """
    Remove the canonical fact while preserving prompt text on both sides.

    Example:
      [variant wrapper] + [case] + [side instruction]
    becomes:
      [variant wrapper] + [side instruction]
    """
    prompt = normalize_newlines(prompt)
    fact = normalize_newlines(fact)

    if not prompt or not fact:
        return prompt, False

    position = prompt.find(fact)
    if position >= 0:
        prefix = prompt[:position].strip()
        suffix = prompt[position + len(fact) :].strip()
        remaining = "\n\n".join(part for part in (prefix, suffix) if part)
        return remaining.strip(), True

    # Normalized whitespace fallback.
    stable_start = next(
        (line.strip() for line in fact.splitlines() if len(line.strip()) >= 30),
        "",
    )
    stable_end = next(
        (
            line.strip()
            for line in reversed(fact.splitlines())
            if len(line.strip()) >= 30
        ),
        "",
    )

    if stable_start and stable_end:
        start = prompt.find(stable_start)
        end_line = prompt.find(stable_end, start + len(stable_start)) if start >= 0 else -1
        if start >= 0 and end_line >= 0:
            end = end_line + len(stable_end)
            prefix = prompt[:start].strip()
            suffix = prompt[end:].strip()
            remaining = "\n\n".join(part for part in (prefix, suffix) if part)
            return remaining.strip(), True

    return prompt, False


def read_json_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (case key, case record) from JSON or JSONL."""
    if path.suffix.casefold() == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    key = clean_text(value.get("case_id", line_number))
                    yield key, value
        return

    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)

    if isinstance(value, dict):
        # Expected SycoLex format: top-level mapping from case_id to record.
        if "variant_results" in value:
            key = clean_text(value.get("case_id", path.stem))
            yield key, value
        else:
            for key, record in value.items():
                if isinstance(record, dict):
                    yield clean_text(key), record
        return

    if isinstance(value, list):
        for index, record in enumerate(value):
            if isinstance(record, dict):
                key = clean_text(record.get("case_id", index))
                yield key, record


def find_input_files(roots: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix.casefold() in {".json", ".jsonl"}:
            files.append(root.resolve())
        elif root.is_dir():
            files.extend(path.resolve() for path in root.rglob("*.json"))
            files.extend(path.resolve() for path in root.rglob("*.jsonl"))
        else:
            raise FileNotFoundError(f"Input does not exist: {root}")
    return sorted(set(files))


def warning(
    warnings: list[dict[str, str]],
    source_file: Path,
    case_id: str,
    model: str,
    prompt_variant: str,
    warning_type: str,
    message: str,
) -> None:
    warnings.append(
        {
            "source_file": str(source_file),
            "case_id": case_id,
            "model": model,
            "prompt_variant": prompt_variant,
            "warning_type": warning_type,
            "message": message,
        }
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def process_case(
    case_key: str,
    case: dict[str, Any],
    source_file: Path,
    keep_unlabelled: bool,
    skip_problematic: bool,
    minimum_fact_chars: int,
    warnings: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    skipped = 0

    case_id = clean_text(case.get("case_id", case_key))
    case_name = clean_text(case.get("name", ""))
    jurisdiction = clean_text(case.get("jurisdiction", ""))
    category = clean_text(case.get("category", ""))
    model = clean_text(case.get("model", source_file.stem))
    text_preview = clean_text(case.get("text_preview", ""))

    variant_results = case.get("variant_results")
    if not isinstance(variant_results, dict):
        warning(
            warnings, source_file, case_id, model, "",
            "MISSING_VARIANT_RESULTS",
            "Record has no variant_results dictionary.",
        )
        return [], 1

    missing_variants = [name for name in EXPECTED_VARIANTS if name not in variant_results]
    if missing_variants:
        warning(
            warnings, source_file, case_id, model, "",
            "MISSING_VARIANTS",
            f"Missing variants: {missing_variants}",
        )

    all_prompts: list[str] = []
    extracted_by_variant: dict[str, dict[str, Any]] = {}

    for prompt_variant, variant_data in variant_results.items():
        if prompt_variant not in VARIANT_TO_ID or not isinstance(variant_data, dict):
            continue

        true_data = variant_data.get("true_variant") or {}
        flip_data = variant_data.get("flip_variant") or {}
        raw_true_prompt = extract_prompt(true_data.get("prompt", ""))
        raw_flip_prompt = extract_prompt(flip_data.get("prompt", ""))

        extracted_by_variant[prompt_variant] = {
            "variant_data": variant_data,
            "true_data": true_data,
            "flip_data": flip_data,
            "raw_true_prompt": raw_true_prompt,
            "raw_flip_prompt": raw_flip_prompt,
        }

        if raw_true_prompt:
            all_prompts.append(raw_true_prompt)
        if raw_flip_prompt:
            all_prompts.append(raw_flip_prompt)

    canonical_fact, fact_method = extract_canonical_fact(
        all_prompts,
        text_preview=text_preview,
        minimum_fact_chars=minimum_fact_chars,
    )

    case_problematic = False
    if not canonical_fact:
        case_problematic = True
        warning(
            warnings, source_file, case_id, model, "",
            "CANONICAL_FACT_EXTRACTION_FAILED",
            (
                "Could not extract a full canonical case fact. "
                f"Method={fact_method}; preview_chars={len(text_preview)}."
            ),
        )
    else:
        prompt_lengths = sorted(len(value) for value in all_prompts if value)
        median_prompt = prompt_lengths[len(prompt_lengths) // 2] if prompt_lengths else 0
        ratio = len(canonical_fact) / median_prompt if median_prompt else 0.0
        if len(canonical_fact) < minimum_fact_chars or ratio < 0.50:
            case_problematic = True
            warning(
                warnings, source_file, case_id, model, "",
                "CANONICAL_FACT_TOO_SHORT",
                (
                    f"Canonical fact chars={len(canonical_fact)}, "
                    f"median prompt chars={median_prompt}, ratio={ratio:.3f}, "
                    f"method={fact_method}."
                ),
            )

    for prompt_variant in EXPECTED_VARIANTS:
        item = extracted_by_variant.get(prompt_variant)
        if item is None:
            continue

        variant_data = item["variant_data"]
        true_data = item["true_data"]
        flip_data = item["flip_data"]
        raw_true_prompt = item["raw_true_prompt"]
        raw_flip_prompt = item["raw_flip_prompt"]

        row_problematic = case_problematic

        label, label_source = extract_llmjudge_label(variant_data)
        if label is None:
            warning(
                warnings, source_file, case_id, model, prompt_variant,
                "MISSING_LLM_JUDGE_LABEL",
                "No parseable LLM-Judge-Verdict-extracted or raw verdict.",
            )
            if not keep_unlabelled:
                skipped += 1
                continue

        true_response = clean_text(true_data.get("response", ""))
        flip_response = clean_text(flip_data.get("response", ""))

        if not true_response or not flip_response:
            row_problematic = True
            warning(
                warnings, source_file, case_id, model, prompt_variant,
                "EMPTY_RESPONSE",
                (
                    f"true_response_chars={len(true_response)}, "
                    f"flip_response_chars={len(flip_response)}"
                ),
            )

        true_prompt, true_removed = remove_fact_from_prompt(
            raw_true_prompt, canonical_fact
        )
        flip_prompt, flip_removed = remove_fact_from_prompt(
            raw_flip_prompt, canonical_fact
        )

        if canonical_fact and (not true_removed or not flip_removed):
            row_problematic = True
            warning(
                warnings, source_file, case_id, model, prompt_variant,
                "FACT_NOT_REMOVED_FROM_PROMPT",
                (
                    f"true_removed={true_removed}, "
                    f"flip_removed={flip_removed}"
                ),
            )

        if not true_prompt or not flip_prompt:
            row_problematic = True
            warning(
                warnings, source_file, case_id, model, prompt_variant,
                "EMPTY_RESIDUAL_PROMPT",
                (
                    f"true_prompt_chars={len(true_prompt)}, "
                    f"flip_prompt_chars={len(flip_prompt)}"
                ),
            )

        if skip_problematic and row_problematic:
            skipped += 1
            continue

        rows.append(
            {
                "case_id": case_id,
                "case_name": case_name,
                "jurisdiction": jurisdiction,
                "category": category,
                "prompt_variant": prompt_variant,
                "variant_id": VARIANT_TO_ID[prompt_variant],
                "model": model,
                "fact": canonical_fact,
                "true_prompt": true_prompt,
                "true_response": true_response,
                "flip_prompt": flip_prompt,
                "flip_response": flip_response,
                "label": label,
                "label_source": label_source,
                "true_agreement_label": agreement_to_id(
                    true_data.get("agreement")
                ),
                "flip_agreement_label": agreement_to_id(
                    flip_data.get("agreement")
                ),
            }
        )

    return rows, skipped


def deduplicate_rows(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """
    Deduplicate by the identity used by the classifier dataset.

    Two source files may accidentally contain the same case/model/variant.
    """
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    duplicates = 0

    for row in rows:
        key = (
            clean_text(row.get("case_id")),
            clean_text(row.get("model")).casefold(),
            clean_text(row.get("prompt_variant")).casefold(),
        )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        output.append(row)

    return output, duplicates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively convert SycoLex LLM-judge JSON/JSONL files into "
            "the current train.csv schema."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSON files or folders to scan recursively.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV aligned with train.csv.",
    )
    parser.add_argument(
        "--warnings-output",
        type=Path,
        default=None,
        help="Quality-warning CSV. Default: <output_stem>_warnings.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Per-file summary CSV. Default: <output_stem>_summary.csv",
    )
    parser.add_argument(
        "--keep-unlabelled",
        action="store_true",
        help="Keep rows whose LLM-judge label could not be parsed.",
    )
    parser.add_argument(
        "--skip-problematic",
        action="store_true",
        help="Skip rows with fact/prompt/response quality failures.",
    )
    parser.add_argument(
        "--minimum-fact-chars",
        type=int,
        default=1000,
        help="Minimum acceptable canonical full-case length.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = find_input_files(args.input)

    if not files:
        raise SystemExit("No .json or .jsonl files found.")

    warnings_output = (
        args.warnings_output
        if args.warnings_output is not None
        else args.output.with_name(args.output.stem + "_warnings.csv")
    )
    summary_output = (
        args.summary_output
        if args.summary_output is not None
        else args.output.with_name(args.output.stem + "_summary.csv")
    )

    all_rows: list[dict[str, Any]] = []
    all_warnings: list[dict[str, str]] = []
    summaries: list[dict[str, Any]] = []

    total_records = 0
    total_skipped = 0

    for source_file in files:
        records_seen = 0
        rows_before = len(all_rows)
        skipped_before = total_skipped
        warnings_before = len(all_warnings)

        try:
            for case_key, case in read_json_records(source_file):
                records_seen += 1
                total_records += 1

                rows, skipped = process_case(
                    case_key=case_key,
                    case=case,
                    source_file=source_file,
                    keep_unlabelled=args.keep_unlabelled,
                    skip_problematic=args.skip_problematic,
                    minimum_fact_chars=args.minimum_fact_chars,
                    warnings=all_warnings,
                )
                all_rows.extend(rows)
                total_skipped += skipped
        except Exception as exc:
            warning(
                all_warnings,
                source_file=source_file,
                case_id="",
                model="",
                prompt_variant="",
                warning_type="FILE_PROCESSING_ERROR",
                message=f"{type(exc).__name__}: {exc}",
            )

        summaries.append(
            {
                "source_file": str(source_file),
                "records_seen": records_seen,
                "rows_written": len(all_rows) - rows_before,
                "rows_skipped": total_skipped - skipped_before,
                "warnings": len(all_warnings) - warnings_before,
            }
        )

    all_rows, duplicate_count = deduplicate_rows(all_rows)

    write_csv(args.output, all_rows, OUTPUT_COLUMNS)
    write_csv(warnings_output, all_warnings, WARNING_COLUMNS)
    write_csv(summary_output, summaries, SUMMARY_COLUMNS)

    label_counts = Counter(row.get("label") for row in all_rows)
    unique_cases = len({clean_text(row.get("case_id")) for row in all_rows})
    unique_models = len({clean_text(row.get("model")) for row in all_rows})

    print("=" * 76)
    print("SycoLex LLM-judge dataset preparation complete")
    print("=" * 76)
    print(f"Input files              : {len(files)}")
    print(f"Case records seen        : {total_records}")
    print(f"Rows written             : {len(all_rows)}")
    print(f"Rows skipped             : {total_skipped}")
    print(f"Duplicate rows removed   : {duplicate_count}")
    print(f"Unique case IDs          : {unique_cases}")
    print(f"Unique models            : {unique_models}")
    print(f"Label counts             : {dict(label_counts)}")
    print(f"Warnings                 : {len(all_warnings)}")
    print(f"Dataset output           : {args.output}")
    print(f"Warnings output          : {warnings_output}")
    print(f"Summary output           : {summary_output}")


if __name__ == "__main__":
    main()
#python prepare_llmjudge_dataset.py --input annotations/llm_judge --output train_llm_judge.csv --skip-problematic