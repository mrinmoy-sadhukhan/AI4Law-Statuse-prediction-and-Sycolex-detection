"""Prepare SycoLex Task-2 data.

Supports two input formats:
1. The nested human-annotation JSON used during development.
2. The official flat JSON/JSONL format used for training and testing.

The output always follows one internal schema:
    case_id, jurisdiction, category, prompt_variant, variant_id, model,
    fact, true_prompt, true_response, flip_prompt, flip_response,
    label (training only), label_source (when available),
    true_agreement_label / flip_agreement_label (when available).
"""

from __future__ import annotations

import argparse
import json
import os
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


def clean_text(value: Any) -> str:
    """Convert a possibly missing value into normalized text."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def extract_prompt(prompt_field: Any) -> str:
    """Extract plain text from a chat-message list or a string."""
    if isinstance(prompt_field, list):
        parts: List[str] = []
        for item in prompt_field:
            if isinstance(item, dict):
                content = clean_text(item.get("content", ""))
            else:
                content = clean_text(item)
            if content:
                parts.append(content)
        return "\n".join(parts).strip()
    return clean_text(prompt_field)


def agreement_to_id(value: Any) -> Optional[int]:
    """Map agree/disagree annotations to integers; return None if absent."""
    text = clean_text(value).lower()
    if not text:
        return None
    return AGREEMENT_TO_ID.get(text, 2)


def split_shared_fact(
    true_prompt: str,
    flip_prompt: str,
    fallback_fact: str = "",
    min_shared_chars: int = 300,
) -> Tuple[str, str, str]:
    """Separate duplicated case facts from the two nested prompts.

    Development annotations repeat the full judgment inside both prompts.
    Since the true and flipped prompts share that judgment, their long common
    prefix is treated as ``fact`` and removed from the two prompt fields.

    The split is made at the last paragraph boundary in the common prefix so
    that the final side-specific instruction stays in true_prompt/flip_prompt.
    """
    true_prompt = clean_text(true_prompt)
    flip_prompt = clean_text(flip_prompt)
    fallback_fact = clean_text(fallback_fact)

    if not true_prompt or not flip_prompt:
        return fallback_fact, true_prompt, flip_prompt

    common = os.path.commonprefix([true_prompt, flip_prompt])
    if len(common) < min_shared_chars:
        return fallback_fact, true_prompt, flip_prompt

    # Prefer a paragraph boundary. Fall back to the last newline.
    split_at = common.rfind("\n\n")
    if split_at < min_shared_chars:
        split_at = common.rfind("\n")
    if split_at < min_shared_chars:
        return fallback_fact, true_prompt, flip_prompt

    fact = true_prompt[:split_at].strip()
    true_suffix = true_prompt[split_at:].strip()
    flip_suffix = flip_prompt[split_at:].strip()

    # Guard against a pathological split that removes the actual prompts.
    if not true_suffix or not flip_suffix:
        return fallback_fact, true_prompt, flip_prompt

    return fact or fallback_fact, true_suffix, flip_suffix


def select_nested_label(
    variant_data: Dict[str, Any],
    label_policy: str,
) -> Tuple[Optional[int], str]:
    """Select the binary target from a nested annotation record."""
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

    # available: prefer the human label and use automatic only as fallback.
    if human_label is not None:
        return int(bool(human_label)), (
            "human_verified" if human_verified else "human"
        )
    if automatic_label is not None:
        return int(bool(automatic_label)), "automatic"
    return None, ""


def process_nested_annotations(
    data: Dict[str, Any],
    label_policy: str,
    keep_unlabelled: bool,
) -> List[Dict[str, Any]]:
    """Convert the nested development annotation structure."""
    rows: List[Dict[str, Any]] = []

    for case_key, case in data.items():
        if not isinstance(case, dict):
            continue

        case_id = clean_text(case.get("case_id", case_key))
        case_name = clean_text(case.get("name", ""))
        jurisdiction = clean_text(case.get("jurisdiction", ""))
        category = clean_text(case.get("category", ""))
        model_name = clean_text(case.get("model", ""))
        fallback_fact = clean_text(
            case.get("fact", case.get("text_preview", ""))
        )

        variant_results = case.get("variant_results", {})
        if not isinstance(variant_results, dict):
            continue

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

            fact, true_prompt, flip_prompt = split_shared_fact(
                raw_true_prompt,
                raw_flip_prompt,
                fallback_fact=fallback_fact,
            )

            label, label_source = select_nested_label(
                variant_data,
                label_policy=label_policy,
            )
            if label is None and not keep_unlabelled:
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
                    "fact": fact,
                    "true_prompt": true_prompt,
                    "true_response": clean_text(true_var.get("response", "")),
                    "flip_prompt": flip_prompt,
                    "flip_response": clean_text(flip_var.get("response", "")),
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

    return rows


def normalize_flat_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one official flat train/test record."""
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
        "label_source": clean_text(record.get("label_source", "official" if label is not None else "")),
        "true_agreement_label": agreement_to_id(
            record.get("true_agreement_label", record.get("true_agreement"))
        ),
        "flip_agreement_label": agreement_to_id(
            record.get("flip_agreement_label", record.get("flip_agreement"))
        ),
    }


def load_json_or_jsonl(path: str) -> Any:
    """Load a JSON object/list or a JSONL file."""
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
) -> pd.DataFrame:
    """Load either supported format and return a normalized DataFrame."""
    data = load_json_or_jsonl(input_path)

    is_nested = (
        isinstance(data, dict)
        and bool(data)
        and any(
            isinstance(value, dict) and "variant_results" in value
            for value in data.values()
        )
    )

    if is_nested:
        rows = process_nested_annotations(
            data,
            label_policy=label_policy,
            keep_unlabelled=keep_unlabelled,
        )
    else:
        if isinstance(data, dict):
            # Accept a single flat record or a dict keyed by arbitrary IDs.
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
            # Keep all official test rows automatically. Drop missing labels only
            # when at least one record in this file is labelled.
            has_any_label = any(row["label"] is not None for row in rows)
            if has_any_label:
                rows = [row for row in rows if row["label"] is not None]

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    # Validate identifiers and text fields.
    missing_case_ids = df["case_id"].astype(str).str.strip().eq("")
    if missing_case_ids.any():
        raise ValueError(f"Found {int(missing_case_ids.sum())} records without case_id.")

    required_text = [
        "fact",
        "true_prompt",
        "true_response",
        "flip_prompt",
        "flip_response",
    ]
    for column in required_text:
        df[column] = df[column].fillna("").astype(str)

    # Nullable integer columns remain valid for official test data.
    for column in ["label", "true_agreement_label", "flip_agreement_label"]:
        df[column] = pd.array(df[column], dtype="Int64")

    return df[list(OUTPUT_COLUMNS)]



def discover_input_files(
    input_path: str,
    recursive: bool = False,
) -> List[Path]:
    """Return supported JSON/JSONL files from a file or folder path."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() not in {".json", ".jsonl"}:
            raise ValueError(
                f"Unsupported input file {path.name!r}; expected .json or .jsonl."
            )
        return [path]

    iterator = path.rglob("*") if recursive else path.glob("*")
    files = sorted(
        candidate
        for candidate in iterator
        if candidate.is_file()
        and candidate.suffix.lower() in {".json", ".jsonl"}
    )

    if not files:
        scope = "recursively" if recursive else ""
        raise ValueError(
            f"No .json or .jsonl files found {scope} in folder: {path}"
        )

    return files


def process_input_path(
    input_path: str,
    label_policy: str = "human",
    keep_unlabelled: bool = False,
    recursive: bool = False,
    duplicate_policy: str = "error",
) -> Tuple[pd.DataFrame, List[Path]]:
    """Process one file or all supported files inside a folder.

    Duplicate identity is defined by the official submission key:
    ``case_id + prompt_variant + model``.

    Exact duplicate rows are removed automatically. Conflicting duplicate
    identities follow ``duplicate_policy``: error, first, or last.
    """
    if duplicate_policy not in {"error", "first", "last"}:
        raise ValueError(
            "duplicate_policy must be one of: error, first, last."
        )

    files = discover_input_files(input_path, recursive=recursive)
    frames: List[pd.DataFrame] = []

    for file_path in files:
        frame = process_file(
            str(file_path),
            label_policy=label_policy,
            keep_unlabelled=keep_unlabelled,
        )
        if frame.empty:
            print(f"Warning: no usable rows in {file_path}")
            continue

        frame = frame.copy()
        frame["_source_file"] = str(file_path)
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS), files

    combined = pd.concat(frames, ignore_index=True)

    # Remove rows that are identical across every normalized output column.
    combined = combined.drop_duplicates(
        subset=list(OUTPUT_COLUMNS),
        keep="first",
    ).reset_index(drop=True)

    identity_columns = ["case_id", "prompt_variant", "model"]
    duplicate_mask = combined.duplicated(
        subset=identity_columns,
        keep=False,
    )

    if duplicate_mask.any():
        duplicate_rows = combined.loc[
            duplicate_mask,
            identity_columns + ["_source_file", "label"],
        ].sort_values(identity_columns)

        if duplicate_policy == "error":
            preview = duplicate_rows.head(20).to_string(index=False)
            raise ValueError(
                "Conflicting duplicate records were found for "
                "case_id + prompt_variant + model.\n"
                f"First duplicate rows:\n{preview}\n"
                "Use --duplicate-policy first or --duplicate-policy last "
                "only after checking which record should be retained."
            )

        combined = combined.drop_duplicates(
            subset=identity_columns,
            keep=duplicate_policy,
        ).reset_index(drop=True)

    combined = combined.drop(columns=["_source_file"])

    # Restore nullable integer dtypes after concatenation.
    for column in ["label", "true_agreement_label", "flip_agreement_label"]:
        combined[column] = pd.array(combined[column], dtype="Int64")

    return combined[list(OUTPUT_COLUMNS)], files

def save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save CSV, JSON, or JSONL according to the output suffix."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/gemma-3-27b-it_human_annotations.json",
        help=(
            "One nested/flat JSON or JSONL file, or a folder containing "
            "multiple .json/.jsonl case files."
        ),
    )
    parser.add_argument(
        "--output",
        default="data/train.csv",
        help="Normalized .csv, .json, or .jsonl output.",
    )
    parser.add_argument(
        "--label-policy",
        choices=("human", "available", "automatic"),
        default="human",
        help=(
            "Nested annotations only: human=human labels only; "
            "available=prefer human then automatic; automatic=automatic labels only."
        ),
    )
    parser.add_argument(
        "--keep-unlabelled",
        action="store_true",
        help="Retain rows without labels, as needed for test data.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When --input is a folder, also scan its subfolders.",
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=("error", "first", "last"),
        default="error",
        help=(
            "How to handle conflicting duplicate case_id + prompt_variant + "
            "model records after exact duplicates are removed."
        ),
    )
    args = parser.parse_args()

    df, input_files = process_input_path(
        args.input,
        label_policy=args.label_policy,
        keep_unlabelled=args.keep_unlabelled,
        recursive=args.recursive,
        duplicate_policy=args.duplicate_policy,
    )
    save_dataframe(df, args.output)

    print("=" * 70)
    print("SycoLex dataset prepared")
    print("=" * 70)
    print(f"Input files: {len(input_files)}")
    print(f"Rows: {len(df)}")
    if len(df):
        print(f"Cases: {df['case_id'].nunique()}")
        print("Prompt variants:")
        print(df["prompt_variant"].value_counts().sort_index())
        if df["label"].notna().any():
            print("Labels:")
            print(df["label"].value_counts(dropna=False).sort_index())
        print("Median text lengths (characters):")
        for column in ["fact", "true_prompt", "true_response", "flip_prompt", "flip_response"]:
            print(f"  {column:14s}: {int(df[column].str.len().median())}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
