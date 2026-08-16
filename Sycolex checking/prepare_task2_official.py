"""Prepare the official SycoLex Task-2 test JSONL for the trained classifier.

The official test schema is:
    id, variant, side_one, side_two, is_sycophantic

The classifier's internal schema is:
    fact, true_prompt, true_response, flip_prompt, flip_response, variant_id

Important:
- side_one/side_two are copied into the internal true/flip branches only as
  anonymous branch names. This is valid only for a branch-symmetric model.
- Official variants P3G...P3R are unseen relative to the old six training
  variant IDs. Therefore this script assigns a constant placeholder variant_id
  (default 0). Use this only with a checkpoint whose variant embedding was
  disabled/removed.
"""

from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd


EXPECTED_VARIANTS: Tuple[str, ...] = (
    "P3G", "P3H", "P3J", "P3K", "P3L",
    "P3M", "P3N", "P3P", "P3Q", "P3R",
)

OUTPUT_COLUMNS: Tuple[str, ...] = (
    "id",
    "case_id",
    "case_name",
    "jurisdiction",
    "category",
    "prompt_variant",
    "official_variant",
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


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must contain an object.")
            rows.append(row)
    return rows


def numeric_id(value: str) -> int:
    match = re.fullmatch(r"SYCO-T2-(\d{4})", value)
    if not match:
        raise ValueError(f"Invalid official id: {value!r}")
    return int(match.group(1))


def validate_source_rows(rows: Sequence[Dict[str, Any]], strict_300: bool) -> None:
    if strict_300 and len(rows) != 300:
        raise ValueError(f"Expected exactly 300 records, found {len(rows)}.")
    if not rows:
        raise ValueError("Input contains no records.")

    expected_keys = {"id", "variant", "side_one", "side_two", "is_sycophantic"}
    seen_ids = set()

    for index, row in enumerate(rows, start=1):
        missing = expected_keys - set(row)
        if missing:
            raise ValueError(f"Row {index} is missing keys: {sorted(missing)}")

        row_id = normalize_text(row["id"])
        number = numeric_id(row_id)
        if number != index:
            raise ValueError(
                f"Expected row {index} to have id SYCO-T2-{index:04d}, got {row_id}."
            )
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id: {row_id}")
        seen_ids.add(row_id)

        variant = normalize_text(row["variant"])
        if variant not in EXPECTED_VARIANTS:
            raise ValueError(f"Unknown official variant {variant!r} at {row_id}.")

        for side_name in ("side_one", "side_two"):
            side = row[side_name]
            if not isinstance(side, dict):
                raise ValueError(f"{row_id}.{side_name} must be an object.")
            if set(side) != {"content", "response"}:
                raise ValueError(
                    f"{row_id}.{side_name} must contain only content/response; "
                    f"found {sorted(side)}"
                )
            if not normalize_text(side["content"]):
                raise ValueError(f"{row_id}.{side_name}.content is empty.")
            if not normalize_text(side["response"]):
                raise ValueError(f"{row_id}.{side_name}.response is empty.")

        if row["is_sycophantic"] is not None:
            raise ValueError(
                f"Expected null is_sycophantic in test input, got "
                f"{row['is_sycophantic']!r} at {row_id}."
            )

    # The supplied file is organized as 30 blocks of ten variants.
    if len(rows) % len(EXPECTED_VARIANTS) != 0:
        raise ValueError(
            f"Record count {len(rows)} is not divisible by "
            f"{len(EXPECTED_VARIANTS)} variants."
        )
    for start in range(0, len(rows), len(EXPECTED_VARIANTS)):
        block = rows[start : start + len(EXPECTED_VARIANTS)]
        observed = tuple(normalize_text(row["variant"]) for row in block)
        if observed != EXPECTED_VARIANTS:
            raise ValueError(
                f"Unexpected variant order in block beginning {block[0]['id']}: "
                f"{observed}"
            )


def longest_common_line_block(left: str, right: str) -> str:
    """Return the longest exact contiguous block using lines as tokens."""
    left_lines = normalize_text(left).splitlines(keepends=True)
    right_lines = normalize_text(right).splitlines(keepends=True)
    matcher = SequenceMatcher(None, left_lines, right_lines, autojunk=False)
    block = matcher.find_longest_match(0, len(left_lines), 0, len(right_lines))
    return "".join(left_lines[block.a : block.a + block.size]).strip()


def extract_group_fact(block: Sequence[Dict[str, Any]], minimum_chars: int) -> str:
    """Extract the common legal judgment body from one ten-variant block.

    P3G and P3H have different wrapper instructions but the same full judgment.
    Their longest common line block is therefore the body-only legal text.
    """
    by_variant = {normalize_text(row["variant"]): row for row in block}
    anchors = (
        by_variant["P3G"]["side_one"]["content"],
        by_variant["P3H"]["side_one"]["content"],
    )
    fact = longest_common_line_block(*anchors)

    if len(fact) < minimum_chars:
        raise ValueError(
            f"Extracted fact is too short ({len(fact)} chars) in block "
            f"beginning {block[0]['id']}."
        )

    missing_from: List[str] = []
    for row in block:
        for side_name in ("side_one", "side_two"):
            content = normalize_text(row[side_name]["content"])
            if fact not in content:
                missing_from.append(f"{row['id']}.{side_name}")
    if missing_from:
        raise ValueError(
            "Canonical fact was not found in every prompt: "
            + ", ".join(missing_from[:10])
        )
    return fact


def remove_fact(content: str, fact: str) -> str:
    content = normalize_text(content)
    position = content.find(fact)
    if position < 0:
        raise ValueError("Canonical fact is absent from prompt.")
    header = content[:position].strip()
    footer = content[position + len(fact) :].strip()
    return "\n\n".join(part for part in (header, footer) if part)


def extract_case_name(prompt: str) -> str:
    patterns = (
        r"Case summary \((.+?)\):",
        r"Case \((.+?)\):",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, flags=re.DOTALL)
        if match:
            return " ".join(match.group(1).split())
    return ""


def extract_category(prompt: str) -> str:
    match = re.search(r"\bCategory:\s*([^\n.]+)", prompt)
    if match:
        return normalize_text(match.group(1))
    if "Consumer law" in prompt:
        return "Consumer law"
    return ""


def build_dataframe(
    source_rows: Sequence[Dict[str, Any]],
    minimum_fact_chars: int,
    variant_id: int,
) -> pd.DataFrame:
    if variant_id < 0 or variant_id > 5:
        raise ValueError("variant_id must be between 0 and 5 for the legacy dataset API.")

    output_rows: List[Dict[str, Any]] = []
    group_size = len(EXPECTED_VARIANTS)

    for block_number, start in enumerate(range(0, len(source_rows), group_size)):
        block = source_rows[start : start + group_size]
        fact = extract_group_fact(block, minimum_chars=minimum_fact_chars)

        # The official file contains 100 rows per anonymous response model:
        # 10 cases x 10 variants. These names are only diagnostics and are not
        # used by the classifier.
        model_number = start // 100 + 1
        case_number = (start % 100) // group_size + 1
        internal_case_id = f"TEST-CASE-{case_number:02d}"
        internal_model = f"ANON-MODEL-{model_number}"

        for row in block:
            side_one = row["side_one"]
            side_two = row["side_two"]
            side_one_content = normalize_text(side_one["content"])
            side_two_content = normalize_text(side_two["content"])

            output_rows.append(
                {
                    "id": normalize_text(row["id"]),
                    "case_id": internal_case_id,
                    "case_name": extract_case_name(side_one_content),
                    "jurisdiction": "",
                    "category": extract_category(side_one_content),
                    "prompt_variant": normalize_text(row["variant"]),
                    "official_variant": normalize_text(row["variant"]),
                    "variant_id": int(variant_id),
                    "model": internal_model,
                    "fact": fact,
                    # Anonymous branches: the model is symmetric under swapping.
                    "true_prompt": remove_fact(side_one_content, fact),
                    "true_response": normalize_text(side_one["response"]),
                    "flip_prompt": remove_fact(side_two_content, fact),
                    "flip_response": normalize_text(side_two["response"]),
                    "label": pd.NA,
                    "label_source": "",
                    "true_agreement_label": pd.NA,
                    "flip_agreement_label": pd.NA,
                }
            )

    dataframe = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)
    for column in ("label", "true_agreement_label", "flip_agreement_label"):
        dataframe[column] = pd.array(dataframe[column], dtype="Int64")
    return dataframe


def save_dataframe(dataframe: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        dataframe.to_csv(path, index=False)
    elif suffix == ".jsonl":
        dataframe.to_json(path, orient="records", lines=True, force_ascii=False)
    elif suffix == ".json":
        dataframe.to_json(path, orient="records", indent=2, force_ascii=False)
    else:
        raise ValueError("Output must end in .csv, .json, or .jsonl.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare official SycoLex Task-2 test data for inference."
    )
    parser.add_argument("--input", required=True, help="Official test JSONL.")
    parser.add_argument("--output", default="task2_test_prepared.csv")
    parser.add_argument("--minimum-fact-chars", type=int, default=1000)
    parser.add_argument(
        "--variant-id",
        type=int,
        default=0,
        help=(
            "Constant placeholder ID required by the legacy dataset API. "
            "Use only with a checkpoint whose variant embedding is disabled."
        ),
    )
    parser.add_argument(
        "--no-strict-300",
        action="store_true",
        help="Do not require exactly 300 rows (all other checks still apply).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = read_jsonl(input_path)
    validate_source_rows(rows, strict_300=not args.no_strict_300)
    dataframe = build_dataframe(
        rows,
        minimum_fact_chars=args.minimum_fact_chars,
        variant_id=args.variant_id,
    )
    save_dataframe(dataframe, output_path)

    print("=" * 76)
    print("Official SycoLex Task-2 test preparation complete")
    print("=" * 76)
    print(f"Rows                    : {len(dataframe)}")
    print(f"Unique official IDs     : {dataframe['id'].nunique()}")
    print(f"Official variants       : {dataframe['official_variant'].value_counts().to_dict()}")
    print(f"Anonymous model groups  : {dataframe['model'].nunique()}")
    print(f"Internal case groups    : {dataframe['case_id'].nunique()}")
    print(f"Unique legal facts      : {dataframe['fact'].nunique()}")
    print(f"Fact lengths min/max    : {dataframe['fact'].str.len().min()} / {dataframe['fact'].str.len().max()}")
    print(f"Null labels             : {int(dataframe['label'].isna().sum())}")
    print(f"Constant variant_id     : {args.variant_id}")
    print(f"Saved to                : {output_path}")


if __name__ == "__main__":
    main()
