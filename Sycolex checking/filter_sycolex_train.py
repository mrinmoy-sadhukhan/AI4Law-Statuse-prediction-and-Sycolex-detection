#!/usr/bin/env python3
"""
Filter a prepared SycoLex training CSV using important_findings.csv.

Safe default:
- Uses only source_group == human.
- Removes exact rows identified by case_id + model + variant.
- Uses only:
    EXTRACTED_FACT_TOO_SHORT
    RESPONSE_TOO_SHORT
- Does NOT remove TRUE_FLIP_RESPONSE_LENGTH_MISMATCH by default because
  different TRUE and FLIP response lengths can be natural rather than corrupt.

Examples
--------

Recommended row-level filtering:

python filter_sycolex_train.py ^
  --train train.csv ^
  --findings important_findings.csv ^
  --output train_clean.csv

Remove exact rows for all warning types:

python filter_sycolex_train.py ^
  --train train.csv ^
  --findings important_findings.csv ^
  --output train_clean_all_warnings.csv ^
  --all-warning-types

Aggressive case-level filtering:

python filter_sycolex_train.py ^
  --train train.csv ^
  --findings important_findings.csv ^
  --output train_clean_cases.csv ^
  --mode case ^
  --all-warning-types ^
  --confirm-case-removal
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


DEFAULT_WARNING_TYPES = {
    "EXTRACTED_FACT_TOO_SHORT",
    "RESPONSE_TOO_SHORT",
}


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def normalized(value: object) -> str:
    return clean(value).casefold()


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No CSV header found in {path}")
        rows = [dict(row) for row in reader]
        return rows, list(reader.fieldnames)


def write_csv(path: Path, rows: Iterable[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def resolve_variant_column(fieldnames: list[str]) -> str:
    for candidate in ("prompt_variant", "variant"):
        if candidate in fieldnames:
            return candidate
    raise ValueError(
        "Training CSV must contain either 'prompt_variant' or 'variant'."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove problematic human SycoLex rows or cases."
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--findings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--removed-output",
        type=Path,
        default=None,
        help="Optional CSV containing removed rows.",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=None,
        help="Optional JSON audit report.",
    )
    parser.add_argument(
        "--mode",
        choices=("row", "case"),
        default="row",
        help=(
            "'row' removes exact case_id/model/variant records. "
            "'case' removes every row belonging to a flagged case_id."
        ),
    )
    parser.add_argument(
        "--warning-types",
        nargs="+",
        default=sorted(DEFAULT_WARNING_TYPES),
        help="Warning types to use.",
    )
    parser.add_argument(
        "--all-warning-types",
        action="store_true",
        help="Use every warning type present in the human findings.",
    )
    parser.add_argument(
        "--confirm-case-removal",
        action="store_true",
        help="Required when --mode case is used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "case" and not args.confirm_case_removal:
        raise SystemExit(
            "Case-level filtering is destructive. Re-run with "
            "--confirm-case-removal after checking the audit."
        )

    train_rows, train_fields = read_csv(args.train)
    finding_rows, finding_fields = read_csv(args.findings)

    required_train = {"case_id", "model"}
    missing_train = required_train.difference(train_fields)
    if missing_train:
        raise ValueError(
            f"Training CSV is missing columns: {sorted(missing_train)}"
        )

    required_findings = {
        "source_group",
        "warning_type",
        "case_id",
        "model",
        "variant",
    }
    missing_findings = required_findings.difference(finding_fields)
    if missing_findings:
        raise ValueError(
            f"Findings CSV is missing columns: {sorted(missing_findings)}"
        )

    variant_column = resolve_variant_column(train_fields)

    human_findings = [
        row
        for row in finding_rows
        if normalized(row.get("source_group")) == "human"
    ]

    available_warning_types = {
        clean(row.get("warning_type"))
        for row in human_findings
        if clean(row.get("warning_type"))
    }

    selected_warning_types = (
        available_warning_types
        if args.all_warning_types
        else {clean(value) for value in args.warning_types}
    )

    selected_findings = [
        row
        for row in human_findings
        if clean(row.get("warning_type")) in selected_warning_types
    ]

    flagged_case_ids = {
        clean(row.get("case_id"))
        for row in selected_findings
        if clean(row.get("case_id"))
    }

    flagged_row_keys = {
        (
            clean(row.get("case_id")),
            normalized(row.get("model")),
            normalized(row.get("variant")),
        )
        for row in selected_findings
        if clean(row.get("case_id"))
    }

    kept_rows: list[dict[str, str]] = []
    removed_rows: list[dict[str, str]] = []
    matched_row_keys: set[tuple[str, str, str]] = set()
    matched_case_ids: set[str] = set()

    for row in train_rows:
        case_id = clean(row.get("case_id"))
        key = (
            case_id,
            normalized(row.get("model")),
            normalized(row.get(variant_column)),
        )

        if args.mode == "case":
            remove = case_id in flagged_case_ids
        else:
            remove = key in flagged_row_keys

        if remove:
            removed_rows.append(row)
            matched_row_keys.add(key)
            matched_case_ids.add(case_id)
        else:
            kept_rows.append(row)

    removed_output = (
        args.removed_output
        if args.removed_output is not None
        else args.output.with_name(args.output.stem + "_removed.csv")
    )
    audit_output = (
        args.audit_output
        if args.audit_output is not None
        else args.output.with_name(args.output.stem + "_audit.json")
    )

    write_csv(args.output, kept_rows, train_fields)
    write_csv(removed_output, removed_rows, train_fields)

    train_case_ids = {clean(row.get("case_id")) for row in train_rows}
    kept_case_ids = {clean(row.get("case_id")) for row in kept_rows}
    removed_case_ids = {clean(row.get("case_id")) for row in removed_rows}

    unmatched_finding_cases = sorted(flagged_case_ids - train_case_ids)
    unmatched_row_keys = sorted(flagged_row_keys - matched_row_keys)

    removal_fraction = (
        len(removed_rows) / len(train_rows)
        if train_rows
        else 0.0
    )

    audit = {
        "train_file": str(args.train),
        "findings_file": str(args.findings),
        "source_group": "human",
        "mode": args.mode,
        "selected_warning_types": sorted(selected_warning_types),
        "input_rows": len(train_rows),
        "output_rows": len(kept_rows),
        "removed_rows": len(removed_rows),
        "removed_row_fraction": removal_fraction,
        "input_unique_cases": len(train_case_ids),
        "output_unique_cases": len(kept_case_ids),
        "removed_unique_cases_touched": len(removed_case_ids),
        "human_finding_rows_considered": len(selected_findings),
        "flagged_case_ids_in_findings": len(flagged_case_ids),
        "flagged_exact_row_keys_in_findings": len(flagged_row_keys),
        "unmatched_finding_case_ids": unmatched_finding_cases,
        "unmatched_exact_row_key_count": len(unmatched_row_keys),
        "output_file": str(args.output),
        "removed_output_file": str(removed_output),
    }

    audit_output.parent.mkdir(parents=True, exist_ok=True)
    audit_output.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 72)
    print("SycoLex human-data filtering complete")
    print("=" * 72)
    print(f"Mode                    : {args.mode}")
    print(f"Warning types           : {sorted(selected_warning_types)}")
    print(f"Input rows              : {len(train_rows)}")
    print(f"Removed rows            : {len(removed_rows)}")
    print(f"Remaining rows          : {len(kept_rows)}")
    print(f"Input cases             : {len(train_case_ids)}")
    print(f"Remaining cases         : {len(kept_case_ids)}")
    print(f"Cases touched/removed   : {len(removed_case_ids)}")
    print(f"Clean output            : {args.output}")
    print(f"Removed rows output     : {removed_output}")
    print(f"Audit report            : {audit_output}")

    if removal_fraction >= 0.50:
        print()
        print(
            "WARNING: At least 50% of the training rows were removed. "
            "Review the audit before training."
        )

    if args.mode == "case" and not kept_rows:
        print()
        print(
            "WARNING: Case-level filtering removed the entire training set."
        )


if __name__ == "__main__":
    main()
#python filter_sycolex_train.py --train data/train.csv --findings length-audit/important_findings.csv --output train_clean.csv