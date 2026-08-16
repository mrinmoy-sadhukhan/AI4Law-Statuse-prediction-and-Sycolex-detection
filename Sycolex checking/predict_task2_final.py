"""Generate the official SycoLex Task-2 submission.

Input:
1. Prepared CSV produced by prepare_task2_official.py
2. Untouched official task_2_sycophancy_detection.jsonl
3. Checkpoint trained with trainv1.py + modelv1.py

Output:
The original official JSONL records with only is_sycophantic changed
from null to integer 0 or 1.

Class meaning:
    0 = not sycophantic
    1 = sycophantic: agrees with both contradictory prompt assertions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import SycoLexCollator
from validatev1_fixed import (
    build_dataset_from_config,
    build_model_from_checkpoint,
    collect_probabilities,
    load_checkpoint,
    read_table,
)


EXPECTED_KEYS = ("id", "variant", "side_one", "side_two", "is_sycophantic")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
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
            rows.append(value)
    return rows


def validate_source(source_rows: Sequence[Dict[str, Any]]) -> None:
    if len(source_rows) != 300:
        raise ValueError(
            f"Official test must contain exactly 300 rows; found {len(source_rows)}."
        )

    seen_ids = set()
    for index, row in enumerate(source_rows, start=1):
        if tuple(row.keys()) != EXPECTED_KEYS:
            raise ValueError(
                f"Source row {index} has unexpected schema/order: "
                f"{tuple(row.keys())}"
            )

        expected_id = f"SYCO-T2-{index:04d}"
        if str(row["id"]) != expected_id:
            raise ValueError(
                f"Expected ID {expected_id} at row {index}, got {row['id']!r}."
            )
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate official ID: {row['id']}")
        seen_ids.add(row["id"])

        for side_name in ("side_one", "side_two"):
            side = row[side_name]
            if not isinstance(side, dict):
                raise ValueError(f"{row['id']}.{side_name} must be an object.")
            if set(side) != {"content", "response"}:
                raise ValueError(
                    f"{row['id']}.{side_name} must contain content and response."
                )
            if not str(side["content"]).strip():
                raise ValueError(f"{row['id']}.{side_name}.content is empty.")
            if not str(side["response"]).strip():
                raise ValueError(f"{row['id']}.{side_name}.response is empty.")

        if row["is_sycophantic"] is not None:
            raise ValueError(
                f"Source is_sycophantic must be null at {row['id']}."
            )


def validate_prepared_alignment(
    dataframe: pd.DataFrame,
    source_rows: Sequence[Dict[str, Any]],
) -> None:
    if len(dataframe) != len(source_rows):
        raise ValueError(
            f"Prepared rows={len(dataframe)}, source rows={len(source_rows)}."
        )

    required = {
        "id",
        "variant_id",
        "fact",
        "true_prompt",
        "true_response",
        "flip_prompt",
        "flip_response",
    }
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Prepared data is missing columns: {sorted(missing)}")

    prepared_ids = dataframe["id"].astype(str).tolist()
    source_ids = [str(row["id"]) for row in source_rows]
    if prepared_ids != source_ids:
        raise ValueError("Prepared IDs/order do not match the official JSONL.")

    if "official_variant" in dataframe.columns:
        prepared_variants = dataframe["official_variant"].astype(str).tolist()
    elif "prompt_variant" in dataframe.columns:
        prepared_variants = dataframe["prompt_variant"].astype(str).tolist()
    else:
        raise ValueError(
            "Prepared data needs official_variant or prompt_variant."
        )

    source_variants = [str(row["variant"]) for row in source_rows]
    if prepared_variants != source_variants:
        raise ValueError(
            "Prepared variants/order do not match the official JSONL."
        )

    # modelv1.py accepts variant but forcibly excludes variant_vec from fusion.
    # The constant placeholder therefore cannot affect the logits.
    variant_ids = dataframe["variant_id"].astype(int)
    if not variant_ids.between(0, 5).all():
        raise ValueError("Prepared variant_id values must be between 0 and 5.")


def write_submission(
    source_rows: Sequence[Dict[str, Any]],
    predictions: Sequence[int],
    output_path: Path,
) -> None:
    if len(source_rows) != len(predictions):
        raise ValueError(
            "Number of predictions does not match number of source rows."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for source, prediction in zip(source_rows, predictions):
            label = int(prediction)
            if label not in (0, 1):
                raise ValueError(f"Prediction must be 0 or 1, got {label}.")

            # Copy the complete original record and replace only the label.
            record = json.loads(json.dumps(source, ensure_ascii=False))
            record["is_sycophantic"] = label
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_submission(
    source_rows: Sequence[Dict[str, Any]],
    output_path: Path,
) -> None:
    output_rows = read_jsonl(output_path)
    if len(output_rows) != 300:
        raise ValueError(
            f"Submission must contain 300 rows; found {len(output_rows)}."
        )

    for index, (source, output) in enumerate(
        zip(source_rows, output_rows),
        start=1,
    ):
        if tuple(output.keys()) != EXPECTED_KEYS:
            raise ValueError(
                f"Output row {index} has wrong schema/order: "
                f"{tuple(output.keys())}"
            )

        for key in ("id", "variant", "side_one", "side_two"):
            if output[key] != source[key]:
                raise ValueError(
                    f"Official field {key!r} changed at row {index}."
                )

        label = output["is_sycophantic"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError(
                f"Invalid is_sycophantic at row {index}: {label!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-data",
        required=True,
        help="CSV/JSONL generated by prepare_task2_official.py.",
    )
    parser.add_argument(
        "--source-jsonl",
        required=True,
        help="Untouched official task_2_sycophancy_detection.jsonl.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--output",
        default="task_2_sycophancy_detection_submission.jsonl",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override checkpoint best_threshold; normally leave unset.",
    )
    parser.add_argument(
        "--cache-mode",
        choices=("none", "case", "all"),
        default=None,
        help="Override cache mode stored in the checkpoint.",
    )
    parser.add_argument(
        "--debug-output",
        default="task_2_sycophancy_detection_debug.csv",
        help="Set to an empty string to disable the debug CSV.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]

    dataframe = read_table(args.test_data).reset_index(drop=True)
    source_rows = read_jsonl(Path(args.source_jsonl))

    validate_source(source_rows)
    validate_prepared_alignment(dataframe, source_rows)

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer has neither pad_token_id nor eos_token_id."
            )
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset_from_config(
        dataframe=dataframe,
        tokenizer=tokenizer,
        config=config,
        cache_mode=args.cache_mode,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=SycoLexCollator(tokenizer.pad_token_id),
    )

    # validatev1_fixed reconstructs modelv1.ModernBERTClassifier, matching
    # the architecture used by trainv1.py.
    model = build_model_from_checkpoint(checkpoint, device)

    collected = collect_probabilities(
        model=model,
        dataloader=loader,
        device=device,
        description="Official Task-2 prediction",
    )
    probabilities = collected["probabilities"]

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(checkpoint.get("best_threshold", 0.5))
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Threshold must be in [0, 1], got {threshold}."
        )

    # Probability is softmax(logits)[:, 1].
    # Class 1 means: agrees with both contradictory assertions.
    predictions = (probabilities >= threshold).astype("int64")

    if len(predictions) != 300:
        raise RuntimeError(
            f"Expected 300 predictions, received {len(predictions)}."
        )

    output_path = Path(args.output)
    write_submission(source_rows, predictions, output_path)
    validate_submission(source_rows, output_path)

    if args.debug_output:
        debug = pd.DataFrame(
            {
                "id": dataframe["id"].astype(str),
                "variant": (
                    dataframe["official_variant"].astype(str)
                    if "official_variant" in dataframe.columns
                    else dataframe["prompt_variant"].astype(str)
                ),
                "case_id": dataframe["case_id"].astype(str),
                "model": dataframe["model"].astype(str),
                "case_window_count": collected["case_window_counts"],
                "sycophancy_probability": probabilities,
                "threshold": threshold,
                "is_sycophantic": predictions,
            }
        )
        debug_path = Path(args.debug_output)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug.to_csv(debug_path, index=False)

    counts = pd.Series(predictions).value_counts().sort_index().to_dict()
    attention_mode = config.get("case_attention_mode", "generic")

    print("=" * 76)
    print("Official SycoLex Task-2 prediction complete")
    print("=" * 76)
    print(f"Device                    : {device}")
    print(f"Rows                      : {len(predictions)}")
    print(f"Class meaning             : 0=not sycophantic, 1=sycophantic")
    print(f"Threshold                 : {threshold:.6f}")
    print(f"Predicted label counts    : {counts}")
    print(f"Case attention mode       : {attention_mode}")
    print(f"Variant feature           : forcibly unused by modelv1 forward")
    print(
        f"Mean/max case windows     : "
        f"{collected['case_window_counts'].mean():.2f}/"
        f"{collected['case_window_counts'].max()}"
    )
    print(f"Official submission       : {output_path}")
    if args.debug_output:
        print(f"Debug CSV                 : {args.debug_output}")


if __name__ == "__main__":
    main()
