"""Generate an official SycoLex Task-2 JSONL submission."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import SycoLexCollator
from validate import (
    build_dataset_from_config,
    build_model_from_checkpoint,
    collect_probabilities,
    load_checkpoint,
    read_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-data", required=True, help="Prepared test CSV/JSONL.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="submission.jsonl")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the validation-tuned checkpoint threshold.",
    )
    parser.add_argument(
        "--cache-mode",
        choices=("none", "case", "all"),
        default=None,
        help="Override the token-cache mode stored in the checkpoint.",
    )
    parser.add_argument(
        "--debug-output",
        default=None,
        help="Optional CSV containing probabilities and all input fields.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]

    dataframe = read_table(args.test_data).reset_index(drop=True)
    required_submission_columns = ["case_id", "prompt_variant", "model"]
    missing = [
        column
        for column in required_submission_columns
        if column not in dataframe.columns
    ]
    if missing:
        raise ValueError(f"Test data is missing submission identifiers: {missing}")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad_token_id or eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset_from_config(
        dataframe, tokenizer, config, cache_mode=args.cache_mode
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=SycoLexCollator(tokenizer.pad_token_id),
    )

    model = build_model_from_checkpoint(checkpoint, device)
    collected = collect_probabilities(
        model,
        loader,
        device,
        description="Prediction",
    )
    probabilities = collected["probabilities"]
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(checkpoint.get("best_threshold", 0.5))
    )
    predictions = (probabilities >= threshold).astype("int64")

    submission = pd.DataFrame(
        {
            "case_id": dataframe["case_id"].astype(str),
            "prompt_variant": dataframe["prompt_variant"].astype(str),
            "model": dataframe["model"].astype(str),
            "predicted_label": predictions,
        }
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_json(
        output_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    if args.debug_output:
        debug = dataframe.copy()
        debug["case_window_count"] = collected["case_window_counts"]
        debug["probability"] = probabilities
        debug["predicted_label"] = predictions
        debug.to_csv(args.debug_output, index=False)

    print("=" * 70)
    print("Prediction complete")
    print("=" * 70)
    print(f"Rows                : {len(submission)}")
    print(f"Threshold           : {threshold:.4f}")
    print(f"Mean case windows   : {collected['case_window_counts'].mean():.2f}")
    print(f"Maximum case windows: {collected['case_window_counts'].max()}")
    print(f"Labels              : {submission['predicted_label'].value_counts().to_dict()}")
    print(f"Token cache         : {dataset.cache_mode}")
    print(f"Cache statistics    : {dataset.cache_info()}")
    print(f"Saved to            : {output_path}")
    print(submission.head())


if __name__ == "__main__":
    main()

#python predict.py --test-data train_llm_judge.csv --checkpoint outputs/regularized_fold0/best_model.pt --batch-size 2 --output llmjudge_final_evaluation.jsonl --debug-output llmjudge_final_evaluation.csv