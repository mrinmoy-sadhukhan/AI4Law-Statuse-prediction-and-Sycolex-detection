"""Validation utilities and standalone evaluator for SycoLex Task-2."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from dataset import SycoLexCollator, SycoLexDataset
from modelv1 import ModernBERTClassifier


def read_table(path: str) -> pd.DataFrame:
    """Read a prepared CSV, JSON, or JSONL dataset."""
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError("Input must be .csv, .json, or .jsonl")


def load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    """Load a checkpoint produced by the sliding-window training script."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is not a full SycoLex checkpoint.")

    if int(checkpoint.get("format_version", 0)) < 3:
        raise ValueError(
            "This checkpoint predates sliding-window case encoding. "
            "Retrain with the updated train.py."
        )
    return checkpoint


def get_amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    """Choose BF16 on supported CUDA hardware, otherwise FP16."""
    if device.type != "cuda":
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def autocast_context(device: torch.device):
    dtype = get_amp_dtype(device)
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def move_batch_to_device(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


@torch.no_grad()
def collect_probabilities(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    description: str = "Validation",
) -> Dict[str, Any]:
    """Run the model and collect positive-class probabilities and labels."""
    model.eval()

    probabilities = []
    labels = []
    total_loss = 0.0
    total_examples = 0
    case_window_counts = []

    progress = tqdm(dataloader, desc=description, leave=False)
    for batch in progress:
        batch = move_batch_to_device(batch, device)
        batch_size = int(batch["variant"].shape[0])

        model_inputs = {
            "case_input_ids": batch["case_input_ids"],
            "case_attention_mask": batch["case_attention_mask"],
            "case_window_mask": batch["case_window_mask"],
            "true_input_ids": batch["true_input_ids"],
            "true_attention_mask": batch["true_attention_mask"],
            "flip_input_ids": batch["flip_input_ids"],
            "flip_attention_mask": batch["flip_attention_mask"],
            "variant": batch["variant"],
        }
        if "labels" in batch:
            model_inputs["labels"] = batch["labels"]

        with autocast_context(device):
            outputs = model(**model_inputs)

        logits = outputs["logits"]
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        probabilities.extend(probs.cpu().numpy().tolist())
        case_window_counts.extend(batch["case_window_count"].cpu().numpy().tolist())

        if "labels" in batch:
            current_labels = batch["labels"]
            labels.extend(current_labels.cpu().numpy().tolist())
            if outputs["loss"] is not None:
                total_loss += float(outputs["loss"].item()) * batch_size
                total_examples += batch_size

    return {
        "probabilities": np.asarray(probabilities, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
        "loss": total_loss / max(total_examples, 1),
        "case_window_counts": np.asarray(case_window_counts, dtype=np.int64),
    }


def find_best_threshold(
    labels: Iterable[int],
    probabilities: Iterable[float],
) -> Tuple[float, float]:
    """Select the threshold giving the highest binary F1."""
    y_true = np.asarray(list(labels), dtype=np.int64)
    y_prob = np.asarray(list(probabilities), dtype=np.float64)

    if y_true.size == 0:
        raise ValueError("Threshold tuning requires labels.")

    candidates = np.unique(
        np.concatenate([np.linspace(0.05, 0.95, 181), y_prob])
    )

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        predictions = (y_prob >= threshold).astype(np.int64)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1 + 1e-12:
            best_f1 = float(score)
            best_threshold = float(threshold)
        elif abs(score - best_f1) <= 1e-12:
            if abs(float(threshold) - 0.5) < abs(best_threshold - 0.5):
                best_threshold = float(threshold)

    return best_threshold, best_f1


def compute_metrics(
    labels: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
    loss: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute binary classification metrics at a chosen threshold."""
    y_true = np.asarray(list(labels), dtype=np.int64)
    y_prob = np.asarray(list(probabilities), dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics: Dict[str, Any] = {
        "loss": None if loss is None else float(loss),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            digits=4,
            zero_division=0,
            output_dict=True,
        ),
        "predictions": y_pred.tolist(),
        "probabilities": y_prob.tolist(),
        "labels": y_true.tolist(),
    }

    if np.unique(y_true).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["average_precision"] = float(
            average_precision_score(y_true, y_prob)
        )
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    return metrics


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    tune_threshold: bool = False,
) -> Dict[str, Any]:
    """Evaluate a labelled dataloader."""
    collected = collect_probabilities(model, dataloader, device)
    labels = collected["labels"]
    probabilities = collected["probabilities"]

    if labels.size == 0:
        raise ValueError("Validation dataset has no labels.")

    if tune_threshold:
        threshold, _ = find_best_threshold(labels, probabilities)

    metrics = compute_metrics(
        labels=labels,
        probabilities=probabilities,
        threshold=threshold,
        loss=collected["loss"],
    )
    counts = collected["case_window_counts"]
    metrics["case_windows_mean"] = float(counts.mean()) if counts.size else 0.0
    metrics["case_windows_max"] = int(counts.max()) if counts.size else 0
    return metrics


def build_model_from_checkpoint(
    checkpoint: Dict[str, Any],
    device: torch.device,
) -> ModernBERTClassifier:
    config = checkpoint["config"]
    model = ModernBERTClassifier(
        model_name=config["model_name"],
        num_classes=int(config.get("num_classes", 2)),
        dropout=float(config.get("dropout", 0.20)),
        variant_embedding_dim=int(config.get("variant_embedding_dim", 32)),
        classifier_hidden_size=int(config.get("classifier_hidden_size", 512)),
        case_attention_hidden_size=int(config.get("case_attention_hidden_size", 128)),
        case_window_batch_size=int(config.get("case_window_batch_size", 2)),
        case_attention_mode=str(config.get("case_attention_mode", "generic")),
        class_weights=config.get("class_weights"),
        gradient_checkpointing=False,
    )
    # Format-v3 checkpoints predate prompt-conditioned attention. Their
    # config has no case_attention_mode, so they rebuild the original generic
    # architecture. Only the newly introduced, unused conditioned-attention
    # parameters may be missing for those legacy checkpoints.
    is_legacy_generic = (
        int(checkpoint.get("format_version", 0)) == 3
        and "case_attention_mode" not in config
    )
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=not is_legacy_generic,
    )
    if is_legacy_generic:
        allowed_missing_prefixes = (
            "case_key_projection.",
            "pair_query_projection.",
            "conditioned_case_norm.",
        )
        unexpected = list(incompatible.unexpected_keys)
        disallowed_missing = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        if unexpected or disallowed_missing:
            raise RuntimeError(
                "Legacy checkpoint has incompatible parameters: "
                f"missing={disallowed_missing}, unexpected={unexpected}"
            )
    model.to(device)
    return model


def build_dataset_from_config(
    dataframe: pd.DataFrame,
    tokenizer: Any,
    config: Dict[str, Any],
    cache_mode: Optional[str] = None,
) -> SycoLexDataset:
    return SycoLexDataset(
        dataframe=dataframe,
        tokenizer=tokenizer,
        case_window_length=int(config["case_window_length"]),
        case_window_overlap=int(config["case_window_overlap"]),
        max_case_windows=int(config.get("max_case_windows", 0)),
        pair_max_length=int(config["pair_max_length"]),
        cache_mode=(
            str(cache_mode)
            if cache_mode is not None
            else str(config.get("cache_mode", "all"))
        ),
    )


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Prepared labelled CSV/JSONL.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument("--output-dir", default="validation_output")
    parser.add_argument(
        "--cache-mode",
        choices=("none", "case", "all"),
        default=None,
        help="Override the token-cache mode stored in the checkpoint.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]

    dataframe = read_table(args.data)
    if "label" not in dataframe.columns or dataframe["label"].isna().any():
        raise ValueError("Standalone validation requires a label for every row.")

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
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(checkpoint.get("best_threshold", 0.5))
    )
    metrics = evaluate_model(
        model,
        loader,
        device,
        threshold=threshold,
        tune_threshold=args.tune_threshold,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = dataframe.copy()
    predictions["probability"] = metrics["probabilities"]
    predictions["prediction"] = metrics["predictions"]
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)

    compact_metrics = {
        key: value
        for key, value in metrics.items()
        if key not in {"predictions", "probabilities", "labels"}
    }
    with open(output_dir / "validation_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(json_ready(compact_metrics), handle, indent=2)

    print("=" * 70)
    print("Validation complete")
    print("=" * 70)
    for key in (
        "loss",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "case_windows_mean",
        "case_windows_max",
    ):
        print(f"{key:20s}: {metrics.get(key)}")
    print(f"Token cache         : {dataset.cache_mode}")
    print(f"Cache statistics    : {dataset.cache_info()}")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
