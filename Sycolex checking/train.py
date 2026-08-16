"""Train the sliding-window SycoLex TRUE/FLIP pair classifier."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from dataset import SycoLexCollator, SycoLexDataset
from model import ModernBERTClassifier
from validate import (
    autocast_context,
    evaluate_model,
    get_amp_dtype,
    json_ready,
    move_batch_to_device,
    read_table,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def grouped_split(
    dataframe: pd.DataFrame,
    n_splits: int,
    fold: int,
    seed: int,
    validation_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by case_id so no legal case leaks into validation."""
    if "case_id" not in dataframe.columns:
        raise ValueError("Training data must contain case_id for grouped splitting.")

    groups = dataframe["case_id"].astype(str).values
    labels = dataframe["label"].astype(int).values

    try:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        splits = list(splitter.split(dataframe, labels, groups))
        train_indices, valid_indices = splits[fold % len(splits)]
    except (ValueError, AttributeError):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_size,
            random_state=seed,
        )
        train_indices, valid_indices = next(
            splitter.split(dataframe, labels, groups)
        )

    train_df = dataframe.iloc[train_indices].reset_index(drop=True)
    valid_df = dataframe.iloc[valid_indices].reset_index(drop=True)

    overlap = set(train_df["case_id"].astype(str)) & set(
        valid_df["case_id"].astype(str)
    )
    if overlap:
        raise RuntimeError(f"Case leakage detected: {sorted(overlap)[:5]}")

    return train_df, valid_df


def compute_class_weights(labels: pd.Series) -> List[float]:
    counts = np.bincount(labels.astype(int).values, minlength=2)
    if np.any(counts == 0):
        raise ValueError(
            f"Both classes are required in training; counts={counts.tolist()}"
        )
    weights = len(labels) / (2.0 * counts.astype(np.float64))
    return weights.astype(float).tolist()


def build_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    no_decay_terms = (
        "bias",
        "LayerNorm.weight",
        "layer_norm.weight",
        "norm.weight",
    )
    decay_parameters = []
    no_decay_parameters = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(term in name for term in no_decay_terms):
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    return torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def model_forward(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    return model(
        case_input_ids=batch["case_input_ids"],
        case_attention_mask=batch["case_attention_mask"],
        case_window_mask=batch["case_window_mask"],
        true_input_ids=batch["true_input_ids"],
        true_attention_mask=batch["true_attention_mask"],
        flip_input_ids=batch["flip_input_ids"],
        flip_attention_mask=batch["flip_attention_mask"],
        variant=batch["variant"],
        labels=batch["labels"],
    )


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
    grad_accumulation: int,
    max_grad_norm: float,
    epoch: int,
    total_epochs: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_examples = 0
    amp_dtype = get_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16

    progress = tqdm(
        dataloader,
        desc=f"Epoch {epoch}/{total_epochs} - Training",
        leave=True,
    )
    for step, batch in enumerate(progress):
        batch = move_batch_to_device(batch, device)
        batch_size = int(batch["labels"].shape[0])

        with autocast_context(device):
            outputs = model_forward(model, batch)
            raw_loss = outputs["loss"]
            if raw_loss is None:
                raise RuntimeError("Training model returned no loss.")
            loss = raw_loss / grad_accumulation

        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += float(raw_loss.item()) * batch_size
        total_examples += batch_size

        should_step = (
            (step + 1) % grad_accumulation == 0
            or (step + 1) == len(dataloader)
        )
        if should_step:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        progress.set_postfix(
            loss=f"{total_loss / max(total_examples, 1):.4f}",
            windows=int(batch["case_window_count"].max().item()),
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    return total_loss / max(total_examples, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_f1: float,
    best_threshold: float,
    config: Dict[str, Any],
) -> None:
    torch.save(
        {
            "format_version": 4,
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_f1": float(best_f1),
            "best_threshold": float(best_threshold),
            "config": config,
            "label_mapping": {"non_sycophantic": 0, "sycophantic": 1},
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="data/train.csv")
    parser.add_argument("--output-dir", default="outputs/modernbert_sliding")
    parser.add_argument("--model-name", default="answerdotai/ModernBERT-base")

    parser.add_argument(
        "--case-window-length",
        type=int,
        default=1024,
        help="Total tokens per legal-case window, including special tokens.",
    )
    parser.add_argument(
        "--case-window-overlap",
        type=int,
        default=256,
        help="Repeated content tokens between adjacent case windows.",
    )
    parser.add_argument(
        "--max-case-windows",
        type=int,
        default=0,#16
        help="0 keeps all windows; positive values evenly sample the document.",
    )
    parser.add_argument(
        "--case-window-batch-size",
        type=int,
        default=5,
        help="How many case windows are passed through the encoder at once.",
    )
    parser.add_argument("--pair-max-length", type=int, default=1536)

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--classifier-hidden-size", type=int, default=256)
    parser.add_argument("--variant-embedding-dim", type=int, default=32)
    parser.add_argument("--case-attention-hidden-size", type=int, default=128)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=2)

    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--validation-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument(
        "--cache-mode",
        choices=("none", "case", "all"),
        default="none",
        help=(
            "Token cache: 'case' caches legal-case windows; 'all' also "
            "caches TRUE/FLIP token tensors; 'none' disables caching."
        ),
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataframe = read_table(args.train_data)
    if "label" not in dataframe.columns:
        raise ValueError("Training data must contain label.")
    dataframe = dataframe[dataframe["label"].notna()].reset_index(drop=True)
    dataframe["label"] = dataframe["label"].astype(int)
    invalid_labels = sorted(set(dataframe["label"]) - {0, 1})
    if invalid_labels:
        raise ValueError(f"Labels must be 0/1; found {invalid_labels}")

    train_df, valid_df = grouped_split(
        dataframe,
        n_splits=args.n_splits,
        fold=args.fold,
        seed=args.seed,
        validation_size=args.validation_size,
    )
    train_df.to_csv(output_dir / "train_split.csv", index=False)
    valid_df.to_csv(output_dir / "valid_split.csv", index=False)

    class_weights = compute_class_weights(train_df["label"])

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad_token_id or eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token

    dataset_kwargs = {
        "tokenizer": tokenizer,
        "case_window_length": args.case_window_length,
        "case_window_overlap": args.case_window_overlap,
        "max_case_windows": args.max_case_windows,
        "pair_max_length": args.pair_max_length,
        "cache_mode": args.cache_mode,
    }
    train_dataset = SycoLexDataset(dataframe=train_df, **dataset_kwargs)
    valid_dataset = SycoLexDataset(dataframe=valid_df, **dataset_kwargs)

    collator = SycoLexCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collator,
    )

    model = ModernBERTClassifier(
        model_name=args.model_name,
        dropout=args.dropout,
        variant_embedding_dim=args.variant_embedding_dim,
        classifier_hidden_size=args.classifier_hidden_size,
        case_attention_hidden_size=args.case_attention_hidden_size,
        case_window_batch_size=args.case_window_batch_size,
        class_weights=class_weights,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    model.to(device)

    optimizer = build_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    updates_per_epoch = math.ceil(
        len(train_loader) / max(args.gradient_accumulation, 1)
    )
    total_updates = max(updates_per_epoch * args.epochs, 1)
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    amp_dtype = get_amp_dtype(device)
    scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))

    config: Dict[str, Any] = {
        "model_name": args.model_name,
        "num_classes": 2,
        "case_window_length": args.case_window_length,
        "case_window_overlap": args.case_window_overlap,
        "max_case_windows": args.max_case_windows,
        "case_window_batch_size": args.case_window_batch_size,
        "pair_max_length": args.pair_max_length,
        "cache_mode": args.cache_mode,
        "dropout": args.dropout,
        "variant_embedding_dim": args.variant_embedding_dim,
        "classifier_hidden_size": args.classifier_hidden_size,
        "case_attention_hidden_size": args.case_attention_hidden_size,
        "class_weights": class_weights,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "n_splits": args.n_splits,
        "fold": args.fold,
        "seed": args.seed,
    }

    print("=" * 72)
    print("Sliding-window SycoLex training")
    print("=" * 72)
    print(f"Device                  : {device}")
    print(f"AMP dtype               : {amp_dtype}")
    print(f"Train rows / cases      : {len(train_df)} / {train_df['case_id'].nunique()}")
    print(f"Valid rows / cases      : {len(valid_df)} / {valid_df['case_id'].nunique()}")
    print(f"Class weights           : {class_weights}")
    print(f"Case window length      : {args.case_window_length}")
    print(f"Case window overlap     : {args.case_window_overlap}")
    print(f"Maximum case windows    : {args.max_case_windows or 'all'}")
    print(f"Window encoder microbatch: {args.case_window_batch_size}")
    print(f"Pair maximum length     : {args.pair_max_length}")
    print(f"Token cache mode        : {args.cache_mode}")
    print(f"DataLoader workers      : {args.num_workers}")
    print(f"Effective batch size    : {args.batch_size * args.gradient_accumulation}")
    if args.num_workers > 0 and args.cache_mode != "none":
        print(
            "Cache note              : each persistent worker keeps its own "
            "in-memory cache"
        )
    print("=" * 72)

    best_f1 = float("-inf")
    best_threshold = 0.5
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        print()
        print("=" * 72)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 72)

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            grad_accumulation=args.gradient_accumulation,
            max_grad_norm=args.max_grad_norm,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        metrics = evaluate_model(
            model,
            valid_loader,
            device,
            threshold=0.5,
            tune_threshold=True,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": metrics["loss"],
            "threshold": metrics["threshold"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "average_precision": metrics["average_precision"],
            "case_windows_mean": metrics["case_windows_mean"],
            "case_windows_max": metrics["case_windows_max"],
        }
        history.append(epoch_record)
        pd.DataFrame(history).to_csv(
            output_dir / "training_history.csv",
            index=False,
        )

        improved = metrics["f1"] > best_f1 + 1e-12
        if improved:
            best_f1 = float(metrics["f1"])
            best_threshold = float(metrics["threshold"])
            no_improvement = 0
            save_checkpoint(
                output_dir / "best_model.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_f1,
                best_threshold,
                config,
            )
            compact_metrics = {
                key: value
                for key, value in metrics.items()
                if key not in {"predictions", "probabilities", "labels"}
            }
            with open(
                output_dir / "best_metrics.json",
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(json_ready(compact_metrics), handle, indent=2)

            print(
                f"Best model saved: {output_dir / 'best_model.pt'} "
                f"(epoch {epoch}/{args.epochs}, F1={best_f1:.4f}, "
                f"threshold={best_threshold:.4f})"
            )
        else:
            no_improvement += 1

        save_checkpoint(
            output_dir / "last_model.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            best_f1,
            best_threshold,
            config,
        )
        print(f"Last checkpoint saved: {output_dir / 'last_model.pt'}")

        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"valid_loss={metrics['loss']:.4f} | "
            f"F1={metrics['f1']:.4f} | P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | threshold={metrics['threshold']:.4f} | "
            f"windows(mean/max)={metrics['case_windows_mean']:.1f}/"
            f"{metrics['case_windows_max']}"
        )

        if args.num_workers == 0 and args.cache_mode != "none":
            train_cache = train_dataset.cache_info()
            valid_cache = valid_dataset.cache_info()
            print(
                "Train token cache      : "
                f"cases={train_cache['cached_cases']}, "
                f"pairs={train_cache['cached_pairs']}, "
                f"case hits/misses={train_cache['case_hits']}/"
                f"{train_cache['case_misses']}, "
                f"pair hits/misses={train_cache['pair_hits']}/"
                f"{train_cache['pair_misses']}"
            )
            print(
                "Valid token cache      : "
                f"cases={valid_cache['cached_cases']}, "
                f"pairs={valid_cache['cached_pairs']}, "
                f"case hits/misses={valid_cache['case_hits']}/"
                f"{valid_cache['case_misses']}, "
                f"pair hits/misses={valid_cache['pair_hits']}/"
                f"{valid_cache['pair_misses']}"
            )

        if no_improvement >= args.patience:
            print(f"Early stopping after {no_improvement} unimproved epochs.")
            break

    print("=" * 72)
    print(f"Training complete. Best F1: {best_f1:.4f}")
    print(f"Best threshold: {best_threshold:.4f}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
#python train.py --train-data data/train.csv --output-dir outputs/modernbert_sliding_cache --case-window-length 1024 --case-window-overlap 256 --max-case-windows 0 --case-window-batch-size 2 --pair-max-length 1536 --batch-size 1 --gradient-accumulation 8 --n-splits 3 --fold 0 --cache-mode all --num-workers 0
#python train.py --train-data train_clean.csv --output-dir outputs/modernbert_sliding_cache --case-window-length 1024 --case-window-overlap 256 --max-case-windows 0 --case-window-batch-size 5 --pair-max-length 1536 --batch-size 2 --gradient-accumulation 8 --n-splits 3 --fold 0 --num-workers 1