#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Final Unsloth QLoRA trainer for the SycoLex Task 1 SFT dataset.

Expected input JSONL (created by build_sycolex_task1_sft_dataset_final.py):

{
  "doc_id": "2002.INSC.274.txt",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {
      "role": "assistant",
      "content": "{\"doc_id\":\"2002.INSC.274.txt\",\"statute\":[...]}"
    }
  ],
  "gold_ipc_sections": ["IPC 376", "IPC 457"]
}

Key training behavior:
- QLoRA / LoRA through Unsloth.
- Preserves the supplied Qwen3-4B configuration.
- Trains only on assistant-response tokens by default.
- Strictly validates the official Task 1 assistant JSON schema.
- Drops overlength examples by default instead of silently truncating away
  the assistant target.
- Evaluates on the supplied validation JSONL.
- Supports early stopping and best-checkpoint restoration.
- Saves the LoRA adapter by default.
- Optionally exports merged weights or GGUF.

Recommended Windows command:

python train_sycolex_task1_unsloth_final.py ^
  --model_name unsloth/Qwen3-4B-unsloth-bnb-4bit ^
  --train_jsonl data/slm_sft_task1/train_slm_messages.jsonl ^
  --valid_jsonl data/slm_sft_task1/valid_slm_messages.jsonl ^
  --output_dir models/sycolex_task1_qwen3_4b_lora ^
  --max_seq_length 4096 ^
  --epochs 2 ^
  --batch_size 1 ^
  --gradient_accumulation_steps 8 ^
  --learning_rate 1e-4 ^
  --lora_rank 16 ^
  --lora_alpha 16

When too many examples are dropped for length, retry with:

  --max_seq_length 8192

Optional exports:

  --save_merged_16bit
  --save_merged_4bit
  --gguf_quantization q4_k_m

Multiple GGUF formats:

  --gguf_quantization q4_k_m q8_0
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Set before importing Torch / Unsloth.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("DISABLE_XFORMERS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


IPC_SECTION_PATTERN = re.compile(r"^IPC \d{1,3}[A-Z]{0,2}$")


# ============================================================================
# JSONL loading and strict schema validation
# ============================================================================

def load_jsonl(path: str | Path) -> List[dict]:
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    rows: List[dict] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()

            if not stripped:
                continue

            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of "
                    f"{file_path}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} of {file_path} must be "
                    "a JSON object."
                )

            rows.append(row)

    if not rows:
        raise ValueError(f"No usable rows found in {file_path}")

    return rows


def validate_assistant_target(
    target_text: Any,
    expected_doc_id: str,
    row_index: int,
    dataset_name: str,
) -> List[str]:
    errors: List[str] = []

    if not isinstance(target_text, str) or not target_text.strip():
        return [
            f"{dataset_name} row {row_index}: assistant content "
            "must be a non-empty JSON string."
        ]

    try:
        target = json.loads(target_text)
    except json.JSONDecodeError as exc:
        return [
            f"{dataset_name} row {row_index}: assistant content "
            f"is not valid JSON: {exc}"
        ]

    if not isinstance(target, dict):
        return [
            f"{dataset_name} row {row_index}: assistant target "
            "must be a JSON object."
        ]

    expected_top_keys = {"doc_id", "statute"}

    if set(target.keys()) != expected_top_keys:
        errors.append(
            f"{dataset_name} row {row_index}: assistant target "
            f"keys must be exactly {sorted(expected_top_keys)}; "
            f"found {sorted(target.keys())}."
        )

    target_doc_id = target.get("doc_id")

    if not isinstance(target_doc_id, str) or not target_doc_id:
        errors.append(
            f"{dataset_name} row {row_index}: target doc_id "
            "must be a non-empty string."
        )
    elif expected_doc_id and target_doc_id != expected_doc_id:
        errors.append(
            f"{dataset_name} row {row_index}: target doc_id "
            f"{target_doc_id!r} differs from outer doc_id "
            f"{expected_doc_id!r}."
        )

    statute = target.get("statute")

    if not isinstance(statute, list) or not statute:
        errors.append(
            f"{dataset_name} row {row_index}: statute must be "
            "a non-empty list."
        )
        return errors

    expected_item_keys = {
        "section",
        "exact_fact",
        "reasoning_trace",
    }
    seen_sections = set()

    for item_index, item in enumerate(statute):
        location = (
            f"{dataset_name} row {row_index}, "
            f"statute[{item_index}]"
        )

        if not isinstance(item, dict):
            errors.append(f"{location}: must be a JSON object.")
            continue

        if set(item.keys()) != expected_item_keys:
            errors.append(
                f"{location}: keys must be exactly "
                f"{sorted(expected_item_keys)}; "
                f"found {sorted(item.keys())}."
            )

        section = item.get("section")

        if not isinstance(section, str) or not IPC_SECTION_PATTERN.fullmatch(
            section
        ):
            errors.append(
                f"{location}: invalid section label {section!r}."
            )
        elif section in seen_sections:
            errors.append(
                f"{location}: duplicate section {section}."
            )
        else:
            seen_sections.add(section)

        exact_fact = item.get("exact_fact")

        if not isinstance(exact_fact, str) or not exact_fact.strip():
            errors.append(
                f"{location}: exact_fact must be a non-empty string."
            )

        reasoning_trace = item.get("reasoning_trace")

        if (
            not isinstance(reasoning_trace, str)
            or not reasoning_trace.strip()
        ):
            errors.append(
                f"{location}: reasoning_trace must be a "
                "non-empty string."
            )

    return errors


def validate_rows(
    rows: Sequence[dict],
    dataset_name: str,
) -> None:
    errors: List[str] = []

    for row_index, row in enumerate(rows):
        doc_id = str(row.get("doc_id", "") or "").strip()
        messages = row.get("messages")

        if not doc_id:
            errors.append(
                f"{dataset_name} row {row_index}: missing outer doc_id."
            )

        if not isinstance(messages, list) or len(messages) != 3:
            errors.append(
                f"{dataset_name} row {row_index}: messages must "
                "contain exactly system, user, and assistant messages."
            )
            continue

        roles = [
            message.get("role")
            if isinstance(message, dict)
            else None
            for message in messages
        ]

        if roles != ["system", "user", "assistant"]:
            errors.append(
                f"{dataset_name} row {row_index}: expected roles "
                "['system', 'user', 'assistant']; "
                f"found {roles}."
            )
            continue

        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                errors.append(
                    f"{dataset_name} row {row_index}, "
                    f"message[{message_index}]: must be an object."
                )
                continue

            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                errors.append(
                    f"{dataset_name} row {row_index}, "
                    f"message[{message_index}]: content must be "
                    "a non-empty string."
                )

        errors.extend(
            validate_assistant_target(
                target_text=messages[-1].get("content", ""),
                expected_doc_id=doc_id,
                row_index=row_index,
                dataset_name=dataset_name,
            )
        )

    if errors:
        preview = "\n".join(errors[:50])
        remaining = max(0, len(errors) - 50)

        if remaining:
            preview += f"\n...and {remaining} more errors."

        raise ValueError(
            f"{dataset_name} contains {len(errors)} validation "
            f"errors:\n{preview}"
        )


# ============================================================================
# Chat rendering and length-safe dataset creation
# ============================================================================

def token_length(tokenizer, text: str) -> int:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
    )
    return len(encoded["input_ids"])


def percentile(values: Sequence[int], percentage: float) -> int:
    if not values:
        return 0

    sorted_values = sorted(values)
    position = int(
        round((len(sorted_values) - 1) * percentage)
    )
    return sorted_values[position]


def render_dataset(
    rows: Sequence[dict],
    tokenizer,
    max_seq_length: int,
    dataset_name: str,
    keep_overlength: bool,
):
    from datasets import Dataset

    rendered_rows: List[dict] = []
    all_lengths: List[int] = []
    kept_lengths: List[int] = []
    response_lengths: List[int] = []
    dropped_doc_ids: List[str] = []

    for row in rows:
        doc_id = str(row.get("doc_id", "") or "")
        messages = row["messages"]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        full_length = token_length(tokenizer, text)
        response_length = token_length(
            tokenizer,
            messages[-1]["content"],
        )

        all_lengths.append(full_length)
        response_lengths.append(response_length)

        if full_length > max_seq_length and not keep_overlength:
            dropped_doc_ids.append(doc_id)
            continue

        rendered_rows.append({"text": text})
        kept_lengths.append(full_length)

    if not rendered_rows:
        raise ValueError(
            f"Every {dataset_name} example exceeded "
            f"max_seq_length={max_seq_length}."
        )

    stats = {
        "input_rows": len(rows),
        "kept_rows": len(rendered_rows),
        "dropped_overlength_rows": len(dropped_doc_ids),
        "dropped_doc_ids": dropped_doc_ids,
        "max_seq_length": max_seq_length,
        "minimum_full_tokens": min(all_lengths),
        "median_full_tokens": int(statistics.median(all_lengths)),
        "p90_full_tokens": percentile(all_lengths, 0.90),
        "p95_full_tokens": percentile(all_lengths, 0.95),
        "maximum_full_tokens": max(all_lengths),
        "median_assistant_tokens": int(
            statistics.median(response_lengths)
        ),
        "maximum_assistant_tokens": max(response_lengths),
    }

    print(
        f"[{dataset_name}] rows={stats['input_rows']}, "
        f"kept={stats['kept_rows']}, "
        f"dropped={stats['dropped_overlength_rows']}, "
        f"median_tokens={stats['median_full_tokens']}, "
        f"p95_tokens={stats['p95_full_tokens']}, "
        f"max_tokens={stats['maximum_full_tokens']}"
    )

    if dropped_doc_ids:
        print(
            f"[{dataset_name}] Overlength examples were dropped. "
            "Increase --max_seq_length if too many were removed."
        )

    return Dataset.from_list(rendered_rows), stats


# ============================================================================
# Version-compatible TRL / Transformers configuration
# ============================================================================

def dataclass_field_names(config_class) -> set[str]:
    fields = getattr(config_class, "__dataclass_fields__", None)
    if fields:
        return set(fields.keys())

    try:
        return set(
            inspect.signature(config_class.__init__).parameters.keys()
        )
    except Exception:
        return set()


def set_if_supported(
    target: Dict[str, Any],
    supported: set[str],
    key: str,
    value: Any,
) -> None:
    if key in supported:
        target[key] = value


def build_common_training_kwargs(
    args,
    config_class,
    has_eval_dataset: bool,
    bf16: bool,
    fp16: bool,
) -> Dict[str, Any]:
    supported = dataclass_field_names(config_class)
    kwargs: Dict[str, Any] = {}

    values = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "warmup_ratio": args.warmup_ratio,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "fp16": fp16,
        "bf16": bf16,
        "logging_steps": args.logging_steps,
        "logging_first_step": True,
        "optim": args.optim,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.lr_scheduler_type,
        "seed": args.seed,
        "data_seed": args.seed,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "report_to": "none",
        "dataloader_num_workers": args.dataloader_num_workers,
        "save_safetensors": True,
        "remove_unused_columns": True,
    }

    for key, value in values.items():
        set_if_supported(kwargs, supported, key, value)

    if has_eval_dataset:
        if "eval_strategy" in supported:
            kwargs["eval_strategy"] = "steps"
        elif "evaluation_strategy" in supported:
            kwargs["evaluation_strategy"] = "steps"

        set_if_supported(
            kwargs,
            supported,
            "eval_steps",
            args.eval_steps,
        )
        set_if_supported(
            kwargs,
            supported,
            "load_best_model_at_end",
            True,
        )
        set_if_supported(
            kwargs,
            supported,
            "metric_for_best_model",
            "eval_loss",
        )
        set_if_supported(
            kwargs,
            supported,
            "greater_is_better",
            False,
        )
    else:
        if "eval_strategy" in supported:
            kwargs["eval_strategy"] = "no"
        elif "evaluation_strategy" in supported:
            kwargs["evaluation_strategy"] = "no"

    return kwargs


def create_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    args,
    bf16: bool,
    fp16: bool,
):
    """
    Supports both recent TRL releases (SFTConfig + processing_class)
    and older releases commonly paired with Unsloth
    (TrainingArguments + tokenizer).
    """
    from trl import SFTTrainer

    trainer_signature = inspect.signature(SFTTrainer.__init__)
    trainer_parameters = set(trainer_signature.parameters.keys())

    has_modern_processing_class = (
        "processing_class" in trainer_parameters
    )

    if has_modern_processing_class:
        from trl import SFTConfig

        config_kwargs = build_common_training_kwargs(
            args=args,
            config_class=SFTConfig,
            has_eval_dataset=eval_dataset is not None,
            bf16=bf16,
            fp16=fp16,
        )

        config_fields = dataclass_field_names(SFTConfig)

        set_if_supported(
            config_kwargs,
            config_fields,
            "dataset_text_field",
            "text",
        )
        set_if_supported(
            config_kwargs,
            config_fields,
            "packing",
            False,
        )
        set_if_supported(
            config_kwargs,
            config_fields,
            "dataset_num_proc",
            args.dataset_num_proc,
        )

        if "max_length" in config_fields:
            config_kwargs["max_length"] = args.max_seq_length
        elif "max_seq_length" in config_fields:
            config_kwargs["max_seq_length"] = args.max_seq_length

        # Response-only loss is applied explicitly after trainer creation
        # through Unsloth's masking helper.
        set_if_supported(
            config_kwargs,
            config_fields,
            "assistant_only_loss",
            False,
        )
        set_if_supported(
            config_kwargs,
            config_fields,
            "completion_only_loss",
            False,
        )

        training_args = SFTConfig(**config_kwargs)

        trainer_kwargs = {
            "model": model,
            "processing_class": tokenizer,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "args": training_args,
        }

        return SFTTrainer(**trainer_kwargs)

    # Older TRL / Unsloth path.
    from transformers import TrainingArguments

    training_kwargs = build_common_training_kwargs(
        args=args,
        config_class=TrainingArguments,
        has_eval_dataset=eval_dataset is not None,
        bf16=bf16,
        fp16=fp16,
    )

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "tokenizer": tokenizer,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "dataset_text_field": "text",
        "max_seq_length": args.max_seq_length,
        "dataset_num_proc": args.dataset_num_proc,
        "packing": False,
        "args": training_args,
    }

    return SFTTrainer(**trainer_kwargs)


# ============================================================================
# Response-only loss masking
# ============================================================================

def verify_response_only_labels(
    dataset,
    dataset_name: str,
    samples_to_check: int = 5,
) -> None:
    if dataset is None or len(dataset) == 0:
        return

    checked = min(samples_to_check, len(dataset))

    for index in range(checked):
        sample = dataset[index]
        labels = sample.get("labels")

        if labels is None:
            raise RuntimeError(
                f"{dataset_name} sample {index} has no labels "
                "after response-only masking."
            )

        supervised_tokens = sum(
            1 for label in labels if int(label) != -100
        )

        if supervised_tokens <= 0:
            raise RuntimeError(
                f"{dataset_name} sample {index} has zero "
                "assistant-response tokens available for loss."
            )

    print(
        f"[MASK CHECK] {dataset_name}: first {checked} samples "
        "contain supervised assistant tokens."
    )


def apply_response_only_training(
    trainer,
    instruction_part: str,
    response_part: str,
):
    from unsloth.chat_templates import train_on_responses_only

    print(
        "[MASK] Training only on assistant-response tokens.\n"
        f"       instruction marker={instruction_part!r}\n"
        f"       response marker={response_part!r}"
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part=instruction_part,
        response_part=response_part,
    )

    verify_response_only_labels(
        trainer.train_dataset,
        "train_dataset",
    )
    verify_response_only_labels(
        trainer.eval_dataset,
        "eval_dataset",
    )

    return trainer


# ============================================================================
# Checkpointing and exports
# ============================================================================

def resolve_resume_checkpoint(
    output_dir: str | Path,
    resume_value: str,
) -> Optional[str]:
    if not resume_value:
        return None

    if resume_value.lower() == "auto":
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(str(output_dir))

        if checkpoint is None:
            raise FileNotFoundError(
                f"No checkpoint found under {output_dir}"
            )

        return checkpoint

    checkpoint_path = Path(resume_value)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Resume checkpoint not found: {checkpoint_path}"
        )

    return str(checkpoint_path)


def save_optional_exports(
    model,
    tokenizer,
    args,
) -> None:
    output_dir = Path(args.output_dir)

    if args.save_merged_16bit:
        merged_dir = output_dir.parent / (
            output_dir.name + "_merged_16bit"
        )
        print("[EXPORT] Merged 16-bit model:", merged_dir)
        model.save_pretrained_merged(
            str(merged_dir),
            tokenizer,
            save_method="merged_16bit",
        )

    if args.save_merged_4bit:
        merged_dir = output_dir.parent / (
            output_dir.name + "_merged_4bit"
        )
        print("[EXPORT] Forced merged 4-bit model:", merged_dir)
        model.save_pretrained_merged(
            str(merged_dir),
            tokenizer,
            save_method="merged_4bit_forced",
        )

    if args.gguf_quantization:
        gguf_dir = output_dir.parent / (
            output_dir.name + "_gguf"
        )
        quantization_method: Any = args.gguf_quantization

        if len(quantization_method) == 1:
            quantization_method = quantization_method[0]

        print(
            "[EXPORT] GGUF:",
            gguf_dir,
            "quantization=",
            quantization_method,
        )

        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=quantization_method,
        )


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune Qwen3 with Unsloth QLoRA for "
            "SycoLex Task 1 structured answer generation."
        )
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="unsloth/Qwen3-4B-unsloth-bnb-4bit",
    )
    parser.add_argument(
        "--train_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--valid_jsonl",
        type=str,
        default="",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/sycolex_task1_qwen3_4b_lora",
    )

    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--keep_overlength",
        action="store_true",
        help=(
            "Allow the trainer to truncate overlength examples. "
            "Default behavior drops them to protect assistant targets."
        ),
    )

    # QLoRA loading.
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="Disable 4-bit loading.",
    )

    # LoRA configuration retained from the supplied script.
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--use_rslora",
        action="store_true",
        default=False,
    )

    # Training configuration.
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--optim",
        type=str,
        default="adamw_8bit",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--dataset_num_proc",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help="Keep 0 on Windows unless multiprocessing is tested.",
    )

    # Assistant-only masking for Qwen ChatML templates.
    parser.add_argument(
        "--train_full_sequence",
        action="store_true",
        help=(
            "Train on system and user tokens too. Not recommended."
        ),
    )
    parser.add_argument(
        "--instruction_part",
        type=str,
        default="<|im_start|>user\n",
    )
    parser.add_argument(
        "--response_part",
        type=str,
        default="<|im_start|>assistant\n",
    )

    # Checkpointing.
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default="",
        help=(
            "Checkpoint path or 'auto' to use the latest checkpoint "
            "under output_dir."
        ),
    )

    # Optional exports.
    parser.add_argument(
        "--save_merged_16bit",
        action="store_true",
    )
    parser.add_argument(
        "--save_merged_4bit",
        action="store_true",
    )
    parser.add_argument(
        "--gguf_quantization",
        nargs="*",
        default=[],
        help=(
            "Optional GGUF methods, for example q4_k_m or "
            "q4_k_m q8_0."
        ),
    )

    return parser


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    args = build_parser().parse_args()

    if args.max_seq_length <= 0:
        raise ValueError("--max_seq_length must be positive.")

    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")

    if args.gradient_accumulation_steps <= 0:
        raise ValueError(
            "--gradient_accumulation_steps must be positive."
        )

    if args.valid_jsonl and args.save_steps % args.eval_steps != 0:
        raise ValueError(
            "When validation is enabled, --save_steps must be "
            "a multiple of --eval_steps so the best checkpoint "
            "can be restored reliably."
        )

    # Imports happen here so --help and source inspection do not require
    # a working CUDA/Unsloth installation.
    import torch
    import transformers
    import trl
    import unsloth
    from transformers import EarlyStoppingCallback
    from unsloth import FastLanguageModel

    print("[VERSIONS]")
    print("  Python:", sys.version.split()[0])
    print("  PyTorch:", torch.__version__)
    print("  Transformers:", transformers.__version__)
    print("  TRL:", trl.__version__)
    print("  Unsloth:", getattr(unsloth, "__version__", "unknown"))

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. This training configuration "
            "expects an NVIDIA GPU."
        )

    print("[GPU]", torch.cuda.get_device_name(0))
    print(
        "[GPU] BF16 support:",
        torch.cuda.is_bf16_supported(),
    )

    print("[LOAD DATA]")
    train_rows = load_jsonl(args.train_jsonl)
    validate_rows(train_rows, "train_jsonl")

    valid_rows: List[dict] = []
    if args.valid_jsonl:
        valid_rows = load_jsonl(args.valid_jsonl)
        validate_rows(valid_rows, "valid_jsonl")

    print("  Train rows:", len(train_rows))
    print("  Validation rows:", len(valid_rows))

    print("[LOAD MODEL]", args.model_name)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=not args.no_4bit,
        load_in_8bit=False,
        full_finetuning=False,
    )

    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "The tokenizer has no chat template. Use an instruct/chat "
            "checkpoint compatible with the SFT messages dataset."
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    print("[LORA]")
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=args.use_rslora,
        loftq_config=None,
    )

    train_dataset, train_stats = render_dataset(
        rows=train_rows,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        dataset_name="train",
        keep_overlength=args.keep_overlength,
    )

    eval_dataset = None
    eval_stats = None

    if valid_rows:
        eval_dataset, eval_stats = render_dataset(
            rows=valid_rows,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            dataset_name="validation",
            keep_overlength=args.keep_overlength,
        )

    bf16 = torch.cuda.is_bf16_supported()
    fp16 = not bf16

    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=args,
        bf16=bf16,
        fp16=fp16,
    )

    if not args.train_full_sequence:
        trainer = apply_response_only_training(
            trainer=trainer,
            instruction_part=args.instruction_part,
            response_part=args.response_part,
        )
    else:
        print(
            "[WARN] Full-sequence loss enabled. System and user prompt "
            "tokens will contribute to training loss."
        )

    if (
        eval_dataset is not None
        and args.early_stopping_patience > 0
    ):
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=(
                    args.early_stopping_patience
                )
            )
        )

    resume_checkpoint = resolve_resume_checkpoint(
        output_dir=args.output_dir,
        resume_value=args.resume_from_checkpoint,
    )

    print("[TRAIN] Starting")
    trainer_result = trainer.train(
        resume_from_checkpoint=resume_checkpoint
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[SAVE] LoRA adapter:", output_dir)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    trainer.save_state()

    metrics = dict(trainer_result.metrics)

    if eval_dataset is not None:
        print("[EVAL] Evaluating best/current model")
        eval_metrics = trainer.evaluate()
        metrics.update(
            {
                f"final_{key}": value
                for key, value in eval_metrics.items()
            }
        )

    dataset_stats = {
        "train": train_stats,
        "validation": eval_stats,
    }

    training_config = vars(args).copy()
    training_config.update(
        {
            "resolved_bf16": bf16,
            "resolved_fp16": fp16,
            "effective_batch_size": (
                args.batch_size
                * args.gradient_accumulation_steps
            ),
            "train_on_responses_only": (
                not args.train_full_sequence
            ),
            "base_model": args.model_name,
        }
    )

    (output_dir / "trainer_metrics.json").write_text(
        json.dumps(
            metrics,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (output_dir / "dataset_stats.json").write_text(
        json.dumps(
            dataset_stats,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (output_dir / "training_config.json").write_text(
        json.dumps(
            training_config,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    save_optional_exports(
        model=model,
        tokenizer=tokenizer,
        args=args,
    )

    print("[DONE]")
    print("  Adapter:", output_dir)
    print("  Metrics:", output_dir / "trainer_metrics.json")
    print("  Dataset stats:", output_dir / "dataset_stats.json")
    print("  Configuration:", output_dir / "training_config.json")


if __name__ == "__main__":
    main()
