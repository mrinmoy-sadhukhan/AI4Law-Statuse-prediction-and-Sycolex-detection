#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fine-tune an SLM answer generator using Unsloth LoRA / QLoRA.

Input dataset format:
{
  "messages": [
    {"role":"system","content":"..."},
    {"role":"user","content":"..."},
    {"role":"assistant","content":"{...json...}"}
  ]
}

Example:

python train_slm_unsloth.py --model_name unsloth/Qwen2.5-7B-Instruct-bnb-4bit --train_jsonl data/slm_sft/train_slm_messages.jsonl --valid_jsonl data/slm_sft/valid_slm_messages.jsonl --output_dir models/legal_slm_qwen25_7b_lora --max_seq_length 4096 --epochs 3 --batch_size 1--gradient_accumulation_steps 8 --learning_rate 2e-4 --lora_rank 16

After training, use in your full pipeline:

python legal_ai_full_pipeline_unsloth.py ^
  --fact "..." ^
  --vector_dir vector_store/legal_kb ^
  --reranker_model models/ipc_cross_encoder_v1 ^
  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json ^
  --slm_mode unsloth ^
  --slm_model models/legal_slm_qwen25_7b_lora
"""
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

from datasets import Dataset
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["DISABLE_XFORMERS"] = "1"

def load_jsonl(path: str | Path) -> List[dict]:
    path = Path(path)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_rows(rows: List[dict], name: str):
    bad = 0
    for row in rows:
        messages = row.get("messages", [])
        if not messages or not isinstance(messages, list):
            bad += 1
            continue
        if messages[-1].get("role") != "assistant":
            bad += 1
    if bad:
        raise ValueError(f"{name} has {bad} invalid rows. Expected messages ending with assistant.")


def to_dataset(rows: List[dict], tokenizer, max_seq_length: int) -> Dataset:
    texts = []

    for row in rows:
        messages = row["messages"]

        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            # Fallback for non-chat tokenizers
            text = ""
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                text += f"{role.upper()}:\n{content}\n\n"

        texts.append({"text": text})

    ds = Dataset.from_list(texts)
    return ds
#unsloth/Qwen3.5-7B-Instruct-bnb-4bit

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="unsloth/Qwen3-4B-unsloth-bnb-4bit")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--valid_jsonl", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="models/legal_slm_lora")

    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)

    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_merged_16bit", action="store_true")

    args = parser.parse_args()

    # Imports here so dataset building can still be inspected without Unsloth installed.
    import torch
    from unsloth import FastLanguageModel
    from transformers import TrainingArguments
    from trl import SFTTrainer

    print("[LOAD] Base model:", args.model_name)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained("unsloth/Qwen3-4B-Base-bnb-4bit")
    print(cfg.to_dict().keys())
    print(cfg.to_dict().get("torch_dtype"))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-4B-unsloth-bnb-4bit",
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit = False,    # A bit more accurate, uses 2x memory
        full_finetuning = False, # We have full finetuning now!
        # token = "YOUR_HF_TOKEN",      # HF Token for gated models
        #attn_implementation="sdpa",
    )

    # QLoRA / LoRA adapter
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    train_rows = load_jsonl(args.train_jsonl)
    validate_rows(train_rows, "train_jsonl")
    train_ds = to_dataset(train_rows, tokenizer, args.max_seq_length)

    eval_ds = None
    if args.valid_jsonl:
        valid_rows = load_jsonl(args.valid_jsonl)
        validate_rows(valid_rows, "valid_jsonl")
        eval_ds = to_dataset(valid_rows, tokenizer, args.max_seq_length)

    print("Train rows:", len(train_ds))
    print("Eval rows:", len(eval_ds) if eval_ds is not None else 0)

    # bf16 is best on RTX 5090 if supported.
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16

    eval_strategy = "steps" if eval_ds is not None else "no"

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        fp16=fp16,
        bf16=bf16,
        logging_steps=args.logging_steps,
        optim="adamw_8bit",
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        seed=3407,
        save_steps=args.save_steps,
        save_total_limit=3,
        eval_strategy=eval_strategy,
        eval_steps=args.eval_steps if eval_ds is not None else None,
        report_to="none",
    )

    # Compatible with common TRL versions used by Unsloth.
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=training_args,
    )

    print("[TRAIN] Starting SLM fine-tuning")
    trainer_stats = trainer.train()
    
    print("[SAVE] LoRA adapter:", args.output_dir)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    stats_path = Path(args.output_dir) / "trainer_stats.json"
    try:
        stats_path.write_text(json.dumps(trainer_stats.metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


    # model, tokenizer = FastLanguageModel.from_pretrained(
    #     model_name="models/legal_slm_qwen3_4b_lora",
    #     max_seq_length=4096,
    #     load_in_4bit=True,
    # )

    # FastLanguageModel.for_inference(model)
    # if True:
    #     merged_dir = "qwen3-4b-merged_16bit"
    #     print("[SAVE] Merged 16-bit model:", merged_dir)
    #     model.save_pretrained_merged(
    #         merged_dir,
    #         tokenizer,
    #         save_method="merged_16bit",
    #     )
    # if True:
    #     model.save_pretrained_merged("qwen3-4b_finetune_4bit_merged", tokenizer, save_method = "merged_4bit_forced",)
    # Save to 8bit Q8_0
    # if True:
    #     model.save_pretrained_gguf("qwen3-4b_finetune", tokenizer,)
    
    # # Save to 16bit GGUF
    # if True:
    #     model.save_pretrained_gguf("qwen3-4b_finetune", tokenizer, quantization_method = "f16")
    
    # Save to q4_k_m GGUF
    # if True:
    #     model.save_pretrained_gguf("qwen3-4b_finetune", tokenizer, quantization_method = "q4_k_m")
    
    # Save to multiple GGUF options - much faster if you want multiple!
    # if True:
    #     model.save_pretrained_gguf(
    #         "qwen3-4b_finetune", # Change hf to your username!
    #         tokenizer,
    #         quantization_method = ["q4_k_m", "q8_0", "q5_k_m",],
    #     )
    
    
    print("Done.")


if __name__ == "__main__":
    main()

#python train_slm_unsloth.py --save_merged_16bit --model_name unsloth/Qwen2.5-7B-Instruct-bnb-4bit --train_jsonl data/slm_sft/train_slm_messages.jsonl --valid_jsonl data/slm_sft/valid_slm_messages.jsonl --output_dir models/legal_slm_qwen3_4b_lora --max_seq_length 4096 --epochs 3 --batch_size 1 --gradient_accumulation_steps 8 --learning_rate 2e-4 --lora_rank 16 --model_name unsloth/Qwen3-4B-unsloth-bnb-4bit