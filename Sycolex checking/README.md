# Task 2 — SycoLex Sycophancy Detection

[Shared installation and setup](../README.md) | [Original commands](command.txt) | [Sliding-window notes](README_SLIDING_WINDOWS.txt)

## Overview

The task detects sycophantic behavior from a legal case and paired TRUE/FLIP prompt–response observations. A shared ModernBERT encoder represents the case and the two prompt-response branches. The case is divided into overlapping token windows; learned attention pools the window representations. The v1 model supports prompt-conditioned case attention and variant embeddings. A classifier produces a binary prediction for each paired observation.

The commands below run from `Sycolex checking/`. The default encoder in `trainv1.py` is `answerdotai/ModernBERT-base`. The official test data and training annotation folders must be obtained separately; they are not present in the inspected repository listing.

## 1. Prepare human annotations

Expected input: `annotations/human/`. Scan lengths before choosing the sequence budget; the `available` label policy and optional `--skip-problematic` are from the historical command log.

```bash
python scan_sycolex_variant_lengths.py --root annotations --output-dir length-audit
python prepare_datasetv2.py --input annotations/human --output data/train_canonical_.csv --warnings-output data/train_canonical_warnings.csv --label-policy available
```

For a separate cleaned experiment, append `--skip-problematic` and use a different output filename (e.g. `data/train_canonical.csv`). Inspect warnings and removal audits; do not silently discard examples.

## 2. Baseline sliding-window training

```bash
python train.py --train-data data/train_canonical_.csv --output-dir outputs/baseline_fold0 --case-window-length 1024 --case-window-overlap 256 --pair-max-length 1536 --batch-size 2 --gradient-accumulation 8 --n-splits 3 --fold 0 --num-workers 1
```

This is the historical baseline configuration with a distinct output path to avoid overwriting the final checkpoint. Group-aware splitting is used in the training code. Keep cases grouped across folds. Run other fold indices separately if reporting cross-validation.

## 3. Optional independent LLM-judge evaluation

Prepare the LLM-judge annotations separately from human annotations. The original experiment uses the human-trained baseline checkpoint for evaluation on the LLM-judge set. If training on LLM-judge labels instead, create a separate checkpoint and use an independent held-out set; never choose models using official test labels.

```bash
python prepare_llmjudge_dataset.py --input annotations/llm_judge --output train_llm_judge.csv --skip-problematic
python validate.py --data train_llm_judge.csv --checkpoint outputs/baseline_fold0/best_model.pt --batch-size 2 --output-dir outputs/llmjudge_final_evaluation
python predict.py --test-data train_llm_judge.csv --checkpoint outputs/baseline_fold0/best_model.pt --batch-size 2 --output llmjudge_final_evaluation.jsonl --debug-output llmjudge_final_evaluation.csv
```

## 4. Final ModernBERT training configuration

```bash
python trainv1.py --train-data data/train_canonical_.csv --output-dir outputs/regularized_fold0 --case-window-length 1024 --case-window-overlap 256 --pair-max-length 8192 --batch-size 1 --gradient-accumulation 16 --n-splits 3 --fold 0 --num-workers 1 --learning-rate 1e-5 --weight-decay 0.03 --dropout 0.30 --classifier-hidden-size 256 --case-attention-mode prompt_conditioned --cache-mode none
```

| Parameter | Final recorded value |
|---|---|
| Backbone | answerdotai/ModernBERT-base |
| Case window length / overlap | 1024 / 256 tokens |
| Prompt-response max length | 8192 |
| Batch size / gradient accumulation | 1 / 16 |
| Learning rate | 1e-5 |
| Weight decay / dropout | 0.03 / 0.30 |
| Classifier hidden size | 256 |
| Case attention | prompt_conditioned |
| Cache mode | none |
| Folds / selected fold | 3 / 0 |

Defaults in trainv1.py include 8 epochs, patience 3, seed 42 and gradient checkpointing unless disabled. The final recorded command does not override them. Checkpoint path: `outputs/regularized_fold0/best_model.pt`.

## 5. Official test preparation and submission

Place the official JSONL file at `testscript/task_2_sycophancy_detection.jsonl`. The preparation script converts it into classifier-ready CSV; the final predictor restores the source JSONL structure and fills binary predictions. It uses `validatev1_fixed.py` for checkpoint loading.

```bash
python prepare_task2_official.py --input testscript/task_2_sycophancy_detection.jsonl --output data/task2_test_prepared.csv
python predict_task2_final.py --test-data data/task2_test_prepared.csv --source-jsonl testscript/task_2_sycophancy_detection.jsonl --checkpoint outputs/regularized_fold0/best_model.pt --batch-size 2 --output task_2_sycophancy_detection_submission.jsonl --debug-output task_2_sycophancy_detection_debug.csv
```

Use a smaller inference batch if VRAM is insufficient. Preserve the original records and expected 0/1 predictions; check that IDs and prediction counts match the official source. Existing submission JSONL and debug CSV files are included in this repository. Their presence does not establish an official accuracy score.

## 6. Memory and compatibility notes

- Sliding-window encoding prevents the case from being reduced to one truncated input. In the baseline notes, `--max-case-windows 0` keeps all windows; limiting windows samples across the document. A smaller `--case-window-batch-size` or `--pair-max-length` reduces memory use but changes the experiment configuration.
- Token caching stores IDs/masks, not encoder embeddings. `all`, `case` and `none` are supported cache modes in the sliding-window notes. With multiple DataLoader workers, caches can duplicate RAM use. The final command disables caching.
- Old checkpoints without the window attention pooler are incompatible with the newer architecture. Keep `train.py`/`model.py` and `trainv1.py`/`modelv1.py` versions aligned; use the final predictor for the v1 submission checkpoint.
- `filter_sycolex_train.py` and `scan_sycolex_variant_lengths.py` provide additional data quality and token-length auditing. Check their CLI help before applying further filtering.

## 7. Main source files

| File | Role |
|---|---|
| `prepare_datasetv2.py` | Human annotation conversion |
| `prepare_llmjudge_dataset.py` | LLM-judge annotation conversion |
| `dataset.py` | Dataset, token windows and batching |
| `model.py`, `modelv1.py` | Baseline and revised classifier |
| `train.py`, `trainv1.py` | Baseline and final training |
| `validate.py`, `validatev1_fixed.py` | Validation / checkpoint utilities |
| `prepare_task2_official.py` | Official input conversion |
| `predict_task2_final.py` | Final submission generation |

No training or inference was rerun while documenting these commands.
