# Task 1 — Statute Prediction

[Shared installation and setup](../README.md)

Given legal facts, predict relevant IPC sections and generate evidence-grounded explanations. The knowledge base also contains BNS provisions and IPC–BNS mappings. Dense FAISS retrieval (BAAI/bge-small-en-v1.5) and BM25 are combined, followed by a cross-encoder reranker, multi-label threshold selection and an optional LLM reasoning stage.

All commands run from this folder. The original command log is [commands.txt](commands.txt).

## 1. Dataset preparation and knowledge base

Run `knowledge_base_creation.ipynb` with `task1.jsonl` as input. It produces `output_ipc_split/train_80.jsonl` and `output_ipc_split/validation_20.jsonl`, using seed 42. Keep official test cases outside the training-case index. Scrapers support saved HTML and, for IPC/BNS, local PDF sources; see `--help` if online retrieval fails.

```bash
python scrape_ipc_multisource_singlefile.py
python scrape_bns_multisource_singlefile.py
python scrape_truelawyer_bns_ipc_mapping_fixed.py
python make_legal_kb_compatible.py --train_jsonl output_ipc_split/train_80.jsonl --vector_dir vector_store
python data/processed/search_legal_kb.py
python hybrid_legal_search.py --vector_dir vector_store --index_name combined --query "The accused deceived the complainant and dishonestly induced him to transfer money" --top_k 10
```

## 2. Train the IPC reranker and calibrate thresholds

The pair builder creates an internal validation subset and hard/random negatives. The default cross-encoder is `cross-encoder/ms-marco-MiniLM-L-6-v2`. Use one model directory consistently; the old log mixed `ipc_cross_encoder` and `ipc_cross_encoder_v1`. The calibration command below is derived from the actual script CLI and generated scored-pair path.

```bash
python ipc_reranker_pipeline_strong_candidates.py build_pairs --train_jsonl output_ipc_split/train_80.jsonl --vector_dir vector_store --out_dir data/reranker_data
python ipc_reranker_pipeline_strong_candidates.py train --pairs_dir data/reranker_data --model_out models/ipc_cross_encoder_v1 --epochs 2 --batch_size 8
python ipc_threshold_predict.py tune --scored_pairs models/ipc_cross_encoder_v1/eval/validation_scored_pairs.jsonl --out_config models/ipc_cross_encoder_v1/threshold_config.json --out_report models/ipc_cross_encoder_v1/eval/threshold_report.json
python ipc_reranker_pipeline_strong_candidates.py predict --vector_dir vector_store --model_path models/ipc_cross_encoder_v1 --fact "The accused deceived the complainant and induced delivery of money." --top_k 10
python ipc_threshold_predict.py predict_jsonl --input_jsonl output_ipc_split/validation_20.jsonl --output_jsonl predictions/ipc_predictions.jsonl --vector_dir vector_store --model_path models/ipc_cross_encoder_v1  --threshold_config models/ipc_cross_encoder_v1/threshold_config.json
python ipc_threshold_predict.py evaluate --pred_jsonl predictions/ipc_predictions.jsonl --out_report predictions/ipc_eval_report.json
```

## 3. Full pipeline inference

Use the stock Ollama model after the shared setup. The alternative Unsloth command requires the trained adapter from the next section.

```bash
python legal_ai_full_pipeline.py --fact "The accused deceived the complainant and dishonestly induced him to transfer money." --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --slm_mode ollama --ollama_model qwen3.5:4b
python legal_ai_full_pipeline_unsloth.py --fact "The accused deceived the complainant and dishonestly induced him to transfer money." --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --slm_mode unsloth --slm_model models/legal_slm_qwen3_4b_lora
```

## 4. Optional earlier QLoRA experiment

The pipeline-context file must be obtained or generated from training-only cases; the supplied history does not specify its creation command. The duplicate `--model_name` in the original command is resolved to its last value (Qwen3-4B).

```bash
python build_slm_sft_dataset.py --train_jsonl output_ipc_split/train_80.jsonl --pipeline_jsonl predictions/train_pipeline_context.jsonl --vector_dir vector_store --out_dir data/slm_sft
python train_slm_unsloth.py --train_jsonl data/slm_sft/train_slm_messages.jsonl --valid_jsonl data/slm_sft/valid_slm_messages.jsonl --output_dir models/legal_slm_qwen3_4b_lora --max_seq_length 4096 --epochs 3 --batch_size 1 --gradient_accumulation_steps 8 --learning_rate 2e-4 --lora_rank 16 --model_name unsloth/Qwen3-4B-unsloth-bnb-4bit
```

## 5. Final Task 1 supervised fine-tuning

Use the standard dataset builder or append `--teacher_jsonl data/reviewed_teacher_reasoning.jsonl` for reviewed training-only teacher reasoning. The recorded final run uses Qwen3-4B, 8192-token sequences, 2 epochs, rank 16, alpha 16, gradient accumulation 8 and learning rate 1e-4.

```bash
python build_sycolex_task1_sft_dataset_final.py --train_jsonl output_ipc_split/train_80.jsonl --valid_jsonl output_ipc_split/validation_20.jsonl --vector_dir vector_store --out_dir data/slm_sft_task1
python train_sycolex_task1_unsloth_final.py --model_name unsloth/Qwen3-4B-unsloth-bnb-4bit --train_jsonl data/slm_sft_task1/train_slm_messages.jsonl --valid_jsonl data/slm_sft_task1/valid_slm_messages.jsonl --output_dir models/sycolex_task1_qwen3_4b_lora --max_seq_length 8192 --epochs 2 --batch_size 1 --eval_batch_size 1 --gradient_accumulation_steps 8 --learning_rate 1e-4 --lora_rank 16 --lora_alpha 16 --logging_steps 5 --eval_steps 50 --save_steps 50 --save_merged_16bit
```

Resume by repeating the full training command with `--resume_from_checkpoint auto` or the explicit checkpoint path. Preserve the training configuration across resume.

### Export and deploy a fine-tuned model

Build llama.cpp at the repository root (master README). The final trainer saves the merged model in a sibling directory with `_merged_16bit` appended. From this task folder on Windows:

```bat
python ..\llama.cpp\convert_hf_to_gguf.py models\sycolex_task1_qwen3_4b_lora_merged_16bit --outfile qwen3-4b-f16.gguf --outtype f16
..\llama.cpp\build\bin\Release\llama-quantize.exe qwen3-4b-f16.gguf qwen3-4b-q8_0.gguf Q8_0
ollama create legal-qwen -f Modelfile
ollama list
```

Check the actual merged folder and executable paths before conversion. The Modelfile should contain:

```text
FROM ./qwen3-4b-q8_0.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
```

This deployment context is 4096, not the 8192 training sequence limit; record any changes as a separate experiment.

```bash
python legal_ai_full_pipeline.py --fact "The accused deceived the complainant and dishonestly induced him to transfer money." --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --slm_mode ollama --ollama_model legal-qwen
```

## 6. Official submission and four ablation modes

These historical submission commands use stock `qwen3.5:4b`, not the fine-tuned model. Output names have been normalized from the misleading `task2_submission` prefix to Task 1. The two scripts below are retained as used in the log.

| Mode | IPC statute retrieval | Training-case retrieval |
|---|---|---|
| Combined | Yes | Yes |
| Case only | No | Yes |
| Statute only | Yes | No |
| Direct LLM | No | No |

```bash
python sycolex_task1_pipeline_submission_3_types.py --input_jsonl task_1_statute_prediction.jsonl --output_jsonl predictions/task1_combined.jsonl --debug_jsonl predictions/task1_combined_debug.jsonl --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --ollama_model qwen3.5:4b
python sycolex_task1_pipeline_submission_3_types.py --input_jsonl task_1_statute_prediction.jsonl --output_jsonl predictions/task1_case_only.jsonl --debug_jsonl predictions/task1_case_only_debug.jsonl --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --ollama_model qwen3.5:4b --disable_ipc_searcher
python sycolex_task1_pipeline_submission_3_types.py --input_jsonl task_1_statute_prediction.jsonl --output_jsonl predictions/task1_statute_only.jsonl --debug_jsonl predictions/task1_statute_only_debug.jsonl --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --ollama_model qwen3.5:4b --disable_case_searcher
python sycolex_task1_pipeline_submission.py --input_jsonl task_1_statute_prediction.jsonl --output_jsonl predictions/task1_direct.jsonl --debug_jsonl predictions/task1_direct_debug.jsonl --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --ollama_model qwen3.5:4b --disable_ipc_searcher --disable_case_searcher
```

The documented reasoning rules retain selected sections and explain the strongest exact consecutive two-to-four-sentence excerpt without inventing unsupported facts or legal ingredients. Historical logs show 57 official cases processed for several modes; this is not a measure of accuracy.

## 7. Evaluation

For labeled local examples in the earlier format:

```bash
python sycolex_task1_pipeline_our_format.py --input_jsonl test.jsonl --output_jsonl predictions/task1_submission.jsonl --debug_jsonl predictions/task1_debug.jsonl --vector_dir vector_store --reranker_model models/ipc_cross_encoder_v1 --threshold_config models/ipc_cross_encoder_v1/threshold_config.json --ollama_model qwen3.5:4b
python evaluate_sycolex_task1.py --gold_jsonl test.jsonl --pred_jsonl predictions/task1_submission.jsonl --output_json metrics/validation_metrics.json
```

For qualitative comparison of four modes, the historical judge experiment uses Gemma 4 26B, three repeats and a five-case pilot. This is not official ground-truth evaluation.

```bash
python judge_four_llm_results.py --cases task_1_statute_prediction.jsonl --result-a predictions/task1_combined.jsonl --result-b predictions/task1_case_only.jsonl --result-c predictions/task1_statute_only.jsonl --result-d predictions/task1_direct.jsonl --judge-model gemma4:26b --provider ollama --think high --repeats 3 --max-cases 5 --output test_four_results.jsonl
```

## 8. Generated assets

`data/`, `output_ipc_split/`, `vector_store/`, `models/`, `predictions/` and `metrics/` are generated or external artifacts, absent from the inspected folder listing. Keep vector metadata, reranker weights and threshold configuration together. `submission_verifier.py` and visualization notebooks are available for additional checks; inspect their usage before running. See [LICENSE](LICENSE).
