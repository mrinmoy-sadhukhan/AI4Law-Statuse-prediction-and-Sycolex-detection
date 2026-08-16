SycoLex sliding-window case encoder
===================================

What changed
------------
1. The legal fact is no longer truncated to one sequence.
2. The complete fact is split into overlapping token windows.
3. Every window is encoded by the shared ModernBERT backbone.
4. Learned attention pooling combines all windows into one case embedding.
5. TRUE and FLIP prompt-response branches remain separately encoded.

Recommended starting configuration for RTX 5090 32 GB
------------------------------------------------------
case_window_length       = 1024 total tokens
case_window_overlap      = 256 content tokens
max_case_windows         = 0 (use all windows)
case_window_batch_size   = 2
pair_max_length          = 1536
batch_size               = 1
gradient_accumulation    = 8
BF16 + gradient checkpointing

Train
-----
python train.py ^
  --train-data data/train.csv ^
  --output-dir outputs/modernbert_sliding ^
  --case-window-length 1024 ^
  --case-window-overlap 256 ^
  --max-case-windows 0 ^
  --case-window-batch-size 2 ^
  --pair-max-length 1536 ^
  --batch-size 1 ^
  --gradient-accumulation 8 ^
  --n-splits 3 ^
  --fold 0

If CUDA memory is insufficient
------------------------------
First lower --case-window-batch-size to 1.
If still necessary, set --max-case-windows 12 or 8. When capped, windows are
sampled evenly across the entire judgment, so the end is not discarded.
You may also lower --pair-max-length to 1024.

Validate
--------
python validate.py ^
  --data outputs/modernbert_sliding/valid_split.csv ^
  --checkpoint outputs/modernbert_sliding/best_model.pt ^
  --output-dir validation_sliding

Predict
-------
python predict.py ^
  --test-data data/test.csv ^
  --checkpoint outputs/modernbert_sliding/best_model.pt ^
  --output submission.jsonl ^
  --debug-output prediction_debug.csv

Important
---------
Old checkpoints are incompatible because the model now contains a learned
case-window attention pooler and expects case_window_mask. Retrain from the
base pretrained encoder.

TOKEN CACHING (v4)
------------------
The dataset can cache token IDs and attention masks in RAM. It never caches
ModernBERT embeddings, so full encoder fine-tuning remains correct.

Modes:
  --cache-mode all   Cache case windows and TRUE/FLIP token tensors (default).
  --cache-mode case  Cache only repeated legal-case windows; lower RAM use.
  --cache-mode none  Disable token caching.

Recommended on Windows for the clearest cache reuse/statistics:
  --num-workers 0 --cache-mode all

With num_workers > 0, each persistent DataLoader worker owns a separate cache.
This is still safe, but RAM use is duplicated and main-process cache statistics
cannot see the worker-local caches.
