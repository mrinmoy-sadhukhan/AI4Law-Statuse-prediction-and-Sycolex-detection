# AI4Law — Statute Prediction and SycoLex Detection

**Team meooo | IPTA 2026 | Mrinmoy Sadhukhan**

This repository contains two independent legal NLP pipelines: IPC statute prediction with evidence-grounded reasoning, and detection of sycophantic behavior in paired LLM responses.

## Repository structure

| Folder | Purpose | Documentation |
|---|---|---|
| `stature predicition/` | Task 1: legal knowledge base, hybrid retrieval, reranking, statute prediction, optional QLoRA and evaluation | [Task 1 README](stature%20predicition/README.md) |
| `Sycolex checking/` | Task 2: annotation preparation, ModernBERT training, validation and official submission | [Task 2 README](Sycolex%20checking/README.md) |

The original folder spellings are preserved so existing paths remain valid.

## 1. Clone and set up the environment

Install Git, Miniconda or an equivalent Python environment manager, and a compatible NVIDIA driver for GPU training. Python 3.11 is the recorded environment. A CUDA-enabled NVIDIA GPU is recommended for training; the sliding-window notes target an RTX 5090 with 32 GB VRAM.

```bash
git clone https://github.com/mrinmoy-sadhukhan/AI4Law-Statuse-prediction-and-Sycolex-detection.git
cd AI4Law-Statuse-prediction-and-Sycolex-detection
conda create -n ai4law python=3.11 -y
conda activate ai4law
python -m pip install --upgrade pip
```

Install GPU-compatible PyTorch using the [official installation selector](https://pytorch.org/get-started/locally/) for your OS and driver. The recorded pip snapshot uses torch 2.11.0+cu130 and transformers 4.56.2. Do not assume these are compatible with every machine.

Install the core libraries (proposed portable starting environment; not a tested lockfile):

```bash
python -m pip install numpy pandas scipy scikit-learn tqdm requests beautifulsoup4 pymupdf rank-bm25 sentence-transformers matplotlib jupyter
python -m pip install transformers==4.56.2 accelerate safetensors sentencepiece
```

Install FAISS via a compatible package for your platform, e.g. `python -m pip install faiss-cpu` if available. CPU FAISS is sufficient for the retrieval code; GPU FAISS is optional. Verify the import before continuing. For optional QLoRA, follow the [Unsloth installation instructions](https://unsloth.ai/docs/get-started/installing-+-updating) for your OS and GPU; use a separate environment if dependencies conflict. Unsloth, bitsandbytes, PEFT, TRL and datasets are needed for that experiment, not for the basic Task 2 classifier.

### Existing environment snapshots and known limitations

- [`requirements.txt`](stature%20predicition/requirements.txt) contains absolute `file:///C:/...` references and CUDA-specific wheels; **do not install it unchanged on another machine**. It also omits explicit BeautifulSoup, PyMuPDF and notebook plotting dependencies used in source files.
- [`conda-lock.txt`](stature%20predicition/conda-lock.txt) is a Windows `win-64` explicit export, not a cross-platform lock. It records a different libtorch version (2.12.0) from the pip snapshot (2.11.0). Use one consistent PyTorch stack; do not blindly combine these snapshots.
- To reproduce on a matching Windows system, the lock can be attempted with `conda create -n ai4law-win --file "stature predicition/conda-lock.txt"`; install the remaining compatible Python libraries separately. Package availability and compatibility are not verified.

### Verify setup

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "import faiss, transformers, sentence_transformers, rank_bm25, pandas, fitz, bs4; print('Imports OK')"
python -m pip check
```

## 2. Local language-model service (Task 1)

Install [Ollama](https://ollama.com/download) and start its service (run `ollama serve` in another terminal only if not already running). The pipeline uses `http://localhost:11434/api/chat`.

```bash
ollama pull qwen3.5:4b
ollama list
ollama run qwen3.5:4b
```

For optional comparative LLM judging, pull `gemma4:26b` separately. Model availability and memory needs depend on the Ollama version and quantization. Task 2 ModernBERT inference does not require Ollama.

## 3. Optional llama.cpp / GGUF setup

Only needed for exporting and serving fine-tuned Task 1 models. Install CMake, the NVIDIA CUDA Toolkit, and (Windows) Visual Studio C++ Build Tools. From the repository root:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON
cmake --build llama.cpp/build --config Release -j
```

Follow the [CUDA build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda) and install the conversion script dependencies documented by llama.cpp (in a separate environment if needed). The Windows multi-config executable normally resides under `llama.cpp/build/bin/Release/`; Linux paths differ. See the Task 1 README for conversion and quantization commands and [Unsloth GGUF documentation](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf).

## 4. Obtain data and run each task

```bash
cd "stature predicition"
```

Follow Task 1 documentation to create training splits, indexes, reranker, threshold configuration and predictions. For Task 2, return to repository root and enter:

```bash
cd "Sycolex checking"
```

Follow Task 2 documentation. The original training annotation directories, generated indexes and model checkpoints are not present in the inspected folder listings. Obtain authorized copies of missing datasets and generate artifacts locally. Do not train, calibrate or select models on official test labels. Hugging Face downloads and statute scraping require network access. Respect dataset and source licensing.

## 5. Reproducibility and citation

The task READMEs distinguish the historical experiment commands, corrected paths and proposed setup. No end-to-end training or inference was rerun for this documentation update. Record model revisions, seeds, package versions, hardware and split identifiers for each run. The Task 1 folder includes a LICENSE; check rights for datasets, pretrained models and other repository content separately.

If using this work, acknowledge **Mrinmoy Sadhukhan, team meooo, AI4Law / SycoLex, IPTA 2026**. A formal paper title, DOI and complete bibliographic citation should be added when confirmed.

Research software only; outputs are not legal advice.
