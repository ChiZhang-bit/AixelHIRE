# AixelHIRE: Hierarchy-Aware Indexing, Retrieval, and Efficient Reasoning for Data Lake Question Answering

Official implementation of **AixelHIRE**, a data lake question answering framework that combines hierarchy-aware indexing, coarse-to-fine retrieval, retrieval verification and correction, and optimized operator-based reasoning.

## Overview

AixelHIRE separates one-time data lake preparation from per-question inference:

```text
Offline: data lake -> item/block/chunk hierarchy -> schema-content vectors
                   -> three-layer NSW index -> reranker training

Online:  question -> coarse-to-fine retrieval -> verification and correction
                  -> operator routing and optimization -> final answer
```

The offline stage organizes heterogeneous data into a unified hierarchy, represents each level with complementary schema and content embeddings, and constructs a graph index with structural connections across layers. After index construction, AixelHIRE generates positive, hard-negative, and random-negative examples and optionally fine-tunes the retrieval reranker.

The online stage retrieves candidate data items from coarse to fine, verifies the candidates with the reranker, expands the search when verification fails, and executes a question-specific operator plan. Independent operators are batched and compatible operator chains are fused to reduce redundant LLM calls.

## Benchmark Datasets

We evaluate AixelHIRE on three heterogeneous data lake QA benchmarks. Following the paper setup, all data items are separated from their associated questions and placed in one global data pool, so every question must first retrieve its supporting item before answer generation.

| Dataset | Data items | QA items | Description |
| --- | ---: | ---: | --- |
| HybridQA | 15,314 | 66,148 | Multi-hop QA over Wikipedia tables and their linked texts. Some tables are represented as semi-structured JSON. |
| HiTab | 2,718 | 3,266 | QA over hierarchical tables, multiple related tables, and contextual descriptive text. Hierarchical tables are stored in JSON format. |
| FeTaQA+ | 10,260 | 17,539 | An extended version of FeTaQA for free-form table QA, augmented with textual descriptions collected from the provided URLs. Non-relational Wikipedia tables are stored as JSON. |

The repository uses `FeTaQA` as the command-line dataset name for the FeTaQA+ data lake constructed for the paper.

## Data

Datasets are expected under the following local layout. They are not included in the GitHub repository.

```text
dataset/
├── HybridQA/
│   ├── data_lake/
│   └── {train,test}.json
├── HiTab/
│   ├── data_lake/
│   └── 1213_QA_{train,dev,test}.json
└── FeTaQA/
    ├── data_lake/
    └── {train,dev,test}_qa.jsonl
```

HybridQA also supports dataset/HybridQA/qa_data/{train,test}.json. If both layouts exist, the loader prefers the files in qa_data/.

### QA example

A HybridQA annotation contains the question, answer, and both document- and table-level identifiers:

```json
{
  "question_id": "9ea07e5438d40bcf",
  "question": "Which father is referenced by the last name possessed by 161,379 in 2012?",
  "table_id": "Scandinavian_family_name_etymology_0",
  "answer-text": "Anders",
  "document_uid": "3e310a51-a459-4f36-87a4-006e2bcf0118"
}
```

### Data lake item example

A HybridQA data lake item combines source metadata, table content, linked text, and semi-structured hyperlinks:

```json
{
  "uid": "<document_uid>",
  "title": "<page_title>",
  "section_title": "<section_title>",
  "section_text": "<section_text>",
  "header": [["<column_1>", "<column_2>"]],
  "table": [["<cell_1>", "<cell_2>"]],
  "text": ["<linked_passage>"],
  "hyperlink": {"<cell>": "<linked_page>"}
}
```

## Released Models and Large Artifacts

Large model and embedding files are not tracked by GitHub.

The precomputed data lake embeddings and fine-tuned reranker are available from [the AixelHIRE artifact folder on MEGA](https://mega.nz/folder/G442SZLI#1o33ks9iq3Q90l66ftlQMg).

| Resource | Download | Expected use |
| --- | --- | --- |
| Original reranker checkpoint | [BAAI/bge-reranker-v2-m3 on Hugging Face](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Place under `models/reranker_models/bge-reranker-v2-m3/` when using a local checkpoint for offline fine-tuning. |
| AixelHIRE fine-tuned reranker | [AixelHIRE artifacts on MEGA](https://mega.nz/folder/G442SZLI#1o33ks9iq3Q90l66ftlQMg) | Place under `models/reranker_models/fine-tuned-reranker/` and select it with `--reranker-model`. |
| Precomputed data lake embeddings | [AixelHIRE artifacts on MEGA](https://mega.nz/folder/G442SZLI#1o33ks9iq3Q90l66ftlQMg) | `text-embedding-3-large` embeddings for the HybridQA, HiTab, and FeTaQA+ data lakes. |

No model weights are committed to this repository. AixelHIRE expects generated or downloaded indexes and vectors under `artifacts/<dataset>/`; a fine-tuned reranker can be selected with `--reranker-model <path>` during online inference.

## Baseline Implementations

The experiments use the following public implementations to reproduce the baselines. Default repository settings are retained unless an adaptation is explicitly described in the paper.

| Category | Baseline | Reproduction code |
| --- | --- | --- |
| KG-index based | GraphRAG | [GraphRAG](https://github.com/microsoft/graphrag) |
| KG-index based | KET-RAG | [KET-RAG](https://github.com/waetr/KET-RAG) |
| KG-index based | T-RAG | [T-RAG](https://github.com/jiaruzouu/T-RAG) |
| KG-index based | Aurum | [Aurum](https://github.com/mitdbg/aurum-datadiscovery) |
| Hybrid-index based | LOTUS | [LOTUS](https://github.com/lotus-data/lotus) |
| Hybrid-index based | CMDL | [CMDL](https://github.com/qcri/CMDL) |
| Hybrid-index based | PNEUMA | [pneuma](https://github.com/TheDataStation/pneuma) |
| Hybrid-index based | Solo | [Solo](https://github.com/TheDataStation/solo) |

For discovery-only baselines (Aurum, CMDL, PNEUMA, and Solo), their retrieved results are passed to AixelHIRE's reasoning module to provide a unified end-to-end QA setting.

## Project Structure

```text
.
|-- configs/             # Paper hyperparameters and experiment configuration
|-- evaluation/          # Retrieval, answer-quality, token, and latency metrics
|-- hnswlib-hire/        # AixelHIRE's hierarchy-aware hnswlib 0.9.0 extension
|-- indexing/            # Three-layer hierarchy-aware HNSW index
|-- models/              # Local LLM and reranker checkpoints
|-- open_source_LLM/     # Local open-source LLM inference servers
|-- prompt_template/     # Schema extraction and reasoning operator prompts
|-- retrieval/           # Coarse-to-fine retrieval and reranker verification
|-- scripts/             # Offline, online, and evaluation launch scripts
|-- training/            # Reranker example construction and fine-tuning
`-- utils/               # LLM and embedding API clients
```

Local `dataset/`, `artifacts/`, model weights under `models/`, and `results/` contain large or generated files and are excluded from version control.

## Running the Code

### Environment setup

Python 3.10+ and CUDA are recommended. The paper experiments use four NVIDIA
RTX A5000 GPUs. AixelHIRE does **not** use the unmodified PyPI hnswlib wheel:
`hnswlib-hire/` adds the multi-entry search required by Section 4.2.2.

Create the environment and install the regular Python dependencies first:

```bash
conda create -n aixelhire python=3.10 -y
conda activate aixelhire
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The local extension needs NumPy, pybind11, setuptools, and a C++14 compiler.
Its Python build dependencies are declared in `hnswlib-hire/pyproject.toml`.
Install it after the regular dependencies:

```bash
python -m pip install ./hnswlib-hire \
  --no-build-isolation --force-reinstall --no-deps
```

Do not subsequently run `pip install hnswlib`: the official wheel lacks
`knn_query_from_entry_points` and would replace the AixelHIRE extension.

| Platform | Required compiler/toolchain | Typical preparation |
| --- | --- | --- |
| Linux | GCC/G++ with C++14 and OpenMP | `sudo apt-get install build-essential` |
| macOS | Xcode Command Line Tools | `xcode-select --install` |
| Windows | MSVC Build Tools with “Desktop development with C++” and a Windows SDK | Run installation from an x64 Developer PowerShell/Command Prompt |

On Windows, a repository path containing non-ASCII characters can prevent some
setuptools/MSVC combinations from compiling relative C++ paths. If the direct
command fails without a compiler diagnostic, build from an ASCII temporary
directory:

```powershell
$hnswBuild = Join-Path $env:TEMP ("hnswlib-hire-" + [guid]::NewGuid())
Copy-Item .\hnswlib-hire $hnswBuild -Recurse
python -m pip install $hnswBuild --no-build-isolation --force-reinstall --no-deps
Remove-Item $hnswBuild -Recurse -Force
```

Verify both the package version and the AixelHIRE-only API:

```bash
python -c "from importlib.metadata import version; import hnswlib; p=hnswlib.Index(space='ip', dim=2); print(version('hnswlib'), hasattr(p, 'knn_query_from_entry_points'))"
```

The expected result is `0.9.0+hire True`.

All paper hyperparameters are collected in [`configs/hire.json`](configs/hire.json). Command-line arguments override the corresponding configuration values.

### Proprietary LLM and embedding API

Configure an OpenAI-compatible endpoint before using proprietary LLMs or `text-embedding-3-large`:

```bash
export OPENAI_API_KEY="<your_api_key>"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

### Open-source LLM server

The paper evaluates two open-source backbones. Their command keys, local paths, and default ports are:

| Paper model | Command key | Local model directory | Default port |
| --- | --- | --- | ---: |
| Llama-4-Scout | `llama-scout` | `models/llama-scout/` | 6666 |
| Qwen-3.5-Plus | `qwen-plus` | `models/qwen-plus/` | 6671 |

Create the model directory and copy a locally obtained checkpoint into the corresponding directory before launching a server; the launcher does not download model weights.

```text
models/
|-- llama-scout/         # Llama-4-Scout checkpoint
|-- qwen-plus/           # Qwen-3.5-Plus checkpoint
`-- reranker_models/     # Original and fine-tuned reranker checkpoints
```

Install the server-specific dependencies required by the selected model, then launch the service:

```bash
pip install flask accelerate outlines flash-attn --no-build-isolation
python -m open_source_LLM.launch_llm_server --model llama-scout
python -m open_source_LLM.launch_llm_server --model qwen-plus
```

Use `--model-path` or `--port` to override a registered default. The server exposes `POST /generate` on the selected port. For schema-constrained generation, launch `open_source_LLM.launch_llm_json_server` with the same model key.

To use a running local backbone for AixelHIRE's reasoning stage, select the local backend. `--heuristic-schema` avoids a separate proprietary schema-model request during the online stage:

```bash
python main.py online \
  --dataset HybridQA \
  --task qa \
  --llm-backend local \
  --llm-model qwen-plus \
  --heuristic-schema \
  --output results/HybridQA/qwen-plus.jsonl
```

### Offline stage

Build the hierarchy, embeddings, graph index, reranker training data, and fine-tuned reranker:

```bash
python main.py offline --dataset HybridQA --reranker-stage train
python main.py offline --dataset HiTab --reranker-stage train
python main.py offline --dataset FeTaQA --reranker-stage train
```

Download the base checkpoint from Hugging Face and place it under `models/reranker_models/bge-reranker-v2-m3/`. The local path is the default in `configs/hire.json`:

```bash
python main.py offline \
  --dataset HybridQA \
  --reranker-base-model models/reranker_models/bge-reranker-v2-m3 \
  --reranker-stage train
```

Generate reranker examples without starting fine-tuning:

```bash
python main.py offline --dataset HybridQA --reranker-stage prepare
```

Build only the hierarchy, vectors, and index:

```bash
python main.py offline --dataset HybridQA --reranker-stage skip
```

Offline artifacts are written to:

```text
artifacts/<dataset>/
|-- hierarchy.json
|-- dual_vectors.npz
|-- hierarchy_index.pkl          # Hierarchy mappings and native-index metadata
|-- hierarchy_index.item.hnsw    # Native hnswlib Data Item index
|-- hierarchy_index.block.hnsw   # Native hnswlib Data Block index
|-- hierarchy_index.chunk.hnsw   # Native hnswlib Data Chunk index
|-- manifest.json
`-- reranker/
    |-- train.jsonl
    `-- model/
```

The three `.hnsw` files are written by hnswlib's C++ `save_index()` method.
Keep them beside `hierarchy_index.pkl`; online loading validates each file's
presence, byte size, and node count before retrieval. Older monolithic
`hierarchy_index.pkl` artifacts remain loadable and are upgraded in memory.

The corresponding launcher is `scripts/run_offline.sh`.

### Online stage

Run end-to-end retrieval and answer generation over the default test split:

```bash
python main.py online \
  --dataset HybridQA \
  --task qa \
  --output results/HybridQA/qa.jsonl
```

Use the released fine-tuned reranker without retraining:

```bash
python main.py online \
  --dataset HybridQA \
  --task qa \
  --reranker-model models/reranker_models/fine-tuned-reranker \
  --output results/HybridQA/qa.jsonl
```

Run retrieval only:

```bash
python main.py online \
  --dataset HybridQA \
  --task retrieval \
  --output results/HybridQA/retrieval.jsonl
```

Use `--qa-file` for a custom QA split, `--max-questions` for a partial run, and `--include-content` to save complete retrieved evidence. Outputs contain the question ID, retrieved item IDs and aliases, chunk IDs, retrieval distances, reranker scores, answer, optimized operator plan, token usage, and latency as applicable. The corresponding launcher is `scripts/run_online.sh`.

### Evaluation

HybridQA and HiTab use Hit@3/Hit@5 and Exact Match. FeTaQA+ uses UID-based Hit@3/Hit@5, ROUGE-1, ROUGE-2, ROUGE-L, and BERTScore-F1. Offline efficiency is averaged per data item; online token usage and latency are averaged per question.

```bash
python main.py evaluate \
  --dataset HybridQA \
  --predictions results/HybridQA/qa.jsonl \
  --offline-manifest artifacts/HybridQA/manifest.json
```

```bash
python main.py evaluate \
  --dataset FeTaQA \
  --predictions results/FeTaQA/qa.jsonl \
  --offline-manifest artifacts/FeTaQA/manifest.json
```

Metrics are saved to `results/<dataset>/metrics.json`. Use `--skip-bertscore` for retrieval-only FeTaQA outputs. The corresponding launcher is `scripts/run_evaluation.sh`.

### Dry run and command reference

These commands use deterministic embeddings, skip automatic reranker loading, and write to separate smoke-test directories. They make no API calls.

```bash
python main.py offline --dataset HybridQA --max-items 1 --reranker-stage skip --dry-run --artifact-dir artifacts/smoke/HybridQA
python main.py online --dataset HybridQA --task retrieval --max-questions 1 --dry-run --artifact-dir artifacts/smoke/HybridQA --output results/smoke/HybridQA.jsonl
```

Display all available options with:

```bash
python main.py offline --help
python main.py online --help
python main.py evaluate --help
```
