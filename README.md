# FaultAI — AI Equipment Fault Detection & Diagnosis

YOLO vision detection + local RAG knowledge retrieval + LLM-powered diagnosis for
industrial equipment fault inspection. Built with [Streamlit](https://streamlit.io),
[Ultralytics YOLO](https://docs.ultralytics.com), and a pluggable LLM backend that
supports both **local offline models** and **cloud DeepSeek**.

## Features

- **YOLO vision detection** — auto-detects equipment faults (broken insulator,
  flashover damage, bird nest, railpole anomaly, ...) from field inspection photos.
- **RAG knowledge retrieval** — cosine-similarity retrieval over a local expert
  knowledge base (`data/knowledge/default.json`).
- **LLM diagnosis** — generates structured diagnostic reports (root cause,
  maintenance recommendation, risk level) from the retrieved context.
- **Multiple backends** — local Ollama (DeepSeek-R1), local transformers
  (Qwen2.5-7B, DeepSeek-V3), and cloud DeepSeek (OpenAI-compatible API).
- **Fully offline option** — the local R1 pipeline runs completely offline and
  private on an RTX A6000 (48G).

## Architecture

```
             ┌──────────────────────────────────────────────┐
             │  Streamlit app (apps/*.py)                   │
             │  UI, session state, workflow orchestration   │
             └──────────────────────┬───────────────────────┘
                                    │
        ┌───────────────┬───────────┴───────────┬───────────────┐
        ▼               ▼                       ▼               ▼
  ┌────────────┐  ┌────────────┐         ┌────────────┐  ┌─────────────┐
  │ YOLO       │  │ RAGEngine  │         │ LLMModel   │  │ utils       │
  │ Detector   │  │ (embedding │         │ (Ollama /  │  │ draw_bbox,  │
  │ (visual)   │  │  + cosine) │         │  Cloud /   │  │ prompts,    │
  │            │  │            │         │  local HF) │  │ fault rules │
  └────────────┘  └────────────┘         └────────────┘  └─────────────┘
        │                │                      │
   weights/*.pt    data/knowledge/         DEEPSEEK_API_KEY (cloud only)
```

## Project structure

```
.
├── apps/                       # Streamlit entry points
│   ├── app_r1_local.py         #   DeepSeek-R1 via local Ollama (offline, multi-model)
│   ├── app_v4_cloud.py         #   DeepSeek-V4-Flash via cloud API
│   └── archive/                #   Superseded variants (Qwen / DeepSeek-V3 local)
├── src/faultai/                # Shared core package
│   ├── device.py               #   CUDA / CPU device detection
│   ├── embedding.py            #   Sentence embedding model
│   ├── rag.py                  #   RAG engine (local knowledge retrieval)
│   ├── llm.py                  #   LLM backends (Ollama, cloud, transformers)
│   ├── detector.py             #   YOLO detectors (single & multi-model)
│   └── utils.py                #   Drawing, translation, prompts, fault rules
├── data/
│   ├── knowledge/default.json  # Local expert knowledge base
│   └── images/                 # Images for the image-library UI (gitignored)
├── weights/                    # YOLO model weights (gitignored, add your own)
├── tests/                      # Pytest unit tests
├── .env.example                # Copy to .env and set DEEPSEEK_API_KEY
├── pyproject.toml
├── requirements.txt
└── Makefile
```

## Installation

Requires Python >= 3.10 and PyTorch with a compatible CUDA build (optional but
recommended for the local backends).

```bash
# 1. (Recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. install the package (editable, needed for `import faultai`)
pip install -e .
```

## Usage

Every app is a Streamlit entry point. Run them from the project root:

```bash
streamlit run apps/app_r1_local.py      # local DeepSeek-R1 via Ollama (offline)
streamlit run apps/app_v4_cloud.py      # cloud DeepSeek-V4-Flash
```

Older iterations (Qwen2.5-7B local, DeepSeek-V3 local) are kept for reference
under `apps/archive/` and can still be run directly, e.g.
`streamlit run apps/archive/app_v2.py`.

Or use the `Makefile`:

```bash
make install       # pip install -r requirements.txt
make run-local     # streamlit run apps/app_r1_local.py
make run-cloud     # streamlit run apps/app_v4_cloud.py
make test          # run the unit tests
```

### Model weights

YOLO weights (`.pt` files) are gitignored because of their size. Place your
trained weights in `weights/` and reference them from each app via
`WEIGHTS_PATH`. The local R1 app (`app_r1_local.py`) automatically loads **every**
`.pt` file it finds in `weights/`.

### Ollama (local DeepSeek-R1)

```bash
ollama pull deepseek-r1:7b
ollama run deepseek-r1:7b
```

### Cloud DeepSeek

Set your API key:

```bash
cp .env.example .env        # then edit .env with your key
export DEEPSEEK_API_KEY=sk-...   # or load it with `set -a && source .env && set +a`
```

## Tests

```bash
make test        # or: pytest
```

## Contributing

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/my-feature`).
3. Commit your changes (`git commit -am 'Add some feature'`).
4. Push to the branch (`git push origin feature/my-feature`).
5. Open a pull request.

## License

[MIT](LICENSE)
