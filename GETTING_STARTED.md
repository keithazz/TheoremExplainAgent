# Getting Started — TheoremExplainAgent with Local (LM Studio) and OpenRouter Models

This guide sets up the forked TheoremExplainAgent (TEA) pipeline on a Windows machine using WSL2 for the Python/Manim toolchain, LM Studio (running on Windows, using the GPU) for local models, and OpenRouter as a single-key gateway to frontier models.

## 0. Architecture at a glance

```
┌─ Windows ────────────────────────────┐   ┌─ WSL2 (Ubuntu) ─────────────────────┐
│  LM Studio                           │   │  TEA repo (python 3.12)             │
│  - serves OpenAI-compatible API      │◄──┤  generate_video.py / evaluate.py    │
│    on http://<host>:1234/v1          │   │  Manim + LaTeX + ffmpeg + Kokoro    │
│  - GPU inference (RTX 5090)          │   │  RAG: ChromaDB (optional)           │
└──────────────────────────────────────┘   └──────────────┬──────────────────────┘
                                                          │ HTTPS
                                            OpenRouter / OpenAI / Gemini APIs
```

Model routing is handled by LiteLLM. Model names carry a provider prefix:

| Prefix | Example | Credentials |
|---|---|---|
| `lm_studio/` | `lm_studio/qwen2.5-coder-32b-instruct` | `LM_STUDIO_API_BASE`, `LM_STUDIO_API_KEY` |
| `openrouter/` | `openrouter/openai/o3-mini` | `OPENROUTER_API_KEY` |
| (upstream) | `gpt-4o`, `gemini/gemini-2.0-flash-001`, ... | as per the original repo |

## 1. WSL2 environment

Run everything below inside your WSL2 Ubuntu distro. **Clone into the native Linux filesystem** (e.g. `~/repos/`), not `/mnt/c/...` — NTFS breaks `chmod` semantics and slows Manim renders dramatically.

```bash
sudo apt update
sudo apt install -y build-essential pkg-config python3-dev \
    libcairo2-dev libpango1.0-dev libsdl-pango-dev \
    ffmpeg portaudio19-dev \
    texlive texlive-latex-extra texlive-fonts-extra texlive-science \
    sox git wget unzip
```

LaTeX is required by Manim for `MathTex`/`Tex` rendering; missing packages are the most common cause of "LaTeX rendering errors" in the pipeline.

## 2. Repo + Python environment

```bash
cd ~/repos
git clone https://github.com/<your-org>/TheoremExplainAgent.git   # your fork
cd TheoremExplainAgent
git apply local-model-support.patch    # if applying the patch to a fresh upstream clone

# Environment managed with uv (https://docs.astral.sh/uv/) — python 3.12
# Install uv first if you don't have it: curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12.8              # creates .venv/ pinned to python 3.12.8
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt    # pytest, for the unit tests
```

`uv` will download a managed CPython 3.12.8 if that version isn't already on your system, so you don't need a separate Python install. Once `.venv` is active, run the `python`/`pytest` commands below as usual.

Note: unlike conda, a bare `uv venv` does **not** include `setuptools`, so `import manim` would fail with `ModuleNotFoundError: No module named 'pkg_resources'` (via `manim_voiceover`). `requirements.txt` therefore pins `setuptools<81` explicitly (setuptools 81 dropped the bundled `pkg_resources` module) — `uv pip install -r requirements.txt` takes care of it.

Note: `requirements.txt` pins `kokoro-onnx[gpu]`. Inside WSL this pulls `onnxruntime-gpu`; if you don't have CUDA set up inside WSL, install the CPU variant instead (`pip install kokoro-onnx`) — TTS is cheap on CPU.

### Kokoro TTS model files

```bash
mkdir -p models
wget -P models https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx
wget -P models https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin
```

### Verify the install

```ba
python -m pytest tests/ -q        # should be all green, no network needed
python -c "import manim; print(manim.__version__)"   # expect 0.18.x
```

## 3. LM Studio (Windows side)

1. In LM Studio, load your model (e.g. a Qwen coder variant). For **planner/coder** roles pick a strong instruction-following coder model; for **image evaluation** you need a vision model with its mmproj loaded.
2. Start the server: Developer tab → Start Server (default port `1234`). Enable "Serve on Local Network" so WSL can reach it.
3. Note the **model identifier** exactly as LM Studio shows it (e.g. `qwen2.5-coder-32b-instruct`). That string goes after the `lm_studio/` prefix.

### Reaching LM Studio from WSL2

- **Windows 11 with mirrored networking** (`networkingMode=mirrored` in `.wslconfig`): `http://localhost:1234/v1` works directly.
- **Default NAT networking**: `localhost` inside WSL is *not* Windows. Use the Windows host address:
  ```bash
  # Usually works:
  export WIN_HOST=$(ip route show default | awk '{print $3}')
  curl http://$WIN_HOST:1234/v1/models
  ```
  Put that IP in `LM_STUDIO_API_BASE`. If Windows Firewall blocks it, allow inbound TCP 1234 for LM Studio.

## 4. Configure `.env`

```bash
cp .env.template .env
```

Minimal local + OpenRouter setup:

```dotenv
# LM Studio (adjust host per section 3)
LM_STUDIO_API_BASE="http://localhost:1234/v1"
LM_STUDIO_API_KEY="lm-studio"

# OpenRouter
OPENROUTER_API_KEY="sk-or-..."

# Gemini — still required if you run video evaluation (Visual Consistency metric)
GEMINI_API_KEY="..."

# TTS
KOKORO_MODEL_PATH="models/kokoro-v0_19.onnx"
KOKORO_VOICES_PATH="models/voices.bin"
KOKORO_DEFAULT_VOICE="af"
KOKORO_DEFAULT_SPEED="1.0"
KOKORO_DEFAULT_LANG="en-us"

# Recommended for local servers: fail fast instead of retrying 99 times
TEA_LLM_MAX_RETRIES=2
```

## 5. Smoke tests

**Fully local generation** (planner + coder on LM Studio):

```bash
python generate_video.py \
    --model "lm_studio/qwen/qwen3.6-27b" \
    --helper_model "lm_studio/qwen/qwen3.6-27b" \
    --topic "Bubble Sort" \
    --context "a simple sorting algorithm that repeatedly swaps adjacent elements"
```

**Mixed via OpenRouter** (paper-strength planner, local coder):

```bash
python generate_video.py \
    --model "openrouter/openai/o3-mini" \
    --helper_model "lm_studio/qwen2.5-coder-32b-instruct" \
    --topic "Hamming Distance" \
    --context "number of positions at which two strings differ"
```

Output lands in `output/<topic_slug>/`; the combined video is `<topic_slug>_combined.mp4`. Use `--only_plan`, `--only_render`, `--only_combine`, and `--check_status` to run stages independently.

## 6. RAG (optional)

Download the Manim docs bundle linked in the upstream README (Google Drive), unzip to `data/rag/manim_docs`, then add `--use_rag --chroma_db_path data/rag/chroma_db --manim_docs_path data/rag/manim_docs --embedding_model <model>`.

Embedding options:
- `azure/text-embedding-3-large` — repo default (needs Azure creds)
- `vertex_ai/text-embedding-005` — paper configuration (needs GCP creds; or set `TEA_PAPER_EMBEDDINGS=1`)
- `lm_studio/<embedding-model-id>` — fully local, e.g. `lm_studio/text-embedding-nomic-embed-text-v1.5` (load the embedding model in LM Studio first)

The vector DB is built on first RAG run. **It is tied to the embedding model** — if you switch embedding models, delete `data/rag/chroma_db` and rebuild, and don't compare RAG results across different embedding models.

## 7. Evaluation

```bash
python evaluate.py \
    --model_text "lm_studio/qwen2.5-vl-7b" \
    --model_image "lm_studio/qwen2.5-vl-7b" \
    --model_video "gemini/gemini-2.0-flash-001" \
    --eval_type all \
    --file_path output/bubble_sort \
    --output_folder eval_out
```

Constraints to know:
- `--model_video` **must** be a `gemini/...` model: the Visual Consistency metric sends raw video files, which OpenAI-compatible APIs (LM Studio, OpenRouter) can't ingest.
- `--model_image` needs a vision-capable model (in LM Studio: a VLM with mmproj).
- For **scoring runs you intend to compare against the paper**, do not use local eval models — see `REPLICATION_NOTES.md`.

## 8. Running the unit tests

```bash
python -m pytest tests/ -q
```

The tests are hermetic (LLM calls are mocked; no API keys, no network, no GPU needed). They cover the new provider routing plus the pre-existing plumbing (code/JSON extraction, score conversion, geometric-mean scoring, prompt assembly).

## 9. Common failure modes

| Symptom | Cause / fix |
|---|---|
| `Connection refused` on lm_studio/ model | Wrong host from WSL (see §3), server not started, or firewall. `curl $LM_STUDIO_API_BASE/models` to confirm. |
| Model replies but pipeline loops on "fix code" | Local model too weak for the code-gen prompt format; try a larger coder model or route the coder role via OpenRouter. |
| LaTeX errors during render | Missing texlive packages (see §1). |
| Video evaluation errors with lm_studio/openrouter model | Expected — video eval is Gemini-only; the CLI validator now rejects these up front. |
| RAG retrieval returns nothing after switching embedding models | Stale Chroma DB built with a different embedding model; delete `data/rag/chroma_db`. |
| Requests hang for a long time on transient errors | `TEA_LLM_MAX_RETRIES` defaults to 99 (upstream behavior); set it to 2–3 for local servers. |
