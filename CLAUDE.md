# CLAUDE.md — TheoremExplainAgent (local-models fork)

Guidance for Claude Code working in this repository.

## What this repo is

TheoremExplainAgent (TEA) generates long-form theorem-explanation videos: a **planner agent** produces scene outlines → storyboards → technical implementation → animation/narration plans; a **coding agent** turns each scene plan into a Manim Community Edition (0.18.1) Python script with Kokoro TTS voiceover; scripts are rendered and concatenated into one video. A separate **evaluation suite** scores videos on 5 dimensions (Accuracy & Depth, Visual Relevance, Logical Flow, Element Layout, Visual Consistency; overall = geometric mean).

This fork adds **LM Studio** (local, `lm_studio/<model-id>`) and **OpenRouter** (`openrouter/<vendor>/<model>`) support on top of the upstream providers, plus replication feature flags. See `REPLICATION_NOTES.md` and `GETTING_STARTED.md`.

## Commands

```bash
# Unit tests (hermetic — no network, no API keys, LLMs mocked)
python -m pytest tests/ -q

# Generate one topic
python generate_video.py --model "lm_studio/<id>" --topic "Bubble Sort" --context "..."

# Generate a benchmark file (20 theorems)
python generate_video.py --model "openrouter/openai/o3-mini" --theorems_path data/thb_easy/math.json --output_dir output/run1

# Stage control: --only_plan | --only_render | --only_combine | --check_status | --peek

# Evaluate
python evaluate.py --eval_type all --file_path output/run1/<topic> --output_folder eval_out
```

There is no linter/formatter configured upstream; match surrounding style. Python 3.12, managed with `uv` (`.venv/`); activate with `source .venv/bin/activate` before running commands.

## Architecture map

| Path | Role |
|---|---|
| `generate_video.py` | Entry point + `VideoGenerator` orchestrator (async; scene/topic concurrency semaphores; N-retry code-fix loop; success marker = `succ_rendered.txt` per scene) |
| `evaluate.py` | Entry point for the 5-metric evaluation (text via SRT transcript, image via sampled key frames, video via chunked Gemini calls) |
| `src/core/video_planner.py` | Planner agent: outline → per-scene plans |
| `src/core/code_generator.py` | Coding agent: Manim code gen, error-fix loop, banned-reasoning filter, optional visual-fix (VLM) path |
| `src/core/video_renderer.py` | Runs Manim, combines scenes |
| `src/rag/vector_store.py`, `src/rag/rag_integration.py` | ChromaDB RAG over Manim docs (k=2, threshold 0.5); embedding fn via LiteLLM |
| `mllm_tools/litellm.py` | **The** LLM gateway (`LiteLLMWrapper`). All provider routing, o-series handling, message formatting lives here |
| `mllm_tools/gemini.py` | Native Gemini wrapper — required for video-file input (evaluation only) |
| `task_generator/` | Prompt templates. `prompts_raw/*.txt` are the source of truth; `prompts_raw/__init__.py` embeds them as `_prompt_*` strings (keep both in sync if editing) |
| `eval_suite/` | Metric implementations + JSON/score parsing utilities |
| `src/utils/model_registry.py` | Model-name validation: exact allow-list (`allowed_models.json`) + `allowed_model_prefixes` (`lm_studio/`, `openrouter/`) |
| `src/config/feature_flags.py` | All env-var flags (`TEA_*`). Read at call time, never cached at import |
| `src/config/config.py` | Paths + embedding default (flag-aware) |
| `data/thb_{easy,medium,hard}/*.json` | TheoremExplainBench: 12 files × 20 theorems |
| `output/<topic>/scene<i>/` | Per-scene artifacts: plans, `code/` versions, logs, `succ_rendered.txt` |

## Model plumbing — read before touching

- **Model names are LiteLLM route strings.** Provider prefix decides credentials and multimodal formatting: `gemini/*` uses bare data-URL image blocks; `gpt*`, `openai/`, `azure/`, `lm_studio/`, `openrouter/` use OpenAI `image_url: {url, detail}` blocks (`_is_openai_compatible` in `mllm_tools/litellm.py`).
- **o-series models** (`o1`, `o3-mini`, incl. `openai/`, `azure/`, `openrouter/openai/` routings) must not receive `temperature`; the wrapper sends `reasoning_effort="medium"` instead (`_is_o_series_model`). Preserve this — it matches the paper's "o3-mini (medium)".
- **Adding a hosted model**: append to `allowed_models` in `src/utils/allowed_models.json`. Adding a provider prefix: append to `allowed_model_prefixes` *and* make sure `_is_openai_compatible` / message formatting handles it.
- **Video evaluation is Gemini-only** (`validate_video_eval_model`): OpenAI-compatible APIs can't take raw video. Don't "fix" this by routing video eval through LiteLLM.
- **Wrapper error contract**: `LiteLLMWrapper.__call__` returns the *stringified exception* on failure rather than raising (upstream behavior; the retry loop pattern-matches on responses). Don't change to raise without reworking callers.
- Credentials via `.env` (LiteLLM conventions): `LM_STUDIO_API_BASE`/`LM_STUDIO_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, etc.

## Feature flags (env vars, see `src/config/feature_flags.py`)

`TEA_PAPER_EMBEDDINGS`, `TEA_PAPER_EVAL_MODELS` (paper-replication defaults), `TEA_EMBEDDING_MODEL` (explicit override), `TEA_GENERATION_TEMPERATURE` (default 0.7), `TEA_EVAL_TEMPERATURE` (default 0.0), `TEA_LLM_MAX_RETRIES` (default 99). When adding behavior toggles, put them here as call-time functions — the tests rely on `monkeypatch.setenv` taking effect without reimport.

## Conventions & gotchas

- Generated Manim code must import `from src.utils.kokoro_voiceover import KokoroService` — this import path is dictated by the prompt templates; renaming that module breaks every generated script.
- `output/` scene folders are the checkpointing mechanism; stage flags (`--only_*`) resume from what exists on disk. Don't delete markers casually.
- The Chroma DB under `data/rag/chroma_db` is tied to the embedding model that built it; switching embedding models requires deleting it.
- `requirements.txt` pins matter for replication (Manim 0.18.1 + plugin versions from the paper's Appendix D.2). Don't bump them in replication-facing changes.
- Keep tests hermetic: mock `litellm.completion` (see `tests/test_litellm_wrapper.py`), never call real endpoints. Heavy Google SDKs are stubbed in `tests/conftest.py` when absent.
- Windows/WSL context: the maintainer runs Manim in WSL2 with LM Studio on the Windows host — `localhost` may need to be the Windows host IP in `LM_STUDIO_API_BASE` (see GETTING_STARTED.md §3).

## When asked to run experiments

1. Confirm which roles go local vs hosted (planner/coder via `--model`, optional `--helper_model`; eval via `evaluate.py` flags).
2. For paper-comparable runs: set `TEA_PAPER_*` flags, keep `--use_visual_fix_code` and `--use_context_learning` OFF, `--max_retries 5`, no `--helper_model`. Full recipe in `REPLICATION_NOTES.md` §4.
3. Success-rate accounting = all scenes of a theorem have `succ_rendered.txt` (`--check_status`).
4. Long benchmark runs: one theorem ≈ many LLM calls + rendering; prefer `--sample_size` smoke runs before full sweeps.
