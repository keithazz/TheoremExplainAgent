# Replication Notes — TheoremExplainAgent (ACL 2025)

Audit of the released codebase (upstream `TIGER-AI-Lab/TheoremExplainAgent`, commit `7d4db27` "code release" + README-only follow-ups) against the paper *"TheoremExplainAgent: Towards Video-based Multimodal Explanations for LLM Theorem Understanding"* (ACL 2025, pp. 6663–6684). Two goals:

1. Identify where the released code deviates from the setup described in the paper (likely due to post-publication edits or provider changes).
2. Pin down the exact configuration values needed to attempt a replication.

A note on provenance: the repo's history contains a single squashed "code release" commit followed only by README edits, so the code here *is* the public release — but a squashed release can already differ from the internal experiment code. Deviations below are therefore "released code vs. paper text", the best observable proxy.

---

## 1. Deviations behind feature flags (env-toggleable)

These are controlled via environment variables (see `src/config/feature_flags.py`). **Unset = upstream repo behavior. Set = paper behavior** (except where noted).

### D1. Default RAG embedding model — `TEA_PAPER_EMBEDDINGS`

| | Value |
|---|---|
| Repo default | `azure/text-embedding-3-large` (`src/config/config.py`, `--embedding_model` default) |
| Paper (Appendix D.2) | `text-embedding-005` from Google Vertex AI → `vertex_ai/text-embedding-005` |
| Replication | `TEA_PAPER_EMBEDDINGS=1` (or pass `--embedding_model vertex_ai/text-embedding-005`) |

The upstream CLI even *restricted* choices to these two models, with the non-paper one as default — a strong sign the Azure default is a post-hoc convenience change. Note the Chroma DB is embedding-model-specific: rebuild `data/rag/chroma_db` after switching.

`TEA_EMBEDDING_MODEL=<model>` is a general override (e.g. for a local LM Studio embedding model) and takes precedence over the flag. Using a local embedding model is a further deviation from the paper — fine for experimentation, not for replication.

### D2. Evaluation model defaults — `TEA_PAPER_EVAL_MODELS`

| Metric | Repo default | Paper (§3.3) |
|---|---|---|
| Accuracy & Depth, Logical Flow (text) | `azure/gpt-4o` | GPT-4o |
| Visual Relevance, Element Layout (image) | `azure/gpt-4o` | GPT-4o |
| Visual Consistency (video) | `gemini/gemini-1.5-pro-002` | **Gemini 2.0 Flash** |

The video-eval default is a real deviation: the paper explicitly says Visual Consistency is evaluated with Gemini 2.0-Flash, but `evaluate.py` defaults to Gemini 1.5 Pro. `TEA_PAPER_EVAL_MODELS=1` switches defaults to `gpt-4o` (direct OpenAI routing) and `gemini/gemini-2.0-flash-001`.

Caveats that cannot be fully resolved:
- `azure/gpt-4o` vs `gpt-4o` is the same model family but Azure snapshots/versions can differ from openai.com's current `gpt-4o` alias; the paper does not name a snapshot.
- The paper cites "Gemini 2.0 Flash (DeepMind, 2025)"; the upstream choices list also offered `gemini-2.0-flash-exp`. The flag uses the GA checkpoint `gemini-2.0-flash-001`. If you want the experimental checkpoint, pass `--model_video gemini/gemini-2.0-flash-exp` explicitly.

### D3. Generation temperature — `TEA_GENERATION_TEMPERATURE`

The repo hardcodes `temperature=0.7` for planner/coder/helper models. **The paper does not state a generation temperature** (only that *evaluation* uses greedy decoding). Default remains `0.7` (repo behavior); the env var exists for sensitivity analysis. For replication, leave unset.

### D4. Evaluation temperature — `TEA_EVAL_TEMPERATURE`

Repo and paper agree: `0.0` (greedy). Exposed as a knob; **leave unset for replication.**

### D5. Transport-level LLM retries — `TEA_LLM_MAX_RETRIES`

The repo passes `max_retries=99` to every `litellm.completion` call (transport retries, distinct from the paper's N=5 *code-fix* retries). Not mentioned in the paper; it mostly affects wall-clock robustness, not results. Default preserved at 99; set 2–3 for local servers where you want fast failure. **Leave unset for replication.**

---

## 2. Deviations documented but not flaggable

### D6. TTS engine (Kokoro) is baked into the prompts
The paper only says narration comes from "a text-to-speech service". The released prompts hardcode `KokoroService` (`task_generator/prompts_raw/prompt_code_generation.txt` instructs the model to `from src.utils.kokoro_voiceover import KokoroService`), while `requirements.txt` still carries `azure-cognitiveservices-speech` and `gTTS` — residue suggesting a different engine may have been used during the paper's experiments. Swapping TTS would require editing prompt templates (which changes the code-gen prompt itself), so this is not behind a flag. Impact: narration voice and phoneme timing (and hence SRT timing) may differ from the paper's artifacts; the five metrics score transcript text and frames, so the expected impact on scores is small but nonzero (Logical Flow/Accuracy read the transcript, which is model-authored regardless of TTS).

### D7. `banned_reasonings` post-hoc filter
`CodeGenerator` and `generate_video.py` load a list of banned response patterns (`task_generator/prompts_raw/banned_reasonings.txt`) used to reject degenerate model outputs. This mechanism is not described in the paper but is present in the release commit, so it was most plausibly active during the experiments. Kept as-is (treated as paper behavior).

### D8. Optional features that must stay OFF for replication
Two capabilities exist in the release but are absent from the paper's method section; both default to off — **do not enable them for replication runs**:
- `--use_visual_fix_code` (VLM-in-the-loop visual self-correction from rendered frames)
- `--use_context_learning` (few-shot Manim example injection)

### D9. Post-publication model allow-list entries
`allowed_models.json` includes models that postdate the experiments (Claude 3.5 Sonnet v2, Claude 3.5 Haiku, Claude 3.7 Sonnet). Cosmetic. This fork additionally allows `lm_studio/` and `openrouter/` prefixes — using those is by definition not a replication of the paper's four agents.

### D10. Default theorems path points to a non-existent file
`Config.THEOREMS_PATH = data/easy_20.json` does not exist in the repo. The benchmark ships as `data/thb_{easy,medium,hard}/{math,physics,chemistry,comp_sci}.json` (12 files × 20 theorems = 240). Always pass `--theorems_path` explicitly (see §4).

### D11. Fork-local hardening (this patch, behavior-preserving intent)
- `completion_cost` failures are now swallowed (cost printed as $0) — upstream crashed the cost printout for models unknown to LiteLLM's price map. No effect on generation.
- The Vertex-only `task_type` embedding kwarg is now only sent to `vertex_ai/text-embedding-005` (upstream sent `task_type=None` to all other providers). For Azure this is a no-op normalization; it unblocks OpenAI-compatible embedding servers.
- The o-series detection regex was extended to catch `openrouter/openai/o3-mini` and `azure/o3-mini`. For the paper's model strings (`openai/o3-mini`, bare `o3-mini`) behavior is unchanged: temperature dropped, `reasoning_effort="medium"` — matching the paper's "o3-mini (medium)".

---

## 3. Settings verified as MATCHING the paper (no action needed)

| Paper claim | Repo evidence |
|---|---|
| N = 5 code-fix retries (Table 3) | `--max_retries` default 5 |
| o3-mini at medium reasoning effort | `reasoning_effort="medium"` for o-series in `mllm_tools/litellm.py` |
| Greedy decoding for evaluation | `temperature=0.0` in `evaluate.py` |
| RAG: k=2 documents per query | `k=2` in `src/rag/rag_integration.py` |
| RAG: relevance threshold 0.5 | `score_threshold=0.5` in `src/rag/vector_store.py` |
| ChromaDB + Langchain `RecursiveCharacterTextSplitter` | `src/rag/vector_store.py` |
| Manim CE 0.18.1; ManimPango 0.6.0; manim-physics 0.4.0; manim-ml 0.0.24; manim-chemistry 0.4.4; manim-dsa 0.2.0; manim-circuit 0.0.3 | pinned in `requirements.txt` |
| Overall score = geometric mean of dimensions | `calculate_geometric_mean` in `eval_suite/utils.py` |
| Same model for planner and coder | run without `--helper_model` (defaults to `--model`) |

---

## 4. Replication recipe

Environment:
```dotenv
TEA_PAPER_EMBEDDINGS=1        # only matters for +RAG runs
TEA_PAPER_EVAL_MODELS=1       # for evaluate.py runs
# leave TEA_GENERATION_TEMPERATURE, TEA_EVAL_TEMPERATURE, TEA_LLM_MAX_RETRIES unset
```

Paper agent → model string:

| Paper agent | `--model` |
|---|---|
| GPT-4o | `gpt-4o` (or `azure/gpt-4o` if that's your access path — see D2 caveat) |
| Gemini 2.0 Flash | `gemini/gemini-2.0-flash-001` |
| Claude 3.5 Sonnet **v1** | `bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0` (v1 = the 20240620 snapshot; do *not* use v2/20241022) |
| o3-mini (medium) | `openai/o3-mini` |

Generation, per benchmark file (repeat for all 12 files under `data/thb_*/`):
```bash
python generate_video.py \
    --model "openai/o3-mini" \
    --theorems_path data/thb_easy/math.json \
    --output_dir output/o3-mini/thb_easy_math \
    --max_retries 5 \
    --max_scene_concurrency 1
# +RAG variant: add
#   --use_rag --embedding_model vertex_ai/text-embedding-005 \
#   --chroma_db_path data/rag/chroma_db --manim_docs_path data/rag/manim_docs
```
Do **not** pass `--helper_model`, `--use_visual_fix_code`, or `--use_context_learning`.

Success rate (Table 1) = fraction of theorems whose scenes all rendered (`--check_status` / `--peek` report this; a scene is successful when `succ_rendered.txt` exists).

Evaluation (Table 2):
```bash
TEA_PAPER_EVAL_MODELS=1 python evaluate.py \
    --eval_type all --bulk_evaluate \
    --file_path output/o3-mini \
    --output_folder eval/o3-mini \
    --retry_limit 3 --combine
```

## 5. Known irreducible sources of drift

Even with every flag set, exact numbers will not reproduce:
- Closed-source model checkpoints have moved since the experiments (`gpt-4o` and `o3-mini` aliases float; Gemini experimental checkpoints get retired).
- Generation at temperature 0.7 is stochastic; the paper reports single runs, not seeds.
- LLM-as-judge scores drift with judge checkpoint versions (and the paper itself reports weak human correlation for 3 of 5 metrics — Spearman 0.14–0.17).
- TTS engine ambiguity (D6).

Treat "replication" as *methodological* replication: same pipeline, same hyperparameters, same metric definitions — expect scores within a few points of Tables 1–2, not identical values.
