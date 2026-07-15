"""Centralized feature flags for TheoremExplainAgent.

All flags are read from environment variables at *call time* (not import
time) so that tests and long-running processes can toggle behavior without
re-importing modules.

Replication flags (see REPLICATION_NOTES.md):
    TEA_PAPER_EMBEDDINGS      -> use the paper's embedding model
                                 (vertex_ai/text-embedding-005) as the default
                                 instead of the repo default
                                 (azure/text-embedding-3-large).
    TEA_PAPER_EVAL_MODELS     -> use the paper's evaluation model defaults
                                 (GPT-4o for text/image, Gemini 2.0 Flash for
                                 video) instead of the repo defaults
                                 (azure/gpt-4o, gemini-1.5-pro-002).

Behavioral knobs (repo defaults preserved when unset):
    TEA_GENERATION_TEMPERATURE -> temperature for planner/coder/helper models
                                  (repo default: 0.7; the paper does not
                                  specify a generation temperature).
    TEA_EVAL_TEMPERATURE       -> temperature for evaluation models
                                  (repo + paper default: 0.0, greedy).
    TEA_LLM_MAX_RETRIES        -> transport-level retry count passed to
                                  litellm.completion (repo default: 99).
                                  Lower this for local servers where a hard
                                  failure should surface quickly.
"""

import os

_TRUTHY = {"1", "true", "yes", "on"}


def env_flag(name: str, default: bool = False) -> bool:
    """Return True if the environment variable `name` is set to a truthy value."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def use_paper_embeddings() -> bool:
    return env_flag("TEA_PAPER_EMBEDDINGS")


def use_paper_eval_models() -> bool:
    return env_flag("TEA_PAPER_EVAL_MODELS")


def generation_temperature() -> float:
    return env_float("TEA_GENERATION_TEMPERATURE", 0.7)


def eval_temperature() -> float:
    return env_float("TEA_EVAL_TEMPERATURE", 0.0)


def llm_transport_max_retries() -> int:
    return env_int("TEA_LLM_MAX_RETRIES", 99)


# --- Paper-default constants (see REPLICATION_NOTES.md) ---
PAPER_EMBEDDING_MODEL = "vertex_ai/text-embedding-005"
PAPER_TEXT_EVAL_MODEL = "gpt-4o"
PAPER_IMAGE_EVAL_MODEL = "gpt-4o"
PAPER_VIDEO_EVAL_MODEL = "gemini/gemini-2.0-flash-001"
