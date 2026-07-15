"""Model name validation for TheoremExplainAgent.

The upstream repo restricts --model choices to an exact allow-list in
src/utils/allowed_models.json. To support local models (LM Studio) and
aggregators (OpenRouter) — where the model name after the provider prefix is
arbitrary — this module allows any model whose name starts with one of the
prefixes in the "allowed_model_prefixes" key of the same JSON file, in
addition to the exact allow-list.

Provider prefixes are resolved by LiteLLM:
    lm_studio/<model-id>            e.g. lm_studio/qwen2.5-coder-32b-instruct
        Reads LM_STUDIO_API_BASE (e.g. http://localhost:1234/v1) and
        LM_STUDIO_API_KEY (any non-empty string, LM Studio ignores it).
    openrouter/<vendor>/<model-id>  e.g. openrouter/openai/o3-mini
        Reads OPENROUTER_API_KEY (and optional OPENROUTER_API_BASE).
"""

import argparse
import json
import os
from functools import lru_cache
from typing import Dict, List

_ALLOWED_MODELS_PATH = os.path.join(os.path.dirname(__file__), "allowed_models.json")


@lru_cache(maxsize=1)
def _load_registry() -> Dict[str, List[str]]:
    with open(_ALLOWED_MODELS_PATH, "r") as f:
        data = json.load(f)
    return {
        "allowed_models": data.get("allowed_models", []),
        "allowed_model_prefixes": data.get("allowed_model_prefixes", []),
    }


def get_allowed_models() -> List[str]:
    """Exact model names in the allow-list."""
    return list(_load_registry()["allowed_models"])


def get_allowed_prefixes() -> List[str]:
    """Provider prefixes for which any model id is allowed."""
    return list(_load_registry()["allowed_model_prefixes"])


def is_model_allowed(model_name: str) -> bool:
    """Return True if `model_name` is in the allow-list or matches an allowed prefix."""
    if not model_name:
        return False
    registry = _load_registry()
    if model_name in registry["allowed_models"]:
        return True
    return any(
        model_name.startswith(prefix) and len(model_name) > len(prefix)
        for prefix in registry["allowed_model_prefixes"]
    )


def validate_model_name(model_name: str) -> str:
    """argparse `type=` validator: returns the name or raises ArgumentTypeError."""
    if is_model_allowed(model_name):
        return model_name
    registry = _load_registry()
    raise argparse.ArgumentTypeError(
        f"Invalid model {model_name!r}. Allowed exact names: "
        f"{registry['allowed_models']}. Also allowed: any model starting with "
        f"one of the prefixes {registry['allowed_model_prefixes']} "
        f"(e.g. 'lm_studio/qwen2.5-coder-32b-instruct', 'openrouter/openai/o3-mini')."
    )


def validate_video_eval_model(model_name: str) -> str:
    """argparse validator for video-evaluation models.

    Video evaluation (the Visual Consistency metric) requires native video
    file input, which only Gemini models support among the wired-up
    providers. LM Studio / OpenRouter models cannot accept raw video input,
    so video evaluation stays on Gemini regardless of which models generate
    the videos.
    """
    if model_name.startswith("gemini/") and len(model_name) > len("gemini/"):
        return model_name
    raise argparse.ArgumentTypeError(
        f"Invalid video evaluation model {model_name!r}: must be a 'gemini/...' "
        "model because the Visual Consistency metric requires native video "
        "input, which OpenAI-compatible providers (LM Studio, OpenRouter) do "
        "not support."
    )


def clear_cache() -> None:
    """Clear the cached registry (useful in tests)."""
    _load_registry.cache_clear()
