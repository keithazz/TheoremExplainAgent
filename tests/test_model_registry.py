"""Tests for src/utils/model_registry.py."""

import argparse

import pytest

from src.utils import model_registry
from src.utils.model_registry import (
    get_allowed_models,
    get_allowed_prefixes,
    is_model_allowed,
    validate_model_name,
    validate_video_eval_model,
)


class TestAllowList:
    def test_exact_models_still_allowed(self):
        # Every model shipped in allowed_models.json must validate.
        for name in get_allowed_models():
            assert is_model_allowed(name), name

    def test_prefixes_present(self):
        prefixes = get_allowed_prefixes()
        assert "lm_studio/" in prefixes
        assert "openrouter/" in prefixes

    @pytest.mark.parametrize(
        "name",
        [
            "lm_studio/qwen2.5-coder-32b-instruct",
            "lm_studio/qwen3.6-27b",
            "openrouter/openai/o3-mini",
            "openrouter/anthropic/claude-3.5-sonnet",
            "openrouter/google/gemini-2.0-flash-001",
        ],
    )
    def test_prefixed_models_allowed(self, name):
        assert is_model_allowed(name)

    @pytest.mark.parametrize(
        "name",
        [
            "",  # empty
            "lm_studio/",  # prefix without a model id
            "openrouter/",  # prefix without a model id
            "totally-made-up-model",
            "ollama/llama3",  # provider not in the allow-list
            "gpt-5",  # not in the exact list
        ],
    )
    def test_disallowed_models_rejected(self, name):
        assert not is_model_allowed(name)


class TestArgparseValidators:
    def test_validate_model_name_passthrough(self):
        assert validate_model_name("gpt-4o") == "gpt-4o"
        assert (
            validate_model_name("lm_studio/qwen2.5-coder-32b-instruct")
            == "lm_studio/qwen2.5-coder-32b-instruct"
        )

    def test_validate_model_name_raises_argument_type_error(self):
        with pytest.raises(argparse.ArgumentTypeError):
            validate_model_name("not-a-real-model")

    def test_validate_video_eval_model_accepts_gemini(self):
        assert (
            validate_video_eval_model("gemini/gemini-2.0-flash-001")
            == "gemini/gemini-2.0-flash-001"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "lm_studio/qwen2.5-vl-7b",
            "openrouter/google/gemini-2.0-flash-001",
            "gpt-4o",
            "gemini/",
        ],
    )
    def test_validate_video_eval_model_rejects_non_gemini(self, name):
        with pytest.raises(argparse.ArgumentTypeError):
            validate_video_eval_model(name)


class TestRegistryCache:
    def test_clear_cache_reloads(self):
        # Just exercises the cache-clearing path; content should be identical.
        before = get_allowed_models()
        model_registry.clear_cache()
        after = get_allowed_models()
        assert before == after
