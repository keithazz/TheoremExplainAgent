"""Tests for mllm_tools/litellm.py (LiteLLMWrapper)."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

import mllm_tools.litellm as litellm_module
from mllm_tools.litellm import (
    LiteLLMWrapper,
    _is_o_series_model,
    _is_openai_compatible,
)


def _fake_response(content="hello"):
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


def _wrapper(**kwargs):
    kwargs.setdefault("use_langfuse", False)
    return LiteLLMWrapper(**kwargs)


class TestOSeriesDetection:
    @pytest.mark.parametrize(
        "name",
        [
            "o1",
            "o3-mini",
            "o4-mini",
            "openai/o3-mini",
            "azure/o3-mini",
            "openrouter/openai/o3-mini",
            "openrouter/openai/o1",
        ],
    )
    def test_o_series_models_detected(self, name):
        assert _is_o_series_model(name)

    @pytest.mark.parametrize(
        "name",
        [
            "gpt-4o",
            "azure/gpt-4o",
            "gemini/gemini-2.0-flash-001",
            "lm_studio/o3-mini",  # local model that happens to share the name
            "openrouter/qwen/qwq-32b",
            "ollama/llama3",
            "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        ],
    )
    def test_non_o_series_models_not_detected(self, name):
        assert not _is_o_series_model(name)


class TestOpenAICompatibleDetection:
    @pytest.mark.parametrize(
        "name",
        [
            "gpt-4o",
            "azure/gpt-4o",
            "openai/o3-mini",
            "lm_studio/qwen2.5-vl-7b",
            "openrouter/openai/gpt-4o",
        ],
    )
    def test_openai_compatible(self, name):
        assert _is_openai_compatible(name)

    @pytest.mark.parametrize(
        "name",
        ["gemini/gemini-2.0-flash-001", "vertex_ai/gemini-1.5-pro-002"],
    )
    def test_not_openai_compatible(self, name):
        assert not _is_openai_compatible(name)


class TestMessageFormatting:
    def test_text_message(self):
        wrapper = _wrapper(model_name="lm_studio/qwen2.5-coder-32b-instruct")
        formatted = wrapper._format_messages([{"type": "text", "content": "hi"}])
        assert formatted == [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        ]

    def test_image_message_lm_studio_uses_openai_format(self):
        wrapper = _wrapper(model_name="lm_studio/qwen2.5-vl-7b")
        img = Image.new("RGB", (4, 4))
        formatted = wrapper._format_messages([{"type": "image", "content": img}])
        assert len(formatted) == 1
        block = formatted[0]["content"][0]
        assert block["type"] == "image_url"
        assert block["image_url"]["url"].startswith("data:image/png;base64,")
        assert block["image_url"]["detail"] == "high"

    def test_image_message_openrouter_uses_openai_format(self):
        wrapper = _wrapper(model_name="openrouter/openai/gpt-4o")
        img = Image.new("RGB", (4, 4))
        formatted = wrapper._format_messages([{"type": "image", "content": img}])
        assert formatted[0]["content"][0]["type"] == "image_url"

    def test_image_message_gemini_format_unchanged(self):
        wrapper = _wrapper(model_name="gemini/gemini-2.0-flash-001")
        img = Image.new("RGB", (4, 4))
        formatted = wrapper._format_messages([{"type": "image", "content": img}])
        block = formatted[0]["content"][0]
        assert block["type"] == "image_url"
        # Gemini format uses a bare data URL, not the {"url": ...} dict.
        assert isinstance(block["image_url"], str)
        assert block["image_url"].startswith("data:image/png;base64,")

    def test_video_message_rejected_for_openai_compatible(self):
        wrapper = _wrapper(model_name="lm_studio/qwen2.5-vl-7b")
        with pytest.raises(ValueError):
            wrapper._format_messages(
                [{"type": "video", "content": "https://example.com/x.mp4"}]
            )

    def test_multimodal_rejected_for_unknown_provider(self):
        wrapper = _wrapper(model_name="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0")
        with pytest.raises(ValueError):
            wrapper._format_messages(
                [{"type": "image", "content": "https://example.com/x.png"}]
            )


class TestCompletionCalls:
    def test_standard_model_passes_temperature_and_retries(self, monkeypatch):
        monkeypatch.setenv("TEA_LLM_MAX_RETRIES", "3")
        wrapper = _wrapper(
            model_name="lm_studio/qwen2.5-coder-32b-instruct", temperature=0.4
        )
        with patch.object(
            litellm_module, "completion", return_value=_fake_response("ok")
        ) as mock_completion:
            result = wrapper([{"type": "text", "content": "hi"}], metadata={})
        assert result == "ok"
        kwargs = mock_completion.call_args.kwargs
        assert kwargs["model"] == "lm_studio/qwen2.5-coder-32b-instruct"
        assert kwargs["temperature"] == 0.4
        assert kwargs["max_retries"] == 3
        assert "reasoning_effort" not in kwargs

    def test_o_series_uses_reasoning_effort_medium(self):
        wrapper = _wrapper(model_name="openrouter/openai/o3-mini", temperature=0.7)
        with patch.object(
            litellm_module, "completion", return_value=_fake_response("ok")
        ) as mock_completion:
            result = wrapper([{"type": "text", "content": "hi"}], metadata={})
        assert result == "ok"
        kwargs = mock_completion.call_args.kwargs
        assert kwargs["temperature"] is None
        assert kwargs["reasoning_effort"] == "medium"

    def test_api_base_and_key_passthrough(self):
        wrapper = _wrapper(
            model_name="lm_studio/some-model",
            api_base="http://127.0.0.1:5678/v1",
            api_key="abc",
        )
        with patch.object(
            litellm_module, "completion", return_value=_fake_response("ok")
        ) as mock_completion:
            wrapper([{"type": "text", "content": "hi"}], metadata={})
        kwargs = mock_completion.call_args.kwargs
        assert kwargs["api_base"] == "http://127.0.0.1:5678/v1"
        assert kwargs["api_key"] == "abc"

    def test_cost_lookup_failure_is_tolerated(self):
        # Local models are unknown to LiteLLM's price map; completion_cost
        # raises. The wrapper must still return the content.
        wrapper = _wrapper(model_name="lm_studio/some-model", print_cost=True)
        with patch.object(
            litellm_module, "completion", return_value=_fake_response("content!")
        ), patch.object(
            litellm_module,
            "completion_cost",
            side_effect=Exception("model not mapped"),
        ):
            result = wrapper([{"type": "text", "content": "hi"}], metadata={})
        assert result == "content!"
        assert wrapper.accumulated_cost == 0

    def test_exception_returns_error_string(self):
        # Preserves upstream behavior: errors are stringified, not raised.
        wrapper = _wrapper(model_name="gpt-4o")
        with patch.object(
            litellm_module, "completion", side_effect=RuntimeError("boom")
        ):
            result = wrapper([{"type": "text", "content": "hi"}], metadata={})
        assert "boom" in result

    def test_metadata_trace_name_set(self):
        wrapper = _wrapper(model_name="gpt-4o")
        with patch.object(
            litellm_module, "completion", return_value=_fake_response("ok")
        ) as mock_completion:
            wrapper([{"type": "text", "content": "hi"}], metadata={})
        metadata = mock_completion.call_args.kwargs["metadata"]
        assert metadata["trace_name"] == "litellm-completion-gpt-4o"


class TestLMStudioDefaults:
    def test_lm_studio_api_key_defaulted(self, monkeypatch):
        monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
        _wrapper(model_name="lm_studio/some-model")
        assert os.environ.get("LM_STUDIO_API_KEY") == "lm-studio"

    def test_existing_lm_studio_api_key_untouched(self, monkeypatch):
        monkeypatch.setenv("LM_STUDIO_API_KEY", "custom")
        _wrapper(model_name="lm_studio/some-model")
        assert os.environ.get("LM_STUDIO_API_KEY") == "custom"
