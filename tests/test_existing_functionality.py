"""Tests for pre-existing key functionality across the codebase.

Covers the pure-Python plumbing the pipeline depends on: JSON/code
extraction, evaluation score handling, prompt assembly, and input
preparation for the multimodal wrappers.
"""

import math

import pytest

from eval_suite.utils import (
    calculate_geometric_mean,
    convert_score_fields,
    extract_json as eval_extract_json,
)
from src.utils.utils import _extract_code, extract_json as core_extract_json
from task_generator import (
    get_banned_reasonings,
    get_prompt_scene_plan,
    get_prompt_scene_vision_storyboard,
)
from mllm_tools.utils import (
    _prepare_text_inputs,
    _prepare_text_image_inputs,
)


class TestEvalSuiteUtils:
    def test_extract_json_direct(self):
        assert eval_extract_json('{"score": 1}') == {"score": 1}

    def test_extract_json_from_json_code_block(self):
        response = 'Here you go:\n```json\n{"evaluation": {"score": 2}}\n```\ndone'
        assert eval_extract_json(response) == {"evaluation": {"score": 2}}

    def test_extract_json_from_bare_code_block(self):
        response = '```\n{"score": 3}\n```'
        assert eval_extract_json(response) == {"score": 3}

    def test_extract_json_failure_raises(self):
        with pytest.raises(ValueError):
            eval_extract_json("no json here at all")

    def test_convert_score_fields_recursive(self):
        data = {
            "accuracy": {"score": "3", "comment": "ok"},
            "layout": {"score": 2},
        }
        converted = convert_score_fields(data)
        assert converted["accuracy"]["score"] == 3
        assert isinstance(converted["accuracy"]["score"], int)
        assert converted["layout"]["score"] == 2

    def test_convert_score_fields_invalid_raises(self):
        with pytest.raises(ValueError):
            convert_score_fields({"score": "three"})

    def test_geometric_mean_basic(self):
        # Overall score in the paper is the geometric mean of dimensions.
        assert calculate_geometric_mean([1, 4]) == pytest.approx(2.0)
        assert calculate_geometric_mean([2, 2, 2]) == pytest.approx(2.0)

    def test_geometric_mean_ignores_none(self):
        assert calculate_geometric_mean([4, None, 1]) == pytest.approx(2.0)

    def test_geometric_mean_empty_or_all_none(self):
        assert calculate_geometric_mean([]) == 0.0
        assert calculate_geometric_mean([None, None]) == 0.0


class TestCoreUtils:
    def test_extract_code_from_python_block(self):
        text = "intro\n```python\nprint('hi')\n```\noutro"
        assert _extract_code(text) == "print('hi')"

    def test_extract_code_multiple_blocks_joined(self):
        text = "```python\na = 1\n```\nmiddle\n```python\nb = 2\n```"
        assert _extract_code(text) == "a = 1\n\nb = 2"

    def test_extract_code_no_block_returns_all(self):
        assert _extract_code("just code, no fences") == "just code, no fences"

    def test_extract_code_non_python_fence_returns_empty(self):
        # A response with only non-python fences yields empty (upstream behavior).
        assert _extract_code("```text\nnope\n```") == ""

    def test_core_extract_json_fallback_returns_empty_list(self):
        # Unlike eval_suite.extract_json, the core version warns and returns [].
        assert core_extract_json("garbage") == []


class TestTaskGenerator:
    def test_banned_reasonings_nonempty_list(self):
        banned = get_banned_reasonings()
        assert isinstance(banned, list)
        assert len(banned) > 0
        assert all(isinstance(b, str) for b in banned)

    def test_scene_plan_prompt_formatting(self):
        prompt = get_prompt_scene_plan("Pythagorean Theorem", "a^2+b^2=c^2")
        assert "Pythagorean Theorem" in prompt
        assert "a^2+b^2=c^2" in prompt

    def test_vision_storyboard_prompt_includes_plugins(self):
        prompt = get_prompt_scene_vision_storyboard(
            scene_number=1,
            topic="Bubble Sort",
            description="sorting",
            scene_outline="<outline/>",
            relevant_plugins=["manim_dsa", "manim_ml"],
        )
        assert "Bubble Sort" in prompt
        assert "manim_dsa, manim_ml" in prompt


class TestMllmInputPreparation:
    def test_prepare_text_inputs_from_string(self):
        assert _prepare_text_inputs("hello") == [
            {"type": "text", "content": "hello"}
        ]

    def test_prepare_text_inputs_from_list(self):
        result = _prepare_text_inputs(["a", "b"])
        assert result == [
            {"type": "text", "content": "a"},
            {"type": "text", "content": "b"},
        ]

    def test_prepare_text_image_inputs(self):
        result = _prepare_text_image_inputs("caption", "/tmp/img.png")
        assert result == [
            {"type": "text", "content": "caption"},
            {"type": "image", "content": "/tmp/img.png"},
        ]
