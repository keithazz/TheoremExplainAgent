"""Tests for src/config/feature_flags.py and Config embedding resolution."""

import importlib

import pytest

from src.config import feature_flags


class TestEnvFlag:
    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
    def test_truthy_values(self, monkeypatch, value):
        monkeypatch.setenv("TEA_TEST_FLAG", value)
        assert feature_flags.env_flag("TEA_TEST_FLAG") is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "banana"])
    def test_falsy_values(self, monkeypatch, value):
        monkeypatch.setenv("TEA_TEST_FLAG", value)
        assert feature_flags.env_flag("TEA_TEST_FLAG") is False

    def test_default_when_unset(self, monkeypatch):
        monkeypatch.delenv("TEA_TEST_FLAG", raising=False)
        assert feature_flags.env_flag("TEA_TEST_FLAG") is False
        assert feature_flags.env_flag("TEA_TEST_FLAG", default=True) is True


class TestNumericEnv:
    def test_env_float_default_and_override(self, monkeypatch):
        monkeypatch.delenv("TEA_GENERATION_TEMPERATURE", raising=False)
        assert feature_flags.generation_temperature() == pytest.approx(0.7)
        monkeypatch.setenv("TEA_GENERATION_TEMPERATURE", "0.2")
        assert feature_flags.generation_temperature() == pytest.approx(0.2)

    def test_eval_temperature_default_is_greedy(self, monkeypatch):
        monkeypatch.delenv("TEA_EVAL_TEMPERATURE", raising=False)
        assert feature_flags.eval_temperature() == pytest.approx(0.0)

    def test_llm_transport_max_retries(self, monkeypatch):
        monkeypatch.delenv("TEA_LLM_MAX_RETRIES", raising=False)
        assert feature_flags.llm_transport_max_retries() == 99  # repo default
        monkeypatch.setenv("TEA_LLM_MAX_RETRIES", "2")
        assert feature_flags.llm_transport_max_retries() == 2


class TestReplicationFlags:
    def test_paper_flags_default_off(self, monkeypatch):
        monkeypatch.delenv("TEA_PAPER_EMBEDDINGS", raising=False)
        monkeypatch.delenv("TEA_PAPER_EVAL_MODELS", raising=False)
        assert feature_flags.use_paper_embeddings() is False
        assert feature_flags.use_paper_eval_models() is False

    def test_paper_flags_toggle_on(self, monkeypatch):
        monkeypatch.setenv("TEA_PAPER_EMBEDDINGS", "1")
        monkeypatch.setenv("TEA_PAPER_EVAL_MODELS", "1")
        assert feature_flags.use_paper_embeddings() is True
        assert feature_flags.use_paper_eval_models() is True

    def test_paper_constants(self):
        assert feature_flags.PAPER_EMBEDDING_MODEL == "vertex_ai/text-embedding-005"
        assert feature_flags.PAPER_VIDEO_EVAL_MODEL == "gemini/gemini-2.0-flash-001"


class TestConfigEmbeddingDefault:
    def _reload_config(self):
        import src.config.config as config_module

        return importlib.reload(config_module)

    def test_repo_default(self, monkeypatch):
        monkeypatch.delenv("TEA_EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("TEA_PAPER_EMBEDDINGS", raising=False)
        cfg = self._reload_config()
        assert cfg.Config.EMBEDDING_MODEL == "azure/text-embedding-3-large"

    def test_paper_flag_switches_to_vertex(self, monkeypatch):
        monkeypatch.delenv("TEA_EMBEDDING_MODEL", raising=False)
        monkeypatch.setenv("TEA_PAPER_EMBEDDINGS", "1")
        cfg = self._reload_config()
        assert cfg.Config.EMBEDDING_MODEL == "vertex_ai/text-embedding-005"

    def test_explicit_override_wins(self, monkeypatch):
        monkeypatch.setenv("TEA_PAPER_EMBEDDINGS", "1")
        monkeypatch.setenv(
            "TEA_EMBEDDING_MODEL", "lm_studio/text-embedding-nomic-embed-text-v1.5"
        )
        cfg = self._reload_config()
        assert (
            cfg.Config.EMBEDDING_MODEL
            == "lm_studio/text-embedding-nomic-embed-text-v1.5"
        )

    def teardown_method(self):
        # Restore config module to a clean state for other tests.
        import os

        os.environ.pop("TEA_PAPER_EMBEDDINGS", None)
        os.environ.pop("TEA_EMBEDDING_MODEL", None)
        self._reload_config()
