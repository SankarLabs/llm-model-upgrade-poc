"""Tests for prompt configuration, request building, and config loading.

These tests require no API key and make no network calls.
"""

from __future__ import annotations

import pytest

from config import ConfigError, Settings, load_settings, redact
from experiments import build_request
from experiments.modern_prompt import CALCULATOR_TOOL
from prompts import (
    LEGACY_PROMPT,
    MODERN_PROMPT,
    PROMPT_TYPES,
    TEST_QUESTION,
    get_prompt,
)


def test_both_prompt_types_registered():
    assert set(PROMPT_TYPES) == {"legacy", "modern"}
    assert get_prompt("legacy") is LEGACY_PROMPT
    assert get_prompt("modern") is MODERN_PROMPT


def test_unknown_prompt_type_raises():
    with pytest.raises(KeyError):
        get_prompt("ancient")  # type: ignore[arg-type]


def test_legacy_prompt_requests_visible_reasoning():
    assert LEGACY_PROMPT.requests_visible_reasoning is True
    rendered = LEGACY_PROMPT.render_user_message()
    assert "<thinking>" in rendered
    assert TEST_QUESTION in rendered


def test_modern_prompt_does_not_request_visible_reasoning():
    assert MODERN_PROMPT.requests_visible_reasoning is False
    rendered = MODERN_PROMPT.render_user_message()
    assert "<thinking>" not in rendered
    assert "concise" in rendered.lower()


def test_same_question_used_for_both_prompts():
    assert TEST_QUESTION in LEGACY_PROMPT.render_user_message()
    assert TEST_QUESTION in MODERN_PROMPT.render_user_message()


def test_legacy_request_uses_shared_tool():
    # Phase 2: both prompt styles advertise the identical tool so only the prompt
    # wording differs between combinations.
    req = build_request("legacy", model_id="m-old", max_tokens=256)
    assert req["model"] == "m-old"
    assert req["max_tokens"] == 256
    assert req["tools"] == [CALCULATOR_TOOL]
    assert req["messages"][0]["role"] == "user"
    assert req["system"] == LEGACY_PROMPT.system


def test_modern_request_allows_tool_use():
    req = build_request("modern", model_id="m-new", max_tokens=256)
    assert req["tools"] == [CALCULATOR_TOOL]
    assert req["tool_choice"] == {"type": "auto"}


def test_both_prompts_use_identical_tool_definition():
    legacy = build_request("legacy", model_id="m", max_tokens=1)
    modern = build_request("modern", model_id="m", max_tokens=1)
    assert legacy["tools"] == modern["tools"]


def test_build_request_rejects_unknown_type():
    with pytest.raises(KeyError):
        build_request("legacyz", model_id="m", max_tokens=1)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# config.py
# --------------------------------------------------------------------------- #
def test_settings_require_models_and_key(monkeypatch):
    for var in ["ANTHROPIC_API_KEY", "MODEL_OLD", "MODEL_NEW", "EXPERIMENT_RUNS", "MAX_TOKENS"]:
        monkeypatch.delenv(var, raising=False)
    settings = load_settings(load_env_file=False)
    missing = settings.missing_for_experiment()
    assert set(missing) == {"ANTHROPIC_API_KEY", "MODEL_OLD", "MODEL_NEW"}
    assert settings.has_api_key is False


def test_settings_reads_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("MODEL_OLD", "claude-sonnet-4-6")
    monkeypatch.setenv("MODEL_NEW", "claude-sonnet-5-5")
    monkeypatch.setenv("EXPERIMENT_RUNS", "5")
    monkeypatch.setenv("MAX_TOKENS", "512")
    settings = load_settings(load_env_file=False)
    assert settings.missing_for_experiment() == []
    assert settings.experiment_runs == 5
    assert settings.max_tokens == 512
    assert settings.model_old == "claude-sonnet-4-6"


def test_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("EXPERIMENT_RUNS", "not-a-number")
    with pytest.raises(ConfigError):
        load_settings(load_env_file=False)


def test_settings_repr_hides_api_key():
    settings = Settings(api_key="sk-ant-secret", model_old="a", model_new="b")
    assert "sk-ant-secret" not in repr(settings)
    assert "sk-ant-secret" not in str(settings.public_dict())


def test_langfuse_verify_tls_defaults_true(monkeypatch):
    monkeypatch.delenv("LANGFUSE_VERIFY_TLS", raising=False)
    assert load_settings(load_env_file=False).langfuse_verify_tls is True


@pytest.mark.parametrize(
    "raw,expected",
    [("false", False), ("0", False), ("no", False), ("true", True), ("1", True), ("", True)],
)
def test_langfuse_verify_tls_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("LANGFUSE_VERIFY_TLS", raw)
    assert load_settings(load_env_file=False).langfuse_verify_tls is expected


def test_redact_removes_keys():
    assert "sk-ant-secret" not in (redact("key is sk-ant-secret123 end") or "")
    assert "***REDACTED***" in (redact("sk-ant-abc") or "")
    assert redact(None) is None
