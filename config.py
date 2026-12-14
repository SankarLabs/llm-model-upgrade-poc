"""Configuration loading and structured logging for the compatibility POC.

All runtime settings come from environment variables (optionally loaded from
a local ``.env`` file). Model IDs have no hard-coded defaults: they must be
set explicitly so that a model is never silently substituted.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_EXPERIMENT_RUNS = 20
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_TOOL_ITERATIONS = 5
DEFAULT_SDK_MAX_RETRIES = 2
DEFAULT_REQUEST_TIMEOUT_S = 120.0

_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]+"),
    re.compile(r"(?i)(x-api-key|authorization)(\"?\s*[:=]\s*\"?)[^\s\",}]+"),
]


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


def redact(text: str | None) -> str | None:
    """Remove anything that looks like an API key or auth header from ``text``."""
    if text is None:
        return None
    redacted = _SECRET_PATTERNS[0].sub("sk-ant-***REDACTED***", text)
    return _SECRET_PATTERNS[1].sub(r"\1\2***REDACTED***", redacted)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_positive_int(name: str, raw: str | None, default: int) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be a positive integer, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings. ``api_key`` is excluded from ``repr`` to avoid leaks."""

    api_key: str | None = field(repr=False)
    model_old: str | None
    model_new: str | None
    experiment_runs: int = DEFAULT_EXPERIMENT_RUNS
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_tool_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS
    sdk_max_retries: int = DEFAULT_SDK_MAX_RETRIES
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    results_dir: Path = RESULTS_DIR

    # Langfuse (optional). Secret key is excluded from repr to avoid leaks.
    langfuse_secret_key: str | None = field(default=None, repr=False)
    langfuse_public_key: str | None = None
    langfuse_base_url: str | None = None
    # Opt-in TLS bypass for self-hosted Langfuse with a self-signed certificate.
    # Defaults to verifying TLS; only set False for trusted local/dev instances.
    langfuse_verify_tls: bool = True

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def langfuse_enabled(self) -> bool:
        """True only when both Langfuse keys are present."""
        return bool(self.langfuse_secret_key and self.langfuse_public_key)

    def missing_for_experiment(self) -> list[str]:
        """Return the names of required variables that are not set."""
        missing: list[str] = []
        if not self.api_key:
            missing.append("ANTHROPIC_API_KEY")
        if not self.model_old:
            missing.append("MODEL_OLD")
        if not self.model_new:
            missing.append("MODEL_NEW")
        return missing

    def public_dict(self) -> dict[str, Any]:
        """Settings safe to log or persist (never includes the API key)."""
        return {
            "api_key_configured": self.has_api_key,
            "model_old": self.model_old,
            "model_new": self.model_new,
            "experiment_runs": self.experiment_runs,
            "max_tokens": self.max_tokens,
            "max_tool_iterations": self.max_tool_iterations,
            "sdk_max_retries": self.sdk_max_retries,
            "request_timeout_s": self.request_timeout_s,
            "langfuse_enabled": self.langfuse_enabled,
            "langfuse_base_url": self.langfuse_base_url,
            "langfuse_verify_tls": self.langfuse_verify_tls,
        }


def load_settings(env_file: Path | None = None, *, load_env_file: bool = True) -> Settings:
    """Load settings from the environment, optionally reading ``.env`` first."""
    if load_env_file:
        load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    def _clean(name: str) -> str | None:
        value = os.getenv(name)
        return value.strip() if value and value.strip() else None

    return Settings(
        api_key=_clean("ANTHROPIC_API_KEY"),
        model_old=_clean("MODEL_OLD"),
        model_new=_clean("MODEL_NEW"),
        experiment_runs=_parse_positive_int(
            "EXPERIMENT_RUNS", os.getenv("EXPERIMENT_RUNS"), DEFAULT_EXPERIMENT_RUNS
        ),
        max_tokens=_parse_positive_int("MAX_TOKENS", os.getenv("MAX_TOKENS"), DEFAULT_MAX_TOKENS),
        max_tool_iterations=_parse_positive_int(
            "MAX_TOOL_ITERATIONS", os.getenv("MAX_TOOL_ITERATIONS"), DEFAULT_MAX_TOOL_ITERATIONS
        ),
        langfuse_secret_key=_clean("LANGFUSE_SECRET_KEY"),
        langfuse_public_key=_clean("LANGFUSE_PUBLIC_KEY"),
        langfuse_base_url=_clean("LANGFUSE_BASE_URL"),
        langfuse_verify_tls=_parse_bool(os.getenv("LANGFUSE_VERIFY_TLS"), True),
    )


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line. Structured fields go in ``extra={"fields": {...}}``."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": redact(record.getMessage()),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                payload[key] = redact(value) if isinstance(value, str) else value
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def setup_logging(level: str | int | None = None) -> None:
    """Configure root logging with JSON output on stderr."""
    resolved = level or os.getenv("LOG_LEVEL", "INFO")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(resolved)
    # The HTTP client logs full request lines at DEBUG/INFO; keep it quiet.
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
