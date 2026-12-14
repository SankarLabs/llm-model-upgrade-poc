"""Optional Langfuse observability for experiment executions.

This module is deliberately independent of the Anthropic API code: it consumes
already-captured data (an ``ExecutionRecord`` and a ``ConversationResult``) and
emits Langfuse traces/spans. The experiment still runs fully when Langfuse is
not configured or not installed.

Design notes:

* Uses the installed Langfuse v3-style OpenTelemetry SDK
  (``start_as_current_observation`` / ``start_observation`` / ``get_trace_url``).
* Each experiment execution becomes one trace: a root span with one
  ``generation`` child per model turn and one ``tool`` child per tool call.
* Only visible prompt/response text is traced. API keys are redacted via
  :func:`config.redact`. We do **not** trace hidden model reasoning, and nothing
  here implies Langfuse captures a model's private chain of thought.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Protocol

from config import Settings, redact

logger = logging.getLogger("tracing")

# Cap traced text length so large responses don't bloat traces.
_MAX_TEXT = 4000


def _clip(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    safe = redact(text) or ""
    return safe if len(safe) <= _MAX_TEXT else safe[:_MAX_TEXT] + "...[truncated]"


class Tracer(Protocol):
    """Protocol implemented by both the real and the no-op tracer."""

    enabled: bool

    def trace_execution(self, *, record: Any, result: Any, prompt_version: str) -> tuple[Optional[str], Optional[str]]:
        """Emit a trace for one execution; return (trace_id, trace_url)."""
        ...

    def flush(self) -> None:
        """Flush any buffered trace data."""
        ...


class NullTracer:
    """No-op tracer used when Langfuse is disabled or unavailable."""

    enabled = False

    def trace_execution(self, *, record: Any, result: Any, prompt_version: str) -> tuple[Optional[str], Optional[str]]:
        return None, None

    def flush(self) -> None:
        return None


class LangfuseTracer:
    """Emit one Langfuse trace per execution using the installed SDK."""

    enabled = True

    def __init__(self, client: Any) -> None:
        self._client = client

    def trace_execution(self, *, record: Any, result: Any, prompt_version: str) -> tuple[Optional[str], Optional[str]]:
        trace_id: Optional[str] = None
        try:
            trace_metadata = {
                "combination": record.combination,
                "model_role": record.model_role,
                "model_id": record.model_id,
                "prompt_type": record.prompt_type,
                "prompt_version": prompt_version,
                "run_index": record.run_index,
            }
            with self._client.start_as_current_observation(
                name=f"execution:{record.combination}",
                as_type="span",
                input={"prompt_type": record.prompt_type, "prompt_version": prompt_version},
                metadata=trace_metadata,
            ) as root:
                self._add_turn_spans(root, record, result)
                self._add_tool_spans(root, result)
                root.update(
                    output={
                        "final_response": _clip(record.response_text),
                        "response_category": record.response_category,
                        "app_success": record.app_success,
                        "first_response_app_success": record.first_response_app_success,
                    },
                    metadata={
                        **trace_metadata,
                        "api_success": record.api_success,
                        "app_success": record.app_success,
                        "is_refusal": record.is_refusal,
                        "refusal_category": record.refusal_category,
                        "refusal_category_source": record.refusal_category_source,
                        "stop_reason": record.stop_reason,
                        "tool_call_count": record.tool_call_count,
                        "tool_success": record.tool_success,
                        "hit_max_iterations": record.hit_max_iterations,
                        "input_tokens": record.input_tokens,
                        "output_tokens": record.output_tokens,
                        "latency_s": record.latency_s,
                        "http_status": record.http_status,
                        "error_type": record.error_type,
                    },
                    level="ERROR" if not record.api_success else "DEFAULT",
                    status_message=redact(record.error_message) if record.error_message else None,
                )
                trace_id = self._client.get_current_trace_id()
        except Exception as exc:  # pragma: no cover - observability must never break the run
            logger.warning("langfuse_trace_failed", extra={"fields": {"error_type": type(exc).__name__}})
            return None, None

        url = None
        try:
            url = self._client.get_trace_url(trace_id=trace_id) if trace_id else None
        except Exception:  # pragma: no cover
            url = None
        return trace_id, url

    def _add_turn_spans(self, root: Any, record: Any, result: Any) -> None:
        for i, turn in enumerate(getattr(result, "turns", []) or [], start=1):
            message = turn.message
            usage = getattr(message, "usage", None)
            usage_details = None
            if usage is not None:
                usage_details = {
                    "input": getattr(usage, "input_tokens", 0) or 0,
                    "output": getattr(usage, "output_tokens", 0) or 0,
                }
            text = self._message_text(message)
            gen = root.start_observation(
                name=f"model_call_{i}",
                as_type="generation",
                model=record.model_id,
                input={"turn": i, "prompt_type": record.prompt_type},
                output=_clip(text),
                usage_details=usage_details,
                metadata={
                    "stop_reason": getattr(message, "stop_reason", None),
                    "http_status": getattr(turn, "http_status", None),
                    "latency_s": round(getattr(turn, "latency_s", 0.0), 4),
                },
            )
            gen.end()

    def _add_tool_spans(self, root: Any, result: Any) -> None:
        for te in getattr(result, "tool_executions", []) or []:
            data = te.to_dict() if hasattr(te, "to_dict") else dict(te)
            span = root.start_observation(
                name=f"tool:{data.get('tool_name')}",
                as_type="tool",
                input=data.get("tool_input"),
                output=data.get("output") if data.get("success") else data.get("error"),
                level="DEFAULT" if data.get("success") else "ERROR",
                status_message=None if data.get("success") else data.get("error"),
                metadata={
                    "iteration": data.get("iteration"),
                    "success": data.get("success"),
                    "latency_s": data.get("latency_s"),
                },
            )
            span.end()

    @staticmethod
    def _message_text(message: Any) -> str:
        parts = []
        for block in getattr(message, "content", None) or []:
            if getattr(block, "type", None) == "text" and getattr(block, "text", None):
                parts.append(block.text)
        return "".join(parts)

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception:  # pragma: no cover
            logger.warning("langfuse_flush_failed")


def build_tracer(settings: Settings) -> Tracer:
    """Return a :class:`LangfuseTracer` if configured, else a :class:`NullTracer`.

    Never raises: any import or initialization problem logs a warning and falls
    back to the no-op tracer so experiments keep working.
    """
    if not settings.langfuse_enabled:
        logger.info("langfuse_disabled")
        return NullTracer()

    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning("langfuse_not_installed")
        return NullTracer()

    client_kwargs: dict[str, Any] = dict(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_base_url or None,
        mask=_langfuse_mask,
    )
    # Opt-in TLS bypass for self-hosted instances with a self-signed certificate.
    # This must cover BOTH transports Langfuse uses: the ingestion/REST client
    # (httpx) and the OpenTelemetry OTLP span exporter (requests), otherwise span
    # data silently fails to export even though auth checks pass.
    if not settings.langfuse_verify_tls:
        try:
            import httpx

            client_kwargs["httpx_client"] = httpx.Client(verify=False, timeout=30)
        except ImportError:  # pragma: no cover - httpx ships with langfuse
            logger.warning("langfuse_httpx_unavailable")

        exporter = _build_insecure_span_exporter(settings)
        if exporter is not None:
            client_kwargs["span_exporter"] = exporter
        logger.warning("langfuse_tls_verification_disabled")

    try:
        client = Langfuse(**client_kwargs)
    except Exception as exc:
        logger.warning("langfuse_init_failed", extra={"fields": {"error_type": type(exc).__name__}})
        return NullTracer()

    logger.info("langfuse_enabled", extra={"fields": {"base_url": settings.langfuse_base_url}})
    return LangfuseTracer(client)


def _build_insecure_span_exporter(settings: Settings) -> Any:
    """Build an OTLP span exporter that skips TLS verification.

    Mirrors Langfuse's own exporter construction (endpoint + Basic auth) but uses
    a ``requests`` session with ``verify=False``, so span data can reach a
    self-hosted instance that presents a self-signed certificate. Returns ``None``
    if the required packages are unavailable (tracing then falls back to the
    default exporter).
    """
    try:
        import base64

        import requests
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:  # pragma: no cover - ships with langfuse
        logger.warning("langfuse_otlp_exporter_unavailable")
        return None

    base_url = (settings.langfuse_base_url or "").rstrip("/")
    if not base_url:
        return None

    auth = base64.b64encode(
        f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode("utf-8")
    ).decode("ascii")

    # Silence the per-request "InsecureRequestWarning" noise from urllib3.
    try:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except Exception:  # pragma: no cover
        pass

    session = requests.Session()
    exporter = OTLPSpanExporter(
        endpoint=f"{base_url}/api/public/otel/v1/traces",
        headers={
            "Authorization": f"Basic {auth}",
            "x-langfuse-sdk-name": "python",
            "x-langfuse-public-key": settings.langfuse_public_key or "",
            "x-langfuse-ingestion-version": "4",
        },
        session=session,
    )
    # The OTLP transport forces ``session.verify = True`` during construction
    # (it cannot be passed False through the public API). Because it mutates the
    # same session object we hold, we flip it back off here so span export skips
    # verification for this trusted self-hosted instance.
    session.verify = False
    return exporter


def _langfuse_mask(*, data: Any) -> Any:
    """Langfuse mask callback: redact secrets from any string payload."""
    if isinstance(data, str):
        return redact(data)
    if isinstance(data, dict):
        return {k: _langfuse_mask(data=v) for k, v in data.items()}
    if isinstance(data, list):
        return [_langfuse_mask(data=v) for v in data]
    return data
