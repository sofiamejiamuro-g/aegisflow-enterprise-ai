"""OpenTelemetry distributed tracing & LLM FinOps cost accounting for AegisFlow.

Instruments every agent turn with real OpenTelemetry spans (`guardrail.ingress`,
`agent.route`, `mcp.rag_search`, `mcp.core_ops`, `llm.synthesize`, `guardrail.egress`)
and produces a structured `TurnTraceSummary` containing:
- `trace_id` (standard 32-hex OTel trace identifier for Cloud Trace correlation)
- Per-step span latencies (`duration_ms`) and status (`OK` / `ERROR`)
- Streaming Time-To-First-Token (`ttft_ms`), total turn latency (`total_latency_ms`), and effective output throughput (`tokens_per_sec`)
- Token breakdown (`prompt_tokens`, `cached_tokens`, `completion_tokens`)
- Estimated per-turn FinOps USD cost (`cost_usd`) reflecting Vertex AI's 90% cached-read discount
"""

import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from pydantic import BaseModel, Field

_OTEL_INITIALIZED = False


@dataclass(frozen=True)
class ModelPricing:
    """Reference Vertex AI token rates in USD per 1,000,000 tokens (FinOps modeling)."""

    input_per_1m: float
    cached_input_per_1m: float  # Vertex AI 90% discount on explicit/implicit KV cache hits
    output_per_1m: float


MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(
        input_per_1m=0.30,
        cached_input_per_1m=0.03,
        output_per_1m=2.50,
    ),
    "gemini-4-argon": ModelPricing(
        input_per_1m=2.50,
        cached_input_per_1m=0.25,
        output_per_1m=15.00,
    ),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Estimate USD cost for one LLM call, applying the 90% cached-token discount."""
    pricing = MODEL_PRICING_TABLE.get(model, MODEL_PRICING_TABLE["gemini-3.8-flash"])
    safe_cached = max(0, min(cached_tokens, prompt_tokens))
    non_cached_input = max(0, prompt_tokens - safe_cached)

    cost = (
        (non_cached_input / 1_000_000.0) * pricing.input_per_1m
        + (safe_cached / 1_000_000.0) * pricing.cached_input_per_1m
        + (max(0, completion_tokens) / 1_000_000.0) * pricing.output_per_1m
    )
    return round(cost, 6)


def compute_tokens_per_sec(completion_tokens: int, latency_ms: float) -> float:
    """Compute effective output throughput (`tokens/sec`) from completion tokens and latency.

    In multi-tool, non-streaming ADK turns, `total_latency_ms` represents the end-to-end
    turn duration; returning `completion_tokens / (latency_ms / 1000.0)` gives an honest,
    monotonic effective output rate without division-by-near-zero distortion.
    """
    if completion_tokens <= 0 or latency_ms <= 0.0:
        return 0.0
    return round(completion_tokens / max(latency_ms / 1000.0, 1e-3), 2)


class SpanRecord(BaseModel):
    """Serializable summary of one OpenTelemetry span inside an agent turn."""

    name: str = Field(..., min_length=1)
    duration_ms: float = Field(..., ge=0.0)
    status: Literal["OK", "ERROR"] = "OK"
    attributes: dict[str, str | int | float | bool] = Field(default_factory=dict)


class TurnTraceSummary(BaseModel):
    """End-to-end observability & FinOps report attached to every agent response."""

    trace_id: str = Field(..., min_length=1)
    model: str = Field(default="gemini-3.8-flash")
    total_latency_ms: float = Field(..., ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    spans: list[SpanRecord] = Field(default_factory=list)


def init_otel_tracer(service_name: str = "aegisflow-agent-orchestrator") -> trace.Tracer:
    """Initialize a real OpenTelemetry TracerProvider once per process."""
    global _OTEL_INITIALIZED
    if not _OTEL_INITIALIZED:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if os.environ.get("OTEL_EXPORT_CONSOLE", "").lower() == "true":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _OTEL_INITIALIZED = True
    return trace.get_tracer(service_name)


class TurnTracer:
    """Per-request OTel span recorder & FinOps accumulator for one agent turn."""

    def __init__(self, model: str = "gemini-3.8-flash") -> None:
        self._tracer = init_otel_tracer()
        self._start_ts = time.perf_counter()
        self.trace_id: str = uuid.uuid4().hex
        self.model: str = model
        self.ttft_ms: float | None = None
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.completion_tokens: int = 0
        self.spans: list[SpanRecord] = []

    @contextmanager
    def span(
        self,
        name: str,
        **initial_attrs: str | float | bool,
    ) -> Iterator[dict[str, str | float | bool]]:
        """Record a timed OpenTelemetry span and collect its structured summary."""
        attrs: dict[str, str | float | bool] = dict(initial_attrs)
        start = time.perf_counter()
        status: Literal["OK", "ERROR"] = "OK"

        with self._tracer.start_as_current_span(name) as otel_span:
            # Capture the OTel hex trace ID on the first span if valid
            ctx = otel_span.get_span_context()
            if ctx.is_valid and ctx.trace_id:
                self.trace_id = f"{ctx.trace_id:032x}"
            try:
                yield attrs
            except Exception as exc:
                status = "ERROR"
                attrs["error.type"] = type(exc).__name__
                otel_span.record_exception(exc)
                raise
            finally:
                duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
                for key, val in attrs.items():
                    otel_span.set_attribute(key, val)
                otel_span.set_attribute("aegisflow.duration_ms", duration_ms)
                self.spans.append(
                    SpanRecord(
                        name=name,
                        duration_ms=duration_ms,
                        status=status,
                        attributes=attrs,
                    )
                )

    def record_llm_usage(
        self,
        *,
        model: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        ttft_ms: float | None = None,
    ) -> None:
        """Accumulate LLM token usage and optional streaming TTFT across sub-calls."""
        if model:
            self.model = model
        self.prompt_tokens += max(0, prompt_tokens)
        self.cached_tokens += max(0, cached_tokens)
        self.completion_tokens += max(0, completion_tokens)
        if ttft_ms is not None and self.ttft_ms is None:
            self.ttft_ms = round(max(0.0, ttft_ms), 2)

    def finalize(self) -> TurnTraceSummary:
        """Return the finalized end-to-end trace & FinOps cost report for this turn."""
        total_ms = round((time.perf_counter() - self._start_ts) * 1000.0, 2)
        tok_per_sec = compute_tokens_per_sec(self.completion_tokens, total_ms)
        cost = estimate_cost_usd(
            model=self.model,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            cached_tokens=self.cached_tokens,
        )
        return TurnTraceSummary(
            trace_id=self.trace_id,
            model=self.model,
            total_latency_ms=total_ms,
            ttft_ms=self.ttft_ms,
            prompt_tokens=self.prompt_tokens,
            cached_tokens=self.cached_tokens,
            completion_tokens=self.completion_tokens,
            tokens_per_sec=tok_per_sec,
            cost_usd=cost,
            spans=list(self.spans),
        )
