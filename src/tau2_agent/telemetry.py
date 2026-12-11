"""OpenTelemetry per-step tracing for multi-turn reasoning, MCP calls, policy checks, and HITL gates."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


class ListSpanExporter(SpanExporter):
    """In-memory OpenTelemetry SpanExporter capturing structured per-step spans for UI & benchmarks."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    def export(self, spans: Any) -> SpanExportResult:
        for sp in spans:
            self.spans.append(self._serialize(sp))
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    @staticmethod
    def _serialize(sp: ReadableSpan) -> dict[str, Any]:
        start_ns = sp.start_time or 0
        end_ns = sp.end_time or start_ns
        duration_ms = round((end_ns - start_ns) / 1_000_000.0, 2)
        ctx = sp.get_span_context()
        parent_id = f"{sp.parent.span_id:016x}" if sp.parent else None
        attrs = {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in (sp.attributes or {}).items()}
        return {
            "name": sp.name,
            "trace_id": f"{ctx.trace_id:032x}",
            "span_id": f"{ctx.span_id:016x}",
            "parent_span_id": parent_id,
            "start_ms": round(start_ns / 1_000_000.0, 2),
            "duration_ms": duration_ms,
            "status": sp.status.status_code.name,
            "attributes": attrs,
        }


class RunTelemetry:
    """Isolated per-run OpenTelemetry tracer producing real OTel spans without global state leaks."""

    def __init__(self, run_id: str, domain: str, arm: str, task_id: str) -> None:
        self.run_id = run_id
        self.domain = domain
        self.arm = arm
        self.task_id = task_id
        self.exporter = ListSpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("tau2_agent")

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
        with self.tracer.start_as_current_span(name) as sp:
            sp.set_attribute("run.id", self.run_id)
            sp.set_attribute("tau2.domain", self.domain)
            sp.set_attribute("tau2.arm", self.arm)
            sp.set_attribute("tau2.task_id", self.task_id)
            for k, v in (attributes or {}).items():
                if v is not None:
                    sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
            yield sp

    def export_spans(self) -> list[dict[str, Any]]:
        return list(self.exporter.spans)

    def summarize_bottlenecks(self) -> dict[str, Any]:
        by_stage: dict[str, float] = {}
        counts: dict[str, int] = {}
        for sp in self.exporter.spans:
            if sp["name"] == "agent.run":
                continue
            stage = sp["name"]
            by_stage[stage] = round(by_stage.get(stage, 0.0) + float(sp["duration_ms"]), 2)
            counts[stage] = counts.get(stage, 0) + 1
        return {"stage_ms": by_stage, "stage_counts": counts, "total_spans": len(self.exporter.spans)}
