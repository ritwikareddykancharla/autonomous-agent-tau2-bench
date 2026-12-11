"""Generate doc/architecture.excalidraw for Autonomous Agent on tau2-bench."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_ORANGE,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)


def build() -> Diagram:
    d = Diagram()
    d.title(
        "Policy-Gated Autonomous Agent on tau2-bench (Retail, Airline & Telecom)",
        "Compiled State-Graph · Official MCP Read/Write Tool Boundary · Durable HITL Approval Gate · OpenTelemetry Tracing",
        x=48,
        y=20,
    )

    # Row 1: Ingress + Reasoning + Policy/HITL Control Plane
    d.group(48, 120, 260, 270, "Ingress & Live API", color=STROKE_BLUE)
    d.box(
        "user",
        70,
        162,
        216,
        88,
        "Customer Request\nRetail · Airline · Telecom\n(POST /api/run)",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=14,
    )
    d.box(
        "human",
        70,
        280,
        216,
        88,
        "Human Reviewer Gate\nApprove or Reject Write\n(POST /api/approve)",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
        size=14,
    )

    d.group(360, 120, 480, 270, "Compiled LangGraph StateGraph (graph.py + SqliteSaver)", color=STROKE_GREEN)
    d.box(
        "planner",
        382,
        162,
        204,
        88,
        "1. plan_and_read\nBedrock Claude Haiku 4.5\nRead/Device MCP Only",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=14,
    )
    d.box(
        "policy",
        614,
        162,
        204,
        88,
        "2. policy_verify\npolicy_engine.py\n24h · Auth · Overdue Rules",
        bg=BG_ORANGE,
        stroke=STROKE_YELLOW,
        size=14,
    )
    d.box(
        "hitl",
        382,
        280,
        204,
        88,
        "3. human_approval_gate\nlanggraph interrupt()\nCommand(resume=...)",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
        size=14,
    )
    d.box(
        "deny",
        614,
        280,
        204,
        88,
        "5. verify_post_state\nDB & Device Invariants\nSelf-Correct / Escalate",
        bg=BG_RED,
        stroke=RED,
        size=14,
        dashed=True,
        text_color=RED,
    )

    # Right: Official MCP SDK Boundary
    d.group(892, 120, 310, 270, "MCP Tool Boundary (mcp_server.py)", color=STROKE_VIOLET)
    d.box(
        "mcp_read",
        914,
        162,
        266,
        88,
        "Read-Only & Device Tools\nget_order · get_reservation\ninspect_user_device · toggle_*",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
        size=14,
    )
    d.box(
        "mcp_write",
        914,
        280,
        266,
        88,
        "Idempotent Write Gate\nsha256(run|tool|args) key\ncancel · refund · rebook · resume",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=14,
    )

    # Bottom Row: Domain State + Durable Checkpoints + OpenTelemetry & Grading
    d.group(48, 440, 1154, 152, "Durable State, Sandbox Databases & Observability", color=GRAY)
    d.box(
        "ckdb",
        70,
        482,
        260,
        88,
        "Checkpoint Store\nSQLite WAL + Portable Token\nZero-Loss Pause / Resume",
        bg=BG_GRAY,
        size=14,
    )
    d.box(
        "otel",
        376,
        482,
        320,
        88,
        "OpenTelemetry Tracer (telemetry.py)\npolicy.load · llm.converse · policy.verify\nhitl.approval_gate · mcp.tool.call",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=14,
    )
    d.box(
        "dbs",
        742,
        482,
        438,
        88,
        "tau2-bench Sandboxed DBs + Dual-Control Device\nRetail (orders/products) · Airline (flights/res) · Telecom (lines/phone)\nDeterministic SHA-256 State Hash & pass^k Grader",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
        size=14,
    )

    # Clean non-crossing orthogonal arrows
    d.arrow([(286, 206), (382, 206)], start="user", end="planner", label="task", label_at=(314, 184))
    d.arrow([(586, 206), (614, 206)], start="planner", end="policy")
    d.arrow([(716, 250), (716, 280)], start="policy", end="deny", label="deny", label_at=(724, 255), color=RED)
    d.arrow([(614, 224), (586, 224), (586, 280)], start="policy", end="hitl", label="write ok", label_at=(518, 255))
    d.arrow([(286, 324), (382, 324)], start="human", end="hitl", label="approve / reject", label_at=(290, 330), both=True)
    d.arrow([(818, 206), (914, 206)], start="policy", end="mcp_read", label="read", label_at=(848, 184), color=STROKE_GREEN)
    d.arrow([(484, 368), (484, 412), (1047, 412), (1047, 368)], start="hitl", end="mcp_write", label="approved token", label_at=(700, 390), color=STROKE_BLUE)
    d.arrow([(200, 368), (200, 482)], start="human", end="ckdb", label="persist", label_at=(208, 415), dashed=True)
    d.arrow([(536, 390), (536, 482)], start=None, end="otel", label="spans", label_at=(544, 422), color=STROKE_VIOLET, dashed=True)
    d.arrow([(1047, 368), (1047, 482)], start="mcp_write", end="dbs", label="snapshot diff", label_at=(1055, 422), color=STROKE_GREEN)

    return d


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    excal_path = out_dir / "architecture.excalidraw"
    build().save(str(excal_path))
    print(f"Wrote {excal_path}")


if __name__ == "__main__":
    main()
