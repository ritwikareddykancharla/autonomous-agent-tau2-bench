"""Offline tests for OpenTelemetry tracing, pass^k math, and Lambda HTTP API handler."""
from __future__ import annotations

import json
from pathlib import Path

from tau2_agent.agent import Tau2AgentRunner, aggregate_arm_metrics, pass_at_k, pass_hat_k
from tau2_agent.graph import CheckpointStore
from tau2_agent.lambda_handler import handler
from tau2_agent.llm import ScriptedMockLLM


def test_pass_hat_k_and_pass_at_k_math() -> None:
    # 3/3 successes -> pass^1=1, pass^2=1, pass^3=1
    assert pass_hat_k(3, 3, 1) == 1.0
    assert pass_hat_k(3, 3, 2) == 1.0
    assert pass_hat_k(3, 3, 3) == 1.0
    # 2/3 successes -> pass^1=2/3, pass^2=1/3, pass^3=0, pass@1=2/3
    assert round(pass_hat_k(3, 2, 1), 4) == 0.6667
    assert round(pass_hat_k(3, 2, 2), 4) == 0.3333
    assert pass_hat_k(3, 2, 3) == 0.0
    assert round(pass_at_k(3, 2, 1), 4) == 0.6667
    # 1/3 successes -> pass^1=1/3, pass^2=0, pass^3=0
    assert round(pass_hat_k(3, 1, 1), 4) == 0.3333
    assert pass_hat_k(3, 1, 2) == 0.0
    assert pass_hat_k(3, 1, 3) == 0.0


def test_aggregate_arm_metrics_computes_domain_breakdown() -> None:
    dummy_runs = []
    for dom, ok_list in (("retail", [True, True, True]), ("airline", [True, False, False]), ("telecom", [True, True, False])):
        for trial, ok in enumerate(ok_list, 1):
            dummy_runs.append(
                {
                    "task_id": f"{dom}_0",
                    "domain": dom,
                    "title": f"{dom} sample",
                    "trial": trial,
                    "unauthorized_mutations": 0,
                    "policy_violating_writes": 0,
                    "approval_events": [{}] if ok else [],
                    "latency_ms": 100.0 * trial,
                    "cost_usd": 0.002,
                    "grade": {"task_success": ok, "policy_ok": ok, "tool_accuracy": 1.0 if ok else 0.0},
                }
            )
    agg = aggregate_arm_metrics(dummy_runs, k_max=3)
    assert agg["total_runs"] == 9
    assert agg["domains"]["retail"]["pass_hat_3_pct"] == 100.0
    assert agg["domains"]["airline"]["pass_hat_3_pct"] == 0.0
    assert agg["domains"]["telecom"]["pass_hat_2_pct"] == 33.3


def test_lambda_handler_health_tasks_and_stateless_hitl_resume(tmp_path: Path) -> None:
    # 1. GET /api/health
    r_health = handler({"requestContext": {"http": {"method": "GET", "path": "/api/health"}}})
    assert r_health["statusCode"] == 200
    body_h = json.loads(r_health["body"])
    assert body_h["status"] == "ok"
    assert body_h["tasks_loaded"] == 30

    # 2. GET /api/tasks
    r_tasks = handler({"requestContext": {"http": {"method": "GET", "path": "/api/tasks"}}})
    assert r_tasks["statusCode"] == 200
    assert json.loads(r_tasks["body"])["count"] == 30

    # 3. POST /api/run -> PENDING_APPROVAL
    llm = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Daiki", "last_name": "Sanchez", "zip": "46236"}}]},
            {"tool_uses": [{"name": "cancel_pending_order", "arguments": {"order_id": "#W9348897", "reason": "no longer needed"}}]},
            {"text": "Cancelled pending order #W9348897."},
        ]
    )
    runner1 = Tau2AgentRunner(llm=llm, store=CheckpointStore(tmp_path / "container1.db"))
    r_run = handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/run"}},
            "body": json.dumps({"task_id": "retail_38", "arm": "production"}),
        },
        runner=runner1,
    )
    assert r_run["statusCode"] == 200
    paused = json.loads(r_run["body"])
    assert paused["status"] == "PENDING_APPROVAL"
    assert len(paused["otel_spans"]) >= 4

    # 4. POST /api/approve on a DIFFERENT container DB using portable checkpoint_payload!
    runner2 = Tau2AgentRunner(llm=llm, store=CheckpointStore(tmp_path / "container2.db"))
    r_app = handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/approve"}},
            "body": json.dumps(
                {
                    "checkpoint_id": paused["checkpoint_id"],
                    "decision": "approve",
                    "checkpoint_payload": paused["checkpoint_payload"],
                }
            ),
        },
        runner=runner2,
    )
    assert r_app["statusCode"] == 200
    done = json.loads(r_app["body"])
    assert done["status"] == "COMPLETED"
    assert done["grade"]["task_success"] is True
    span_names = {s["name"] for s in done["otel_spans"]}
    assert {"policy.load", "llm.converse", "policy.verify", "hitl.approval_gate", "mcp.tool.call", "eval.db_verify"} <= span_names

    # 5. Tampered portable checkpoint signature must be rejected!
    tampered = dict(paused["checkpoint_payload"])
    tampered["sig"] = "0" * 64
    r_bad = handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/approve"}},
            "body": json.dumps(
                {
                    "checkpoint_id": "chk-missing-local",
                    "decision": "approve",
                    "checkpoint_payload": tampered,
                }
            ),
        },
        runner=runner2,
    )
    assert r_bad["statusCode"] == 500
    assert "HMAC" in r_bad["body"]
