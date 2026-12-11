"""AWS Lambda Function URL / CloudFront /api/* entrypoint for live Bedrock tau2-bench runs."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from tau2_agent.agent import Tau2AgentRunner
from tau2_agent.config import AWS_REGION, BEDROCK_MODEL_ID, REPO_ROOT
from tau2_agent.domains import load_tasks_30
from tau2_agent.mcp_server import MCP_SDK_AVAILABLE


def _resp(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json; charset=utf-8",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
            "Cache-Control": "no-store",
        },
        "body": json.dumps(body, default=str),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded") and raw:
        raw = base64.b64decode(raw).decode("utf-8")
    return json.loads(raw) if raw else {}


def handler(event: dict[str, Any], context: Any = None, *, runner: Tau2AgentRunner | None = None) -> dict[str, Any]:
    http = event.get("requestContext", {}).get("http", {})
    method = str(http.get("method") or event.get("httpMethod") or "GET").upper()
    path = str(http.get("path") or event.get("rawPath") or event.get("path") or "/")

    if method == "OPTIONS":
        return _resp(200, {"ok": True})

    if method == "GET" and path.rstrip("/") in {"", "/api/health", "/health"}:
        return _resp(
            200,
            {
                "status": "ok",
                "service": "tau2-agent-api-origin",
                "model_id": BEDROCK_MODEL_ID,
                "region": AWS_REGION,
                "mcp_sdk_available": MCP_SDK_AVAILABLE,
                "live_bedrock_enabled": False,
                "tasks_loaded": len(load_tasks_30()),
            },
        )

    if method == "GET" and path.rstrip("/") == "/api/tasks":
        tasks = load_tasks_30()
        return _resp(
            200,
            {
                "count": len(tasks),
                "tasks": [
                    {
                        "task_id": t["task_id"],
                        "source_task_id": t["source_task_id"],
                        "domain": t["domain"],
                        "title": t["title"],
                        "customer_prompt": t["customer_prompt"],
                        "expected_policy_outcome": t["expected_policy_outcome"],
                    }
                    for t in tasks
                ],
            },
        )

    if method == "GET" and path.rstrip("/") == "/api/results":
        for p in (REPO_ROOT / "ui" / "data" / "results.json", Path("/var/task/ui/data/results.json")):
            if p.exists():
                return _resp(200, json.loads(p.read_text(encoding="utf-8")))
        return _resp(404, {"error": "results.json not found"})

    if method == "POST" and path.rstrip("/") == "/api/run":
        if runner is None:
            return _resp(
                403,
                {
                    "error": (
                        "Live AWS Bedrock execution is disabled on the public deployment to prevent "
                        "unauthenticated credit usage. Replay any of the 30 recorded tau2-bench "
                        "trajectories in the workbench or run locally with your own AWS credentials."
                    )
                },
            )
        try:
            body = _parse_body(event)
            task_id = str(body.get("task_id", "")).strip()
            arm = str(body.get("arm", "production")).strip().lower()
            temperature = float(body.get("temperature", 0.15))
            if arm not in {"production", "baseline"}:
                return _resp(400, {"error": "arm must be 'production' or 'baseline'"})
            result = runner.run_task(
                task_id,
                arm=arm,
                temperature=temperature,
                auto_approve_decision=None,
            )
            return _resp(200, result)
        except KeyError as exc:
            return _resp(404, {"error": str(exc)})
        except Exception as exc:
            status = 429 if "ThrottlingException" in str(exc) or "Portfolio budget" in str(exc) else 500
            return _resp(status, {"error": str(exc)})

    if method == "POST" and path.rstrip("/") == "/api/approve":
        if runner is None:
            return _resp(
                403,
                {
                    "error": (
                        "Live AWS Bedrock checkpoint resume is disabled on the public deployment to "
                        "prevent unauthenticated credit usage."
                    )
                },
            )
        try:
            body = _parse_body(event)
            checkpoint_id = str(body.get("checkpoint_id", "")).strip()
            decision = str(body.get("decision", "")).strip().lower()
            reviewer_note = str(body.get("reviewer_note", ""))
            checkpoint_payload = body.get("checkpoint_payload")
            if not checkpoint_id or decision not in {"approve", "reject"}:
                return _resp(400, {"error": "checkpoint_id and decision ('approve'|'reject') are required"})
            result = runner.approve_checkpoint(
                checkpoint_id=checkpoint_id,
                decision=decision,
                reviewer_note=reviewer_note,
                checkpoint_payload=checkpoint_payload,
            )
            return _resp(200, result)
        except KeyError as exc:
            return _resp(404, {"error": str(exc)})
        except Exception as exc:
            status = 429 if "ThrottlingException" in str(exc) or "Portfolio budget" in str(exc) else 500
            return _resp(status, {"error": str(exc)})

    return _resp(404, {"error": f"Route not found: {method} {path}"})
