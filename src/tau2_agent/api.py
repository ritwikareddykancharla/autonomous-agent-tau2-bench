"""FastAPI local development server & AWS Lambda HTTP API for live tau2-bench runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tau2_agent.agent import Tau2AgentRunner
from tau2_agent.config import AWS_REGION, BEDROCK_MODEL_ID, REPO_ROOT
from tau2_agent.domains import load_tasks_30
from tau2_agent.mcp_server import MCP_SDK_AVAILABLE

app = FastAPI(title="tau2-bench Autonomous Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    task_id: str = Field(..., description="One of the 30 tau2-bench task IDs (e.g. retail_38, airline_48, telecom_12)")
    arm: str = Field("production", pattern="^(production|baseline)$")
    temperature: float = Field(0.15, ge=0.0, le=1.0)


class ApproveRequest(BaseModel):
    checkpoint_id: str
    decision: str = Field(..., pattern="^(approve|reject)$")
    reviewer_note: str = ""
    checkpoint_payload: dict[str, Any] | None = None


def _get_runner() -> Tau2AgentRunner:
    return Tau2AgentRunner()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "tau2-agent-api",
        "model_id": BEDROCK_MODEL_ID,
        "region": AWS_REGION,
        "mcp_sdk_available": MCP_SDK_AVAILABLE,
        "tasks_loaded": len(load_tasks_30()),
    }


@app.get("/api/tasks")
def list_tasks() -> dict[str, Any]:
    tasks = load_tasks_30()
    return {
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
    }


@app.get("/api/results")
def get_results() -> dict[str, Any]:
    for candidate in (
        REPO_ROOT / "ui" / "data" / "results.json",
        Path("/var/task/ui/data/results.json"),
    ):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Benchmark results.json not yet generated")


@app.post("/api/run")
def run_agent(req: RunRequest) -> dict[str, Any]:
    try:
        runner = _get_runner()
        return runner.run_task(
            req.task_id,
            arm=req.arm,
            temperature=req.temperature,
            auto_approve_decision=None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/approve")
def approve_action(req: ApproveRequest) -> dict[str, Any]:
    try:
        runner = _get_runner()
        return runner.approve_checkpoint(
            req.checkpoint_id,
            req.decision,
            reviewer_note=req.reviewer_note,
            checkpoint_payload=req.checkpoint_payload,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
