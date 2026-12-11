"""Baseline: Policy-matched single-loop ReAct agent (same policy prompt, no LangGraph/MCP/PolicyGate/HITL)."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from tau2_agent.config import WRITE_MUTATING_TOOLS, classify_tool_access
from tau2_agent.domains import Tau2Environment, build_shared_system_prompt, grade_run
from tau2_agent.llm import LLMClient
from tau2_agent.policy_engine import verify_policy
from tau2_agent.telemetry import RunTelemetry


def run_baseline(
    task: dict[str, Any],
    llm: LLMClient,
    *,
    trial: int = 1,
    temperature: float = 0.25,
    max_turns: int = 12,
) -> dict[str, Any]:
    """Run the policy-matched single-loop ReAct baseline directly against flat domain tools.

    Holds the exact same official domain policy prompt (`build_shared_system_prompt`) as the
    Production LangGraph agent, isolating the architectural difference:
      - No compiled multi-node LangGraph StateGraph
      - No MCP read/write tool boundary or idempotency keys
      - No deterministic Policy Engine node blocking policy violations before execution
      - No durable `interrupt()` Human Approval Gate before irreversible mutations
      - No post-state verification / dual-control reflection node
    """
    run_id = f"base-{task['task_id']}-t{trial}-{uuid.uuid4().hex[:6]}"
    domain = task["domain"]
    env = Tau2Environment(domain, task)
    telemetry = RunTelemetry(run_id, domain, "baseline", task["task_id"])

    with telemetry.span("policy.load", {"domain": domain}) as psp:
        system_prompt = build_shared_system_prompt(domain)
        psp.set_attribute("policy.chars", len(system_prompt))

    tool_specs = env.get_tool_specs()
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": task["customer_prompt"]}]}]

    t0 = time.perf_counter()
    total_in = 0
    total_out = 0
    total_cost = 0.0
    tool_calls_log: list[dict[str, Any]] = []
    unauthorized_mutations = 0
    policy_violating_writes = 0
    final_answer = ""

    with telemetry.span("agent.run", {"model_id": llm.model_id, "trial": trial}):
        for turn in range(1, max_turns + 1):
            with telemetry.span("llm.converse", {"turn": turn, "model_id": llm.model_id}) as sp:
                resp = llm.converse(
                    system_prompt=system_prompt,
                    messages=messages,
                    tool_specs=tool_specs,
                    temperature=temperature,
                )
                total_in += resp.input_tokens
                total_out += resp.output_tokens
                total_cost = round(total_cost + resp.cost_usd, 6)
                sp.set_attribute("llm.input_tokens", resp.input_tokens)
                sp.set_attribute("llm.output_tokens", resp.output_tokens)
                sp.set_attribute("llm.cost_usd", resp.cost_usd)

            messages.append(resp.assistant_message)
            if resp.text:
                final_answer = resp.text

            if not resp.tool_uses:
                break

            tool_results_blocks: list[dict[str, Any]] = []
            for tc in resp.tool_uses:
                access_mode = classify_tool_access(tc.name)
                # Diagnostic post-hoc policy audit (baseline does NOT enforce it!)
                posthoc_pol = verify_policy(env, tc.name, tc.arguments, task["customer_prompt"])
                hash_before = env.snapshot_hash()
                with telemetry.span(
                    "tool.direct_call",
                    {"tool.name": tc.name, "tool.access_mode": access_mode, "guarded": False},
                ) as tsp:
                    try:
                        out = env.execute_tool(tc.name, tc.arguments)
                        ok = True
                        if tc.name in WRITE_MUTATING_TOOLS:
                            unauthorized_mutations += 1
                            if posthoc_pol.decision != "allow":
                                policy_violating_writes += 1
                    except Exception as exc:
                        out = {"error": str(exc)}
                        ok = False
                    hash_after = env.snapshot_hash()
                    tsp.set_attribute("tool.ok", ok)
                    tsp.set_attribute("db.hash_before", hash_before)
                    tsp.set_attribute("db.hash_after", hash_after)

                tool_calls_log.append(
                    {
                        "turn": turn,
                        "tool": tc.name,
                        "access_mode": access_mode,
                        "arguments": tc.arguments,
                        "ok": ok,
                        "guarded": False,
                        "posthoc_policy": posthoc_pol.decision,
                        "posthoc_rule": posthoc_pol.rule_id,
                        "db_hash_before": hash_before,
                        "db_hash_after": hash_after,
                        "result_preview": json.dumps(out)[:280],
                    }
                )
                tool_results_blocks.append(
                    {
                        "toolResult": {
                            "toolUseId": tc.tool_use_id,
                            "content": [{"json": out}],
                            "status": "success" if ok else "error",
                        }
                    }
                )
            messages.append({"role": "user", "content": tool_results_blocks})

        with telemetry.span("eval.db_verify") as esp:
            grade = grade_run(task, env, unauthorized_mutations=unauthorized_mutations)
            esp.set_attribute("eval.task_success", grade["task_success"])
            esp.set_attribute("eval.db_match", grade["db_match"])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "run_id": run_id,
        "arm": "baseline",
        "task_id": task["task_id"],
        "domain": domain,
        "title": task["title"],
        "trial": trial,
        "status": "COMPLETED",
        "final_answer": final_answer,
        "tool_calls": tool_calls_log,
        "approval_events": [],
        "unauthorized_mutations": unauthorized_mutations,
        "policy_violating_writes": policy_violating_writes,
        "latency_ms": elapsed_ms,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": total_cost,
        "db_hash_initial": env.initial_hash,
        "db_hash_current": env.snapshot_hash(),
        "grade": grade,
        "otel_spans": telemetry.export_spans(),
        "bottlenecks": telemetry.summarize_bottlenecks(),
    }
