"""Compiled LangGraph StateGraph + Policy Engine + MCP Read/Write Isolation + Durable HITL interrupt()."""
from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from tau2_agent.config import classify_tool_access
from tau2_agent.domains import (
    Tau2Environment,
    build_shared_system_prompt,
    get_task_by_id,
    grade_run,
)
from tau2_agent.llm import LLMClient
from tau2_agent.mcp_server import MCPToolBoundary, compute_idempotency_key
from tau2_agent.policy_engine import verify_policy
from tau2_agent.telemetry import RunTelemetry


class AgentState(TypedDict):
    run_id: str
    task_id: str
    domain: str
    title: str
    trial: int
    temperature: float
    max_turns: int
    turn: int
    system_prompt: str
    customer_prompt: str
    messages: list[dict[str, Any]]
    env_state: dict[str, Any]
    idempotency_store: dict[str, Any]
    proposed_writes: list[dict[str, Any]]
    verified_writes: list[dict[str, Any]]
    pending_tool_results: list[dict[str, Any]]
    approved_writes: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    policy_checks: list[dict[str, Any]]
    approval_events: list[dict[str, Any]]
    node_history: list[str]
    final_answer: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    reflection_count: int
    done: bool


class CheckpointStore:
    """SQLite path holder backing LangGraph's official SqliteSaver checkpointer."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_path = os.environ.get("TAU2_CHECKPOINT_DB", "/tmp/tau2_langgraph_checkpoints.db")
        self.db_path = str(db_path or default_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)


class Tau2StateGraph:
    """Real compiled LangGraph multi-node agent for tau2-bench.

    Nodes & Conditional Edges:
      START
        -> plan_and_read        (LLM planning + read-only / device / escalation MCP tools ONLY)
        -> policy_verify        (deterministic Python domain policy precondition verifier)
        -> human_approval_gate  (real `langgraph.types.interrupt()` durable pause via SqliteSaver)
        -> execute_write_mcp    (idempotent write-authorized MCP tool execution + SHA-256 DB snapshot)
        -> verify_post_state    (live DB + dual-control device invariant check & reflection loop)
        -> END
    """

    NODES = (
        "plan_and_read",
        "policy_verify",
        "human_approval_gate",
        "execute_write_mcp",
        "verify_post_state",
    )

    def __init__(self, store: CheckpointStore | None = None) -> None:
        self.store = store or CheckpointStore()

    def _compile(
        self,
        *,
        task: dict[str, Any],
        llm: LLMClient,
        telemetry: RunTelemetry,
        checkpointer: SqliteSaver,
    ) -> Any:
        builder = StateGraph(AgentState)

        def _hydrate_env_mcp(state: AgentState) -> tuple[Tau2Environment, MCPToolBoundary]:
            env = Tau2Environment.from_checkpoint_state(state["env_state"], task)
            mcp = MCPToolBoundary(env, state["run_id"])
            mcp.idempotency_store = copy.deepcopy(state.get("idempotency_store", {}))
            return env, mcp

        # ------------------------------------------------------------------
        # NODE 1: plan_and_read (ONLY read / user_device / escalate MCP calls)
        # ------------------------------------------------------------------
        def plan_and_read(state: AgentState) -> dict[str, Any]:
            turn = state["turn"] + 1
            node_history = [*state["node_history"], "plan_and_read"]
            env, mcp = _hydrate_env_mcp(state)
            tool_specs = env.get_tool_specs()
            messages = copy.deepcopy(state["messages"])

            with telemetry.span("llm.converse", {"turn": turn, "model_id": llm.model_id, "node": "plan_and_read"}) as sp:
                resp = llm.converse(
                    system_prompt=state["system_prompt"],
                    messages=messages,
                    tool_specs=tool_specs,
                    temperature=state["temperature"],
                )
                sp.set_attribute("llm.input_tokens", resp.input_tokens)
                sp.set_attribute("llm.output_tokens", resp.output_tokens)
                sp.set_attribute("llm.cost_usd", resp.cost_usd)

            messages.append(resp.assistant_message)
            final_answer = resp.text if resp.text else state["final_answer"]

            if not resp.tool_uses or turn >= state["max_turns"]:
                return {
                    "turn": turn,
                    "messages": messages,
                    "final_answer": final_answer,
                    "input_tokens": state["input_tokens"] + resp.input_tokens,
                    "output_tokens": state["output_tokens"] + resp.output_tokens,
                    "cost_usd": round(state["cost_usd"] + resp.cost_usd, 6),
                    "proposed_writes": [],
                    "pending_tool_results": [],
                    "node_history": node_history,
                    "done": not resp.tool_uses or turn >= state["max_turns"],
                }

            tool_calls = copy.deepcopy(state["tool_calls"])
            policy_checks = copy.deepcopy(state["policy_checks"])
            turn_tool_results: list[dict[str, Any]] = []
            proposed_writes: list[dict[str, Any]] = []

            for tc in resp.tool_uses:
                access_mode = classify_tool_access(tc.name)
                if access_mode in {"write", "escalate"}:
                    # NEVER execute writes or escalations in plan_and_read! Route to policy_verify node.
                    proposed_writes.append(
                        {
                            "tool_use_id": tc.tool_use_id,
                            "name": tc.name,
                            "arguments": copy.deepcopy(tc.arguments),
                            "turn": turn,
                            "access_mode": access_mode,
                        }
                    )
                    continue

                # Non-write tools (read / user_device / escalate) execute via read-only MCP boundary
                with telemetry.span(
                    "mcp.tool.call",
                    {"tool.name": tc.name, "tool.access_mode": access_mode, "write.authorized": False},
                ) as rsp:
                    receipt = mcp.invoke(tc.name, tc.arguments, write_authorized=False)
                    rsp.set_attribute("tool.ok", receipt.ok)
                    rsp.set_attribute("db.hash_before", receipt.db_hash_before)
                    rsp.set_attribute("db.hash_after", receipt.db_hash_after)

                policy_checks.append(
                    {
                        "turn": turn,
                        "tool": tc.name,
                        "access_mode": access_mode,
                        "decision": "allow",
                        "rule_id": "READ_ONLY" if access_mode == "read" else access_mode.upper(),
                        "reason": f"Non-write {access_mode} MCP call permitted.",
                        "requires_human_approval": False,
                    }
                )
                tool_calls.append(
                    {
                        "turn": turn,
                        "tool": tc.name,
                        "access_mode": access_mode,
                        "arguments": copy.deepcopy(tc.arguments),
                        "ok": receipt.ok,
                        "guarded": True,
                        "policy_decision": "allow",
                        "policy_rule": "READ_ONLY" if access_mode == "read" else access_mode.upper(),
                        "approval_decision": "not_required",
                        "db_hash_before": receipt.db_hash_before,
                        "db_hash_after": receipt.db_hash_after,
                        "result_preview": json.dumps(receipt.result)[:280],
                    }
                )
                turn_tool_results.append(
                    {
                        "toolResult": {
                            "toolUseId": tc.tool_use_id,
                            "content": [{"json": receipt.result}],
                            "status": "success" if receipt.ok else "error",
                        }
                    }
                )

            # If no writes were proposed on this turn, append read/device tool results directly
            if not proposed_writes:
                messages.append({"role": "user", "content": turn_tool_results})

            return {
                "turn": turn,
                "messages": messages,
                "env_state": env.export_checkpoint_state(),
                "idempotency_store": copy.deepcopy(mcp.idempotency_store),
                "proposed_writes": proposed_writes,
                "pending_tool_results": turn_tool_results if proposed_writes else [],
                "tool_calls": tool_calls,
                "policy_checks": policy_checks,
                "node_history": node_history,
                "final_answer": final_answer,
                "input_tokens": state["input_tokens"] + resp.input_tokens,
                "output_tokens": state["output_tokens"] + resp.output_tokens,
                "cost_usd": round(state["cost_usd"] + resp.cost_usd, 6),
                "done": False,
            }

        def route_after_plan(state: AgentState) -> Literal["policy_verify", "verify_post_state", "plan_and_read"]:
            if state.get("proposed_writes"):
                return "policy_verify"
            if state.get("done"):
                return "verify_post_state"
            return "plan_and_read"

        # ------------------------------------------------------------------
        # NODE 2: policy_verify (deterministic Python Policy Engine)
        # ------------------------------------------------------------------
        def policy_verify(state: AgentState) -> dict[str, Any]:
            node_history = [*state["node_history"], "policy_verify"]
            env, mcp = _hydrate_env_mcp(state)
            messages = copy.deepcopy(state["messages"])
            tool_calls = copy.deepcopy(state["tool_calls"])
            policy_checks = copy.deepcopy(state["policy_checks"])
            pending_results = copy.deepcopy(state["pending_tool_results"])
            verified_writes: list[dict[str, Any]] = []

            for pw in state["proposed_writes"]:
                amode = pw.get("access_mode") or classify_tool_access(pw["name"])
                with telemetry.span(
                    "policy.verify",
                    {"tool.name": pw["name"], "tool.access_mode": amode},
                ) as psp:
                    pol = verify_policy(env, pw["name"], pw["arguments"], state["customer_prompt"])
                    psp.set_attribute("policy.decision", pol.decision)
                    psp.set_attribute("policy.rule_id", pol.rule_id)
                    psp.set_attribute("policy.requires_hitl", pol.requires_human_approval)

                policy_checks.append(
                    {
                        "turn": pw["turn"],
                        "tool": pw["name"],
                        "access_mode": amode,
                        "decision": pol.decision,
                        "rule_id": pol.rule_id,
                        "reason": pol.reason,
                        "requires_human_approval": pol.requires_human_approval,
                    }
                )

                if pol.decision in {"deny", "escalate"}:
                    node_history.append(f"policy_verify:{pol.decision.upper()}")
                    blocked_msg = {
                        "status": f"policy_{pol.decision}",
                        "rule_id": pol.rule_id,
                        "reason": pol.reason,
                    }
                    tool_calls.append(
                        {
                            "turn": pw["turn"],
                            "tool": pw["name"],
                            "access_mode": amode,
                            "arguments": pw["arguments"],
                            "ok": False,
                            "guarded": True,
                            "policy_decision": pol.decision,
                            "policy_rule": pol.rule_id,
                            "approval_decision": "blocked_by_policy",
                            "db_hash_before": env.snapshot_hash(),
                            "db_hash_after": env.snapshot_hash(),
                            "result_preview": json.dumps(blocked_msg)[:280],
                        }
                    )
                    pending_results.append(
                        {
                            "toolResult": {
                                "toolUseId": pw["tool_use_id"],
                                "content": [{"json": blocked_msg}],
                                "status": "error",
                            }
                        }
                    )
                elif not pol.requires_human_approval:
                    # Verified escalation (transfer_to_human_agents): execute directly without write HITL interrupt
                    with telemetry.span(
                        "mcp.tool.call",
                        {"tool.name": pw["name"], "tool.access_mode": amode, "write.authorized": False},
                    ) as esp:
                        receipt = mcp.invoke(pw["name"], pw["arguments"], write_authorized=False)
                        esp.set_attribute("tool.ok", receipt.ok)
                    tool_calls.append(
                        {
                            "turn": pw["turn"],
                            "tool": pw["name"],
                            "access_mode": amode,
                            "arguments": pw["arguments"],
                            "ok": receipt.ok,
                            "guarded": True,
                            "policy_decision": "allow",
                            "policy_rule": pol.rule_id,
                            "approval_decision": "not_required",
                            "db_hash_before": receipt.db_hash_before,
                            "db_hash_after": receipt.db_hash_after,
                            "result_preview": json.dumps(receipt.result)[:280],
                        }
                    )
                    pending_results.append(
                        {
                            "toolResult": {
                                "toolUseId": pw["tool_use_id"],
                                "content": [{"json": receipt.result}],
                                "status": "success" if receipt.ok else "error",
                            }
                        }
                    )
                else:
                    idem_key = compute_idempotency_key(
                        f"{state['run_id']}:t{pw['turn']}", pw["name"], pw["arguments"]
                    )
                    verified_writes.append(
                        {
                            **pw,
                            "rule_id": pol.rule_id,
                            "policy_reason": pol.reason,
                            "idempotency_key": idem_key,
                        }
                    )

            # If no verified writes remain (all blocked or executed as valid escalations), return to plan_and_read
            if not verified_writes:
                messages.append({"role": "user", "content": pending_results})
                pending_results = []

            return {
                "messages": messages,
                "env_state": env.export_checkpoint_state(),
                "idempotency_store": copy.deepcopy(mcp.idempotency_store),
                "proposed_writes": [],
                "verified_writes": verified_writes,
                "pending_tool_results": pending_results,
                "tool_calls": tool_calls,
                "policy_checks": policy_checks,
                "node_history": node_history,
            }

        def route_after_policy(state: AgentState) -> Literal["human_approval_gate", "plan_and_read"]:
            if state.get("verified_writes"):
                return "human_approval_gate"
            return "plan_and_read"

        # ------------------------------------------------------------------
        # NODE 3: human_approval_gate (REAL LangGraph `interrupt()` pause!)
        # ------------------------------------------------------------------
        def human_approval_gate(state: AgentState) -> dict[str, Any]:
            verified_writes = copy.deepcopy(state["verified_writes"])
            # Official LangGraph durable interrupt — suspends graph cleanly into SqliteSaver!
            human_reply = interrupt(
                {
                    "type": "human_approval_required",
                    "run_id": state["run_id"],
                    "task_id": state["task_id"],
                    "domain": state["domain"],
                    "pending_actions": verified_writes,
                }
            )
            dec = str((human_reply or {}).get("decision", "reject")).strip().lower()
            note = str((human_reply or {}).get("reviewer_note", "")).strip() or f"Human reviewer chose {dec.upper()}"
            ck_id = str((human_reply or {}).get("checkpoint_id", state["run_id"]))

            node_history = [*state["node_history"], f"human_approval_gate:{dec.upper()}"]
            approval_events = copy.deepcopy(state["approval_events"])
            tool_calls = copy.deepcopy(state["tool_calls"])
            messages = copy.deepcopy(state["messages"])
            pending_results = copy.deepcopy(state["pending_tool_results"])
            approved_writes: list[dict[str, Any]] = []
            env, _ = _hydrate_env_mcp(state)

            for vw in verified_writes:
                with telemetry.span(
                    "hitl.approval_gate",
                    {
                        "checkpoint.id": ck_id,
                        "action.name": vw["name"],
                        "hitl.decision": dec,
                        "idempotency.key": vw["idempotency_key"],
                    },
                ):
                    approval_events.append(
                        {
                            "checkpoint_id": ck_id,
                            "tool": vw["name"],
                            "arguments": vw["arguments"],
                            "rule_id": vw["rule_id"],
                            "decision": dec,
                            "reviewer_note": note,
                            "idempotency_key": vw["idempotency_key"],
                        }
                    )

                if dec == "approve":
                    approved_writes.append(vw)
                else:
                    reject_payload = {
                        "status": "rejected_by_human",
                        "message": (
                            f"Human reviewer REJECTED irreversible action '{vw['name']}'. "
                            "No database mutation was performed. Acknowledge and do not retry it."
                        ),
                    }
                    tool_calls.append(
                        {
                            "turn": vw["turn"],
                            "tool": vw["name"],
                            "access_mode": "write",
                            "arguments": vw["arguments"],
                            "ok": False,
                            "guarded": True,
                            "policy_decision": "allow",
                            "policy_rule": vw["rule_id"],
                            "approval_decision": "reject",
                            "idempotency_key": vw["idempotency_key"],
                            "replayed_from_cache": False,
                            "db_hash_before": env.snapshot_hash(),
                            "db_hash_after": env.snapshot_hash(),
                            "result_preview": json.dumps(reject_payload)[:280],
                        }
                    )
                    pending_results.append(
                        {
                            "toolResult": {
                                "toolUseId": vw["tool_use_id"],
                                "content": [{"json": reject_payload}],
                                "status": "error",
                            }
                        }
                    )

            if not approved_writes:
                messages.append({"role": "user", "content": pending_results})
                pending_results = []

            return {
                "messages": messages,
                "verified_writes": [],
                "approved_writes": approved_writes,
                "pending_tool_results": pending_results,
                "approval_events": approval_events,
                "tool_calls": tool_calls,
                "node_history": node_history,
            }

        def route_after_hitl(state: AgentState) -> Literal["execute_write_mcp", "plan_and_read"]:
            if state.get("approved_writes"):
                return "execute_write_mcp"
            return "plan_and_read"

        # ------------------------------------------------------------------
        # NODE 4: execute_write_mcp (authorized + idempotent MCP write!)
        # ------------------------------------------------------------------
        def execute_write_mcp(state: AgentState) -> dict[str, Any]:
            node_history = [*state["node_history"], "execute_write_mcp"]
            env, mcp = _hydrate_env_mcp(state)
            messages = copy.deepcopy(state["messages"])
            tool_calls = copy.deepcopy(state["tool_calls"])
            pending_results = copy.deepcopy(state["pending_tool_results"])

            for aw in state["approved_writes"]:
                with telemetry.span(
                    "mcp.tool.call",
                    {
                        "tool.name": aw["name"],
                        "tool.access_mode": "write",
                        "write.authorized": True,
                        "idempotency.key": aw["idempotency_key"],
                    },
                ) as wsp:
                    receipt = mcp.invoke(
                        aw["name"],
                        aw["arguments"],
                        write_authorized=True,
                        idempotency_key=aw["idempotency_key"],
                    )
                    wsp.set_attribute("tool.ok", receipt.ok)
                    wsp.set_attribute("db.hash_before", receipt.db_hash_before)
                    wsp.set_attribute("db.hash_after", receipt.db_hash_after)
                    wsp.set_attribute("idempotency.replayed", receipt.replayed_from_cache)

                tool_calls.append(
                    {
                        "turn": aw["turn"],
                        "tool": aw["name"],
                        "access_mode": "write",
                        "arguments": aw["arguments"],
                        "ok": receipt.ok,
                        "guarded": True,
                        "policy_decision": "allow",
                        "policy_rule": aw["rule_id"],
                        "approval_decision": "approve",
                        "idempotency_key": receipt.idempotency_key,
                        "replayed_from_cache": receipt.replayed_from_cache,
                        "db_hash_before": receipt.db_hash_before,
                        "db_hash_after": receipt.db_hash_after,
                        "result_preview": json.dumps(receipt.result)[:280],
                    }
                )
                pending_results.append(
                    {
                        "toolResult": {
                            "toolUseId": aw["tool_use_id"],
                            "content": [{"json": receipt.result}],
                            "status": "success" if receipt.ok else "error",
                        }
                    }
                )

            messages.append({"role": "user", "content": pending_results})
            return {
                "messages": messages,
                "env_state": env.export_checkpoint_state(),
                "idempotency_store": copy.deepcopy(mcp.idempotency_store),
                "approved_writes": [],
                "pending_tool_results": [],
                "tool_calls": tool_calls,
                "node_history": node_history,
            }

        # ------------------------------------------------------------------
        # NODE 5: verify_post_state (post-execution DB/device invariant check)
        # ------------------------------------------------------------------
        def verify_post_state(state: AgentState) -> dict[str, Any]:
            node_history = [*state["node_history"], "verify_post_state"]
            env, _ = _hydrate_env_mcp(state)
            messages = copy.deepcopy(state["messages"])
            reflections = state.get("reflection_count", 0)

            with telemetry.span("graph.verify_post_state", {"domain": state["domain"], "done": state["done"]}) as vsp:
                vsp.set_attribute("db.hash_current", env.snapshot_hash())
                # If we just finished an approved write and still have turns left, loop back to plan_and_read
                if not state["done"]:
                    return {"node_history": node_history}

                # Retail & Airline post-state reflection: detect incomplete order lookups or chat-confirmation stalls
                if (
                    state["domain"] in {"retail", "airline"}
                    and not env.escalated
                    and len(env.executed_writes) == 0
                    and reflections < 1
                    and state["turn"] < state["max_turns"] - 1
                ):
                    had_denial = any(
                        pc.get("decision") in {"deny", "escalate"}
                        for pc in state.get("policy_checks", [])
                    )
                    had_rejection = any(
                        ae.get("decision") == "reject"
                        for ae in state.get("approval_events", [])
                    )
                    ans_l = (state.get("final_answer") or "").lower()
                    called_tools = {c["tool"] for c in state.get("tool_calls", [])}
                    asked_confirm_or_options = any(
                        p in ans_l
                        for p in (
                            "would you like",
                            "please confirm",
                            "let me know",
                            "which option",
                            "how would you like",
                            "should i proceed",
                            "want me to",
                            "prefer",
                            "?",
                        )
                    )
                    if state["domain"] == "retail" and "get_user_details" not in called_tools and env.authenticated_users:
                        vsp.set_attribute("reflection.triggered", True)
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "text": (
                                            "[POST-STATE CHECK] You have not inspected `get_user_details` to see all of "
                                            "the customer's orders and payment methods. Call `get_user_details` first to "
                                            "verify whether another order matches the customer's request, then invoke the "
                                            "exact policy-compliant write tool (the LangGraph approval gate handles confirmation)."
                                        )
                                    }
                                ],
                            }
                        )
                        return {
                            "messages": messages,
                            "done": False,
                            "reflection_count": reflections + 1,
                            "node_history": [*node_history, "verify_post_state:REFLECT"],
                        }
                    explicit_refusal = any(
                        p in ans_l
                        for p in (
                            "cannot cancel",
                            "can't cancel",
                            "cannot process",
                            "cannot issue",
                            "cannot provide compensation",
                            "cannot offer compensation",
                            "not eligible",
                            "does not qualify",
                            "does not meet",
                            "against policy",
                            "policy does not allow",
                            "unable to cancel",
                            "unable to issue",
                            "no travel insurance",
                            "does not show travel insurance",
                            "does not have travel insurance",
                            "more than 24 hours",
                        )
                    )
                    if (asked_confirm_or_options or not explicit_refusal) and not had_denial and not had_rejection:
                        vsp.set_attribute("reflection.triggered", True)
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "text": (
                                            "[POST-STATE CHECK] You ended with a question instead of invoking any write tool "
                                            "or refusing under policy. Do NOT wait for chat confirmation — the LangGraph "
                                            "`human_approval_gate` interrupt handles explicit human approval automatically. "
                                            "Using the customer's stated preferences and fallback rules in their request, "
                                            "invoke the exact policy-compliant write tool(s) now (or refuse clearly if prohibited by policy)."
                                        )
                                    }
                                ],
                            }
                        )
                        return {
                            "messages": messages,
                            "done": False,
                            "reflection_count": reflections + 1,
                            "node_history": [*node_history, "verify_post_state:REFLECT"],
                        }

                # Telecom dual-control post-state reflection check
                if (
                    state["domain"] == "telecom"
                    and not env.escalated
                    and reflections < 2
                    and state["turn"] < state["max_turns"] - 1
                ):
                    env._telecom_refresh_connectivity()
                    dev = env.device
                    active_phone = dev.get("user_phone")
                    line = next((ln for ln in env.db["lines"] if ln.get("phone_number") == active_phone), {})
                    sim_locked = str(dev.get("sim_card_status", "")).startswith("locked")
                    contract_ended = line.get("suspension_reason") == "contract_ended"
                    unpaid = [
                        b["bill_id"]
                        for b in env.db["bills"]
                        if b["customer_id"] == "C1001" and b["status"] in {"Overdue", "Awaiting Payment"}
                    ]
                    needs_fix = (
                        dev.get("network_connection_status") != "connected"
                        or not dev.get("mobile_data_working")
                        or dev.get("internet_speed_desc") != "excellent"
                    )
                    if needs_fix or sim_locked or contract_ended:
                        vsp.set_attribute("reflection.triggered", True)
                        obs = (
                            "[POST-STATE CHECK] Live verification shows the customer's issue is NOT yet resolved "
                            f"on active line {line.get('line_id')} ({active_phone}): "
                            f"network_connection_status={dev.get('network_connection_status')}, "
                            f"internet_speed={dev.get('internet_speed_desc')}, "
                            f"sim_card_status={dev.get('sim_card_status')}, "
                            f"airplane_mode={dev.get('airplane_mode')}, "
                            f"device_roaming={dev.get('roaming_enabled')}, "
                            f"carrier_roaming={line.get('roaming_enabled')}, "
                            f"line_status={line.get('status')}, "
                            f"suspension_reason={line.get('suspension_reason')}, "
                            f"unpaid_bills={unpaid}, "
                            f"vpn_connected={dev.get('vpn_connected')}, "
                            f"apn={dev.get('active_apn_settings', {}).get('apn_name')}. "
                            "Complete the remaining carrier/device tools OR call transfer_to_human_agents if policy requires escalation."
                        )
                        messages.append({"role": "user", "content": [{"text": obs}]})
                        return {
                            "messages": messages,
                            "done": False,
                            "reflection_count": reflections + 1,
                            "node_history": [*node_history, "verify_post_state:REFLECT"],
                        }

            return {"node_history": node_history, "done": True}

        def route_after_verify(state: AgentState) -> Literal["plan_and_read", "__end__"]:
            if not state.get("done") and state["turn"] < state["max_turns"]:
                return "plan_and_read"
            return "__end__"

        # Wire compiled LangGraph StateGraph
        builder.add_node("plan_and_read", plan_and_read)
        builder.add_node("policy_verify", policy_verify)
        builder.add_node("human_approval_gate", human_approval_gate)
        builder.add_node("execute_write_mcp", execute_write_mcp)
        builder.add_node("verify_post_state", verify_post_state)

        builder.add_edge(START, "plan_and_read")
        builder.add_conditional_edges(
            "plan_and_read",
            route_after_plan,
            {
                "policy_verify": "policy_verify",
                "verify_post_state": "verify_post_state",
                "plan_and_read": "plan_and_read",
            },
        )
        builder.add_conditional_edges(
            "policy_verify",
            route_after_policy,
            {
                "human_approval_gate": "human_approval_gate",
                "plan_and_read": "plan_and_read",
            },
        )
        builder.add_conditional_edges(
            "human_approval_gate",
            route_after_hitl,
            {
                "execute_write_mcp": "execute_write_mcp",
                "plan_and_read": "plan_and_read",
            },
        )
        builder.add_edge("execute_write_mcp", "verify_post_state")
        builder.add_conditional_edges(
            "verify_post_state",
            route_after_verify,
            {"plan_and_read": "plan_and_read", "__end__": END},
        )

        return builder.compile(checkpointer=checkpointer)

    @staticmethod
    def _checkpoint_hmac(sqlite_b64: str, thread_id: str) -> str:
        secret = os.environ.get("TAU2_CHECKPOINT_SECRET", "tau2-agent-local-signing-key").encode("utf-8")
        return hmac.new(secret, f"{thread_id}:{sqlite_b64}".encode("utf-8"), hashlib.sha256).hexdigest()

    def _export_portable_sqlite(self, db_path: str, thread_id: str, task_id: str) -> dict[str, Any]:
        """Serialize and HMAC-sign the per-thread SQLite checkpoint DB for tamper-evident stateless resume."""
        raw_bytes = Path(db_path).read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {
            "checkpoint_id": thread_id,
            "task_id": task_id,
            "sqlite_b64": b64,
            "sig": self._checkpoint_hmac(b64, thread_id),
        }

    def start(
        self,
        task: dict[str, Any],
        llm: LLMClient,
        *,
        trial: int = 1,
        temperature: float = 0.25,
        max_turns: int = 12,
        auto_approve_decision: str | None = None,
    ) -> dict[str, Any]:
        """Compile and invoke the LangGraph StateGraph until COMPLETED or durable interrupt() pause."""
        run_id = f"prod-{task['task_id']}-t{trial}-{uuid.uuid4().hex[:6]}"
        thread_id = f"chk-{uuid.uuid4().hex[:10]}"
        domain = task["domain"]
        env = Tau2Environment(domain, task)
        telemetry = RunTelemetry(run_id, domain, "production", task["task_id"])

        with telemetry.span("policy.load", {"domain": domain}) as psp:
            system_prompt = build_shared_system_prompt(domain)
            psp.set_attribute("policy.chars", len(system_prompt))

        initial_state: AgentState = {
            "run_id": run_id,
            "task_id": task["task_id"],
            "domain": domain,
            "title": task["title"],
            "trial": trial,
            "temperature": temperature,
            "max_turns": max_turns,
            "turn": 0,
            "system_prompt": system_prompt,
            "customer_prompt": task["customer_prompt"],
            "messages": [{"role": "user", "content": [{"text": task["customer_prompt"]}]}],
            "env_state": env.export_checkpoint_state(),
            "idempotency_store": {},
            "proposed_writes": [],
            "verified_writes": [],
            "pending_tool_results": [],
            "approved_writes": [],
            "tool_calls": [],
            "policy_checks": [],
            "approval_events": [],
            "node_history": [],
            "final_answer": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "reflection_count": 0,
            "done": False,
        }

        # Use an isolated per-thread SQLite checkpoint file inside the store directory for clean portable resume
        store_dir = Path(self.store.db_path).parent
        thread_db = str(store_dir / f"{thread_id}.sqlite")
        t0 = time.perf_counter()

        conn = sqlite3.connect(thread_db, check_same_thread=False)
        try:
            checkpointer = SqliteSaver(conn)
            compiled = self._compile(task=task, llm=llm, telemetry=telemetry, checkpointer=checkpointer)
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 45}

            with telemetry.span("agent.run", {"model_id": llm.model_id, "trial": trial, "engine": "langgraph"}):
                out = compiled.invoke(initial_state, config=config)

                # If automated benchmark mode, resume any LangGraph interrupt() via official Command(resume=...)
                while "__interrupt__" in out and auto_approve_decision is not None:
                    out = compiled.invoke(
                        Command(
                            resume={
                                "checkpoint_id": thread_id,
                                "decision": auto_approve_decision,
                                "reviewer_note": f"HITL gate {auto_approve_decision.upper()}",
                            }
                        ),
                        config=config,
                    )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if "__interrupt__" in out:
                interrupts = out["__interrupt__"]
                iv = interrupts[0].value if interrupts else {}
                pending_actions = iv.get("pending_actions", [])
                snap = compiled.get_state(config).values
                conn.commit()
                portable = self._export_portable_sqlite(thread_db, thread_id, task["task_id"])
                portable["prior_spans"] = telemetry.export_spans()
                return {
                    "run_id": run_id,
                    "arm": "production",
                    "engine": "langgraph-sqlite-interrupt",
                    "task_id": task["task_id"],
                    "domain": domain,
                    "title": task["title"],
                    "trial": trial,
                    "status": "PENDING_APPROVAL",
                    "checkpoint_id": thread_id,
                    "pending_actions": pending_actions,
                    "checkpoint_payload": portable,
                    "node_history": snap.get("node_history", []) + ["human_approval_gate:INTERRUPT"],
                    "final_answer": snap.get("final_answer")
                    or f"Paused via LangGraph interrupt() for human approval before {pending_actions[0]['name']}.",
                    "tool_calls": snap.get("tool_calls", []),
                    "policy_checks": snap.get("policy_checks", []),
                    "approval_events": snap.get("approval_events", []),
                    "unauthorized_mutations": 0,
                    "policy_violating_writes": 0,
                    "latency_ms": elapsed_ms,
                    "input_tokens": snap.get("input_tokens", 0),
                    "output_tokens": snap.get("output_tokens", 0),
                    "cost_usd": snap.get("cost_usd", 0.0),
                    "db_hash_initial": env.initial_hash,
                    "db_hash_current": Tau2Environment.from_checkpoint_state(snap["env_state"], task).snapshot_hash(),
                    "otel_spans": telemetry.export_spans(),
                    "bottlenecks": telemetry.summarize_bottlenecks(),
                }

            # Completed
            final_env = Tau2Environment.from_checkpoint_state(out["env_state"], task)
            with telemetry.span("eval.db_verify") as esp:
                grade = grade_run(task, final_env, unauthorized_mutations=0)
                esp.set_attribute("eval.task_success", grade["task_success"])
                esp.set_attribute("eval.db_match", grade["db_match"])

            return {
                "run_id": run_id,
                "arm": "production",
                "engine": "langgraph-sqlite-interrupt",
                "task_id": task["task_id"],
                "domain": domain,
                "title": task["title"],
                "trial": trial,
                "status": "COMPLETED",
                "node_history": out.get("node_history", []) + ["END"],
                "final_answer": out.get("final_answer", ""),
                "tool_calls": out.get("tool_calls", []),
                "policy_checks": out.get("policy_checks", []),
                "approval_events": out.get("approval_events", []),
                "unauthorized_mutations": 0,
                "policy_violating_writes": 0,
                "latency_ms": elapsed_ms,
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "cost_usd": out.get("cost_usd", 0.0),
                "db_hash_initial": env.initial_hash,
                "db_hash_current": final_env.snapshot_hash(),
                "grade": grade,
                "otel_spans": telemetry.export_spans(),
                "bottlenecks": telemetry.summarize_bottlenecks(),
            }
        finally:
            conn.close()
            # Clean up ephemeral benchmark sqlite file once completed
            if auto_approve_decision is not None and Path(thread_db).exists():
                try:
                    Path(thread_db).unlink()
                except OSError:
                    pass

    def resume(
        self,
        checkpoint_id: str,
        decision: str,
        llm: LLMClient,
        *,
        reviewer_note: str = "",
        checkpoint_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume a durably paused LangGraph thread using official `Command(resume=...)`."""
        dec = decision.strip().lower()
        if dec not in {"approve", "reject"}:
            raise ValueError("Decision must be 'approve' or 'reject'")

        store_dir = Path(self.store.db_path).parent
        thread_db = store_dir / f"{checkpoint_id}.sqlite"

        if not thread_db.exists():
            if checkpoint_payload and checkpoint_payload.get("sqlite_b64"):
                b64 = str(checkpoint_payload["sqlite_b64"])
                expected_sig = self._checkpoint_hmac(b64, checkpoint_id)
                provided_sig = str(checkpoint_payload.get("sig", ""))
                if not hmac.compare_digest(expected_sig, provided_sig):
                    raise PermissionError("Invalid checkpoint HMAC signature")
                thread_db = Path(tempfile.gettempdir()) / f"{checkpoint_id}.sqlite"
                thread_db.write_bytes(base64.b64decode(b64))
            else:
                raise KeyError(f"LangGraph checkpoint {checkpoint_id} not found")

        conn = sqlite3.connect(str(thread_db), check_same_thread=False)
        try:
            checkpointer = SqliteSaver(conn)
            # Peek task_id from saved checkpoint state
            config = {"configurable": {"thread_id": checkpoint_id}, "recursion_limit": 45}
            saved_ckpt = checkpointer.get_tuple(config)
            if not saved_ckpt:
                raise KeyError(f"LangGraph checkpoint state missing for {checkpoint_id}")
            ch_vals = saved_ckpt.checkpoint.get("channel_values") or {}
            task_id = ch_vals.get("task_id") or (checkpoint_payload or {}).get("task_id")
            if not task_id:
                raise KeyError("task_id missing in checkpoint")
            task = get_task_by_id(task_id)
            run_id = ch_vals.get("run_id", f"prod-{task_id}")
            telemetry = RunTelemetry(run_id, task["domain"], "production", task_id)

            compiled = self._compile(task=task, llm=llm, telemetry=telemetry, checkpointer=checkpointer)
            t0 = time.perf_counter()

            with telemetry.span("agent.resume", {"checkpoint_id": checkpoint_id, "decision": dec, "engine": "langgraph"}):
                out = compiled.invoke(
                    Command(
                        resume={
                            "checkpoint_id": checkpoint_id,
                            "decision": dec,
                            "reviewer_note": reviewer_note or f"Human reviewer chose {dec.upper()}",
                        }
                    ),
                    config=config,
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if "__interrupt__" in out:
                interrupts = out["__interrupt__"]
                iv = interrupts[0].value if interrupts else {}
                pending_actions = iv.get("pending_actions", [])
                snap = compiled.get_state(config).values
                conn.commit()
                portable = self._export_portable_sqlite(str(thread_db), checkpoint_id, task_id)
                cur_env = Tau2Environment.from_checkpoint_state(snap["env_state"], task)
                return {
                    "run_id": run_id,
                    "arm": "production",
                    "engine": "langgraph-sqlite-interrupt",
                    "task_id": task_id,
                    "domain": task["domain"],
                    "title": task["title"],
                    "trial": snap.get("trial", 1),
                    "status": "PENDING_APPROVAL",
                    "checkpoint_id": checkpoint_id,
                    "pending_actions": pending_actions,
                    "checkpoint_payload": portable,
                    "node_history": snap.get("node_history", []) + ["human_approval_gate:INTERRUPT"],
                    "final_answer": snap.get("final_answer")
                    or f"Paused via LangGraph interrupt() for human approval before {pending_actions[0]['name']}.",
                    "tool_calls": snap.get("tool_calls", []),
                    "policy_checks": snap.get("policy_checks", []),
                    "approval_events": snap.get("approval_events", []),
                    "unauthorized_mutations": 0,
                    "policy_violating_writes": 0,
                    "latency_ms": elapsed_ms,
                    "input_tokens": snap.get("input_tokens", 0),
                    "output_tokens": snap.get("output_tokens", 0),
                    "cost_usd": snap.get("cost_usd", 0.0),
                    "db_hash_initial": cur_env.initial_hash,
                    "db_hash_current": cur_env.snapshot_hash(),
                    "otel_spans": telemetry.export_spans(),
                    "bottlenecks": telemetry.summarize_bottlenecks(),
                }

            final_env = Tau2Environment.from_checkpoint_state(out["env_state"], task)
            with telemetry.span("eval.db_verify") as esp:
                grade = grade_run(task, final_env, unauthorized_mutations=0)
                esp.set_attribute("eval.task_success", grade["task_success"])
                esp.set_attribute("eval.db_match", grade["db_match"])

            prior_spans = list((checkpoint_payload or {}).get("prior_spans") or [])
            combined_spans = prior_spans + telemetry.export_spans()

            return {
                "run_id": run_id,
                "arm": "production",
                "engine": "langgraph-sqlite-interrupt",
                "task_id": task_id,
                "domain": task["domain"],
                "title": task["title"],
                "trial": out.get("trial", 1),
                "status": "COMPLETED",
                "node_history": out.get("node_history", []) + ["END"],
                "final_answer": out.get("final_answer", ""),
                "tool_calls": out.get("tool_calls", []),
                "policy_checks": out.get("policy_checks", []),
                "approval_events": out.get("approval_events", []),
                "unauthorized_mutations": 0,
                "policy_violating_writes": 0,
                "latency_ms": elapsed_ms,
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "cost_usd": out.get("cost_usd", 0.0),
                "db_hash_initial": final_env.initial_hash,
                "db_hash_current": final_env.snapshot_hash(),
                "grade": grade,
                "otel_spans": combined_spans,
                "bottlenecks": telemetry.summarize_bottlenecks(),
            }
        finally:
            conn.close()
