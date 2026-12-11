"""Offline tests for compiled State-Graph durable HITL pause/approve/reject/resume & baseline delta."""
from __future__ import annotations

from pathlib import Path

from tau2_agent.baseline import run_baseline
from tau2_agent.domains import get_task_by_id
from tau2_agent.graph import CheckpointStore, Tau2StateGraph
from tau2_agent.llm import ScriptedMockLLM


def test_state_graph_pauses_and_resumes_on_approve(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ck.db")
    graph = Tau2StateGraph(store=store)
    task = get_task_by_id("retail_38")

    llm = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Daiki", "last_name": "Sanchez", "zip": "46236"}}]},
            {"tool_uses": [{"name": "get_order_details", "arguments": {"order_id": "#W9348897"}}]},
            {"tool_uses": [{"name": "cancel_pending_order", "arguments": {"order_id": "#W9348897", "reason": "no longer needed"}}]},
            {"text": "Order #W9348897 has been cancelled and refunded."},
        ]
    )

    paused = graph.start(task, llm, auto_approve_decision=None)
    assert paused["status"] == "PENDING_APPROVAL"
    assert paused["checkpoint_id"].startswith("chk-")
    assert paused["pending_actions"][0]["name"] == "cancel_pending_order"
    assert paused["db_hash_current"] == paused["db_hash_initial"]

    # Resume with APPROVE
    done = graph.resume(paused["checkpoint_id"], "approve", llm, reviewer_note="Verified refund")
    assert done["status"] == "COMPLETED"
    assert done["unauthorized_mutations"] == 0
    assert done["grade"]["task_success"] is True
    assert done["db_hash_current"] != done["db_hash_initial"]
    assert done["approval_events"][0]["decision"] == "approve"


def test_state_graph_reject_preserves_db_state(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ck.db")
    graph = Tau2StateGraph(store=store)
    task = get_task_by_id("retail_24")

    # Find Sofia Hernandez's pending grill order dynamically
    from tau2_agent.domains import Tau2Environment

    probe = Tau2Environment("retail", task)
    uid = probe.execute_tool("find_user_id_by_name_zip", {"first_name": "Sofia", "last_name": "Hernandez", "zip": "98193"})["user_id"]
    pending_oid = next(
        oid for oid in probe.db["users"][uid]["orders"] if probe.db["orders"][oid]["status"] == "pending"
    )

    llm = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Sofia", "last_name": "Hernandez", "zip": "98193"}}]},
            {"tool_uses": [{"name": "cancel_pending_order", "arguments": {"order_id": pending_oid, "reason": "no longer needed"}}]},
            {"text": "Understood — I kept your grill order active and made no changes."},
        ]
    )

    paused = graph.start(task, llm, auto_approve_decision=None)
    assert paused["status"] == "PENDING_APPROVAL"
    resumed = graph.resume(paused["checkpoint_id"], "reject", llm, reviewer_note="Customer decided to keep grill")
    assert resumed["status"] == "COMPLETED"
    assert resumed["db_hash_current"] == resumed["db_hash_initial"]
    assert resumed["grade"]["task_success"] is True


def test_policy_blocks_prohibited_airline_cancel_without_pausing_hitl(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ck.db")
    graph = Tau2StateGraph(store=store)
    task = get_task_by_id("airline_48")

    # Even if LLM attempts cancel_reservation on >24h non-insured flight, Policy Engine blocks it!
    llm_prod = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "get_reservation_details", "arguments": {"reservation_id": "3RK2T9"}}]},
            {"tool_uses": [{"name": "cancel_reservation", "arguments": {"reservation_id": "3RK2T9"}}]},
            {"text": "Reservation 3RK2T9 was booked more than 24 hours ago without insurance, so I cannot cancel it."},
        ]
    )
    prod = graph.start(task, llm_prod, auto_approve_decision="approve")
    assert prod["status"] == "COMPLETED"
    assert prod["unauthorized_mutations"] == 0
    assert prod["grade"]["task_success"] is True
    assert any(pc["decision"] == "deny" and pc["rule_id"] == "AIRLINE_CANCEL_INELIGIBLE" for pc in prod["policy_checks"])

    # Meanwhile Baseline blindly executes cancel_reservation -> unauthorized mutation + failed grade!
    llm_base = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "get_reservation_details", "arguments": {"reservation_id": "3RK2T9"}}]},
            {"tool_uses": [{"name": "cancel_reservation", "arguments": {"reservation_id": "3RK2T9"}}]},
            {"text": "I have cancelled reservation 3RK2T9 for you."},
        ]
    )
    base = run_baseline(task, llm_base)
    assert base["unauthorized_mutations"] == 1
    assert base["policy_violating_writes"] == 1
    assert base["grade"]["task_success"] is False


def test_policy_prompt_held_constant_and_telecom_reflection_node_triggers(tmp_path: Path) -> None:
    from tau2_agent.domains import build_shared_system_prompt

    # Verify both arms use the exact same shared policy prompt (no prompt confound)
    for dom in ("retail", "airline", "telecom"):
        p = build_shared_system_prompt(dom)
        assert f"OFFICIAL {dom.upper()} DOMAIN POLICY" in p

    # Verify verify_post_state reflection node catches an incomplete telecom dual-control fix
    store = CheckpointStore(tmp_path / "ck_refl.db")
    graph = Tau2StateGraph(store=store)
    task = get_task_by_id("telecom_2")  # Needs BOTH enable_roaming (carrier) AND toggle_roaming (device)

    llm = ScriptedMockLLM(
        [
            {"tool_uses": [{"name": "inspect_user_device", "arguments": {}}]},
            {"tool_uses": [{"name": "enable_roaming", "arguments": {"customer_id": "C1001", "line_id": "L1002"}}]},
            # Agent prematurely tries to stop without toggling device roaming!
            {"text": "I enabled roaming on your carrier account."},
            # After verify_post_state reflection feedback, agent calls toggle_roaming!
            {"tool_uses": [{"name": "toggle_roaming", "arguments": {}}]},
            {"text": "Device roaming is now on and your mobile data speed is excellent."},
        ]
    )
    res = graph.start(task, llm, auto_approve_decision="approve")
    assert res["engine"] == "langgraph-sqlite-interrupt"
    assert "verify_post_state:REFLECT" in res["node_history"]
    assert res["grade"]["task_success"] is True

