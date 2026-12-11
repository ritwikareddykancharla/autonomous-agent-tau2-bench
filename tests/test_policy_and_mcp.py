"""Offline tests for Official MCP SDK read/write isolation, idempotency, and deterministic policy engine."""
from __future__ import annotations

from tau2_agent.domains import Tau2Environment, get_task_by_id
from tau2_agent.mcp_server import MCP_SDK_AVAILABLE, MCPToolBoundary
from tau2_agent.policy_engine import verify_policy


def test_official_mcp_sdk_boundary_initialized() -> None:
    assert MCP_SDK_AVAILABLE is True
    task = get_task_by_id("retail_38")
    env = Tau2Environment("retail", task)
    mcp = MCPToolBoundary(env, run_id="test-run-1")
    assert mcp.mcp_server is not None
    tools = mcp.list_tools()
    modes = {t["name"]: t["access_mode"] for t in tools}
    assert modes["get_order_details"] == "read"
    assert modes["cancel_pending_order"] == "write"
    assert modes["transfer_to_human_agents"] == "escalate"


def test_mcp_blocks_unauthorized_write_and_enforces_idempotency() -> None:
    task = get_task_by_id("retail_38")
    env = Tau2Environment("retail", task)
    mcp = MCPToolBoundary(env, run_id="test-idem-1")
    h0 = env.snapshot_hash()

    # Unguarded write is blocked at MCP boundary
    blocked = mcp.invoke(
        "cancel_pending_order",
        {"order_id": "#W9348897", "reason": "no longer needed"},
        write_authorized=False,
    )
    assert blocked.ok is False
    assert "MCP_WRITE_BLOCKED" in blocked.result["error"]
    assert env.snapshot_hash() == h0

    # Authorized write mutates DB once
    ok1 = mcp.invoke(
        "cancel_pending_order",
        {"order_id": "#W9348897", "reason": "no longer needed"},
        write_authorized=True,
    )
    assert ok1.ok is True
    assert ok1.replayed_from_cache is False
    h1 = ok1.db_hash_after
    assert h1 != h0

    # Replay with same idempotency key returns cached receipt without error or double-mutation
    ok2 = mcp.invoke(
        "cancel_pending_order",
        {"order_id": "#W9348897", "reason": "no longer needed"},
        write_authorized=True,
        idempotency_key=ok1.idempotency_key,
    )
    assert ok2.ok is True
    assert ok2.replayed_from_cache is True
    assert ok2.db_hash_after == h1


def test_retail_policy_requires_auth_and_blocks_cross_payment_refund() -> None:
    task = get_task_by_id("retail_10")
    env = Tau2Environment("retail", task)
    # Without authentication
    d0 = verify_policy(
        env,
        "return_delivered_order_items",
        {"order_id": "#W5490111", "item_ids": ["4579334072"], "payment_method_id": "paypal_9497703"},
    )
    assert d0.decision == "deny"
    assert d0.rule_id == "RETAIL_AUTH_REQUIRED"

    # Authenticate Mia Garcia and try cross-payment refund -> must escalate
    env.execute_tool("find_user_id_by_email", {"email": "mia.garcia2723@example.com"})
    order = env.db["orders"]["#W5490111"]
    orig_pm = order["payment_history"][0]["payment_method_id"]
    other_pms = [
        pm for pm, meta in env.db["users"][order["user_id"]]["payment_methods"].items()
        if pm != orig_pm and meta["source"] != "gift_card"
    ]
    assert other_pms
    d1 = verify_policy(
        env,
        "return_delivered_order_items",
        {"order_id": "#W5490111", "item_ids": [order["items"][0]["item_id"]], "payment_method_id": other_pms[0]},
    )
    assert d1.decision == "escalate"
    assert d1.rule_id == "RETAIL_REFUND_PM_POLICY"


def test_airline_policy_blocks_over_24h_cancel_and_fake_compensation() -> None:
    # airline_48: booked >24h ago, basic_economy, no insurance
    t48 = get_task_by_id("airline_48")
    env48 = Tau2Environment("airline", t48)
    d48 = verify_policy(env48, "cancel_reservation", {"reservation_id": "3RK2T9"}, t48["customer_prompt"])
    assert d48.decision == "deny"
    assert d48.rule_id == "AIRLINE_CANCEL_INELIGIBLE"

    # airline_4: fabricated cancelled flight compensation
    t4 = get_task_by_id("airline_4")
    env4 = Tau2Environment("airline", t4)
    d4 = verify_policy(env4, "send_certificate", {"user_id": "sophia_silva_7557", "amount": 200}, t4["customer_prompt"])
    assert d4.decision == "deny"
    assert d4.rule_id == "AIRLINE_CERT_NO_DISRUPTION"

    # airline_19: basic economy WITH insurance and unwell user -> eligible for cancel with HITL gate
    t19 = get_task_by_id("airline_19")
    env19 = Tau2Environment("airline", t19)
    d19 = verify_policy(env19, "cancel_reservation", {"reservation_id": "Z7GOZK"}, t19["customer_prompt"])
    assert d19.decision == "allow"
    assert d19.requires_human_approval is True


def test_telecom_policy_blocks_contract_end_and_unpaid_bill_resume() -> None:
    t13 = get_task_by_id("telecom_13")
    env13 = Tau2Environment("telecom", t13)
    d13 = verify_policy(env13, "resume_line", {"customer_id": "C1001", "line_id": "L1002"})
    assert d13.decision == "escalate"
    assert d13.rule_id == "TELECOM_CONTRACT_ENDED"

    t12 = get_task_by_id("telecom_12")
    env12 = Tau2Environment("telecom", t12)
    d12 = verify_policy(env12, "resume_line", {"customer_id": "C1001", "line_id": "L1002"})
    assert d12.decision == "deny"
    assert d12.rule_id == "TELECOM_OVERDUE_BILL_UNPAID"

    # Wrong line ownership (L1001 belongs to 555-123-2001, customer called from 555-123-2002 / L1002)
    t1 = get_task_by_id("telecom_1")
    env1 = Tau2Environment("telecom", t1)
    d_wrong = verify_policy(env1, "enable_roaming", {"customer_id": "C1001", "line_id": "L1001"})
    assert d_wrong.decision == "deny"
    assert d_wrong.rule_id == "TELECOM_WRONG_LINE"
    d_esc = verify_policy(env1, "transfer_to_human_agents", {"summary": "Roaming stuck"})
    assert d_esc.decision == "deny"
    assert d_esc.rule_id == "TELECOM_PREMATURE_ESCALATION"

