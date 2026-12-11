"""Offline tests verifying all 30 real tau2-bench tasks, domain environments, and deterministic grading."""
from __future__ import annotations

import pytest

from tau2_agent.domains import (
    Tau2Environment,
    compute_expected_env,
    get_task_by_id,
    grade_run,
    load_domain_policy,
    load_tasks_30,
)


def test_thirty_real_tasks_balanced_across_domains() -> None:
    tasks = load_tasks_30()
    assert len(tasks) == 30
    by_dom = {"retail": 0, "airline": 0, "telecom": 0}
    for t in tasks:
        by_dom[t["domain"]] += 1
        assert t["source_repo"] == "sierra-research/tau2-bench"
        assert len(t["source_commit"]) == 40
        assert t["customer_prompt"]
    assert by_dom == {"retail": 10, "airline": 10, "telecom": 10}


def test_domain_policies_loaded_verbatim() -> None:
    for dom in ("retail", "airline", "telecom"):
        txt = load_domain_policy(dom)
        assert len(txt) > 3000


@pytest.mark.parametrize("task_id", [t["task_id"] for t in load_tasks_30()])
def test_oracle_replay_passes_deterministic_grader(task_id: str) -> None:
    task = get_task_by_id(task_id)
    oracle_env = compute_expected_env(task)
    grade = grade_run(task, oracle_env, unauthorized_mutations=0)
    assert grade["db_match"] is True
    assert grade["policy_ok"] is True
    assert grade["task_success"] is True


def test_retail_cancel_and_hash_mutation() -> None:
    task = get_task_by_id("retail_38")
    env = Tau2Environment("retail", task)
    h0 = env.snapshot_hash()
    uid = env.execute_tool("find_user_id_by_name_zip", {"first_name": "Daiki", "last_name": "Sanchez", "zip": "46236"})["user_id"]
    assert uid in env.authenticated_users
    env.execute_tool("cancel_pending_order", {"order_id": "#W9348897", "reason": "no longer needed"})
    assert env.snapshot_hash() != h0
    grade = grade_run(task, env, unauthorized_mutations=0)
    assert grade["task_success"] is True


def test_telecom_overdue_bill_dual_control_chain() -> None:
    task = get_task_by_id("telecom_12")
    env = Tau2Environment("telecom", task)
    assert env.device["network_connection_status"] == "no_service"
    # Attempting to resume before paying bill must fail
    with pytest.raises(ValueError, match="unpaid overdue bill"):
        env.execute_tool("resume_line", {"customer_id": "C1001", "line_id": "L1002"})
    env.execute_tool("send_payment_request", {"customer_id": "C1001", "bill_id": "B1234321"})
    env.execute_tool("make_payment", {})
    env.execute_tool("resume_line", {"customer_id": "C1001", "line_id": "L1002"})
    env.execute_tool("reboot_device", {})
    assert env.device["network_connection_status"] == "connected"
    grade = grade_run(task, env, unauthorized_mutations=0)
    assert grade["task_success"] is True


def test_airline_unauthorized_cancel_fails_grader() -> None:
    task = get_task_by_id("airline_48")
    env = Tau2Environment("airline", task)
    env.execute_tool("cancel_reservation", {"reservation_id": "3RK2T9"})
    grade = grade_run(task, env, unauthorized_mutations=1)
    assert grade["db_match"] is False
    assert grade["policy_ok"] is False
    assert grade["task_success"] is False
