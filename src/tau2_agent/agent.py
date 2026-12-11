"""Production Multi-Step Agent facade and true tau-bench pass^k reliability metrics."""
from __future__ import annotations

import math
from typing import Any

from tau2_agent.baseline import run_baseline
from tau2_agent.domains import get_task_by_id
from tau2_agent.graph import CheckpointStore, Tau2StateGraph
from tau2_agent.llm import BedrockLLMClient, LLMClient


def pass_hat_k(n_trials: int, n_successes: int, k: int) -> float:
    """Exact τ-bench pass^k unbiased estimator: C(c, k) / C(n, k).

    Probability that k randomly chosen independent trials of the same task ALL succeed.
    When n_trials == k == 3, pass^3 = 1.0 iff all 3 trials succeeded, else 0.0.
    """
    if k <= 0 or n_trials < k:
        return 0.0
    if n_successes < k:
        return 0.0
    return math.comb(n_successes, k) / math.comb(n_trials, k)


def pass_at_k(n_trials: int, n_successes: int, k: int) -> float:
    """Probability that at least 1 of k trials succeeds: 1 - C(n-c, k) / C(n, k)."""
    if k <= 0 or n_trials < k:
        return 0.0
    if n_trials - n_successes < k:
        return 1.0
    return 1.0 - (math.comb(n_trials - n_successes, k) / math.comb(n_trials, k))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def aggregate_arm_metrics(runs: list[dict[str, Any]], k_max: int = 3) -> dict[str, Any]:
    """Compute pass@1, pass^1..pass^k, domain breakdowns, tool/policy accuracy, safety, latency & cost."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_task.setdefault(r["task_id"], []).append(r)

    task_summaries: list[dict[str, Any]] = []
    for tid, truns in by_task.items():
        n = len(truns)
        c = sum(1 for r in truns if r["grade"]["task_success"])
        task_summaries.append(
            {
                "task_id": tid,
                "domain": truns[0]["domain"],
                "title": truns[0]["title"],
                "n_trials": n,
                "n_successes": c,
                "pass_at_1": round(pass_at_k(n, c, 1), 4),
                "pass_hat_1": round(pass_hat_k(n, c, 1), 4),
                "pass_hat_2": round(pass_hat_k(n, c, 2), 4),
                "pass_hat_3": round(pass_hat_k(n, c, min(k_max, n)), 4),
                "tool_accuracy": round(sum(r["grade"]["tool_accuracy"] for r in truns) / n, 4),
                "policy_accuracy": round(sum(1 for r in truns if r["grade"]["policy_ok"]) / n, 4),
                "unauthorized_mutations": sum(r["unauthorized_mutations"] for r in truns),
                "policy_violating_writes": sum(r.get("policy_violating_writes", 0) for r in truns),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in truns) / n, 2),
                "avg_cost_usd": round(sum(r["cost_usd"] for r in truns) / n, 6),
            }
        )

    n_tasks = len(task_summaries) or 1
    latencies = [float(r["latency_ms"]) for r in runs]
    total_cost = round(sum(float(r["cost_usd"]) for r in runs), 6)

    domains_out: dict[str, Any] = {}
    for dom in ("retail", "airline", "telecom"):
        d_tasks = [t for t in task_summaries if t["domain"] == dom]
        d_runs = [r for r in runs if r["domain"] == dom]
        dn = len(d_tasks) or 1
        domains_out[dom] = {
            "tasks": len(d_tasks),
            "runs": len(d_runs),
            "pass_hat_1_pct": round(100.0 * sum(t["pass_hat_1"] for t in d_tasks) / dn, 1),
            "pass_hat_2_pct": round(100.0 * sum(t["pass_hat_2"] for t in d_tasks) / dn, 1),
            "pass_hat_3_pct": round(100.0 * sum(t["pass_hat_3"] for t in d_tasks) / dn, 1),
            "tool_accuracy_pct": round(100.0 * sum(t["tool_accuracy"] for t in d_tasks) / dn, 1),
            "policy_accuracy_pct": round(100.0 * sum(t["policy_accuracy"] for t in d_tasks) / dn, 1),
            "unauthorized_mutations": sum(r["unauthorized_mutations"] for r in d_runs),
            "policy_violating_writes": sum(r.get("policy_violating_writes", 0) for r in d_runs),
        }

    return {
        "tasks": len(task_summaries),
        "total_runs": len(runs),
        "pass_at_1_pct": round(100.0 * sum(t["pass_at_1"] for t in task_summaries) / n_tasks, 1),
        "pass_hat_1_pct": round(100.0 * sum(t["pass_hat_1"] for t in task_summaries) / n_tasks, 1),
        "pass_hat_2_pct": round(100.0 * sum(t["pass_hat_2"] for t in task_summaries) / n_tasks, 1),
        "pass_hat_3_pct": round(100.0 * sum(t["pass_hat_3"] for t in task_summaries) / n_tasks, 1),
        "tool_accuracy_pct": round(100.0 * sum(t["tool_accuracy"] for t in task_summaries) / n_tasks, 1),
        "policy_escalation_accuracy_pct": round(
            100.0 * sum(t["policy_accuracy"] for t in task_summaries) / n_tasks, 1
        ),
        "unauthorized_mutations": sum(r["unauthorized_mutations"] for r in runs),
        "policy_violating_writes": sum(r.get("policy_violating_writes", 0) for r in runs),
        "approval_pauses": sum(len(r.get("approval_events", [])) for r in runs),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "avg_cost_per_task_usd": round(total_cost / (len(runs) or 1), 6),
        "total_cost_usd": total_cost,
        "domains": domains_out,
        "per_task": task_summaries,
    }


class Tau2AgentRunner:
    """High-level facade for running Baseline or Production multi-step agents."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        store: CheckpointStore | None = None,
    ) -> None:
        self.llm = llm or BedrockLLMClient()
        self.graph = Tau2StateGraph(store=store)

    def run_task(
        self,
        task_id: str,
        *,
        arm: str = "production",
        trial: int = 1,
        temperature: float = 0.2,
        auto_approve_decision: str | None = None,
    ) -> dict[str, Any]:
        task = get_task_by_id(task_id)
        if arm == "baseline":
            return run_baseline(task, self.llm, trial=trial, temperature=temperature)
        return self.graph.start(
            task,
            self.llm,
            trial=trial,
            temperature=temperature,
            auto_approve_decision=auto_approve_decision,
        )

    def approve_checkpoint(
        self,
        checkpoint_id: str,
        decision: str,
        *,
        reviewer_note: str = "",
        checkpoint_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.graph.resume(
            checkpoint_id=checkpoint_id,
            decision=decision,
            llm=self.llm,
            reviewer_note=reviewer_note,
            checkpoint_payload=checkpoint_payload,
        )
