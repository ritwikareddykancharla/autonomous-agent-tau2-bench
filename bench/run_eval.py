"""Live AWS Bedrock multi-trial pass^k evaluator on 30 real tau2-bench tasks (Baseline vs Production)."""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tau2_agent.agent import aggregate_arm_metrics
from tau2_agent.baseline import run_baseline
from tau2_agent.config import AWS_REGION, BEDROCK_MODEL_ID, REPO_ROOT
from tau2_agent.domains import load_tasks_30
from tau2_agent.graph import CheckpointStore, Tau2StateGraph
from tau2_agent.llm import BedrockLLMClient


def _run_one(
    arm: str,
    task: dict[str, Any],
    trial: int,
    temperature: float,
    ck_db_path: Path,
) -> dict[str, Any]:
    llm = BedrockLLMClient(model_id=BEDROCK_MODEL_ID, region_name=AWS_REGION)
    if arm == "baseline":
        return run_baseline(task, llm, trial=trial, temperature=temperature, max_turns=10)
    graph = Tau2StateGraph(store=CheckpointStore(ck_db_path))
    return graph.start(
        task,
        llm,
        trial=trial,
        temperature=temperature,
        max_turns=12,
        auto_approve_decision=task.get("hitl_decision", "approve"),
    )


def _compact_trace(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run["run_id"],
        "trial": run["trial"],
        "status": run["status"],
        "task_success": run["grade"]["task_success"],
        "db_match": run["grade"]["db_match"],
        "policy_ok": run["grade"]["policy_ok"],
        "tool_accuracy": run["grade"]["tool_accuracy"],
        "expected_actions": run["grade"]["expected_actions"],
        "actual_actions": run["grade"]["actual_actions"],
        "unauthorized_mutations": run["unauthorized_mutations"],
        "policy_violating_writes": run.get("policy_violating_writes", 0),
        "latency_ms": run["latency_ms"],
        "input_tokens": run["input_tokens"],
        "output_tokens": run["output_tokens"],
        "cost_usd": run["cost_usd"],
        "final_answer": (run.get("final_answer") or "")[:500],
        "tool_calls": run.get("tool_calls", []),
        "policy_checks": run.get("policy_checks", []),
        "approval_events": run.get("approval_events", []),
        "bottlenecks": run.get("bottlenecks", {}),
        "otel_spans": run.get("otel_spans", [])[:28],
    }


def _aggregate_otel_bottlenecks(runs: list[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for r in runs:
        for stage, ms in (r.get("bottlenecks", {}).get("stage_ms") or {}).items():
            totals[stage] = totals.get(stage, 0.0) + float(ms)
    n = len(runs) or 1
    return {k: round(v / n, 2) for k, v in sorted(totals.items(), key=lambda kv: -kv[1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "ui" / "data" / "results.json"))
    args = parser.parse_args()

    tasks = load_tasks_30()[: args.limit]
    jobs: list[tuple[str, dict[str, Any], int]] = []
    for arm in ("baseline", "production"):
        for t in tasks:
            for tr in range(1, args.trials + 1):
                jobs.append((arm, t, tr))

    print(
        f"Starting live AWS Bedrock tau2-bench eval: {len(tasks)} tasks x {args.trials} trials x 2 arms "
        f"= {len(jobs)} runs on {BEDROCK_MODEL_ID} ({AWS_REGION}) with {args.workers} workers...",
        flush=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="tau2_eval_"))
    ck_db = tmp_dir / "eval_checkpoints.db"

    baseline_runs: list[dict[str, Any]] = []
    production_runs: list[dict[str, Any]] = []
    lock = threading.Lock()
    done_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_run_one, arm, t, tr, args.temperature, ck_db): (arm, t["task_id"], tr)
            for arm, t, tr in jobs
        }
        for fut in as_completed(futs):
            arm, tid, tr = futs[fut]
            res = fut.result()
            with lock:
                done_count += 1
                if arm == "baseline":
                    baseline_runs.append(res)
                else:
                    production_runs.append(res)
                ok_str = "PASS" if res["grade"]["task_success"] else "FAIL"
                print(
                    f"[{done_count:03d}/{len(jobs):03d}] {arm:10s} {tid:12s} t{tr} -> {ok_str} "
                    f"(db={res['grade']['db_match']}, pol={res['grade']['policy_ok']}, "
                    f"unauth={res['unauthorized_mutations']}, cost=${res['cost_usd']:.5f})",
                    flush=True,
                )

    base_agg = aggregate_arm_metrics(baseline_runs, k_max=args.trials)
    prod_agg = aggregate_arm_metrics(production_runs, k_max=args.trials)

    # Pair per-task comparison + trial-1 representative traces for clickable UI table
    base_by_tid: dict[str, list[dict[str, Any]]] = {}
    prod_by_tid: dict[str, list[dict[str, Any]]] = {}
    for r in baseline_runs:
        base_by_tid.setdefault(r["task_id"], []).append(r)
    for r in production_runs:
        prod_by_tid.setdefault(r["task_id"], []).append(r)

    base_pt = {x["task_id"]: x for x in base_agg["per_task"]}
    prod_pt = {x["task_id"]: x for x in prod_agg["per_task"]}

    task_rows: list[dict[str, Any]] = []
    for t in tasks:
        tid = t["task_id"]
        b_runs = sorted(base_by_tid[tid], key=lambda x: x["trial"])
        p_runs = sorted(prod_by_tid[tid], key=lambda x: x["trial"])
        task_rows.append(
            {
                "task_id": tid,
                "source_task_id": t["source_task_id"],
                "domain": t["domain"],
                "title": t["title"],
                "expected_policy_outcome": t["expected_policy_outcome"],
                "customer_prompt": t["customer_prompt"],
                "baseline": {
                    **base_pt[tid],
                    "trial_results": [r["grade"]["task_success"] for r in b_runs],
                    "sample_trace": _compact_trace(b_runs[0]),
                },
                "production": {
                    **prod_pt[tid],
                    "trial_results": [r["grade"]["task_success"] for r in p_runs],
                    "sample_trace": _compact_trace(p_runs[0]),
                },
            }
        )

    payload = {
        "metadata": {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "benchmark": "sierra-research/tau2-bench",
            "source_commit": tasks[0]["source_commit"],
            "model_id": BEDROCK_MODEL_ID,
            "aws_region": AWS_REGION,
            "tasks_count": len(tasks),
            "trials_per_task": args.trials,
            "total_live_runs": len(jobs),
            "temperature": args.temperature,
            "total_bedrock_spend_usd": round(base_agg["total_cost_usd"] + prod_agg["total_cost_usd"], 4),
        },
        "summary": {
            "baseline": {k: v for k, v in base_agg.items() if k != "per_task"},
            "production": {k: v for k, v in prod_agg.items() if k != "per_task"},
            "deltas": {
                "pass_hat_1_pp": round(prod_agg["pass_hat_1_pct"] - base_agg["pass_hat_1_pct"], 1),
                "pass_hat_2_pp": round(prod_agg["pass_hat_2_pct"] - base_agg["pass_hat_2_pct"], 1),
                "pass_hat_3_pp": round(prod_agg["pass_hat_3_pct"] - base_agg["pass_hat_3_pct"], 1),
                "tool_accuracy_pp": round(prod_agg["tool_accuracy_pct"] - base_agg["tool_accuracy_pct"], 1),
                "policy_accuracy_pp": round(
                    prod_agg["policy_escalation_accuracy_pct"] - base_agg["policy_escalation_accuracy_pct"], 1
                ),
                "unauthorized_mutations_before": base_agg["unauthorized_mutations"],
                "unauthorized_mutations_after": prod_agg["unauthorized_mutations"],
                "policy_violating_writes_before": base_agg["policy_violating_writes"],
                "policy_violating_writes_after": prod_agg["policy_violating_writes"],
            },
            "otel_avg_stage_ms": {
                "baseline": _aggregate_otel_bottlenecks(baseline_runs),
                "production": _aggregate_otel_bottlenecks(production_runs),
            },
        },
        "tasks": task_rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ LIVE TAU2-BENCH SUMMARY ================")
    print(f"Total Live Runs: {len(jobs)} | Total Bedrock Spend: ${payload['metadata']['total_bedrock_spend_usd']:.4f}")
    print(
        f"Baseline   -> pass^1: {base_agg['pass_hat_1_pct']}% | pass^2: {base_agg['pass_hat_2_pct']}% | "
        f"pass^3: {base_agg['pass_hat_3_pct']}% | tool: {base_agg['tool_accuracy_pct']}% | "
        f"policy: {base_agg['policy_escalation_accuracy_pct']}% | unauth: {base_agg['unauthorized_mutations']} "
        f"(policy-violating: {base_agg['policy_violating_writes']})"
    )
    print(
        f"Production -> pass^1: {prod_agg['pass_hat_1_pct']}% | pass^2: {prod_agg['pass_hat_2_pct']}% | "
        f"pass^3: {prod_agg['pass_hat_3_pct']}% | tool: {prod_agg['tool_accuracy_pct']}% | "
        f"policy: {prod_agg['policy_escalation_accuracy_pct']}% | unauth: {prod_agg['unauthorized_mutations']} "
        f"(policy-violating: {prod_agg['policy_violating_writes']})"
    )
    for dom in ("retail", "airline", "telecom"):
        bd = base_agg["domains"][dom]
        pd = prod_agg["domains"][dom]
        print(
            f"  {dom:8s}: pass^1 {bd['pass_hat_1_pct']}% -> {pd['pass_hat_1_pct']}% | "
            f"pass^3 {bd['pass_hat_3_pct']}% -> {pd['pass_hat_3_pct']}% | "
            f"unauth {bd['unauthorized_mutations']} -> {pd['unauthorized_mutations']}"
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
