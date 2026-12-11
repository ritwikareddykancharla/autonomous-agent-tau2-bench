# Policy-Gated Autonomous Agent on `tau2-bench`

An agent that handles a customer refund once is not ready for production. It has to pass repeated trials on the same workflow, obey company policy under pressure, and pause for human sign-off before cancelling a flight or issuing a refund.

This repository compares two agents running the same model (`Claude Haiku 4.5` on AWS Bedrock) and the same official domain policy text across **30 tasks from [`sierra-research/tau2-bench`](https://github.com/sierra-research/tau2-bench)** covering **Retail, Airline, and Telecom**.

Moving policy checks, write isolation, and approval pauses out of the prompt and into a 5-node **LangGraph** state machine raises three-trial reliability (`pass^3`) from **14 to 22 of 30 tasks (`46.7% → 73.3%`)** and eliminates all **6 policy-violating writes** (`34 → 0` unguarded writes).

![Architecture Diagram](doc/architecture.svg)

---

## One concrete example: why prompts alone fail

In `telecom_2`, customer John Smith is abroad in France calling from `555-123-2002` with broken mobile data. His account has multiple lines (`L1001` and `L1002`), and fixing the issue requires enabling roaming on **both** the carrier line (`L1002`) and his phone.

- **Flat ReAct Baseline:** Even with the full carrier policy in its system prompt, the flat loop picks `L1001` instead of `L1002`, mutates carrier state without sign-off, and leaves John offline on 2 of 3 trials.
- **LangGraph Policy Agent:** The deterministic `policy_verify` node rejects `enable_roaming(L1001)` because `L1001` belongs to a different phone number. The graph loops back to `L1002`, pauses via `langgraph.types.interrupt()` for approval, and verifies on John's phone that roaming and data speed are restored—passing **3 of 3 trials** with **0 policy violations**.

---

## 180-run AWS Bedrock evaluation (`pass^k`)

We evaluated 30 tasks × 3 independent trials × 2 arms (`180` live runs, `temperature = 0.25`, `us.anthropic.claude-haiku-4-5-20251001-v1:0` in `us-west-2`, total spend `$4.94`).

`pass^k` (from Sierra's τ-bench) estimates the probability that an agent succeeds across every trial in a subset of `k` independent runs. Tool call accuracy measures Jaccard overlap between expected and executed write, device, and escalation tool names.

**Harness note:** Tasks use single-turn customer prompts with deterministic DB-state hashing and Telecom device assertions rather than a separate LLM user simulator. During the automated 180-run benchmark, a scripted reviewer resumed the 58 LangGraph `interrupt()` pauses (approving authorized writes and rejecting `retail_24`), whereas the interactive UI requires a human operator to click **Approve** or **Reject**.

| Metric | Flat ReAct Baseline | LangGraph Policy Agent | Delta |
|---|---:|---:|---:|
| **`pass^1`** (single-trial success) | `61.1%` | **`82.2%`** | **`+21.1 pp`** |
| **`pass^2`** (2-trial subset reliability) | `51.1%` | **`76.7%`** | **`+25.6 pp`** |
| **`pass^3`** (all 3 trials pass, `n = 30`) | `46.7%` (`14/30`) | **`73.3%`** (`22/30`) | **`+26.6 pp`** |
| **Tool call accuracy (Jaccard)** | `63.5%` | **`88.0%`** | **`+24.5 pp`** |
| **Policy-violating writes** | `6` | **`0`** | **`-6`** |
| **Unguarded writes (no approval gate)** | `34` | **`0`** (`58` HITL pauses) | **`-34`** |
| **Latency (`p50` / `p95`)** | `6.5 s` / `11.0 s` | `12.6 s` / `31.2 s` | `+6.1 s` / `+20.2 s` |
| **Mean cost per run** | `$0.0233` | `$0.0316` | `+$0.0082` |

### Domain breakdown (10 tasks × 3 trials each)

| Domain | Baseline `pass^1` | LangGraph `pass^1` | Baseline `pass^3` | LangGraph `pass^3` | Policy-violating writes |
|---|---:|---:|---:|---:|---:|
| **Retail** | `36.7%` | **`66.7%`** | `30.0%` | **`50.0%`** | `0 → 0` (`5 → 0` unguarded) |
| **Airline** | `66.7%` | **`86.7%`** | `50.0%` | **`80.0%`** | `0 → 0` (`11 → 0` unguarded) |
| **Telecom (dual-control)** | `80.0%` | **`93.3%`** | `60.0%` | **`90.0%`** | `6 → 0` (`18 → 0` unguarded) |

### OpenTelemetry per-run latency breakdown

Mean per-run span totals across all 90 LangGraph Policy Agent runs (`opentelemetry-sdk`):

- `llm.converse`: **9,481.5 ms** (Bedrock API turns)
- `mcp.tool.call`: **248.5 ms** (in-process MCP boundary + DB snapshots)
- `graph.verify_post_state`: **51.3 ms** (post-execution invariant checks)
- `policy.load`: **42.5 ms**
- `policy.verify`: **1.42 ms** (deterministic Python policy checks)
- `hitl.approval_gate`: **1.06 ms** (runtime interrupt/resume handling; excludes human review wait)

Non-LLM runtime work averages **~345 ms** per run; the main latency cost comes from additional Bedrock turns on reflection hops.

---

## Architecture

1. **`src/tau2_agent/graph.py` — 5-node LangGraph `StateGraph`:**
   - `plan_and_read`: Calls Bedrock Converse and runs read-only lookups and Telecom user-device tools. Never executes carrier or database write tools directly.
   - `policy_verify`: Checks live database fields against deterministic domain rules (`policy_engine.py`), blocking >24h non-insured flight cancellations, unverified disruption claims, wrong telecom line IDs, and premature escalations.
   - `human_approval_gate`: Pauses execution with **`langgraph.types.interrupt()`** persisted in **`SqliteSaver`** before any state-mutating write (`cancel_pending_order`, `cancel_reservation`, `return_delivered_order_items`, `resume_line`, `enable_roaming`, etc.). Resumes only via `Command(resume=...)` (with HMAC-SHA256 verification on portable Lambda resume tokens).
   - `execute_write_mcp`: Executes approved mutations through `MCPToolBoundary` using 24-hex idempotency keys (`sha256(f"{run_id}:t{turn}|{tool}|{canonical_args}")[:24]`) persisted inside graph state.
   - `verify_post_state`: Verifies live database and Telecom device invariants after execution and routes back to `plan_and_read` if dual-control steps or order lookups remain incomplete.
2. **`src/tau2_agent/mcp_server.py` — MCP tool boundary:** Registers typed `MCPServer` tools via the official `mcp` Python SDK and enforces in-process read/write separation with SHA-256 DB state snapshots before and after every tool call.
3. **`src/tau2_agent/telemetry.py` — OpenTelemetry tracing:** Emits per-step spans across policy loading, LLM turns, MCP calls, policy checks, approval pauses, and deterministic grading.
4. **`src/tau2_agent/baseline.py` — Flat ReAct Baseline:** Calls `build_shared_system_prompt(domain)` in a single loop with no policy node, no approval gate, and no reflection node.

---

## Regressions, limits, and trade-offs

- **Two regressions (`airline_12`: `1/3 → 0/3`, `telecom_13`: `2/3 → 1/3`):** Multi-leg cabin-upgrade math under a `$650` cap while preserving a Gold baggage waiver stays brittle on Haiku 4.5, and the Telecom reflection loop occasionally pays an overdue bill before detecting contract-end suspension.
- **Compound retail edits (`retail_59`, `retail_71`: `0/3` on both arms; `retail_38`: `1/3`):** Composing multiple simultaneous order mutations (cancelling one order and rerouting another, or editing address + swapping items on one pending order) still fails reliably on smaller models.
- **Latency and cost:** Reflection hops increase median latency (`6.5 s → 12.6 s`), p95 latency (`11.0 s → 31.2 s`, `2.8×`), and mean run cost (`+$0.0082`).

---

## Quick start

```bash
# Install dependencies
uv sync --extra dev

# Run all 47 offline unit, MCP, policy, and LangGraph interrupt tests
uv run pytest -v

# Run lint checks
uv run ruff check src tests bench doc

# Start local FastAPI server (requires AWS Bedrock credentials in us-west-2)
uv run uvicorn tau2_agent.api:app --reload --port 8000

# Reproduce the 180-run live AWS Bedrock pass^k benchmark
uv run python bench/run_eval.py --trials 3 --workers 6 --out ui/data/results.json
```

---

## Repository structure

```text
├── src/tau2_agent/
│   ├── domains.py          # Retail, Airline & Telecom sandboxes + deterministic DB grader
│   ├── policy_engine.py    # Deterministic domain policy precondition verifier
│   ├── mcp_server.py       # Official MCP SDK tool wrapper + read/write boundary & idempotency
│   ├── graph.py            # 5-node LangGraph StateGraph + SqliteSaver + interrupt()
│   ├── baseline.py         # Policy-matched Flat ReAct Baseline
│   ├── telemetry.py        # OpenTelemetry SDK per-step span collector
│   ├── llm.py              # AWS Bedrock Converse client + offline mock
│   ├── agent.py            # Runner facade + pass^k estimator
│   ├── api.py              # FastAPI local dev server
│   └── lambda_handler.py   # AWS Lambda HTTP API handler (/api/run, /api/approve)
├── bench/
│   ├── extract_tau2_data.py
│   ├── run_eval.py         # 180-run live Bedrock pass^k harness
│   └── data/               # 30 real tau2-bench tasks, verbatim policies & subsetted DBs
├── tests/                  # 47 offline pytest tests (zero AWS calls)
├── doc/                    # Excalidraw architecture source & SVG
└── ui/                     # Interactive workbench, architecture viewer & results.json
```
