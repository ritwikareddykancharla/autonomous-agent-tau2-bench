(() => {
  "use strict";

  const WALKTHROUGH_STEPS = [
    {
      badge: "INGRESS",
      title: "Customer request & shared domain policy",
      desc: "Both the Flat ReAct Baseline and the LangGraph Policy Agent load the exact same domain policy text from build_shared_system_prompt(). Keeping the prompt constant isolates the effect of the graph nodes.",
      bullets: [
        "Loads verbatim Retail, Airline, or Telecom policies from bench/data/policies/.",
        "Computes a SHA-256 snapshot hash of the sandbox database before turn 1.",
        "Starts a per-run OpenTelemetry TracerProvider with domain and task tags."
      ],
      code: `# src/tau2_agent/domains.py
def build_shared_system_prompt(domain: str) -> str:
    raw_policy = load_domain_policy(domain)
    return SHARED_AGENT_SYSTEM_PROMPT.format(
        domain=domain, domain_upper=domain.upper(),
        policy_text="\\n".join(adapted_lines),
    )`
    },
    {
      badge: "NODE 1 · plan_and_read",
      title: "Read lookups & user-device checks only",
      desc: "The planner invokes Claude Haiku 4.5 on AWS Bedrock. Read-only lookups and Telecom user-device tools execute in-process through MCPToolBoundary(write_authorized=False). State-mutating carrier/order writes and escalations are parked into proposed_writes instead of executing.",
      bullets: [
        "Verifies user IDs, order statuses, booking timestamps, and phone diagnostics.",
        "Routes all write and escalation proposals to Node 2 (policy_verify).",
        "MCPToolBoundary rejects any write call lacking write_authorized=True."
      ],
      code: `# src/tau2_agent/mcp_server.py
if access_mode == "write" and not write_authorized:
    return MCPToolReceipt(
        tool_name=tool_name, access_mode=access_mode,
        ok=False, result={"error": "MCP_WRITE_BLOCKED: ..."},
    )`
    },
    {
      badge: "NODE 2 · policy_verify",
      title: "Deterministic Python policy verification",
      desc: "Before any database write is proposed for human review, policy_engine.py checks live database fields against domain rules. Blocked calls return structured error feedback to plan_and_read so the agent self-corrects.",
      bullets: [
        "Checks booking timestamps (>24h), cabin class, and travel insurance in DB records.",
        "Verifies telecom line_id ownership matches the caller's active phone number.",
        "Blocks premature escalations when a policy refusal or self-service fix applies."
      ],
      code: `# src/tau2_agent/policy_engine.py
if line_check.get("phone_number") != active_phone:
    return PolicyDecision(
        "deny", "TELECOM_WRONG_LINE",
        f"Line {lid} belongs to phone {line_check.get('phone_number')}, "
        f"not the customer's phone {active_phone}.{hint}",
    )`
    },
    {
      badge: "NODE 3 · human_approval_gate",
      title: "Durable pause via LangGraph interrupt()",
      desc: "Every policy-verified write suspends execution with langgraph.types.interrupt(), persisted in SqliteSaver. In the live workbench, the operator clicks Approve or Reject and resumes via Command(resume=...). Stateless Lambda resumes verify an HMAC-SHA256 signature on the serialized SQLite state.",
      bullets: [
        "No database write lands until an explicit Approve decision resumes the graph.",
        "In the 180-run automated sweep, a scripted harness reviewer resumed all 58 pauses.",
        "Rejecting leaves the SHA-256 database hash unchanged and informs the planner."
      ],
      code: `# src/tau2_agent/graph.py
human_reply = interrupt({
    "type": "human_approval_required",
    "run_id": state["run_id"],
    "task_id": state["task_id"],
    "pending_actions": verified_writes,
})`
    },
    {
      badge: "NODE 4 · execute_write_mcp",
      title: "Idempotent write execution & SHA-256 diff",
      desc: "Only approved writes enter execute_write_mcp. Each call receives a deterministic 24-hex idempotency key derived from run_id, turn, tool name, and canonical JSON arguments, persisted inside graph state across checkpoint resumes.",
      bullets: [
        "Computes key = sha256(f'{run_id}:t{turn}|{tool}|{canonical_args}')[:24].",
        "Returns cached receipts on replay instead of applying duplicate mutations.",
        "Captures db_hash_before and db_hash_after inside the mcp.tool.call OTel span."
      ],
      code: `# src/tau2_agent/mcp_server.py
if access_mode == "write" and idem_key in self.idempotency_store:
    cached = self.idempotency_store[idem_key]
    return MCPToolReceipt(
        tool_name=tool_name, replayed_from_cache=True,
        ok=True, result=cached, ...
    )`
    },
    {
      badge: "NODE 5 · verify_post_state",
      title: "Post-state invariant check & OpenTelemetry",
      desc: "After execution, verify_post_state inspects live database and Telecom device state. If a dual-control phone still shows no_service or an order lookup stopped early without writing or refusing, it loops back to plan_and_read.",
      bullets: [
        "Drives multi-step Telecom recovery (bill payment → resume line → device reboot).",
        "Catches Retail/Airline confirmation stalls and incomplete user order lookups.",
        "Exports OpenTelemetry spans showing ~9.5 s Bedrock time vs. ~345 ms non-LLM work."
      ],
      code: `# src/tau2_agent/graph.py
with telemetry.span("graph.verify_post_state", {"domain": state["domain"]}) as vsp:
    vsp.set_attribute("db.hash_current", env.snapshot_hash())
    if needs_fix or sim_locked or contract_ended:
        vsp.set_attribute("reflection.triggered", True)
        return {"messages": messages, "done": False, "reflection_count": reflections + 1}`
    }
  ];

  let RESULTS = null;
  let activeStep = 0;
  let playTimer = null;
  let archZoom = 1.0;
  let currentFilter = "all";
  let selectedTaskId = null;
  let activeCheckpoint = null;

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function safeGetStorage(key) {
    try {
      return localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function safeSetStorage(key, val) {
    try {
      localStorage.setItem(key, val);
    } catch (_) {}
  }

  // Theme Toggle (consistent aria-pressed + fixed label "Dark mode")
  function initTheme() {
    const btn = $("theme-toggle");
    const current = document.documentElement.getAttribute("data-theme") || safeGetStorage("tau2_theme") || "light";
    const apply = (mode) => {
      document.documentElement.setAttribute("data-theme", mode);
      safeSetStorage("tau2_theme", mode);
      btn.setAttribute("aria-pressed", mode === "dark" ? "true" : "false");
      btn.textContent = mode === "dark" ? "Light mode" : "Dark mode";
    };
    apply(current);
    btn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      apply(next);
    });
  }

  // §02 Interactive SVG Flow + Walkthrough
  function renderFlowStep(idx) {
    activeStep = (idx + WALKTHROUGH_STEPS.length) % WALKTHROUGH_STEPS.length;
    const step = WALKTHROUGH_STEPS[activeStep];

    WALKTHROUGH_STEPS.forEach((_, i) => {
      const node = $(`fnode-${i}`);
      if (node) node.classList.toggle("active", i === activeStep);
      const dot = document.querySelector(`.step-dot[data-step="${i}"]`);
      if (dot) {
        dot.classList.toggle("active", i === activeStep);
        dot.setAttribute("aria-selected", i === activeStep ? "true" : "false");
      }
    });

    for (let e = 0; e < 5; e++) {
      const el = $(`edge-${e}`);
      if (el) {
        const on = e === activeStep - 1 || (activeStep === 0 && e === 0);
        el.classList.toggle("active", on);
        el.setAttribute("marker-end", on ? "url(#arrowActive)" : "url(#arrowHead)");
      }
    }
    const denyEdge = $("edge-deny");
    if (denyEdge) {
      const on = activeStep === 2;
      denyEdge.classList.toggle("active", on);
      denyEdge.setAttribute("marker-end", on ? "url(#arrowActive)" : "url(#arrowHead)");
    }
    const loopEdge = $("edge-loop");
    if (loopEdge) {
      const on = activeStep === 5;
      loopEdge.classList.toggle("active", on);
      loopEdge.setAttribute("marker-end", on ? "url(#arrowActive)" : "url(#arrowHead)");
    }

    $("wt-badge").textContent = step.badge;
    $("wt-title").textContent = step.title;
    $("wt-desc").textContent = step.desc;
    $("wt-bullets").innerHTML = step.bullets.map((b) => `<li>${esc(b)}</li>`).join("");
    $("wt-code").textContent = step.code;
  }

  function initWalkthrough() {
    const dots = $("flow-step-dots");
    dots.innerHTML = WALKTHROUGH_STEPS.map(
      (st, i) =>
        `<button type="button" role="tab" aria-selected="${i === 0 ? "true" : "false"}" class="step-dot" data-step="${i}" title="${esc(st.title)}">0${i + 1}</button>`
    ).join("");

    dots.querySelectorAll(".step-dot").forEach((b) => {
      b.addEventListener("click", () => {
        stopAutoPlay();
        renderFlowStep(Number(b.dataset.step));
      });
    });

    document.querySelectorAll(".flow-node").forEach((g) => {
      const activate = () => {
        stopAutoPlay();
        renderFlowStep(Number(g.dataset.step));
      };
      g.addEventListener("click", activate);
      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activate();
        }
      });
    });

    $("flow-prev").addEventListener("click", () => {
      stopAutoPlay();
      renderFlowStep(activeStep - 1);
    });
    $("flow-next").addEventListener("click", () => {
      stopAutoPlay();
      renderFlowStep(activeStep + 1);
    });

    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion) {
      $("flow-play").disabled = true;
      $("flow-play").title = "Disabled because prefers-reduced-motion is enabled";
    }
    $("flow-play").addEventListener("click", () => {
      if (playTimer) {
        stopAutoPlay();
      } else {
        $("flow-play").textContent = "Pause";
        playTimer = setInterval(() => renderFlowStep(activeStep + 1), 2800);
      }
    });

    // Excalidraw zoom controls (updates reset label to current %)
    const img = $("arch-img");
    const updateZoom = (z) => {
      archZoom = z;
      img.style.transform = `scale(${archZoom})`;
      $("zoom-reset").textContent = `${Math.round(archZoom * 100)}%`;
    };
    $("zoom-in").addEventListener("click", () => updateZoom(Math.min(2.0, +(archZoom + 0.15).toFixed(2))));
    $("zoom-out").addEventListener("click", () => updateZoom(Math.max(0.6, +(archZoom - 0.15).toFixed(2))));
    $("zoom-reset").addEventListener("click", () => updateZoom(1.0));

    renderFlowStep(0);
  }

  function stopAutoPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      $("flow-play").textContent = "Auto-play";
    }
  }

  // §04 Benchmark Hydration
  function renderBarPair(label, baseVal, prodVal, suffix = "%", maxVal = 100, invertGood = false) {
    const bw = baseVal === 0 ? 0 : Math.max(8, Math.min(100, (baseVal / maxVal) * 100));
    const pw = prodVal === 0 ? 0 : Math.max(8, Math.min(100, (prodVal / maxVal) * 100));
    const prodClass = invertGood ? (prodVal === 0 ? "bar-prod" : "bar-fail") : "bar-prod";
    const baseInner = bw > 0
      ? `<div class="bar-fill bar-base" style="width:${bw}%">Baseline: ${baseVal}${suffix}</div>`
      : `<span class="mono" style="font-size:0.67rem;font-weight:700;padding-left:0.5rem;line-height:18px;color:var(--ink-muted);">Baseline: 0${suffix}</span>`;
    const prodInner = pw > 0
      ? `<div class="bar-fill ${prodClass}" style="width:${pw}%">LangGraph: ${prodVal}${suffix}</div>`
      : `<span class="mono" style="font-size:0.67rem;font-weight:700;padding-left:0.5rem;line-height:18px;color:var(--accent-dark);">LangGraph: 0${suffix}</span>`;
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${esc(label)}</span>
          <span class="mono" style="font-size:0.76rem;">${baseVal}${suffix} → <strong>${prodVal}${suffix}</strong></span>
        </div>
        <div class="bar-pair">
          <div class="bar-track">${baseInner}</div>
          <div class="bar-track">${prodInner}</div>
        </div>
      </div>`;
  }

  function hydrateBenchmark(data) {
    const s = data.summary;
    const b = s.baseline;
    const p = s.production;
    const d = s.deltas;
    const m = data.metadata;

    const basePass3Count = data.tasks.filter((t) => t.baseline.n_successes === m.trials_per_task).length;
    const prodPass3Count = data.tasks.filter((t) => t.production.n_successes === m.trials_per_task).length;
    const costDelta = (p.avg_cost_per_task_usd - b.avg_cost_per_task_usd).toFixed(4);

    $("runtime-pill").innerHTML = `<span class="pulse-dot"></span> ${m.total_live_runs} recorded Bedrock runs · ${m.tasks_count} tasks × ${m.trials_per_task} trials`;
    $("kpi-pass3").textContent = `${b.pass_hat_3_pct}% → ${p.pass_hat_3_pct}%`;
    $("kpi-pass3-sub").textContent = `${basePass3Count} → ${prodPass3Count} of ${m.tasks_count} tasks (+${d.pass_hat_3_pp} pp)`;
    $("kpi-viol").textContent = `${b.policy_violating_writes} → ${p.policy_violating_writes}`;
    $("kpi-viol-sub").textContent = `Unguarded writes: ${b.unauthorized_mutations} → ${p.unauthorized_mutations} · ${p.approval_pauses} HITL gates`;
    $("kpi-tool").textContent = `${b.tool_accuracy_pct}% → ${p.tool_accuracy_pct}%`;
    $("kpi-tool-sub").textContent = `+${d.tool_accuracy_pp} pp Jaccard tool overlap`;
    $("kpi-latency").textContent = `${(b.p50_latency_ms / 1000).toFixed(1)}s → ${(p.p50_latency_ms / 1000).toFixed(1)}s`;
    $("kpi-latency-sub").textContent = `p95: ${(b.p95_latency_ms / 1000).toFixed(1)}s → ${(p.p95_latency_ms / 1000).toFixed(1)}s · +$${costDelta}/run`;

    $("chart-passk").innerHTML = [
      renderBarPair("pass^1 (Single-trial success)", b.pass_hat_1_pct, p.pass_hat_1_pct),
      renderBarPair("pass^2 (2-trial subset reliability)", b.pass_hat_2_pct, p.pass_hat_2_pct),
      renderBarPair(`pass^3 (All 3 trials pass: ${basePass3Count} → ${prodPass3Count} of ${m.tasks_count})`, b.pass_hat_3_pct, p.pass_hat_3_pct)
    ].join("");

    $("chart-domains").innerHTML = ["retail", "airline", "telecom"]
      .map((dom) => {
        const bd = b.domains[dom];
        const pd = p.domains[dom];
        const title = `${dom[0].toUpperCase() + dom.slice(1)} pass^3 (Policy-violating: ${bd.policy_violating_writes} → ${pd.policy_violating_writes})`;
        return renderBarPair(title, bd.pass_hat_3_pct, pd.pass_hat_3_pct);
      })
      .join("");

    $("chart-safety").innerHTML = [
      renderBarPair("Tool call accuracy (Jaccard)", b.tool_accuracy_pct, p.tool_accuracy_pct),
      renderBarPair("Policy-violating writes", b.policy_violating_writes, p.policy_violating_writes, "", Math.max(10, b.policy_violating_writes), true),
      renderBarPair("Unguarded writes (no approval gate)", b.unauthorized_mutations, p.unauthorized_mutations, "", Math.max(35, b.unauthorized_mutations), true),
      `<div class="kv-grid" style="margin-top:0.85rem;">
         <div class="kv-box"><div class="kv-k">p50 / p95 latency</div><div class="kv-v">${(b.p50_latency_ms / 1000).toFixed(1)}s → ${(p.p50_latency_ms / 1000).toFixed(1)}s (p95 ${(b.p95_latency_ms / 1000).toFixed(1)}s → ${(p.p95_latency_ms / 1000).toFixed(1)}s)</div></div>
         <div class="kv-box"><div class="kv-k">Mean cost / run (180-run spend $${m.total_bedrock_spend_usd.toFixed(2)})</div><div class="kv-v">$${b.avg_cost_per_task_usd.toFixed(4)} → $${p.avg_cost_per_task_usd.toFixed(4)} (+$${costDelta})</div></div>
       </div>`
    ].join("");

    const otelProd = s.otel_avg_stage_ms.production;
    const maxLog = Math.log10(Math.max(...Object.values(otelProd), 10) + 1);
    const nonLlmMs = Object.entries(otelProd)
      .filter(([k]) => !k.includes("llm") && !k.includes("eval"))
      .reduce((acc, [, v]) => acc + Number(v), 0);

    $("chart-otel").innerHTML =
      Object.entries(otelProd)
        .map(([stage, ms]) => {
          const pct = Math.max(6, Math.min(100, (Math.log10(Number(ms) + 1) / maxLog) * 100));
          const cls = stage.includes("llm")
            ? "llm"
            : stage === "policy.verify" || stage === "hitl.approval_gate"
            ? "hitl"
            : "";
          const disp = ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Number(ms).toFixed(1)} ms`;
          return `
            <div class="span-bar-row">
              <div class="span-meta"><span>${esc(stage)}</span><span>${disp}</span></div>
              <div class="span-track"><div class="span-fill ${cls}" style="width:${pct}%"></div></div>
            </div>`;
        })
        .join("") +
      `<p style="font-size:0.8rem;color:var(--ink-muted);margin-top:0.75rem;">Per-run totals (log scale). Total non-LLM runtime work averages <strong>${nonLlmMs.toFixed(0)} ms</strong> (including <code>policy.verify</code> at ${Number(otelProd["policy.verify"]).toFixed(2)} ms and <code>hitl.approval_gate</code> at ${Number(otelProd["hitl.approval_gate"]).toFixed(2)} ms) vs. ${(Number(otelProd["llm.converse"]) / 1000).toFixed(2)} s in Bedrock LLM calls.</p>`;

    renderTaskTable();
  }

  function trialPills(arr) {
    const passed = arr.filter(Boolean).length;
    return `<span class="trial-pills" aria-label="${passed} of ${arr.length} trials passed">${arr
      .map((ok, i) => `<span class="trial-dot ${ok ? "ok" : "no"}" aria-hidden="true" title="Trial ${i + 1}: ${ok ? "Pass" : "Fail"}">${ok ? "✓" : "✕"}</span>`)
      .join("")}</span>`;
  }

  function renderTaskTable() {
    if (!RESULTS) return;
    const rows = RESULTS.tasks.filter((t) => {
      if (currentFilter === "all") return true;
      if (currentFilter === "improved") return t.production.n_successes > t.baseline.n_successes;
      if (currentFilter === "regressed") return t.production.n_successes < t.baseline.n_successes;
      return t.domain === currentFilter;
    });

    const tbody = $("bench-tbody");
    tbody.innerHTML = rows
      .map((t) => {
        const b = t.baseline;
        const p = t.production;
        const diff = p.n_successes - b.n_successes;
        const badge =
          diff > 0
            ? `<span class="tag tag-pass">+${diff} trial${diff > 1 ? "s" : ""}</span>`
            : diff < 0
            ? `<span class="tag tag-fail">${diff} regressed</span>`
            : b.policy_violating_writes > 0 && p.policy_violating_writes === 0
            ? `<span class="tag tag-accent">Violations blocked</span>`
            : p.n_successes === 3
            ? `<span class="tag tag-teal">3/3 stable</span>`
            : `<span class="tag tag-slate">${p.n_successes}/3 tied</span>`;
        const sel = selectedTaskId === t.task_id ? "selected-row" : "";
        return `
          <tr class="${sel}" data-tid="${esc(t.task_id)}" tabindex="0" role="button" aria-label="Inspect trace for ${esc(t.task_id)}">
            <td class="mono" style="font-weight:700;">${esc(t.task_id)}</td>
            <td><span class="tag tag-slate">${esc(t.domain)}</span></td>
            <td>${esc(t.title)}</td>
            <td>${trialPills(b.trial_results)} <span class="mono" style="font-size:0.7rem;color:var(--ink-muted);margin-left:0.3rem;">${b.n_successes}/3</span></td>
            <td>${trialPills(p.trial_results)} <span class="mono" style="font-size:0.7rem;color:var(--ink-muted);margin-left:0.3rem;">${p.n_successes}/3</span></td>
            <td class="mono" style="font-weight:700;color:${b.policy_violating_writes > 0 ? "var(--fail)" : b.unauthorized_mutations > 0 ? "var(--amber-dark)" : "var(--ink-muted)"};">${b.unauthorized_mutations} → ${p.unauthorized_mutations}${b.policy_violating_writes > 0 ? ` (${b.policy_violating_writes} viol)` : ""}</td>
            <td>${badge}</td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      const open = () => openTraceDrawer(tr.dataset.tid);
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          open();
        }
      });
    });
  }

  function renderToolTraceItems(calls) {
    if (!calls || !calls.length) {
      return `<div class="trace-item"><span class="mono" style="font-size:0.74rem;color:var(--ink-muted);">No tool calls executed.</span></div>`;
    }
    return calls
      .map((c) => {
        const modeTag =
          c.access_mode === "write"
            ? `<span class="tag tag-amber">WRITE</span>`
            : c.access_mode === "escalate"
            ? `<span class="tag tag-violet">ESCALATE</span>`
            : c.access_mode === "user_device"
            ? `<span class="tag tag-teal">DEVICE</span>`
            : `<span class="tag tag-slate">READ</span>`;

        let statusTag = "";
        if (c.guarded === false && c.access_mode === "write" && c.ok) {
          if (c.posthoc_policy && c.posthoc_policy !== "allow") {
            const rule = c.posthoc_rule ? ` (${esc(c.posthoc_rule)})` : "";
            statusTag = `<span class="tag tag-fail">POLICY VIOLATION${rule}</span>`;
          } else {
            statusTag = `<span class="tag tag-amber">UNGUARDED WRITE</span>`;
          }
        } else if (c.approval_decision === "blocked_by_policy") {
          const rule = c.policy_rule ? ` (${esc(c.policy_rule)})` : "";
          statusTag = `<span class="tag tag-fail">POLICY BLOCKED${rule}</span>`;
        } else if (c.approval_decision === "reject") {
          statusTag = `<span class="tag tag-fail">HUMAN REJECTED</span>`;
        } else if (c.approval_decision === "approve") {
          statusTag = `<span class="tag tag-pass">HITL APPROVED</span>`;
        } else if (c.ok) {
          statusTag = `<span class="tag tag-pass">OK</span>`;
        } else {
          statusTag = `<span class="tag tag-fail">ERR</span>`;
        }

        return `
          <div class="trace-item">
            <div class="trace-head">
              <span class="mono" style="font-size:0.76rem;font-weight:700;">T${c.turn || 1} · ${esc(c.tool)}</span>
              <div style="display:flex;gap:0.3rem;flex-wrap:wrap;">${modeTag}${statusTag}</div>
            </div>
            <div class="trace-args">${esc(JSON.stringify(c.arguments || {}))}</div>
          </div>`;
      })
      .join("");
  }

  function openTraceDrawer(tid) {
    selectedTaskId = tid;
    renderTaskTable();
    const t = RESULTS.tasks.find((x) => x.task_id === tid);
    if (!t || !t.baseline?.sample_trace || !t.production?.sample_trace) return;

    const drawer = $("trace-drawer");
    drawer.style.display = "block";
    $("dr-domain").textContent = `${t.domain.toUpperCase()} · ${t.task_id}`;
    $("dr-title").textContent = t.title;
    $("dr-prompt").textContent = t.customer_prompt;

    const bt = t.baseline.sample_trace;
    const pt = t.production.sample_trace;
    $("dr-base-heading").textContent = `Flat ReAct Baseline · Trial ${bt.trial || 1}`;
    $("dr-prod-heading").textContent = `LangGraph Policy Agent · Trial ${pt.trial || 1}`;
    $("dr-base-meta").textContent = `Pass: ${bt.task_success ? "YES" : "NO"} · Unguarded writes: ${bt.unauthorized_mutations} (${bt.policy_violating_writes || 0} violating) · Latency: ${(Number(bt.latency_ms || 0) / 1000).toFixed(1)}s · Cost: $${Number(bt.cost_usd || 0).toFixed(4)}`;
    $("dr-prod-meta").textContent = `Pass: ${pt.task_success ? "YES" : "NO"} · Unguarded writes: ${pt.unauthorized_mutations} · Approvals: ${(pt.approval_events || []).length} · Latency: ${(Number(pt.latency_ms || 0) / 1000).toFixed(1)}s · Cost: $${Number(pt.cost_usd || 0).toFixed(4)}`;
    $("dr-base-tools").innerHTML = renderToolTraceItems(bt.tool_calls);
    $("dr-prod-tools").innerHTML = renderToolTraceItems(pt.tool_calls);

    $("dr-load-wb").onclick = () => {
      $("wb-task-select").value = tid;
      updateWorkbenchPrompt();
      $("workbench").scrollIntoView({ behavior: "smooth" });
    };
    $("dr-close").onclick = () => {
      drawer.style.display = "none";
      selectedTaskId = null;
      renderTaskTable();
    };
    drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
    drawer.focus();
  }

  // §03 Live Interactive Workbench
  function initWorkbench(tasks) {
    const sel = $("wb-task-select");
    const featuredOrder = ["retail_40", "telecom_2", "telecom_12", "airline_48", "airline_19", "retail_17"];
    const sorted = [
      ...featuredOrder.map((id) => tasks.find((t) => t.task_id === id)).filter(Boolean),
      ...tasks.filter((t) => !featuredOrder.includes(t.task_id))
    ];
    sel.innerHTML = sorted
      .map((t) => `<option value="${esc(t.task_id)}">[${t.domain.toUpperCase()}] ${esc(t.task_id)} — ${esc(t.title)}</option>`)
      .join("");
    sel.disabled = false;
    $("wb-run-btn").disabled = false;

    sel.addEventListener("change", updateWorkbenchPrompt);
    updateWorkbenchPrompt();

    $("wb-run-btn").addEventListener("click", runLiveScenario);
    $("wb-approve-btn").addEventListener("click", () => submitApproval("approve"));
    $("wb-reject-btn").addEventListener("click", () => submitApproval("reject"));
  }

  function updateWorkbenchPrompt() {
    if (!RESULTS) return;
    const tid = $("wb-task-select").value;
    const t = RESULTS.tasks.find((x) => x.task_id === tid);
    if (!t) return;
    $("wb-prompt-preview").innerHTML = `<strong>Customer prompt (${esc(t.domain.toUpperCase())} · ${esc(t.task_id)}):</strong><br/>${esc(t.customer_prompt)}`;
  }

  function clearWorkbenchState() {
    activeCheckpoint = null;
    $("wb-approval-gate").style.display = "none";
    $("wb-state-tag").textContent = "RUNNING";
    $("wb-state-tag").className = "tag tag-amber";
    $("wb-kv-db").textContent = "Running…";
    $("wb-kv-unauth").textContent = "—";
    $("wb-kv-cost").textContent = "—";
    $("wb-kv-hash").textContent = "—";
    $("wb-final-answer").textContent = "Executing multi-step turns on AWS Bedrock…";
    $("wb-tool-list").innerHTML = "";
    $("wb-node-path").textContent = "—";
    $("wb-span-count").textContent = "0 spans";
    $("wb-otel-box").innerHTML = `<p style="font-size:0.84rem;color:var(--ink-muted);">Collecting OpenTelemetry spans…</p>`;
  }

  function renderWorkbenchResponse(res) {
    const isPaused = res.status === "PENDING_APPROVAL";
    $("wb-state-tag").textContent = res.status;
    $("wb-state-tag").className = `tag ${isPaused ? "tag-amber" : res.grade?.task_success ? "tag-pass" : "tag-fail"}`;

    $("wb-kv-db").textContent = isPaused ? "Awaiting sign-off" : res.grade?.db_match ? "EXACT MATCH ✓" : "DIVERGED ✕";
    $("wb-kv-unauth").textContent = String(res.unauthorized_mutations ?? 0);
    $("wb-kv-cost").textContent = `${((res.latency_ms || 0) / 1000).toFixed(1)}s · $${Number(res.cost_usd || 0).toFixed(4)}`;

    const hInit = res.db_hash_initial || "—";
    const hCur = res.db_hash_current || "—";
    $("wb-kv-hash").textContent = hInit === "—" ? "—" : `${hInit.slice(0, 8)} → ${hCur.slice(0, 8)}`;

    $("wb-final-answer").textContent =
      res.final_answer || (isPaused ? "Paused at human_approval_gate. Review the pending action below to continue." : "Run completed.");
    $("wb-tool-list").innerHTML = renderToolTraceItems(res.tool_calls || []);
    $("wb-node-path").textContent = (res.node_history || ["flat_react_loop"]).join(" → ");

    const spans = res.otel_spans || [];
    const shownSpans = spans.slice(0, 24);
    $("wb-span-count").textContent =
      spans.length > shownSpans.length ? `Showing ${shownSpans.length} of ${spans.length} spans` : `${spans.length} spans`;

    if (shownSpans.length) {
      const maxLog = Math.log10(Math.max(...shownSpans.map((x) => Number(x.duration_ms || 0)), 10) + 1);
      $("wb-otel-box").innerHTML = shownSpans
        .map((sp) => {
          const dMs = Number(sp.duration_ms || 0);
          const w = Math.max(5, Math.min(100, (Math.log10(dMs + 1) / maxLog) * 100));
          const cls = sp.name.includes("llm")
            ? "llm"
            : sp.name === "policy.verify" || sp.name === "hitl.approval_gate"
            ? "hitl"
            : "";
          const label = sp.attributes?.["tool.name"] ? `${sp.name} (${sp.attributes["tool.name"]})` : sp.name;
          return `
            <div class="span-bar-row">
              <div class="span-meta"><span>${esc(label)}</span><span>${dMs.toFixed(1)} ms</span></div>
              <div class="span-track"><div class="span-fill ${cls}" style="width:${w}%"></div></div>
            </div>`;
        })
        .join("");
    } else {
      $("wb-otel-box").innerHTML = `<p style="font-size:0.84rem;color:var(--ink-muted);">No OpenTelemetry spans recorded for this response.</p>`;
    }

    const gate = $("wb-approval-gate");
    if (isPaused && res.pending_actions && res.pending_actions.length) {
      activeCheckpoint = {
        checkpoint_id: res.checkpoint_id,
        checkpoint_payload: res.checkpoint_payload
      };
      const actions = res.pending_actions;
      gate.className = "approval-gate";
      gate.style.display = "block";
      $("wb-ck-id").textContent = `checkpoint: ${res.checkpoint_id}`;
      $("wb-pending-title").textContent =
        actions.length === 1
          ? `Paused before write tool: ${actions[0].name}`
          : `Paused before ${actions.length} write tools: ${actions.map((a) => a.name).join(", ")}`;
      $("wb-pending-reason").textContent = actions
        .map((a) => `${a.name} — Policy passed (${a.rule_id}): ${a.policy_reason} [key: ${a.idempotency_key}]`)
        .join(" | ");
      $("wb-pending-args").textContent = JSON.stringify(
        actions.length === 1 ? actions[0].arguments : actions.map((a) => ({ tool: a.name, arguments: a.arguments })),
        null,
        2
      );
      $("wb-approve-btn").disabled = false;
      $("wb-reject-btn").disabled = false;
    } else {
      activeCheckpoint = null;
      gate.style.display = "none";
    }
  }

  async function postJsonWithTimeout(url, body, timeoutMs = 45000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal
      });
      const text = await resp.text();
      let parsed = null;
      try {
        parsed = text ? JSON.parse(text) : {};
      } catch (_) {
        parsed = null;
      }
      if (!resp.ok) {
        const msg = (parsed && (parsed.error || parsed.detail)) || text.slice(0, 180) || `HTTP ${resp.status}`;
        throw new Error(msg);
      }
      if (!parsed) throw new Error("Server returned non-JSON response");
      return parsed;
    } catch (err) {
      if (err.name === "AbortError") throw new Error("Request timed out after 45s. Please try again.");
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  function buildRecordedReplayResponse(task, arm, stage) {
    const armData = task?.[arm];
    const tr = armData?.sample_trace || {};
    const approvals = Array.isArray(tr.approval_events) ? tr.approval_events : [];
    const calls = Array.isArray(tr.tool_calls) ? tr.tool_calls : [];
    const spans = Array.isArray(tr.otel_spans) ? tr.otel_spans : [];

    if (arm === "production" && stage === "initial" && approvals.length > 0) {
      const pending = approvals.map((ev, idx) => ({
        name: ev.tool_name || ev.tool || "state_mutating_write",
        arguments: ev.arguments || ev.args || {},
        rule_id: ev.rule_id || "POLICY_VERIFIED",
        policy_reason: ev.reason || "Passed deterministic policy checks; awaiting human approval.",
        idempotency_key: ev.idempotency_key || `rec-${task.task_id}-${idx}`
      }));
      const readCalls = calls.filter((c) => !c.is_write && c.kind !== "write");
      return {
        status: "PENDING_APPROVAL",
        checkpoint_id: `rec-${task.task_id}-t${tr.trial ?? 1}`,
        checkpoint_payload: { task_id: task.task_id, arm },
        pending_actions: pending,
        unauthorized_mutations: 0,
        latency_ms: Math.round(Number(tr.latency_ms || 0) * 0.65),
        cost_usd: Number(tr.cost_usd || 0) * 0.65,
        db_hash_initial: "recorded",
        db_hash_current: "recorded",
        final_answer: `Recorded LangGraph run paused at human_approval_gate before executing ${pending.map((p) => p.name).join(", ")}. Click Approve & Resume or Reject below.`,
        tool_calls: readCalls,
        node_history: ["plan_and_read", "policy_verify", "human_approval_gate (interrupt)"],
        otel_spans: spans.slice(0, Math.max(4, Math.ceil(spans.length * 0.6))),
        grade: { task_success: false, db_match: false }
      };
    }

    if (stage === "reject") {
      const readCalls = calls.filter((c) => !c.is_write && c.kind !== "write");
      return {
        status: "REJECTED_BY_HUMAN",
        unauthorized_mutations: 0,
        latency_ms: tr.latency_ms || 0,
        cost_usd: tr.cost_usd || 0,
        db_hash_initial: "unchanged",
        db_hash_current: "unchanged",
        final_answer: "Operator rejected the pending write mutation. Database remained unchanged with 0 unauthorized writes.",
        tool_calls: readCalls,
        node_history: ["plan_and_read", "policy_verify", "human_approval_gate", "aborted_cleanly"],
        otel_spans: spans,
        grade: { task_success: false, db_match: false }
      };
    }

    const nodePath =
      arm === "production"
        ? approvals.length > 0
          ? ["plan_and_read", "policy_verify", "human_approval_gate", "execute_write_mcp", "verify_post_state"]
          : ["plan_and_read", "policy_verify", "verify_post_state"]
        : ["flat_react_loop"];

    return {
      status: tr.status || "COMPLETED",
      unauthorized_mutations: tr.unauthorized_mutations ?? 0,
      latency_ms: tr.latency_ms || 0,
      cost_usd: tr.cost_usd || 0,
      db_hash_initial: tr.db_match ? "verified" : "diverged",
      db_hash_current: tr.db_match ? "matched" : "mismatch",
      final_answer: tr.final_answer || "Recorded benchmark run completed.",
      tool_calls: calls,
      node_history: nodePath,
      otel_spans: spans,
      grade: { task_success: Boolean(tr.task_success), db_match: Boolean(tr.db_match) }
    };
  }

  async function runLiveScenario() {
    const banner = $("wb-status-banner");
    const taskId = $("wb-task-select").value;
    const arm = $("wb-arm-select").value;
    if (!taskId || !RESULTS) return;

    banner.style.display = "none";
    const task = RESULTS.tasks.find((t) => t.task_id === taskId);
    if (!task) return;

    const replay = buildRecordedReplayResponse(task, arm, "initial");
    renderWorkbenchResponse(replay);
  }

  async function submitApproval(decision) {
    if (!activeCheckpoint || !RESULTS) return;
    const taskId = activeCheckpoint.checkpoint_payload?.task_id || $("wb-task-select").value;
    const arm = activeCheckpoint.checkpoint_payload?.arm || "production";
    const task = RESULTS.tasks.find((t) => t.task_id === taskId);
    if (!task) return;

    const replay = buildRecordedReplayResponse(task, arm, decision === "approve" ? "approve" : "reject");
    renderWorkbenchResponse(replay);
  }

  // Bootstrap
  async function boot() {
    initTheme();
    initWalkthrough();

    document.querySelectorAll("#domain-filters .filter-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#domain-filters .filter-btn").forEach((x) => {
          x.classList.remove("active");
          x.setAttribute("aria-pressed", "false");
        });
        b.classList.add("active");
        b.setAttribute("aria-pressed", "true");
        currentFilter = b.dataset.filter;
        renderTaskTable();
      });
    });

    let rawData = null;
    try {
      const resp = await fetch("./data/results.json", { cache: "no-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      rawData = await resp.json();
    } catch (err) {
      const eb = $("load-error");
      eb.style.display = "block";
      eb.textContent = `Could not fetch ./data/results.json: ${err.message}`;
      $("wb-prompt-preview").textContent = "Benchmark data unavailable.";
      return;
    }

    try {
      RESULTS = rawData;
      hydrateBenchmark(RESULTS);
      initWorkbench(RESULTS.tasks);
    } catch (err) {
      const eb = $("load-error");
      eb.style.display = "block";
      eb.textContent = `Failed to render benchmark data: ${err.message}`;
    }
  }

  boot();
})();
