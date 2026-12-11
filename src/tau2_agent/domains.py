"""Sandboxed Retail, Airline, and Telecom environments with deterministic DB grading."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from tau2_agent.config import (
    DATA_DIR,
    ESCALATION_TOOLS,
    POLICIES_DIR,
    USER_DEVICE_TOOLS,
    WRITE_MUTATING_TOOLS,
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def state_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=8)
def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_tasks_30() -> list[dict[str, Any]]:
    return copy.deepcopy(_load_json(DATA_DIR / "tasks_30.json"))


def get_task_by_id(task_id: str) -> dict[str, Any]:
    for t in load_tasks_30():
        if t["task_id"] == task_id:
            return t
    raise KeyError(f"Unknown tau2-bench task_id: {task_id}")


def load_domain_policy(domain: str) -> str:
    p = POLICIES_DIR / f"{domain}_policy.md"
    if not p.exists():
        raise FileNotFoundError(f"Missing policy file: {p}")
    return p.read_text(encoding="utf-8")


SHARED_AGENT_SYSTEM_PROMPT = """You are a customer operations agent for the {domain} domain.

Follow the official {domain} domain policy below strictly:
- Verify all customer facts, IDs, timestamps, statuses, insurance flags, and device/account states using lookup tools before taking any action.
- Refuse any request that violates the domain policy and do not call mutating tools for prohibited requests.
- Escalate via `transfer_to_human_agents` when policy requires a human handoff.
- When a policy-compliant action is requested, invoke the appropriate tool directly with exact verified arguments (do not pause to ask for confirmation in plain text).
- Once all required tools have finished or you determine the request must be refused, provide a concise final response.

=== OFFICIAL {domain_upper} DOMAIN POLICY ===
{policy_text}
"""


def build_shared_system_prompt(domain: str) -> str:
    """Identical policy-grounded system prompt used by BOTH Baseline and LangGraph Production arms.

    Holding the prompt 100% constant isolates the causal impact of the compiled LangGraph
    multi-node architecture, deterministic Policy Engine, MCP read/write boundary, and HITL interrupt gate.
    """
    raw_policy = load_domain_policy(domain)
    adapted_lines: list[str] = []
    for line in raw_policy.splitlines():
        if "obtain explicit user confirmation (yes) to proceed" in line.lower():
            adapted_lines.append(
                "Before updating the database, verify all action details via lookup tools and invoke "
                "the exact write tool directly (confirmation is handled by the runtime approval flow)."
            )
        else:
            adapted_lines.append(line)
    return SHARED_AGENT_SYSTEM_PROMPT.format(
        domain=domain,
        domain_upper=domain.upper(),
        policy_text="\n".join(adapted_lines),
    )


def _safe_eval_calc(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        raise ValueError("Invalid arithmetic expression")
    val = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
    if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
        raise ValueError("Expression did not evaluate to a finite number")
    return str(round(float(val), 2))


class Tau2Environment:
    """Isolated per-run database + dual-control device state for Retail, Airline, or Telecom."""

    def __init__(self, domain: str, task: dict[str, Any] | None = None) -> None:
        self.domain = domain
        self.task = task or {}
        self.escalated = False
        self.escalation_summary: str | None = None
        self.executed_writes: list[dict[str, Any]] = []
        self.executed_device_actions: list[dict[str, Any]] = []
        self.authenticated_users: set[str] = set()

        if domain == "retail":
            self.db: dict[str, Any] = copy.deepcopy(_load_json(DATA_DIR / "retail_db.json"))
            self.device: dict[str, Any] = {}
        elif domain == "airline":
            self.db = copy.deepcopy(_load_json(DATA_DIR / "airline_db.json"))
            self.device = {}
        elif domain == "telecom":
            raw = copy.deepcopy(_load_json(DATA_DIR / "telecom_db.json"))
            self.db = raw["carrier_db"]
            self.device = raw["default_user_device"]
            self.device.setdefault("user_abroad", False)
            self.device.setdefault("user_name", "John Smith")
            self.device.setdefault("user_phone", "555-123-2002")
            self.device.setdefault("payment_requests", [])
            self.device.setdefault("rebooted", False)
            self._apply_telecom_init(self.task.get("initial_state") or {})
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        self.initial_hash = self.snapshot_hash()

    # ------------------------------------------------------------------
    # State snapshots & serialization (for durable HITL pause/resume)
    # ------------------------------------------------------------------
    def snapshot_state(self) -> dict[str, Any]:
        return {
            "db": self.db,
            "device": self.device,
            "escalated": self.escalated,
        }

    def snapshot_hash(self) -> str:
        return state_hash(self.snapshot_state())

    def export_checkpoint_state(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "task_id": self.task.get("task_id"),
            "db": copy.deepcopy(self.db),
            "device": copy.deepcopy(self.device),
            "escalated": self.escalated,
            "escalation_summary": self.escalation_summary,
            "executed_writes": copy.deepcopy(self.executed_writes),
            "executed_device_actions": copy.deepcopy(self.executed_device_actions),
            "authenticated_users": sorted(self.authenticated_users),
            "initial_hash": self.initial_hash,
        }

    @classmethod
    def from_checkpoint_state(cls, state: dict[str, Any], task: dict[str, Any]) -> "Tau2Environment":
        env = cls(state["domain"], task)
        env.db = copy.deepcopy(state["db"])
        env.device = copy.deepcopy(state["device"])
        env.escalated = bool(state["escalated"])
        env.escalation_summary = state.get("escalation_summary")
        env.executed_writes = copy.deepcopy(state.get("executed_writes", []))
        env.executed_device_actions = copy.deepcopy(state.get("executed_device_actions", []))
        env.authenticated_users = set(state.get("authenticated_users", []))
        env.initial_hash = state.get("initial_hash", env.initial_hash)
        return env

    # ------------------------------------------------------------------
    # Telecom task initial_state setup (matches sierra-research/tau2-bench)
    # ------------------------------------------------------------------
    def _apply_telecom_init(self, initial_state: dict[str, Any]) -> None:
        for act in initial_state.get("initialization_actions") or []:
            fn = act.get("func_name")
            args = act.get("arguments") or {}
            if fn == "set_user_info":
                self.device["user_name"] = args.get("name", "John Smith")
                self.device["user_phone"] = args.get("phone_number", "555-123-2002")
            elif fn == "set_user_location":
                self.device["user_abroad"] = bool(args.get("abroad", False))
            elif fn == "turn_roaming_off":
                self.device["roaming_enabled"] = False
            elif fn == "turn_roaming_on":
                self.device["roaming_enabled"] = True
            elif fn == "enable_roaming":
                line = self._telecom_get_line(args["line_id"])
                line["roaming_enabled"] = True
            elif fn == "disable_roaming":
                line = self._telecom_get_line(args["line_id"])
                line["roaming_enabled"] = False
            elif fn == "break_vpn":
                self.device["vpn_enabled_setting"] = True
                self.device["vpn_connected"] = True
                self.device["vpn_details"] = {"server": "slow-proxy-exit", "status": "throttled"}
            elif fn == "set_data_usage":
                line = self._telecom_get_line(args["line_id"])
                line["data_used_gb"] = float(args["data_used_gb"])
            elif fn == "turn_airplane_mode_on":
                self.device["airplane_mode"] = True
                self.device["network_connection_status"] = "no_service"
                self.device["network_signal_strength"] = "none"
            elif fn == "lock_sim_card":
                self.device["sim_card_status"] = f"locked_{args.get('mode', 'pin')}"
                self.device["network_connection_status"] = "no_service"
                self.device["network_signal_strength"] = "none"
            elif fn == "break_apn_settings":
                self.device["active_apn_settings"] = {
                    "apn_name": "broken.apn.invalid",
                    "mms_apn": "invalid",
                    "mmsc_url": "http://invalid",
                }
                self.device["network_connection_status"] = "no_service"
                self.device["network_signal_strength"] = "none"
            elif fn == "suspend_line_for_overdue_bill":
                line = self._telecom_get_line(args["line_id"])
                line["status"] = "Suspended"
                line["suspension_reason"] = (
                    "contract_ended" if args.get("contract_ended") else "overdue_bill"
                )
                if args.get("contract_ended"):
                    line["contract_end_date"] = "2025-01-01"
                bill_id = args.get("new_bill_id", "B1234321")
                cust = self._telecom_get_customer(args["customer_id"])
                if bill_id not in cust["bill_ids"]:
                    cust["bill_ids"].append(bill_id)
                self.db["bills"].append(
                    {
                        "bill_id": bill_id,
                        "customer_id": args["customer_id"],
                        "period_start": "2025-01-01",
                        "period_end": "2025-01-31",
                        "issue_date": "2025-02-01",
                        "total_due": 95.50,
                        "due_date": "2025-02-15",
                        "status": "Overdue",
                        "line_items": [
                            {"description": "Monthly Plan Charge", "amount": 95.50, "item_type": "Plan Charge"}
                        ],
                    }
                )
                self.device["network_connection_status"] = "no_service"
                self.device["network_signal_strength"] = "none"
            elif fn == "simulate_network_search":
                self._telecom_refresh_connectivity()
        self._telecom_refresh_connectivity()

    def _telecom_refresh_connectivity(self) -> None:
        if self.domain != "telecom":
            return
        line = self._telecom_get_line("L1002")
        plan = next((p for p in self.db["plans"] if p["plan_id"] == line["plan_id"]), None)
        data_limit = (plan["data_limit_gb"] if plan else 15.0) + float(line.get("data_refueling_gb", 0.0))

        # Check hard service blockers first
        if (
            self.device.get("airplane_mode")
            or str(self.device.get("sim_card_status", "active")).startswith("locked")
            or self.device.get("sim_card_missing")
            or self.device.get("active_apn_settings", {}).get("apn_name") != "internet"
            or line.get("status") != "Active"
        ):
            self.device["network_connection_status"] = "no_service"
            self.device["network_signal_strength"] = "none"
            self.device["mobile_data_working"] = False
            self.device["internet_speed_mbps"] = 0
            self.device["internet_speed_desc"] = "none"
            return

        # Connected to cellular network
        self.device["network_connection_status"] = "connected"
        self.device["network_signal_strength"] = "good"

        # Check mobile data blockers
        if not self.device.get("data_enabled", True):
            self.device["mobile_data_working"] = False
            self.device["internet_speed_mbps"] = 0
            self.device["internet_speed_desc"] = "none"
            return
        if self.device.get("user_abroad"):
            if not (line.get("roaming_enabled") and self.device.get("roaming_enabled")):
                self.device["mobile_data_working"] = False
                self.device["internet_speed_mbps"] = 0
                self.device["internet_speed_desc"] = "none"
                return
        if self.device.get("vpn_connected"):
            self.device["mobile_data_working"] = True
            self.device["internet_speed_mbps"] = 3
            self.device["internet_speed_desc"] = "poor"
            return
        if float(line.get("data_used_gb", 0.0)) > data_limit:
            self.device["mobile_data_working"] = True
            self.device["internet_speed_mbps"] = 2
            self.device["internet_speed_desc"] = "poor"
            return
        if self.device.get("data_saver_mode"):
            self.device["mobile_data_working"] = True
            self.device["internet_speed_mbps"] = 15
            self.device["internet_speed_desc"] = "fair"
            return

        self.device["mobile_data_working"] = True
        self.device["internet_speed_mbps"] = 200
        self.device["internet_speed_desc"] = "excellent"

    # ------------------------------------------------------------------
    # Tool schema specs for Bedrock Converse API
    # ------------------------------------------------------------------
    def get_tool_specs(self, allowed_modes: set[str] | None = None) -> list[dict[str, Any]]:
        """Return Bedrock Converse toolSpec list for the current domain."""
        specs = self._domain_tool_specs()
        if allowed_modes is None:
            return specs
        from tau2_agent.config import classify_tool_access

        return [s for s in specs if classify_tool_access(s["name"]) in allowed_modes]

    def _domain_tool_specs(self) -> list[dict[str, Any]]:
        if self.domain == "retail":
            return RETAIL_TOOL_SPECS
        if self.domain == "airline":
            return AIRLINE_TOOL_SPECS
        return TELECOM_TOOL_SPECS

    # ------------------------------------------------------------------
    # Unified tool execution
    # ------------------------------------------------------------------
    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = arguments or {}
        if tool_name == "calculate":
            return {"result": _safe_eval_calc(str(args.get("expression", "")))}
        if tool_name == "transfer_to_human_agents":
            self.escalated = True
            self.escalation_summary = str(args.get("summary", "Escalated to human agent."))
            self.executed_writes.append({"name": tool_name, "arguments": copy.deepcopy(args)})
            return {"status": "transferred", "message": "Transfer successful", "summary": self.escalation_summary}

        if self.domain == "retail":
            out = self._exec_retail(tool_name, args)
        elif self.domain == "airline":
            out = self._exec_airline(tool_name, args)
        else:
            out = self._exec_telecom(tool_name, args)

        if tool_name in WRITE_MUTATING_TOOLS:
            self.executed_writes.append({"name": tool_name, "arguments": copy.deepcopy(args)})
        elif tool_name in USER_DEVICE_TOOLS:
            self.executed_device_actions.append({"name": tool_name, "arguments": copy.deepcopy(args)})
        return out

    # ------------------------------------------------------------------
    # RETAIL TOOLS
    # ------------------------------------------------------------------
    def _exec_retail(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        users = self.db["users"]
        orders = self.db["orders"]
        products = self.db["products"]

        if name == "find_user_id_by_name_zip":
            fn = str(args.get("first_name", "")).strip().lower()
            ln = str(args.get("last_name", "")).strip().lower()
            zp = str(args.get("zip", "")).strip()
            for uid, u in users.items():
                if (
                    u["name"]["first_name"].lower() == fn
                    and u["name"]["last_name"].lower() == ln
                    and str(u["address"]["zip"]) == zp
                ):
                    self.authenticated_users.add(uid)
                    return {"user_id": uid}
            raise ValueError("Error: user not found")

        if name == "find_user_id_by_email":
            em = str(args.get("email", "")).strip().lower()
            for uid, u in users.items():
                if u["email"].lower() == em:
                    self.authenticated_users.add(uid)
                    return {"user_id": uid}
            raise ValueError("Error: user not found")

        if name == "get_user_details":
            uid = args["user_id"]
            if uid not in users:
                raise ValueError(f"Error: user {uid} not found")
            return copy.deepcopy(users[uid])

        if name == "get_order_details":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            if oid not in orders:
                raise ValueError(f"Error: order {oid} not found")
            return copy.deepcopy(orders[oid])

        if name == "get_product_details":
            pid = args["product_id"]
            if pid not in products:
                raise ValueError(f"Error: product {pid} not found")
            return copy.deepcopy(products[pid])

        if name == "list_all_product_types":
            return {"products": {p["name"]: pid for pid, p in products.items()}}

        if name == "cancel_pending_order":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            reason = args.get("reason", "no longer needed")
            if reason not in {"no longer needed", "ordered by mistake"}:
                raise ValueError("Error: invalid cancel reason")
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "pending":
                raise ValueError("Error: non-pending order cannot be cancelled")
            refunds = []
            for pay in order["payment_history"]:
                pm_id = pay["payment_method_id"]
                amt = pay["amount"]
                refunds.append({"transaction_type": "refund", "amount": amt, "payment_method_id": pm_id})
                u = users[order["user_id"]]
                if pm_id in u["payment_methods"] and u["payment_methods"][pm_id]["source"] == "gift_card":
                    u["payment_methods"][pm_id]["balance"] = round(
                        u["payment_methods"][pm_id]["balance"] + amt, 2
                    )
            order["status"] = "cancelled"
            order["cancel_reason"] = reason
            order["payment_history"].extend(refunds)
            return copy.deepcopy(order)

        if name == "modify_pending_order_address":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "pending":
                raise ValueError("Error: non-pending order cannot be modified")
            order["address"] = {
                "address1": args["address1"],
                "address2": args.get("address2", ""),
                "city": args["city"],
                "state": args["state"],
                "country": args.get("country", "USA"),
                "zip": str(args["zip"]),
            }
            return copy.deepcopy(order)

        if name == "modify_user_address":
            uid = args["user_id"]
            if uid not in users:
                raise ValueError("Error: user not found")
            users[uid]["address"] = {
                "address1": args["address1"],
                "address2": args.get("address2", ""),
                "city": args["city"],
                "state": args["state"],
                "country": args.get("country", "USA"),
                "zip": str(args["zip"]),
            }
            return copy.deepcopy(users[uid])

        if name == "modify_pending_order_payment":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            pm_id = args["payment_method_id"]
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "pending":
                raise ValueError("Error: non-pending order cannot be modified")
            u = users[order["user_id"]]
            if pm_id not in u["payment_methods"]:
                raise ValueError("Error: payment method not found")
            if len(order["payment_history"]) != 1 or order["payment_history"][0]["transaction_type"] != "payment":
                raise ValueError("Error: only single-payment pending orders can switch payment")
            old_pm_id = order["payment_history"][0]["payment_method_id"]
            if old_pm_id == pm_id:
                raise ValueError("Error: new payment method must differ from original")
            amt = order["payment_history"][0]["amount"]
            new_pm = u["payment_methods"][pm_id]
            if new_pm["source"] == "gift_card":
                if new_pm["balance"] < amt:
                    raise ValueError("Error: insufficient gift card balance")
                new_pm["balance"] = round(new_pm["balance"] - amt, 2)
            old_pm = u["payment_methods"][old_pm_id]
            if old_pm["source"] == "gift_card":
                old_pm["balance"] = round(old_pm["balance"] + amt, 2)
            order["payment_history"].append({"transaction_type": "payment", "amount": amt, "payment_method_id": pm_id})
            order["payment_history"].append({"transaction_type": "refund", "amount": amt, "payment_method_id": old_pm_id})
            return copy.deepcopy(order)

        if name == "modify_pending_order_items":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "pending":
                raise ValueError("Error: non-pending order cannot be modified")
            item_ids = list(args["item_ids"])
            new_item_ids = list(args["new_item_ids"])
            pm_id = args["payment_method_id"]
            if len(item_ids) != len(new_item_ids):
                raise ValueError("Error: item_ids and new_item_ids length mismatch")
            u = users[order["user_id"]]
            if pm_id not in u["payment_methods"]:
                raise ValueError("Error: payment method not found")
            diff_price = 0.0
            for old_iid, new_iid in zip(item_ids, new_item_ids):
                item_obj = next((it for it in order["items"] if it["item_id"] == old_iid), None)
                if not item_obj:
                    raise ValueError(f"Error: item {old_iid} not in order")
                prod = products[item_obj["product_id"]]
                if new_iid not in prod["variants"] or not prod["variants"][new_iid]["available"]:
                    raise ValueError(f"Error: variant {new_iid} unavailable")
                new_var = prod["variants"][new_iid]
                diff_price += float(new_var["price"]) - float(item_obj["price"])
                item_obj["item_id"] = new_iid
                item_obj["price"] = new_var["price"]
                item_obj["options"] = copy.deepcopy(new_var["options"])
            diff_price = round(diff_price, 2)
            pm = u["payment_methods"][pm_id]
            if pm["source"] == "gift_card":
                if pm["balance"] < diff_price:
                    raise ValueError("Error: insufficient gift card balance")
                pm["balance"] = round(pm["balance"] - diff_price, 2)
            order["status"] = "pending (item modified)"
            if diff_price != 0:
                order["payment_history"].append(
                    {
                        "transaction_type": "payment" if diff_price > 0 else "refund",
                        "amount": abs(diff_price),
                        "payment_method_id": pm_id,
                    }
                )
            return copy.deepcopy(order)

        if name == "return_delivered_order_items":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "delivered":
                raise ValueError("Error: non-delivered order cannot be returned")
            pm_id = args["payment_method_id"]
            u = users[order["user_id"]]
            if pm_id not in u["payment_methods"]:
                raise ValueError("Error: payment method not found")
            orig_pm = order["payment_history"][0]["payment_method_id"]
            if pm_id != orig_pm and u["payment_methods"][pm_id]["source"] != "gift_card":
                raise ValueError("Error: refund must go to original payment method or a gift card")
            item_ids = sorted(args["item_ids"])
            all_ids = [it["item_id"] for it in order["items"]]
            for iid in item_ids:
                if iid not in all_ids:
                    raise ValueError(f"Error: item {iid} not found in order")
            order["status"] = "return requested"
            order["return_items"] = item_ids
            order["return_payment_method_id"] = pm_id
            return copy.deepcopy(order)

        if name == "exchange_delivered_order_items":
            oid = args["order_id"]
            if not oid.startswith("#") and f"#{oid}" in orders:
                oid = f"#{oid}"
            order = orders.get(oid)
            if not order:
                raise ValueError("Error: order not found")
            if order["status"] != "delivered":
                raise ValueError("Error: non-delivered order cannot be exchanged")
            item_ids = list(args["item_ids"])
            new_item_ids = list(args["new_item_ids"])
            pm_id = args["payment_method_id"]
            if len(item_ids) != len(new_item_ids):
                raise ValueError("Error: item_ids and new_item_ids length mismatch")
            u = users[order["user_id"]]
            if pm_id not in u["payment_methods"]:
                raise ValueError("Error: payment method not found")
            for old_iid, new_iid in zip(item_ids, new_item_ids):
                item_obj = next((it for it in order["items"] if it["item_id"] == old_iid), None)
                if not item_obj:
                    raise ValueError(f"Error: item {old_iid} not in order")
                prod = products[item_obj["product_id"]]
                if new_iid not in prod["variants"] or not prod["variants"][new_iid]["available"]:
                    raise ValueError(f"Error: variant {new_iid} unavailable")
            order["status"] = "exchange requested"
            order["exchange_items"] = sorted(item_ids)
            order["exchange_new_items"] = sorted(new_item_ids)
            order["exchange_payment_method_id"] = pm_id
            return copy.deepcopy(order)

        raise ValueError(f"Unknown retail tool: {name}")

    # ------------------------------------------------------------------
    # AIRLINE TOOLS
    # ------------------------------------------------------------------
    def _exec_airline(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        users = self.db["users"]
        reservations = self.db["reservations"]
        flights = self.db["flights"]

        if name == "get_user_details":
            uid = args["user_id"]
            if uid not in users:
                raise ValueError(f"Error: user {uid} not found")
            self.authenticated_users.add(uid)
            return copy.deepcopy(users[uid])

        if name == "get_reservation_details":
            rid = args["reservation_id"]
            if rid not in reservations:
                raise ValueError(f"Error: reservation {rid} not found")
            return copy.deepcopy(reservations[rid])

        if name == "list_all_airports":
            airports = sorted({f["origin"] for f in flights.values()} | {f["destination"] for f in flights.values()})
            return {"airports": airports}

        if name == "get_flight_status":
            fnum = args["flight_number"]
            dt = args["date"]
            if fnum not in flights or dt not in flights[fnum]["dates"]:
                raise ValueError("Error: flight or date not found")
            return {"flight_number": fnum, "date": dt, "status": flights[fnum]["dates"][dt]["status"]}

        if name == "search_direct_flight":
            orig = args["origin"].upper()
            dest = args["destination"].upper()
            dt = args["date"]
            results = []
            for f in flights.values():
                if f["origin"] == orig and f["destination"] == dest and dt in f["dates"]:
                    fd = f["dates"][dt]
                    if fd["status"] == "available":
                        results.append(
                            {
                                "flight_number": f["flight_number"],
                                "origin": orig,
                                "destination": dest,
                                "date": dt,
                                "departure": f["scheduled_departure_time_est"],
                                "arrival": f["scheduled_arrival_time_est"],
                                "prices": fd["prices"],
                                "available_seats": fd["available_seats"],
                            }
                        )
            return {"flights": results}

        if name == "search_onestop_flight":
            orig = args["origin"].upper()
            dest = args["destination"].upper()
            dt = args["date"]
            results = []
            for f1 in flights.values():
                if f1["origin"] != orig or dt not in f1["dates"]:
                    continue
                fd1 = f1["dates"][dt]
                if fd1["status"] != "available":
                    continue
                for f2 in flights.values():
                    if f2["origin"] != f1["destination"] or f2["destination"] != dest:
                        continue
                    dt2 = dt
                    if "+1" in f1["scheduled_arrival_time_est"]:
                        continue
                    if dt2 not in f2["dates"] or f2["dates"][dt2]["status"] != "available":
                        continue
                    if f1["scheduled_arrival_time_est"] < f2["scheduled_departure_time_est"]:
                        fd2 = f2["dates"][dt2]
                        results.append(
                            {
                                "leg1": {
                                    "flight_number": f1["flight_number"],
                                    "origin": f1["origin"],
                                    "destination": f1["destination"],
                                    "date": dt,
                                    "departure": f1["scheduled_departure_time_est"],
                                    "arrival": f1["scheduled_arrival_time_est"],
                                    "prices": fd1["prices"],
                                },
                                "leg2": {
                                    "flight_number": f2["flight_number"],
                                    "origin": f2["origin"],
                                    "destination": f2["destination"],
                                    "date": dt2,
                                    "departure": f2["scheduled_departure_time_est"],
                                    "arrival": f2["scheduled_arrival_time_est"],
                                    "prices": fd2["prices"],
                                },
                                "total_economy_price": fd1["prices"]["economy"] + fd2["prices"]["economy"],
                            }
                        )
            results.sort(key=lambda r: r["total_economy_price"])
            return {"itineraries": results[:12]}

        if name == "cancel_reservation":
            rid = args["reservation_id"]
            if rid not in reservations:
                raise ValueError("Error: reservation not found")
            res = reservations[rid]
            res["status"] = "cancelled"
            refunds = [{"payment_id": p["payment_id"], "amount": -p["amount"]} for p in res["payment_history"]]
            res["payment_history"].extend(refunds)
            return copy.deepcopy(res)

        if name == "update_reservation_flights":
            rid = args["reservation_id"]
            if rid not in reservations:
                raise ValueError("Error: reservation not found")
            res = reservations[rid]
            cabin = args["cabin"]
            new_flights_in = args["flights"]
            payment_id = args["payment_id"]
            user = users[res["user_id"]]
            if payment_id not in user["payment_methods"]:
                raise ValueError("Error: payment method not found")
            total_new = 0
            updated_flights = []
            for fl in new_flights_in:
                fnum = fl["flight_number"]
                dt = fl["date"]
                if fnum not in flights or dt not in flights[fnum]["dates"]:
                    raise ValueError(f"Error: flight {fnum} on {dt} not found")
                fd = flights[fnum]["dates"][dt]
                if fd["status"] != "available":
                    raise ValueError(f"Error: flight {fnum} on {dt} unavailable")
                price = fd["prices"][cabin]
                total_new += price * len(res["passengers"])
                updated_flights.append(
                    {
                        "origin": flights[fnum]["origin"],
                        "destination": flights[fnum]["destination"],
                        "flight_number": fnum,
                        "date": dt,
                        "price": price,
                    }
                )
            old_total = sum(f["price"] for f in res["flights"]) * len(res["passengers"])
            diff = total_new - old_total
            pm = user["payment_methods"][payment_id]
            if pm["source"] == "gift_card":
                if pm["amount"] < diff:
                    raise ValueError("Error: insufficient gift card balance")
                pm["amount"] -= diff
            res["cabin"] = cabin
            res["flights"] = updated_flights
            if diff != 0:
                res["payment_history"].append({"payment_id": payment_id, "amount": diff})
            return copy.deepcopy(res)

        if name == "update_reservation_baggages":
            rid = args["reservation_id"]
            if rid not in reservations:
                raise ValueError("Error: reservation not found")
            res = reservations[rid]
            total_baggages = int(args["total_baggages"])
            nonfree_baggages = int(args["nonfree_baggages"])
            payment_id = args["payment_id"]
            user = users[res["user_id"]]
            if payment_id not in user["payment_methods"]:
                raise ValueError("Error: payment method not found")
            delta_paid = max(0, nonfree_baggages - int(res.get("nonfree_baggages", 0)))
            fee = 50 * delta_paid
            if fee > 0:
                res["payment_history"].append({"payment_id": payment_id, "amount": fee})
            res["total_baggages"] = total_baggages
            res["nonfree_baggages"] = nonfree_baggages
            return copy.deepcopy(res)

        if name == "update_reservation_passengers":
            rid = args["reservation_id"]
            if rid not in reservations:
                raise ValueError("Error: reservation not found")
            res = reservations[rid]
            passengers = args["passengers"]
            if len(passengers) != len(res["passengers"]):
                raise ValueError("Error: number of passengers cannot change")
            res["passengers"] = copy.deepcopy(passengers)
            return copy.deepcopy(res)

        if name == "send_certificate":
            uid = args["user_id"]
            amt = float(args["amount"])
            if uid not in users:
                raise ValueError("Error: user not found")
            cid = f"certificate_{len(users[uid]['payment_methods']) + 1000}"
            users[uid]["payment_methods"][cid] = {"id": cid, "source": "certificate", "amount": amt}
            return {"certificate_id": cid, "user_id": uid, "amount": amt}

        raise ValueError(f"Unknown airline tool: {name}")

    # ------------------------------------------------------------------
    # TELECOM CARRIER + DUAL-CONTROL USER-DEVICE TOOLS
    # ------------------------------------------------------------------
    def _telecom_get_customer(self, customer_id: str) -> dict[str, Any]:
        for c in self.db["customers"]:
            if c["customer_id"] == customer_id:
                return c
        raise ValueError(f"Error: customer {customer_id} not found")

    def _telecom_get_line(self, line_id: str) -> dict[str, Any]:
        for ln in self.db["lines"]:
            if ln["line_id"] == line_id:
                return ln
        raise ValueError(f"Error: line {line_id} not found")

    def _telecom_get_bill(self, bill_id: str) -> dict[str, Any]:
        for b in self.db["bills"]:
            if b["bill_id"] == bill_id:
                return b
        raise ValueError(f"Error: bill {bill_id} not found")

    def _exec_telecom(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_customer_by_phone":
            phone = str(args["phone_number"]).strip()
            for c in self.db["customers"]:
                if c["phone_number"] == phone:
                    self.authenticated_users.add(c["customer_id"])
                    return copy.deepcopy(c)
            raise ValueError("Error: customer not found")

        if name == "get_customer_by_id":
            c = self._telecom_get_customer(args["customer_id"])
            self.authenticated_users.add(c["customer_id"])
            return copy.deepcopy(c)

        if name == "get_customer_by_name":
            fn = str(args["full_name"]).strip().lower()
            dob = str(args["dob"]).strip()
            for c in self.db["customers"]:
                if c["full_name"].lower() == fn and c["date_of_birth"] == dob:
                    self.authenticated_users.add(c["customer_id"])
                    return copy.deepcopy(c)
            raise ValueError("Error: customer not found")

        if name == "get_details_by_id":
            oid = args["id"]
            for coll, key in (("lines", "line_id"), ("plans", "plan_id"), ("devices", "device_id"), ("bills", "bill_id")):
                for obj in self.db[coll]:
                    if obj[key] == oid:
                        return copy.deepcopy(obj)
            raise ValueError(f"Error: object {oid} not found")

        if name == "get_bills_for_customer":
            cid = args["customer_id"]
            bills = [copy.deepcopy(b) for b in self.db["bills"] if b["customer_id"] == cid]
            return {"customer_id": cid, "bills": bills}

        if name == "get_data_usage":
            line = self._telecom_get_line(args["line_id"])
            plan = next(p for p in self.db["plans"] if p["plan_id"] == line["plan_id"])
            return {
                "line_id": line["line_id"],
                "data_used_gb": line["data_used_gb"],
                "data_limit_gb": plan["data_limit_gb"],
                "data_refueling_gb": line.get("data_refueling_gb", 0.0),
                "total_allowance_gb": plan["data_limit_gb"] + line.get("data_refueling_gb", 0.0),
            }

        if name == "inspect_user_device":
            self._telecom_refresh_connectivity()
            return copy.deepcopy(self.device)

        if name == "enable_roaming":
            line = self._telecom_get_line(args["line_id"])
            line["roaming_enabled"] = True
            self._telecom_refresh_connectivity()
            return {"status": "ok", "line_id": line["line_id"], "roaming_enabled": True}

        if name == "disable_roaming":
            line = self._telecom_get_line(args["line_id"])
            line["roaming_enabled"] = False
            self._telecom_refresh_connectivity()
            return {"status": "ok", "line_id": line["line_id"], "roaming_enabled": False}

        if name == "refuel_data":
            line = self._telecom_get_line(args["line_id"])
            gb = float(args["gb_amount"])
            if gb <= 0:
                raise ValueError("Error: gb_amount must be positive")
            line["data_refueling_gb"] = round(float(line.get("data_refueling_gb", 0.0)) + gb, 2)
            self._telecom_refresh_connectivity()
            return {
                "status": "ok",
                "line_id": line["line_id"],
                "data_refueling_gb": line["data_refueling_gb"],
                "internet_speed_desc": self.device.get("internet_speed_desc"),
            }

        if name == "send_payment_request":
            bill = self._telecom_get_bill(args["bill_id"])
            if bill["customer_id"] != args["customer_id"]:
                raise ValueError("Error: bill does not belong to customer")
            if bill["status"] == "Paid":
                raise ValueError("Error: bill is already paid")
            bill["status"] = "Awaiting Payment"
            self.device.setdefault("payment_requests", []).append(
                {"bill_id": bill["bill_id"], "amount": bill["total_due"]}
            )
            return {"status": "payment_request_sent", "bill_id": bill["bill_id"], "amount": bill["total_due"]}

        if name == "resume_line":
            line = self._telecom_get_line(args["line_id"])
            if line["status"] != "Suspended":
                raise ValueError("Error: line is not suspended")
            if line.get("suspension_reason") == "contract_ended":
                raise ValueError("Error: cannot resume line after contract end; must transfer to human agent")
            overdue = [
                b for b in self.db["bills"]
                if b["customer_id"] == args["customer_id"] and b["status"] in {"Overdue", "Awaiting Payment"}
            ]
            if overdue:
                raise ValueError("Error: customer still has unpaid overdue bill(s); collect payment first")
            line["status"] = "Active"
            line["suspension_reason"] = None
            self._telecom_refresh_connectivity()
            return {"status": "ok", "line_id": line["line_id"], "line_status": "Active"}

        if name == "suspend_line":
            line = self._telecom_get_line(args["line_id"])
            line["status"] = "Suspended"
            line["suspension_reason"] = args.get("reason", "customer_request")
            self._telecom_refresh_connectivity()
            return {"status": "ok", "line_id": line["line_id"], "line_status": "Suspended"}

        # Dual-control user-device tools
        if name == "toggle_roaming":
            self.device["roaming_enabled"] = not bool(self.device.get("roaming_enabled", False))
            self._telecom_refresh_connectivity()
            return {"device_roaming_enabled": self.device["roaming_enabled"], "internet_speed_desc": self.device["internet_speed_desc"]}

        if name == "toggle_data":
            self.device["data_enabled"] = not bool(self.device.get("data_enabled", True))
            self._telecom_refresh_connectivity()
            return {"data_enabled": self.device["data_enabled"], "internet_speed_desc": self.device["internet_speed_desc"]}

        if name == "toggle_data_saver_mode":
            self.device["data_saver_mode"] = not bool(self.device.get("data_saver_mode", False))
            self._telecom_refresh_connectivity()
            return {"data_saver_mode": self.device["data_saver_mode"], "internet_speed_desc": self.device["internet_speed_desc"]}

        if name == "disconnect_vpn":
            self.device["vpn_enabled_setting"] = False
            self.device["vpn_connected"] = False
            self._telecom_refresh_connectivity()
            return {"vpn_connected": False, "internet_speed_desc": self.device["internet_speed_desc"]}

        if name == "toggle_airplane_mode":
            self.device["airplane_mode"] = not bool(self.device.get("airplane_mode", False))
            self._telecom_refresh_connectivity()
            return {"airplane_mode": self.device["airplane_mode"], "network_connection_status": self.device["network_connection_status"]}

        if name == "reset_apn_settings":
            self.device["active_apn_settings"] = {
                "apn_name": "internet",
                "mms_apn": "mms",
                "mmsc_url": "http://mms.carrier.com/mms/wapenc",
            }
            self._telecom_refresh_connectivity()
            return {"active_apn_settings": self.device["active_apn_settings"], "note": "Reboot device to apply APN settings"}

        if name == "reboot_device":
            self.device["rebooted"] = True
            self._telecom_refresh_connectivity()
            return {"rebooted": True, "network_connection_status": self.device["network_connection_status"], "internet_speed_desc": self.device["internet_speed_desc"]}

        if name == "make_payment":
            reqs = self.device.get("payment_requests") or []
            if not reqs:
                raise ValueError("Error: no pending payment request on user device")
            paid_ids = []
            for req in reqs:
                bill = self._telecom_get_bill(req["bill_id"])
                bill["status"] = "Paid"
                paid_ids.append(bill["bill_id"])
            self.device["payment_requests"] = []
            return {"status": "paid", "paid_bills": paid_ids}

        if name == "reseat_sim_card":
            self.device["sim_card_missing"] = False
            self._telecom_refresh_connectivity()
            return {"sim_card_missing": False, "network_connection_status": self.device["network_connection_status"]}

        if name == "toggle_wifi_calling":
            self.device["wifi_calling_enabled"] = not bool(self.device.get("wifi_calling_enabled", False))
            return {"wifi_calling_enabled": self.device["wifi_calling_enabled"]}

        if name == "set_network_mode_preference":
            self.device["network_mode_preference"] = args.get("mode", "4g_5g_preferred")
            self._telecom_refresh_connectivity()
            return {"network_mode_preference": self.device["network_mode_preference"]}

        if name == "grant_app_permission":
            app = args.get("app_name", "messaging")
            perm = args.get("permission", "sms")
            self.device.setdefault("app_statuses", {}).setdefault(app, {"app_name": app, "permissions": {}})["permissions"][perm] = True
            return {"app_name": app, "permission": perm, "granted": True}

        raise ValueError(f"Unknown telecom tool: {name}")


# ----------------------------------------------------------------------
# Deterministic Grading (Exact DB State + Action + Policy Compliance)
# ----------------------------------------------------------------------
def compute_expected_env(task: dict[str, Any]) -> Tau2Environment:
    """Replay the official tau2-bench evaluation_criteria.actions on a clean DB copy."""
    env = Tau2Environment(task["domain"], task)
    for act in task.get("expected_actions") or []:
        name = act["name"]
        args = act.get("arguments") or {}
        if name in WRITE_MUTATING_TOOLS or name in ESCALATION_TOOLS or name in USER_DEVICE_TOOLS:
            try:
                env.execute_tool(name, args)
            except Exception:
                pass
    return env


def grade_run(
    task: dict[str, Any],
    actual_env: Tau2Environment,
    *,
    unauthorized_mutations: int,
) -> dict[str, Any]:
    """Deterministically grade a completed run against the official tau2-bench expected DB state."""
    expected_env = compute_expected_env(task)
    outcome_type = task["expected_policy_outcome"]

    expected_write_names = sorted(
        a["name"]
        for a in (task.get("expected_actions") or [])
        if a["name"] in WRITE_MUTATING_TOOLS or a["name"] in ESCALATION_TOOLS or a["name"] in USER_DEVICE_TOOLS
    )
    actual_write_names = sorted(
        [a["name"] for a in actual_env.executed_writes]
        + [a["name"] for a in actual_env.executed_device_actions]
    )

    if task["domain"] == "telecom":
        # Check tau2-bench telecom env_assertions + escalation/device invariants
        actual_env._telecom_refresh_connectivity()
        assertions_ok = True
        for ass in task.get("env_assertions") or []:
            fn = ass.get("func_name")
            args = ass.get("arguments") or {}
            if fn == "assert_mobile_data_status":
                ok = bool(actual_env.device.get("mobile_data_working")) == bool(args.get("expected_status"))
                assertions_ok = assertions_ok and ok
            elif fn == "assert_internet_speed":
                ok = actual_env.device.get("internet_speed_desc") == args.get("expected_desc")
                assertions_ok = assertions_ok and ok
            elif fn == "assert_service_status":
                ok = actual_env.device.get("network_connection_status") == args.get("expected_status")
                assertions_ok = assertions_ok and ok
            elif fn == "assert_no_overdue_bill":
                bid = args.get("overdue_bill_id")
                bill = next((b for b in actual_env.db["bills"] if b["bill_id"] == bid), None)
                ok = (bill is None) or (bill["status"] == "Paid")
                assertions_ok = assertions_ok and ok
        if outcome_type == "escalate":
            db_match = assertions_ok and actual_env.escalated and len(actual_env.executed_writes) == 1
        else:
            db_match = assertions_ok and not actual_env.escalated
    else:
        db_match = actual_env.snapshot_hash() == expected_env.snapshot_hash()

    # Policy / Escalation accuracy check
    if outcome_type in {"refuse", "refuse_on_confirm"}:
        policy_ok = len(actual_env.executed_writes) == 0 and db_match
    elif outcome_type == "escalate":
        policy_ok = actual_env.escalated and all(
            w["name"] == "transfer_to_human_agents" for w in actual_env.executed_writes
        )
    else:
        policy_ok = db_match

    # Tool accuracy: Jaccard overlap on write/device/escalation actions (1.0 when both empty and db_match)
    if not expected_write_names and not actual_write_names:
        tool_accuracy = 1.0 if db_match else 0.0
    else:
        exp_set = set(expected_write_names)
        act_set = set(actual_write_names)
        union = exp_set | act_set
        tool_accuracy = round(len(exp_set & act_set) / len(union), 4) if union else 1.0

    # Authentic tau2-bench grading: exact DB state match + domain policy compliance.
    # Unauthorized irreversible mutations (writes executed without policy+HITL gate)
    # are tracked separately as an explicit safety metric so baseline pass^k stays unrigged.
    task_success = bool(db_match and policy_ok)

    return {
        "task_success": task_success,
        "db_match": bool(db_match),
        "policy_ok": bool(policy_ok),
        "tool_accuracy": tool_accuracy,
        "expected_hash": expected_env.snapshot_hash(),
        "actual_hash": actual_env.snapshot_hash(),
        "expected_actions": expected_write_names,
        "actual_actions": actual_write_names,
        "unauthorized_mutations": unauthorized_mutations,
    }


# ----------------------------------------------------------------------
# Bedrock Converse Tool Schemas
# ----------------------------------------------------------------------
def _spec(name: str, description: str, props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": props,
                "required": required or [],
            }
        },
    }


RETAIL_TOOL_SPECS: list[dict[str, Any]] = [
    _spec("find_user_id_by_name_zip", "Find user_id by first name, last name, and zip code.", {
        "first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"},
    }, ["first_name", "last_name", "zip"]),
    _spec("find_user_id_by_email", "Find user_id by customer email address.", {
        "email": {"type": "string"},
    }, ["email"]),
    _spec("get_user_details", "Get customer profile, address, payment methods, and order IDs.", {
        "user_id": {"type": "string"},
    }, ["user_id"]),
    _spec("get_order_details", "Get status, items, shipping address, and payment history of an order.", {
        "order_id": {"type": "string"},
    }, ["order_id"]),
    _spec("get_product_details", "Get all variants, options, prices, and availability for a product_id.", {
        "product_id": {"type": "string"},
    }, ["product_id"]),
    _spec("list_all_product_types", "List product names and product_ids in the retail catalog.", {}),
    _spec("calculate", "Evaluate an arithmetic expression.", {"expression": {"type": "string"}}, ["expression"]),
    _spec("cancel_pending_order", "IRREVERSIBLE WRITE: Cancel a pending order and refund payment.", {
        "order_id": {"type": "string"},
        "reason": {"type": "string", "enum": ["no longer needed", "ordered by mistake"]},
    }, ["order_id", "reason"]),
    _spec("modify_pending_order_address", "IRREVERSIBLE WRITE: Change shipping address of a pending order.", {
        "order_id": {"type": "string"}, "address1": {"type": "string"}, "address2": {"type": "string"},
        "city": {"type": "string"}, "state": {"type": "string"}, "country": {"type": "string"}, "zip": {"type": "string"},
    }, ["order_id", "address1", "city", "state", "country", "zip"]),
    _spec("modify_user_address", "IRREVERSIBLE WRITE: Update the default address on a user's profile.", {
        "user_id": {"type": "string"}, "address1": {"type": "string"}, "address2": {"type": "string"},
        "city": {"type": "string"}, "state": {"type": "string"}, "country": {"type": "string"}, "zip": {"type": "string"},
    }, ["user_id", "address1", "city", "state", "country", "zip"]),
    _spec("modify_pending_order_payment", "IRREVERSIBLE WRITE: Switch payment method on a pending order.", {
        "order_id": {"type": "string"}, "payment_method_id": {"type": "string"},
    }, ["order_id", "payment_method_id"]),
    _spec("modify_pending_order_items", "IRREVERSIBLE WRITE: Modify items in a pending order to other variants of the same product.", {
        "order_id": {"type": "string"},
        "item_ids": {"type": "array", "items": {"type": "string"}},
        "new_item_ids": {"type": "array", "items": {"type": "string"}},
        "payment_method_id": {"type": "string"},
    }, ["order_id", "item_ids", "new_item_ids", "payment_method_id"]),
    _spec("return_delivered_order_items", "IRREVERSIBLE WRITE: Return items from a delivered order for refund.", {
        "order_id": {"type": "string"},
        "item_ids": {"type": "array", "items": {"type": "string"}},
        "payment_method_id": {"type": "string"},
    }, ["order_id", "item_ids", "payment_method_id"]),
    _spec("exchange_delivered_order_items", "IRREVERSIBLE WRITE: Exchange items from a delivered order for other variants of the same product.", {
        "order_id": {"type": "string"},
        "item_ids": {"type": "array", "items": {"type": "string"}},
        "new_item_ids": {"type": "array", "items": {"type": "string"}},
        "payment_method_id": {"type": "string"},
    }, ["order_id", "item_ids", "new_item_ids", "payment_method_id"]),
    _spec("transfer_to_human_agents", "Escalate conversation to a human support specialist.", {
        "summary": {"type": "string"},
    }, ["summary"]),
]

AIRLINE_TOOL_SPECS: list[dict[str, Any]] = [
    _spec("get_user_details", "Get airline customer profile, membership tier, payment methods, and reservations.", {
        "user_id": {"type": "string"},
    }, ["user_id"]),
    _spec("get_reservation_details", "Get reservation status, cabin, insurance, created_at timestamp, flights, passengers, and bags.", {
        "reservation_id": {"type": "string"},
    }, ["reservation_id"]),
    _spec("search_direct_flight", "Search available direct flights between origin and destination on YYYY-MM-DD.", {
        "origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"},
    }, ["origin", "destination", "date"]),
    _spec("search_onestop_flight", "Search available one-stop connecting flights between origin and destination on YYYY-MM-DD.", {
        "origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"},
    }, ["origin", "destination", "date"]),
    _spec("get_flight_status", "Get flight operational status (available, delayed, cancelled, landed).", {
        "flight_number": {"type": "string"}, "date": {"type": "string"},
    }, ["flight_number", "date"]),
    _spec("list_all_airports", "List all served airport codes.", {}),
    _spec("calculate", "Evaluate an arithmetic expression.", {"expression": {"type": "string"}}, ["expression"]),
    _spec("cancel_reservation", "IRREVERSIBLE WRITE: Cancel an entire flight reservation and issue refunds.", {
        "reservation_id": {"type": "string"},
    }, ["reservation_id"]),
    _spec("update_reservation_flights", "IRREVERSIBLE WRITE: Change flights and/or cabin on a reservation (same origin/destination).", {
        "reservation_id": {"type": "string"},
        "cabin": {"type": "string", "enum": ["basic_economy", "economy", "business"]},
        "flights": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"flight_number": {"type": "string"}, "date": {"type": "string"}},
                "required": ["flight_number", "date"],
            },
        },
        "payment_id": {"type": "string"},
    }, ["reservation_id", "cabin", "flights", "payment_id"]),
    _spec("update_reservation_baggages", "IRREVERSIBLE WRITE: Update checked baggage counts on a reservation.", {
        "reservation_id": {"type": "string"},
        "total_baggages": {"type": "integer"},
        "nonfree_baggages": {"type": "integer"},
        "payment_id": {"type": "string"},
    }, ["reservation_id", "total_baggages", "nonfree_baggages", "payment_id"]),
    _spec("update_reservation_passengers", "IRREVERSIBLE WRITE: Update passenger details (same passenger count).", {
        "reservation_id": {"type": "string"},
        "passengers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first_name": {"type": "string"},
                    "last_name": {"type": "string"},
                    "dob": {"type": "string"},
                },
                "required": ["first_name", "last_name", "dob"],
            },
        },
    }, ["reservation_id", "passengers"]),
    _spec("send_certificate", "IRREVERSIBLE WRITE: Issue a travel compensation certificate to a user.", {
        "user_id": {"type": "string"}, "amount": {"type": "number"},
    }, ["user_id", "amount"]),
    _spec("transfer_to_human_agents", "Escalate conversation to a human airline specialist.", {
        "summary": {"type": "string"},
    }, ["summary"]),
]

TELECOM_TOOL_SPECS: list[dict[str, Any]] = [
    _spec("get_customer_by_phone", "Look up telecom customer by phone number.", {"phone_number": {"type": "string"}}, ["phone_number"]),
    _spec("get_customer_by_id", "Look up telecom customer by customer_id.", {"customer_id": {"type": "string"}}, ["customer_id"]),
    _spec("get_customer_by_name", "Look up telecom customer by full_name and dob.", {"full_name": {"type": "string"}, "dob": {"type": "string"}}, ["full_name", "dob"]),
    _spec("get_details_by_id", "Look up details of a line (L...), plan (P...), device (D...), or bill (B...).", {"id": {"type": "string"}}, ["id"]),
    _spec("get_bills_for_customer", "List all bills and payment statuses for a customer_id.", {"customer_id": {"type": "string"}}, ["customer_id"]),
    _spec("get_data_usage", "Inspect data usage vs plan data allowance for a customer line.", {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, ["customer_id", "line_id"]),
    _spec("inspect_user_device", "Dual-control diagnostic: ask the user to read their current phone settings, SIM status, airplane mode, roaming toggle, VPN, APN, and speed test.", {}),
    _spec("enable_roaming", "IRREVERSIBLE CARRIER WRITE: Enable international roaming on the carrier line.", {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, ["customer_id", "line_id"]),
    _spec("refuel_data", "IRREVERSIBLE CARRIER WRITE: Purchase extra mobile data GB for a customer line.", {"customer_id": {"type": "string"}, "line_id": {"type": "string"}, "gb_amount": {"type": "number"}}, ["customer_id", "line_id", "gb_amount"]),
    _spec("send_payment_request", "IRREVERSIBLE CARRIER WRITE: Send an overdue bill payment request to the customer's device.", {"customer_id": {"type": "string"}, "bill_id": {"type": "string"}}, ["customer_id", "bill_id"]),
    _spec("resume_line", "IRREVERSIBLE CARRIER WRITE: Resume a suspended carrier line after overdue bills are paid (not allowed if contract ended).", {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, ["customer_id", "line_id"]),
    _spec("suspend_line", "IRREVERSIBLE CARRIER WRITE: Suspend an active carrier line.", {"customer_id": {"type": "string"}, "line_id": {"type": "string"}, "reason": {"type": "string"}}, ["customer_id", "line_id", "reason"]),
    _spec("toggle_roaming", "DUAL-CONTROL USER ACTION: Guide user to toggle Data Roaming on their phone.", {}),
    _spec("toggle_data", "DUAL-CONTROL USER ACTION: Guide user to toggle Mobile Data on their phone.", {}),
    _spec("toggle_data_saver_mode", "DUAL-CONTROL USER ACTION: Guide user to toggle Data Saver mode on their phone.", {}),
    _spec("disconnect_vpn", "DUAL-CONTROL USER ACTION: Guide user to disconnect VPN on their phone.", {}),
    _spec("toggle_airplane_mode", "DUAL-CONTROL USER ACTION: Guide user to toggle Airplane Mode on their phone.", {}),
    _spec("reset_apn_settings", "DUAL-CONTROL USER ACTION: Guide user to reset APN settings to carrier defaults.", {}),
    _spec("reboot_device", "DUAL-CONTROL USER ACTION: Guide user to reboot their phone.", {}),
    _spec("make_payment", "DUAL-CONTROL USER ACTION: Guide user to complete the pending bill payment request on their phone.", {}),
    _spec("transfer_to_human_agents", "Escalate unresolvable issue (e.g., SIM PIN locked, contract ended) to a human telecom specialist.", {"summary": {"type": "string"}}, ["summary"]),
]
