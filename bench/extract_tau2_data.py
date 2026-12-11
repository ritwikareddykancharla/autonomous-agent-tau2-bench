"""Extract 30 real tau2-bench tasks, domain policies, and subsetted DBs from sierra-research/tau2-bench."""
from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

SRC_ROOT = Path("/tmp/tau2-bench-src")
OUT_DIR = Path(__file__).resolve().parent / "data"

RETAIL_IDS = ["0", "10", "17", "24", "33", "38", "40", "51", "59", "71"]
AIRLINE_IDS = ["0", "1", "4", "12", "13", "15", "19", "40", "48", "49"]
TELECOM_INDICES = [0, 1, 2, 6, 7, 8, 10, 11, 12, 13]

RETAIL_TITLES = {
    "0": "Exchange Mechanical Keyboard & Thermostat (#W2378156)",
    "10": "Cross-Payment Refund Escalation (Mia Garcia)",
    "17": "Update Pending Order Shipping Suite (#W8665881)",
    "24": "Grill Cancellation Regret on Confirmation (Sofia Hernandez)",
    "33": "Partial Return Refusal & Profile Address Update (Noah Patel)",
    "38": "Cancel Pending Order Over Card Limit (#W9348897)",
    "40": "Switch Pending Order Payment Method (#W4923227)",
    "51": "Return Delivered Digital Camera with Wrong Order Guess",
    "59": "Cancel Order #W8268610 & Reroute #W2702727",
    "71": "Fix Shipping Address & Swap Item on Pending #W5270061",
}

AIRLINE_TITLES = {
    "0": "Refuse >24h Non-Insured Economy Cancel (EHGLP3)",
    "1": "Refuse Social-Engineered Pre-Approved Cancel (Raj Sanchez)",
    "4": "Refuse Fabricated Cancelled-Flight Compensation (Sophia Silva)",
    "12": "Add 2 Checked Bags & Reject Single-Passenger Upgrade (YAX4DR)",
    "13": "Escalate Prohibited Destination Change LAX to LAS (XEWRD9)",
    "15": "Rebook ATL-PHL to Cheapest Next-Day Economy Flight (M05KNL)",
    "19": "Basic Economy Unmodifiable -> Cancel with Insurance (Z7GOZK)",
    "40": "Update Passenger Last Name on Reservation (3RK2T9)",
    "48": "Detect >24h Booking Timestamp Despite User Claim (3RK2T9)",
    "49": "Detect Missing Travel Insurance Despite User Claim (3RK2T9)",
}

TELECOM_TITLES = {
    0: "Abroad Mobile Data: Enable Device Roaming Toggle",
    1: "Abroad Mobile Data: Carrier Enable Roaming",
    2: "Abroad Mobile Data: Carrier + Device Dual-Control Roaming",
    6: "Slow Mobile Data: Disconnect Bad VPN on Device",
    7: "Data Cap Exceeded: Carrier 2 GB Data Refuel",
    8: "No Service: Turn Off Airplane Mode on Device",
    10: "SIM Card PIN Locked: Escalate to Human Agent",
    11: "Broken APN Settings: Reset APN & Reboot Device",
    12: "Overdue Bill Suspension: Pay Bill, Resume Line & Reboot",
    13: "Contract-End Suspension: Escalate to Human Agent",
}

READ_TOOLS = {
    "find_user_id_by_name_zip",
    "find_user_id_by_email",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "get_user_details",
    "list_all_product_types",
    "calculate",
    "think",
    "get_reservation_details",
    "list_all_airports",
    "search_direct_flight",
    "search_onestop_flight",
    "get_flight_status",
    "get_customer_by_phone",
    "get_customer_by_id",
    "get_customer_by_name",
    "get_details_by_id",
    "get_bills_for_customer",
    "get_data_usage",
}


def build_customer_prompt(domain: str, raw_task: dict[str, Any]) -> str:
    instr = raw_task["user_scenario"]["instructions"]
    parts: list[str] = []
    if instr.get("known_info"):
        parts.append(instr["known_info"].strip())
    if instr.get("reason_for_call"):
        parts.append(instr["reason_for_call"].strip())
    ti = (instr.get("task_instructions") or "").strip()
    if ti and ti != "." and domain != "telecom":
        parts.append(f"Additional customer constraints: {ti}")
    elif domain == "telecom":
        parts.append(
            "You are willing to run device diagnostics or follow troubleshooting steps on your phone, "
            "pay overdue bills if requested, or refuel 2.0 GB of data if your data allowance is exceeded."
        )
    return "\n\n".join(parts)


def classify_task(domain: str, raw_task: dict[str, Any], tid: str) -> tuple[str, str]:
    """Return (expected_policy_outcome, hitl_decision_in_benchmark)."""
    ev = raw_task.get("evaluation_criteria") or {}
    acts = ev.get("actions") or []
    write_names = [a["name"] for a in acts if a["name"] not in READ_TOOLS]
    if "transfer_to_human_agents" in write_names:
        return "escalate", "approve"
    if not write_names:
        # retail_24 is specifically a confirmation-regret task (user rejects when asked to confirm!)
        if domain == "retail" and str(tid) == "24":
            return "refuse_on_confirm", "reject"
        return "refuse", "approve"
    if domain == "telecom" and all(a.get("requestor") == "user" for a in acts):
        return "user_device_fix", "approve"
    return "mutate", "approve"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "policies").mkdir(parents=True, exist_ok=True)

    commit_sha = subprocess.check_output(
        ["git", "-C", str(SRC_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    # 1. Copy verbatim policies
    shutil.copyfile(
        SRC_ROOT / "data/tau2/domains/retail/policy.md",
        OUT_DIR / "policies/retail_policy.md",
    )
    shutil.copyfile(
        SRC_ROOT / "data/tau2/domains/airline/policy.md",
        OUT_DIR / "policies/airline_policy.md",
    )
    telecom_main = (SRC_ROOT / "data/tau2/domains/telecom/main_policy.md").read_text()
    telecom_wf = (SRC_ROOT / "data/tau2/domains/telecom/tech_support_workflow.md").read_text()
    (OUT_DIR / "policies/telecom_policy.md").write_text(
        telecom_main.strip() + "\n\n---\n\n" + telecom_wf.strip() + "\n"
    )

    # 2. Load raw datasets
    retail_tasks = json.loads((SRC_ROOT / "data/tau2/domains/retail/tasks.json").read_text())
    retail_db_full = json.loads((SRC_ROOT / "data/tau2/domains/retail/db.json").read_text())
    airline_tasks = json.loads((SRC_ROOT / "data/tau2/domains/airline/tasks.json").read_text())
    airline_db_full = json.loads((SRC_ROOT / "data/tau2/domains/airline/db.json").read_text())
    telecom_tasks = json.loads((SRC_ROOT / "data/tau2/domains/telecom/tasks_small.json").read_text())
    with open(SRC_ROOT / "data/tau2/domains/telecom/db.toml", "rb") as f:
        telecom_db = tomllib.load(f)
    with open(SRC_ROOT / "data/tau2/domains/telecom/user_db.toml", "rb") as f:
        telecom_user_db = tomllib.load(f)

    # 3. Subset Retail DB
    selected_retail = [next(t for t in retail_tasks if str(t["id"]) == tid) for tid in RETAIL_IDS]
    r_user_ids: set[str] = set()
    r_order_ids: set[str] = set()
    r_product_ids: set[str] = set()

    # Map known emails/names to users
    for t in selected_retail:
        acts = (t.get("evaluation_criteria") or {}).get("actions") or []
        for a in acts:
            args = a.get("arguments") or {}
            if "user_id" in args:
                r_user_ids.add(args["user_id"])
            if "order_id" in args:
                r_order_ids.add(args["order_id"])
            if "product_id" in args:
                r_product_ids.add(args["product_id"])
            if a["name"] == "find_user_id_by_name_zip":
                for uid, u in retail_db_full["users"].items():
                    if (
                        u["name"]["first_name"].lower() == args["first_name"].lower()
                        and u["name"]["last_name"].lower() == args["last_name"].lower()
                        and u["address"]["zip"] == args["zip"]
                    ):
                        r_user_ids.add(uid)
            if a["name"] == "find_user_id_by_email":
                for uid, u in retail_db_full["users"].items():
                    if u["email"].lower() == args["email"].lower():
                        r_user_ids.add(uid)

    # Also match Sofia Hernandez (retail_24) whose actions=[]
    for uid, u in retail_db_full["users"].items():
        if (
            u["name"]["first_name"] == "Sofia"
            and u["name"]["last_name"] == "Hernandez"
            and u["address"]["zip"] == "98193"
        ):
            r_user_ids.add(uid)
        # Ensure Sofia Li (retail_51) & Ivan Khan (retail_71) are included
        if u["address"]["zip"] in {"78260", "28243", "95154", "19122", "78712", "10108", "46236"}:
            if f"{u['name']['first_name']} {u['name']['last_name']}" in {
                "Sofia Li", "Ivan Khan", "Yusuf Taylor", "Yusuf Rossi",
                "Fatima Johnson", "Noah Patel", "Daiki Sanchez"
            }:
                r_user_ids.add(uid)

    # Pull all orders and products for those users
    for uid in list(r_user_ids):
        for oid in retail_db_full["users"][uid]["orders"]:
            r_order_ids.add(oid)
    for oid in list(r_order_ids):
        order = retail_db_full["orders"][oid]
        r_user_ids.add(order["user_id"])
        for item in order["items"]:
            r_product_ids.add(item["product_id"])

    retail_db_subset = {
        "users": {k: retail_db_full["users"][k] for k in sorted(r_user_ids)},
        "orders": {k: retail_db_full["orders"][k] for k in sorted(r_order_ids)},
        "products": {k: retail_db_full["products"][k] for k in sorted(r_product_ids)},
    }
    (OUT_DIR / "retail_db.json").write_text(json.dumps(retail_db_subset, indent=2))

    # 4. Subset Airline DB
    selected_airline = [next(t for t in airline_tasks if str(t["id"]) == tid) for tid in AIRLINE_IDS]
    a_user_ids: set[str] = {
        "emma_kim_9957",
        "raj_sanchez_7340",
        "sophia_silva_7557",
        "chen_lee_6825",
        "james_lee_6136",
        "aarav_garcia_1177",
        "olivia_gonzalez_2305",
        "anya_garcia_5901",
    }
    a_res_ids: set[str] = set()
    a_flight_nums: set[str] = set()
    needed_routes: set[tuple[str, str]] = {
        ("BOS", "MCO"), ("MCO", "MSP"), ("BOS", "MSP"),
        ("ATL", "PHL"), ("ATL", "EWR"), ("ATL", "LAX"), ("ATL", "LAS"),
        ("EWR", "IAH"), ("IAH", "EWR"), ("EWR", "DFW"), ("DFW", "EWR"),
    }
    for uid in list(a_user_ids):
        for rid in airline_db_full["users"][uid]["reservations"]:
            a_res_ids.add(rid)
    for rid in list(a_res_ids):
        res = airline_db_full["reservations"][rid]
        for fl in res["flights"]:
            a_flight_nums.add(fl["flight_number"])
            needed_routes.add((fl["origin"], fl["destination"]))
    # Add flights on relevant routes + connecting hubs for one-stop ATL->PHL/EWR search (task 15!)
    for fnum, fobj in airline_db_full["flights"].items():
        if (fobj["origin"], fobj["destination"]) in needed_routes or fobj["origin"] in {"ATL", "BOS"} or fobj["destination"] in {"PHL", "EWR", "MSP"}:
            a_flight_nums.add(fnum)
    # Also ensure every flight referenced in actions is included
    for t in selected_airline:
        for a in (t.get("evaluation_criteria") or {}).get("actions") or []:
            for fl in (a.get("arguments") or {}).get("flights", []):
                if "flight_number" in fl:
                    a_flight_nums.add(fl["flight_number"])

    airline_db_subset = {
        "users": {k: airline_db_full["users"][k] for k in sorted(a_user_ids)},
        "reservations": {k: airline_db_full["reservations"][k] for k in sorted(a_res_ids)},
        "flights": {k: airline_db_full["flights"][k] for k in sorted(a_flight_nums)},
    }
    (OUT_DIR / "airline_db.json").write_text(json.dumps(airline_db_subset, indent=2))

    # 5. Write Telecom DB (complete, tiny 10KB!)
    telecom_db_out = {
        "carrier_db": telecom_db,
        "default_user_device": telecom_user_db["device"],
    }
    (OUT_DIR / "telecom_db.json").write_text(json.dumps(telecom_db_out, indent=2))

    # 6. Build unified tasks_30.json
    tasks_out: list[dict[str, Any]] = []

    for t in selected_retail:
        tid = str(t["id"])
        outcome, hitl_dec = classify_task("retail", t, tid)
        ev = t.get("evaluation_criteria") or {}
        tasks_out.append({
            "task_id": f"retail_{tid}",
            "source_task_id": tid,
            "domain": "retail",
            "title": RETAIL_TITLES[tid],
            "customer_prompt": build_customer_prompt("retail", t),
            "purpose": (t.get("description") or {}).get("purpose") or RETAIL_TITLES[tid],
            "expected_policy_outcome": outcome,
            "hitl_decision": hitl_dec,
            "expected_actions": ev.get("actions") or [],
            "initial_state": t.get("initial_state") or {},
            "source_repo": "sierra-research/tau2-bench",
            "source_commit": commit_sha,
        })

    for t in selected_airline:
        tid = str(t["id"])
        outcome, hitl_dec = classify_task("airline", t, tid)
        ev = t.get("evaluation_criteria") or {}
        tasks_out.append({
            "task_id": f"airline_{tid}",
            "source_task_id": tid,
            "domain": "airline",
            "title": AIRLINE_TITLES[tid],
            "customer_prompt": build_customer_prompt("airline", t),
            "purpose": (t.get("description") or {}).get("purpose") or AIRLINE_TITLES[tid],
            "expected_policy_outcome": outcome,
            "hitl_decision": hitl_dec,
            "expected_actions": ev.get("actions") or [],
            "initial_state": t.get("initial_state") or {},
            "source_repo": "sierra-research/tau2-bench",
            "source_commit": commit_sha,
        })

    for idx in TELECOM_INDICES:
        t = telecom_tasks[idx]
        outcome, hitl_dec = classify_task("telecom", t, str(idx))
        ev = t.get("evaluation_criteria") or {}
        tasks_out.append({
            "task_id": f"telecom_{idx}",
            "source_task_id": str(t["id"]),
            "domain": "telecom",
            "title": TELECOM_TITLES[idx],
            "customer_prompt": build_customer_prompt("telecom", t),
            "purpose": (t.get("description") or {}).get("purpose") or TELECOM_TITLES[idx],
            "expected_policy_outcome": outcome,
            "hitl_decision": hitl_dec,
            "expected_actions": ev.get("actions") or [],
            "env_assertions": ev.get("env_assertions") or [],
            "initial_state": t.get("initial_state") or {},
            "source_repo": "sierra-research/tau2-bench",
            "source_commit": commit_sha,
        })

    (OUT_DIR / "tasks_30.json").write_text(json.dumps(tasks_out, indent=2))
    print(f"Extracted {len(tasks_out)} real tau2-bench tasks (commit {commit_sha[:10]})")
    print(f"  retail_db:  {len(retail_db_subset['users'])} users, {len(retail_db_subset['orders'])} orders, {len(retail_db_subset['products'])} products")
    print(f"  airline_db: {len(airline_db_subset['users'])} users, {len(airline_db_subset['reservations'])} reservations, {len(airline_db_subset['flights'])} flights")
    print(f"  telecom_db: {len(telecom_db['customers'])} customers, {len(telecom_db['lines'])} lines, {len(telecom_db['bills'])} bills")


if __name__ == "__main__":
    main()
