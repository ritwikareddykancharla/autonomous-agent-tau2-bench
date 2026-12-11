"""Configuration, pricing constants, paths, and tool access classifications."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent if (PACKAGE_ROOT.parent.parent / "bench").exists() else PACKAGE_ROOT.parent
DATA_DIR = REPO_ROOT / "bench" / "data"
POLICIES_DIR = DATA_DIR / "policies"

BENCHMARK_DOMAINS = ("retail", "airline", "telecom")

# AWS Bedrock model & pricing (Claude Haiku 4.5 in us-west-2: $1.00 / 1M input, $5.00 / 1M output)
AWS_REGION = os.environ.get("AWS_REGION", "us-west-2")
BEDROCK_MODEL_ID = os.environ.get(
    "TAU2_BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
INPUT_COST_PER_1M = 1.00
OUTPUT_COST_PER_1M = 5.00

# Fixed domain reference clocks from upstream sierra-research/tau2-bench policies
AIRLINE_NOW_ISO = "2024-05-15T15:00:00"
TELECOM_NOW_ISO = "2025-02-25T12:08:00"

# Strict read-only vs. write-mutating vs. escalation vs. dual-control user-device tool sets
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        # Retail
        "find_user_id_by_name_zip",
        "find_user_id_by_email",
        "get_order_details",
        "get_product_details",
        "get_user_details",
        "list_all_product_types",
        "calculate",
        # Airline
        "get_reservation_details",
        "list_all_airports",
        "search_direct_flight",
        "search_onestop_flight",
        "get_flight_status",
        # Telecom
        "get_customer_by_phone",
        "get_customer_by_id",
        "get_customer_by_name",
        "get_details_by_id",
        "get_bills_for_customer",
        "get_data_usage",
        "inspect_user_device",
    }
)

WRITE_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        # Retail irreversible / DB-mutating actions
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "return_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        # Airline irreversible / DB-mutating actions
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
        "send_certificate",
        # Telecom carrier write actions
        "enable_roaming",
        "disable_roaming",
        "refuel_data",
        "send_payment_request",
        "resume_line",
        "suspend_line",
    }
)

ESCALATION_TOOLS: frozenset[str] = frozenset({"transfer_to_human_agents"})

USER_DEVICE_TOOLS: frozenset[str] = frozenset(
    {
        "toggle_roaming",
        "toggle_data",
        "toggle_data_saver_mode",
        "set_network_mode_preference",
        "disconnect_vpn",
        "toggle_airplane_mode",
        "reseat_sim_card",
        "reset_apn_settings",
        "reboot_device",
        "make_payment",
        "toggle_wifi_calling",
        "grant_app_permission",
    }
)


def classify_tool_access(tool_name: str) -> str:
    if tool_name in READ_ONLY_TOOLS:
        return "read"
    if tool_name in WRITE_MUTATING_TOOLS:
        return "write"
    if tool_name in ESCALATION_TOOLS:
        return "escalate"
    if tool_name in USER_DEVICE_TOOLS:
        return "user_device"
    return "write"


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return round(
        (input_tokens * INPUT_COST_PER_1M + output_tokens * OUTPUT_COST_PER_1M) / 1_000_000.0,
        6,
    )
