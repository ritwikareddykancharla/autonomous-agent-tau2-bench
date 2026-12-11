"""Official MCP Python SDK tool boundary with read/write separation & idempotency keys."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from tau2_agent.config import classify_tool_access
from tau2_agent.domains import Tau2Environment, canonical_json

try:
    from mcp.server import MCPServer as _MCPServerClass

    MCP_SDK_AVAILABLE = True
except Exception:  # pragma: no cover
    try:
        from mcp.server.fastmcp import FastMCP as _MCPServerClass  # type: ignore[no-redef]

        MCP_SDK_AVAILABLE = True
    except Exception:
        _MCPServerClass = None  # type: ignore[assignment]
        MCP_SDK_AVAILABLE = False


@dataclass
class MCPToolReceipt:
    tool_name: str
    access_mode: str  # "read" | "write" | "escalate" | "user_device"
    idempotency_key: str
    replayed_from_cache: bool
    ok: bool
    result: dict[str, Any]
    db_hash_before: str
    db_hash_after: str


def compute_idempotency_key(run_id: str, tool_name: str, arguments: dict[str, Any]) -> str:
    payload = f"{run_id}|{tool_name}|{canonical_json(arguments)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class MCPToolBoundary:
    """Wraps tau2-bench Retail, Airline, and Telecom tools behind typed MCP read/write boundaries.

    Every tool call is tagged as `read`, `write`, `escalate`, or `user_device`.
    Write tools require an explicit `write_authorized=True` token issued only after
    passing both the deterministic Policy Engine and the Human Approval Gate, and
    are deduplicated via deterministic idempotency keys + SHA-256 DB snapshots.
    """

    def __init__(self, env: Tau2Environment, run_id: str) -> None:
        self.env = env
        self.run_id = run_id
        self.idempotency_store: dict[str, dict[str, Any]] = {}
        self.mcp_server = self._build_fastmcp_server()

    def _build_fastmcp_server(self) -> Any:
        if not MCP_SDK_AVAILABLE or _MCPServerClass is None:
            return None
        server = _MCPServerClass(name=f"tau2-{self.env.domain}-mcp")

        @server.tool(name="tau2_list_tools")
        def tau2_list_tools() -> str:
            """List all registered tau2-bench tools with their read/write access mode."""
            rows = [
                {"name": s["name"], "access_mode": classify_tool_access(s["name"])}
                for s in self.env.get_tool_specs()
            ]
            return json.dumps(rows)

        @server.tool(name="tau2_call_readonly")
        def tau2_call_readonly(tool_name: str, arguments_json: str = "{}") -> str:
            """Execute a strictly read-only tau2-bench lookup tool with zero DB mutations."""
            if classify_tool_access(tool_name) != "read":
                raise PermissionError(f"Tool '{tool_name}' is not read-only")
            args = json.loads(arguments_json) if arguments_json else {}
            receipt = self.invoke(tool_name, args, write_authorized=False)
            return json.dumps(receipt.__dict__)

        @server.tool(name="tau2_call_authorized_write")
        def tau2_call_authorized_write(
            tool_name: str, arguments_json: str, approval_token: str
        ) -> str:
            """Execute an approved, idempotent write mutation against the domain DB."""
            if not approval_token.startswith("approved:"):
                raise PermissionError("Missing valid human approval token")
            args = json.loads(arguments_json) if arguments_json else {}
            receipt = self.invoke(tool_name, args, write_authorized=True)
            return json.dumps(receipt.__dict__)

        return server

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": s["name"],
                "access_mode": classify_tool_access(s["name"]),
                "description": s["description"],
            }
            for s in self.env.get_tool_specs()
        ]

    def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        write_authorized: bool = False,
        idempotency_key: str | None = None,
    ) -> MCPToolReceipt:
        access_mode = classify_tool_access(tool_name)
        idem_key = idempotency_key or compute_idempotency_key(self.run_id, tool_name, arguments)
        hash_before = self.env.snapshot_hash()

        if access_mode == "write" and not write_authorized:
            return MCPToolReceipt(
                tool_name=tool_name,
                access_mode=access_mode,
                idempotency_key=idem_key,
                replayed_from_cache=False,
                ok=False,
                result={
                    "error": (
                        f"MCP_WRITE_BLOCKED: '{tool_name}' is an irreversible write tool and cannot run "
                        "without policy verification and human approval."
                    )
                },
                db_hash_before=hash_before,
                db_hash_after=hash_before,
            )

        if access_mode == "write" and idem_key in self.idempotency_store:
            cached = self.idempotency_store[idem_key]
            return MCPToolReceipt(
                tool_name=tool_name,
                access_mode=access_mode,
                idempotency_key=idem_key,
                replayed_from_cache=True,
                ok=True,
                result=cached,
                db_hash_before=hash_before,
                db_hash_after=self.env.snapshot_hash(),
            )

        try:
            res = self.env.execute_tool(tool_name, arguments)
            hash_after = self.env.snapshot_hash()
            if access_mode == "write":
                self.idempotency_store[idem_key] = res
            return MCPToolReceipt(
                tool_name=tool_name,
                access_mode=access_mode,
                idempotency_key=idem_key,
                replayed_from_cache=False,
                ok=True,
                result=res,
                db_hash_before=hash_before,
                db_hash_after=hash_after,
            )
        except Exception as exc:
            hash_after = self.env.snapshot_hash()
            return MCPToolReceipt(
                tool_name=tool_name,
                access_mode=access_mode,
                idempotency_key=idem_key,
                replayed_from_cache=False,
                ok=False,
                result={"error": str(exc)},
                db_hash_before=hash_before,
                db_hash_after=hash_after,
            )
