"""AWS Bedrock Converse API client + offline scripted mock for deterministic tests."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from tau2_agent.config import AWS_REGION, BEDROCK_MODEL_ID, estimate_cost_usd


@dataclass
class ToolUseCall:
    tool_use_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_uses: list[ToolUseCall]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    assistant_message: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model_id: str

    def converse(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


class BedrockLLMClient:
    """Live AWS Bedrock Converse client using Claude Haiku 4.5 in us-west-2."""

    def __init__(
        self,
        model_id: str = BEDROCK_MODEL_ID,
        region_name: str = AWS_REGION,
        max_retries: int = 4,
    ) -> None:
        import boto3

        self.model_id = model_id
        self.region_name = region_name
        self.max_retries = max_retries
        self._client = boto3.client("bedrock-runtime", region_name=region_name)

    def converse(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        from botocore.exceptions import ClientError

        tool_config = {"tools": [{"toolSpec": s} for s in tool_specs]} if tool_specs else None
        payload: dict[str, Any] = {
            "modelId": self.model_id,
            "system": [{"text": system_prompt}],
            "messages": messages,
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if tool_config:
            payload["toolConfig"] = tool_config

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.converse(**payload)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self._parse_response(resp, latency_ms)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                msg = exc.response.get("Error", {}).get("Message", "")
                if "Portfolio budget" in msg:
                    raise
                if code in {"ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException"} and attempt < self.max_retries:
                    last_err = exc
                    time.sleep(min(8.0, (0.8 * (2**attempt)) + random.uniform(0.1, 0.5)))
                    continue
                raise
        raise RuntimeError(f"Bedrock converse failed after retries: {last_err}")

    @staticmethod
    def _parse_response(resp: dict[str, Any], latency_ms: float) -> LLMResponse:
        msg = resp.get("output", {}).get("message", {"role": "assistant", "content": []})
        content = msg.get("content", [])
        text_parts: list[str] = []
        tool_uses: list[ToolUseCall] = []
        for blk in content:
            if "text" in blk:
                text_parts.append(str(blk["text"]))
            elif "toolUse" in blk:
                tu = blk["toolUse"]
                tool_uses.append(
                    ToolUseCall(
                        tool_use_id=str(tu["toolUseId"]),
                        name=str(tu["name"]),
                        arguments=dict(tu.get("input") or {}),
                    )
                )
        usage = resp.get("usage") or {}
        in_tok = int(usage.get("inputTokens", 0))
        out_tok = int(usage.get("outputTokens", 0))
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_uses=tool_uses,
            stop_reason=str(resp.get("stopReason", "end_turn")),
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(in_tok, out_tok),
            assistant_message=msg,
        )


class ScriptedMockLLM:
    """Deterministic scripted LLM client for offline pytest suites and CI."""

    def __init__(self, turns: list[dict[str, Any]], model_id: str = "mock-haiku-4.5") -> None:
        self.turns = list(turns)
        self.model_id = model_id
        self.call_count = 0

    def converse(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        idx = min(self.call_count, len(self.turns) - 1)
        spec = self.turns[idx]
        self.call_count += 1
        text = str(spec.get("text", ""))
        tool_uses: list[ToolUseCall] = []
        content: list[dict[str, Any]] = []
        if text:
            content.append({"text": text})
        for j, tc in enumerate(spec.get("tool_uses", [])):
            tuid = tc.get("tool_use_id", f"tu_{self.call_count}_{j}")
            tool_uses.append(ToolUseCall(tool_use_id=tuid, name=tc["name"], arguments=tc.get("arguments", {})))
            content.append({"toolUse": {"toolUseId": tuid, "name": tc["name"], "input": tc.get("arguments", {})}})
        return LLMResponse(
            text=text,
            tool_uses=tool_uses,
            stop_reason="tool_use" if tool_uses else "end_turn",
            input_tokens=int(spec.get("input_tokens", 320)),
            output_tokens=int(spec.get("output_tokens", 85)),
            latency_ms=float(spec.get("latency_ms", 12.5)),
            cost_usd=estimate_cost_usd(int(spec.get("input_tokens", 320)), int(spec.get("output_tokens", 85))),
            assistant_message={"role": "assistant", "content": content or [{"text": "Done."}]},
        )
