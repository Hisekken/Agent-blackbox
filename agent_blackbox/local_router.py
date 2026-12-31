"""Local-first OpenAI-compatible router with automatic cloud fallback.

Routes agent turns to a zero-cost local inference endpoint (Ollama, llama.cpp,
vLLM, LM Studio) first, repairs malformed JSON locally at 0 tokens, and only
escalates to a cloud fallback endpoint (e.g. DeepSeek, Groq, OpenAI) when the
local model fails or the spinal reflex detects repeated errors.

Before escalating, optional delta-debugging (ddmin) shrinks noisy error traces
so the paid fallback model receives only the minimal failing lines.

Pure Python 3.10+ stdlib only — zero third-party dependencies.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .ddmin_reducer import reduce_lines
from .memory_shield import MemoryShield
from .shield import repair_json
from .spinal_reflex import ReflexConfig, SpinalReflex

TransportFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


@dataclass(frozen=True)
class EndpointConfig:
    """Configuration for an OpenAI-compatible chat completions endpoint."""

    name: str
    url: str
    model: str
    api_key: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 30.0
    extra_body: dict[str, Any] = field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


@dataclass(frozen=True)
class RouteResult:
    """Structured outcome of a local-first routed completion."""

    provider_used: str
    model: str
    content: str
    parsed_json: Any | None = None
    repaired_locally: bool = False
    escalated: bool = False
    escalation_reason: str | None = None
    ddmin_applied: bool = False
    ddmin_saved_chars: int = 0
    latency_ms: float = 0.0
    estimated_usd_saved: float = 0.0


def _default_http_transport(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    """Stdlib-only JSON POST transport restricted strictly to http/https."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported or invalid endpoint URL scheme: {parsed.scheme!r}")
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    body = json.dumps(payload).encode("utf-8")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status >= 400:
            raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
        return json.loads(raw)
    finally:
        conn.close()


def _extract_content(response: dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI-compatible chat completion payload."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Response missing non-empty 'choices' list")
    first = choices[0]
    if isinstance(first, dict):
        msg = first.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
        if isinstance(first.get("text"), str):
            return first["text"]
    raise ValueError("Unable to extract assistant content from response")


class LocalFirstRouter:
    """Deterministic local-first LLM router with JSON shield and cloud fallback."""

    def __init__(
        self,
        local: EndpointConfig,
        cloud_fallback: EndpointConfig | None = None,
        *,
        reflex: SpinalReflex | None = None,
        memory_shield: MemoryShield | None = None,
        estimated_cloud_turn_usd: float = 0.015,
        transport: TransportFn | None = None,
    ) -> None:
        self.local = local
        self.cloud_fallback = cloud_fallback
        self.reflex = reflex or SpinalReflex(ReflexConfig())
        self.memory_shield = memory_shield
        self.estimated_cloud_turn_usd = estimated_cloud_turn_usd
        self._transport: TransportFn = transport or _default_http_transport

    def _call_endpoint(
        self,
        endpoint: EndpointConfig,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if endpoint.extra_body:
            payload.update(endpoint.extra_body)

        headers = {"Content-Type": "application/json"}
        api_key = endpoint.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        response = self._transport(endpoint.url, payload, headers, endpoint.timeout_s)
        return _extract_content(response)

    def _check_input_safety(self, messages: list[dict[str, str]]) -> None:
        if self.memory_shield is None:
            return
        for msg in messages:
            content = msg.get("content", "")
            if not content:
                continue
            decision = self.memory_shield.check_write(
                key="router_prompt",
                value=content,
                source_trust="trusted",
            )
            if not decision.allowed:
                reason_str = ", ".join(decision.reasons) if decision.reasons else "blocked"
                raise PermissionError(
                    f"Input blocked by MemoryShield: {reason_str}"
                )

    def _shrink_trace_if_needed(
        self,
        messages: list[dict[str, str]],
        error_trace: str | None,
        failure_predicate: Callable[[str], bool] | None,
    ) -> tuple[list[dict[str, str]], bool, int]:
        if not error_trace or not failure_predicate:
            return messages, False, 0
        lines = error_trace.splitlines()
        if len(lines) <= 3:
            return messages, False, 0
        reduction = reduce_lines(
            lines,
            lambda candidate_lines: failure_predicate("\n".join(candidate_lines)),
        )
        reduced_text = "\n".join(reduction.reduced_lines)
        saved_chars = max(0, len(error_trace) - len(reduced_text))
        if saved_chars == 0:
            return messages, False, 0

        updated = [dict(m) for m in messages]
        replaced = False
        for msg in updated:
            if error_trace in msg.get("content", ""):
                msg["content"] = msg["content"].replace(error_trace, reduced_text)
                replaced = True
        if not replaced:
            updated.append(
                {
                    "role": "user",
                    "content": f"Minimal failing trace (ddmin):\n{reduced_text}",
                }
            )
        return updated, True, saved_chars

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        expect_json: bool = False,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        error_trace: str | None = None,
        failure_predicate: Callable[[str], bool] | None = None,
    ) -> RouteResult:
        """Execute a turn locally first, escalating to cloud only on real failure."""
        t0 = time.perf_counter()
        self._check_input_safety(messages)

        escalation_reason: str | None = None

        try:
            raw = self._call_endpoint(self.local, messages, temperature, max_tokens)
            if not expect_json:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    provider_used="local",
                    model=self.local.model,
                    content=raw,
                    latency_ms=elapsed_ms,
                    estimated_usd_saved=self.estimated_cloud_turn_usd,
                )

            try:
                parsed = json.loads(raw)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    provider_used="local",
                    model=self.local.model,
                    content=raw,
                    parsed_json=parsed,
                    repaired_locally=False,
                    latency_ms=elapsed_ms,
                    estimated_usd_saved=self.estimated_cloud_turn_usd,
                )
            except json.JSONDecodeError:
                repaired, _ = repair_json(raw)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    provider_used="local",
                    model=self.local.model,
                    content=json.dumps(repaired),
                    parsed_json=repaired,
                    repaired_locally=True,
                    latency_ms=elapsed_ms,
                    estimated_usd_saved=self.estimated_cloud_turn_usd,
                )
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            escalation_reason = f"{type(exc).__name__}: {exc}"

        if self.cloud_fallback is None:
            raise RuntimeError(
                f"Local endpoint '{self.local.name}' failed ({escalation_reason}) "
                "and no cloud_fallback is configured."
            )

        cloud_messages, ddmin_applied, saved_chars = self._shrink_trace_if_needed(
            messages, error_trace, failure_predicate
        )
        raw_cloud = self._call_endpoint(
            self.cloud_fallback, cloud_messages, temperature, max_tokens
        )
        parsed_cloud: Any | None = None
        repaired_cloud = False
        final_content = raw_cloud

        if expect_json:
            try:
                parsed_cloud = json.loads(raw_cloud)
            except json.JSONDecodeError:
                parsed_cloud, _ = repair_json(raw_cloud)
                final_content = json.dumps(parsed_cloud)
                repaired_cloud = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouteResult(
            provider_used="cloud_fallback",
            model=self.cloud_fallback.model,
            content=final_content,
            parsed_json=parsed_cloud,
            repaired_locally=repaired_cloud,
            escalated=True,
            escalation_reason=escalation_reason,
            ddmin_applied=ddmin_applied,
            ddmin_saved_chars=saved_chars,
            latency_ms=elapsed_ms,
            estimated_usd_saved=0.0,
        )
