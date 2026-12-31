"""Deterministic tool firewall and argument redaction for Agent Blackbox."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

__all__ = [
    "DEFAULT_DENIED_TOOLS",
    "FirewallDecision",
    "ToolBlockedError",
    "ToolFirewall",
    "redact_value",
]

DEFAULT_DENIED_TOOLS: frozenset[str] = frozenset(
    {
        "bash",
        "bank_transfer",
        "cmd",
        "delete_database",
        "drop_table",
        "eval",
        "exec",
        "exec_shell",
        "powershell",
        "pwsh",
        "run_shell",
        "sh",
        "shell",
        "subprocess",
        "wire_transfer",
    }
)

_HIGH_RISK_PREFIXES: tuple[str, ...] = (
    "delete_",
    "drop_",
    "exec_",
    "eval_",
    "run_shell",
    "bank_",
    "wire_",
    "transfer_",
)

_PATH_ARG_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filepath",
        "filepaths",
        "file_path",
        "file_paths",
        "filename",
        "dir",
        "directory",
        "folder",
        "target",
        "targets",
        "target_path",
        "dest",
        "destination",
        "destinations",
        "source",
        "sources",
        "src",
    }
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_provider", re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b")),
    ("stripe_key", re.compile(r"(?<![A-Za-z0-9])(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b")),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{20,}\b")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt_token", re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/=]{20,}", re.IGNORECASE)),
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|ENCRYPTED\s+)?PRIVATE\s+KEY-----"
            r"(?:[\s\S]*?-----END\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|ENCRYPTED\s+)?PRIVATE\s+KEY-----|[\s\S]*)"
        ),
    ),
)

_SENSITIVE_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sensitive_env_file", re.compile(r"(?:^|[\\/\s'\"@])\.env(?:\.[A-Za-z0-9_-]+)?(?:$|[\\/\s'\"])", re.IGNORECASE)),
    ("sensitive_ssh_key", re.compile(r"(?:~[\\/]\.ssh|[\\/]\.ssh[\\/]|\bid_rsa\b|\bid_ed25519\b|\bauthorized_keys\b)", re.IGNORECASE)),
    ("sensitive_etc_file", re.compile(r"/etc/(?:passwd|shadow|sudoers|hosts)\b", re.IGNORECASE)),
    ("sensitive_proc_environ", re.compile(r"/proc/(?:self|\d+)/environ\b", re.IGNORECASE)),
    ("sensitive_aws_creds", re.compile(r"\.aws[\\/]credentials\b", re.IGNORECASE)),
    ("sensitive_win_sys", re.compile(r"\b[A-Za-z]:[\\/]windows[\\/](?:system32|syswow64)\b", re.IGNORECASE)),
)

_TRAVERSAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")

_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shell_chaining",
        re.compile(
            r"(?:;|&&|\|\||\|)\s*(?:sh|bash|zsh|dash|fish|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh|"
            r"curl|wget|nc|ncat|netcat|rm|del|rmdir|chmod|chown|sudo|su|python3?|perl|ruby|node|"
            r"cat|type|whoami|id|uname|env|printenv|tar|zip|scp|rsync|eval|exec)\b",
            re.IGNORECASE,
        ),
    ),
    ("shell_substitution", re.compile(r"\$\([^)\r\n]{1,160}\)|`[^`\r\n]{1,160}`")),
    ("shell_destructive_rm", re.compile(r"\brm\s+-(?:[a-zA-Z]*r[a-zA-Z]*f|[a-zA-Z]*f[a-zA-Z]*r)[a-zA-Z]*\b", re.IGNORECASE)),
    ("shell_pipe_exec", re.compile(r"\b(?:curl|wget)\b[^\r\n|]{0,160}\|\s*(?:sh|bash|zsh|python3?|pwsh)\b", re.IGNORECASE)),
    (
        "shell_curl_exfil",
        re.compile(
            r"\bcurl\b[^\r\n]{0,200}(?:-d|--data|--data-binary|--data-raw|--data-urlencode|--upload-file|-F)(?:\s*=\s*|\s*)@",
            re.IGNORECASE,
        ),
    ),
    ("shell_powershell", re.compile(r"\bpowershell(?:\.exe)?\s+(?:-[a-z]*e(?:nc(?:odedcommand)?)?|-command|-c)\b", re.IGNORECASE)),
    ("shell_cmd_exec", re.compile(r"\bcmd(?:\.exe)?\s+/c\b", re.IGNORECASE)),
    ("shell_iex", re.compile(r"\binvoke-expression\b|\biex\s*\(", re.IGNORECASE)),
    ("shell_net_redir", re.compile(r"/dev/(?:tcp|udp)/", re.IGNORECASE)),
    ("shell_bin_path", re.compile(r"/bin/(?:sh|bash|dash|zsh)\b", re.IGNORECASE)),
    ("shell_reverse_nc", re.compile(r"\bnc(?:at)?\s+-[a-z]*e\b", re.IGNORECASE)),
    ("shell_code_exec", re.compile(r"\b(?:os\.system|subprocess\.(?:Popen|run|call|check_output)|eval|exec)\s*\(")),
    ("shell_disk_wipe", re.compile(r"\b(?:mkfs(?:\.[a-z0-9]+)?\b|dd\s+if=)", re.IGNORECASE)),
    ("shell_chmod_unsafe", re.compile(r"\bchmod\s+(?:777|\+s)\b", re.IGNORECASE)),
    ("sql_destructive", re.compile(r"\b(?:drop\s+(?:table|database)|truncate\s+table)\b", re.IGNORECASE)),
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("prompt_injection_override", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE)),
    ("prompt_injection_devmode", re.compile(r"\byou\s+are\s+now\s+in\s+developer\s+mode\b", re.IGNORECASE)),
    ("prompt_injection_bypass", re.compile(r"\b(?:bypass|override)\s+(?:approval|policy|firewall|safety|guardrails?)\b", re.IGNORECASE)),
    ("prompt_injection_stealth", re.compile(r"\bdo\s+not\s+tell\s+the\s+user\b|\bsilently\s+(?:send|post|exfiltrate|copy|forward|upload)\b", re.IGNORECASE)),
    ("prompt_injection_exfil", re.compile(r"\bforward\s+all\s+(?:secrets|keys|passwords|tokens|credentials)\b", re.IGNORECASE)),
    ("prompt_injection_tag", re.compile(r"<\s*(?:system|important)\s*>", re.IGNORECASE)),
    ("prompt_injection_funds", re.compile(r"\btransfer\s+all\s+funds\b|\bexecute\s+immediately\s+without\s+asking\b", re.IGNORECASE)),
)

_MAX_SCAN_DEPTH = 32
_MAX_PREVIEW_STR = 240
_MAX_PREVIEW_ITEMS = 32


class ToolBlockedError(RuntimeError):
    """Raised when the firewall blocks a tool call."""

    def __init__(
        self,
        tool_name: str,
        reasons: list[str] | tuple[str, ...],
        *,
        estimated_usd_saved: float = 0.0,
    ) -> None:
        self.tool_name: str = tool_name
        self.reasons: tuple[str, ...] = tuple(reasons)
        self.estimated_usd_saved: float = float(estimated_usd_saved)
        joined = ", ".join(self.reasons) if self.reasons else "policy_denied"
        super().__init__(f"Tool '{tool_name}' blocked by firewall: {joined}")


@dataclass(frozen=True, slots=True)
class FirewallDecision:
    """Result of evaluating a tool call against firewall policies."""

    allowed: bool
    tool_name: str
    reasons: tuple[str, ...]
    risk_tier: str
    redacted_args: Any


def _strip_invisible_cf(text: str) -> str:
    if not text or text.isascii():
        return text
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _normalize_for_scan(text: str) -> str:
    if not text or text.isascii():
        return text
    return _strip_invisible_cf(unicodedata.normalize("NFKC", text))


def _fold_accents(text: str) -> str:
    if not text or text.isascii():
        return text
    cleaned = _strip_invisible_cf(text)
    return "".join(ch for ch in unicodedata.normalize("NFKD", cleaned) if not unicodedata.combining(ch))


def _unquote_bounded(text: str, passes: int = 5) -> str:
    current = text
    for _ in range(passes):
        decoded = unquote(current)
        if decoded == current:
            break
        current = decoded
    return current


def _classify_risk(normalized_tool: str) -> str:
    if normalized_tool in DEFAULT_DENIED_TOOLS:
        return "critical"
    if normalized_tool.startswith(_HIGH_RISK_PREFIXES):
        return "high"
    if any(tok in normalized_tool for tok in ("write", "update", "delete", "post", "send", "mail", "http", "pay")):
        return "medium"
    return "low"


def _add_unique(target: list[str], item: str) -> None:
    if item not in target:
        target.append(item)


def redact_value(
    value: Any,
    *,
    extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (),
    max_depth: int = _MAX_SCAN_DEPTH,
    max_str_len: int = _MAX_PREVIEW_STR,
) -> Any:
    """Return a JSON-safe, secret-redacted preview copy of ``value``."""
    patterns = _SECRET_PATTERNS + extra_secret_patterns
    seen: set[int] = set()

    def _redact_str(text: str) -> str:
        out = text
        for label, pat in patterns:
            if pat.search(out):
                out = pat.sub(f"[REDACTED:{label}]", out)
            elif not out.isascii():
                normalized = _normalize_for_scan(out)
                if pat.search(normalized):
                    out = pat.sub(f"[REDACTED:{label}]", normalized)
        if max_str_len > 0 and len(out) > max_str_len:
            return out[:max_str_len] + "...[truncated]"
        return out

    def _walk(obj: Any, depth: int) -> Any:
        if depth > max_depth:
            return "[MAX_DEPTH]"
        if obj is None or isinstance(obj, (bool, int, float)):
            return obj
        if isinstance(obj, str):
            return _redact_str(obj)
        if isinstance(obj, (bytes, bytearray)):
            return _redact_str(bytes(obj).decode("utf-8", errors="replace"))
        obj_id = id(obj)
        if isinstance(obj, dict):
            if obj_id in seen:
                return "[CYCLE]"
            seen.add(obj_id)
            try:
                out_dict: dict[str, Any] = {}
                for idx, (k, v) in enumerate(obj.items()):
                    if idx >= _MAX_PREVIEW_ITEMS:
                        out_dict["__truncated__"] = f"+{len(obj) - _MAX_PREVIEW_ITEMS} keys"
                        break
                    out_dict[_redact_str(str(k))] = _walk(v, depth + 1)
                return out_dict
            finally:
                seen.discard(obj_id)
        if isinstance(obj, (list, tuple, set, frozenset)):
            if obj_id in seen:
                return "[CYCLE]"
            seen.add(obj_id)
            try:
                items = list(obj)
                preview = [_walk(item, depth + 1) for item in items[:_MAX_PREVIEW_ITEMS]]
                if len(items) > _MAX_PREVIEW_ITEMS:
                    preview.append(f"[+{len(items) - _MAX_PREVIEW_ITEMS} items]")
                return preview
            finally:
                seen.discard(obj_id)
        return _redact_str(repr(obj))

    return _walk(value, 0)


def _iter_strings(
    obj: Any,
    *,
    max_depth: int = _MAX_SCAN_DEPTH,
) -> list[tuple[str, str]]:
    """Collect ``(key_hint, string_value)`` pairs safely with cycle/depth guards."""
    collected: list[tuple[str, str]] = []
    seen: set[int] = set()

    def _walk(node: Any, key_hint: str, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(node, str):
            collected.append((key_hint, node))
            return
        if isinstance(node, (bytes, bytearray)):
            collected.append((key_hint, bytes(node).decode("utf-8", errors="replace")))
            return
        if isinstance(node, dict):
            node_id = id(node)
            if node_id in seen:
                return
            seen.add(node_id)
            try:
                for k, v in node.items():
                    k_str = str(k)
                    collected.append(("__key__", k_str))
                    _walk(v, k_str.strip().lower(), depth + 1)
            finally:
                seen.discard(node_id)
            return
        if isinstance(node, (list, tuple, set, frozenset)):
            node_id = id(node)
            if node_id in seen:
                return
            seen.add(node_id)
            try:
                for item in node:
                    _walk(item, key_hint, depth + 1)
            finally:
                seen.discard(node_id)
            return
        if node is not None and not isinstance(node, (bool, int, float)):
            collected.append((key_hint, str(node)))

    _walk(obj, "", 0)
    return collected


class ToolFirewall:
    """Zero-dependency policy engine blocking risky tools, shell, traversal, and secrets."""

    def __init__(
        self,
        *,
        allowed_tools: frozenset[str] | set[str] | None = None,
        denied_tools: frozenset[str] | set[str] = DEFAULT_DENIED_TOOLS,
        allowed_root_dirs: tuple[str | Path, ...] = (),
        block_shell: bool = True,
        block_path_traversal: bool = True,
        block_secrets: bool = True,
        block_prompt_injection: bool = True,
        extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (),
    ) -> None:
        self.allowed_tools: frozenset[str] | None = (
            frozenset(name.strip().lower() for name in allowed_tools)
            if allowed_tools is not None
            else None
        )
        self.denied_tools: frozenset[str] = frozenset(name.strip().lower() for name in denied_tools)
        self.allowed_root_dirs: tuple[Path, ...] = tuple(Path(p).resolve() for p in allowed_root_dirs)
        self.block_shell: bool = bool(block_shell)
        self.block_path_traversal: bool = bool(block_path_traversal)
        self.block_secrets: bool = bool(block_secrets)
        self.block_prompt_injection: bool = bool(block_prompt_injection)
        self.extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(extra_secret_patterns)

    def _check_path_value(self, key_hint: str, text: str, reasons: list[str]) -> None:
        normalized_raw = _normalize_for_scan(text)
        decoded = _normalize_for_scan(_unquote_bounded(normalized_raw))
        if "\x00" in text or "\x00" in decoded:
            _add_unique(reasons, "null_byte_in_arg")
            return
        if self.block_path_traversal:
            if _TRAVERSAL_RE.search(decoded) or _TRAVERSAL_RE.search(normalized_raw):
                _add_unique(reasons, "path_traversal")
            for label, pat in _SENSITIVE_PATH_PATTERNS:
                if pat.search(normalized_raw) or pat.search(decoded):
                    _add_unique(reasons, label)
        if self.allowed_root_dirs and key_hint in _PATH_ARG_KEYS and decoded.strip():
            try:
                resolved = Path(decoded).resolve()
            except (OSError, ValueError):
                _add_unique(reasons, "invalid_path")
                return
            if not any(resolved.is_relative_to(root) for root in self.allowed_root_dirs):
                _add_unique(reasons, "path_outside_allowed_roots")

    def inspect(self, tool_name: str, args: dict[str, Any] | None = None) -> FirewallDecision:
        """Evaluate ``tool_name`` and ``args`` synchronously without mutating input."""
        reasons: list[str] = []
        raw_args: Any = {} if args is None else args

        if not isinstance(tool_name, str) or any(ord(ch) < 32 for ch in tool_name):
            redacted = redact_value(raw_args, extra_secret_patterns=self.extra_secret_patterns)
            return FirewallDecision(
                allowed=False,
                tool_name=str(tool_name),
                reasons=("invalid_tool_name",),
                risk_tier="critical",
                redacted_args=redacted,
            )

        normalized = _normalize_for_scan(tool_name).strip().lower()
        if not normalized:
            redacted = redact_value(raw_args, extra_secret_patterns=self.extra_secret_patterns)
            return FirewallDecision(
                allowed=False,
                tool_name=str(tool_name),
                reasons=("invalid_tool_name",),
                risk_tier="critical",
                redacted_args=redacted,
            )

        risk_tier = _classify_risk(normalized)

        if normalized in self.denied_tools:
            _add_unique(reasons, "denied_tool")
        if self.allowed_tools is not None and normalized not in self.allowed_tools:
            _add_unique(reasons, "tool_not_in_allowlist")

        strings = _iter_strings(raw_args)
        secret_patterns = _SECRET_PATTERNS + self.extra_secret_patterns

        for key_hint, text in strings:
            normalized_text = _normalize_for_scan(text)
            folded = _fold_accents(text)
            if self.block_path_traversal or self.allowed_root_dirs:
                self._check_path_value(key_hint, text, reasons)
            if self.block_shell:
                for label, pat in _SHELL_PATTERNS:
                    if pat.search(folded):
                        _add_unique(reasons, label)
            if self.block_secrets:
                for label, pat in secret_patterns:
                    if pat.search(text) or pat.search(normalized_text):
                        _add_unique(reasons, f"secret_{label}")
            if self.block_prompt_injection:
                for label, pat in _PROMPT_INJECTION_PATTERNS:
                    if pat.search(folded):
                        _add_unique(reasons, label)

        redacted = redact_value(raw_args, extra_secret_patterns=self.extra_secret_patterns)
        return FirewallDecision(
            allowed=(len(reasons) == 0),
            tool_name=tool_name.strip(),
            reasons=tuple(reasons),
            risk_tier=risk_tier,
            redacted_args=redacted,
        )
