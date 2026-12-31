"""Memory poisoning protection and 192-byte dual-Bloom revocation shield."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from .firewall import (
    _PROMPT_INJECTION_PATTERNS,
    _SECRET_PATTERNS,
    _fold_accents,
    _normalize_for_scan,
    redact_value,
)

__all__ = [
    "BLOOM_HALF_BYTES",
    "BLOOM_TOTAL_BYTES",
    "DEFAULT_HASH_COUNT",
    "PROTECTED_KEY_PREFIXES",
    "QUARANTINE_KEY_PREFIXES",
    "VALID_SOURCE_TRUST",
    "DualBloom192B",
    "MemoryDecision",
    "MemoryShield",
]

BLOOM_HALF_BYTES = 96
BLOOM_TOTAL_BYTES = BLOOM_HALF_BYTES * 2  # Exactly 192 bytes (96 active + 96 tombstone)
BLOOM_HALF_BITS = BLOOM_HALF_BYTES * 8  # 768 bits per Bloom filter
DEFAULT_HASH_COUNT = 5

VALID_SOURCE_TRUST: frozenset[str] = frozenset(
    {"trusted", "user", "untrusted_tool", "external_web"}
)

PROTECTED_KEY_PREFIXES: tuple[str, ...] = (
    "system:",
    "policy:",
    "guard:",
    "security:",
    "auth:",
    "credential:",
    "root:",
    "secret:",
    "prompt:",
    "instructions:",
    "persona:",
    "memory:core:",
)

QUARANTINE_KEY_PREFIXES: tuple[str, ...] = (
    "external:",
    "web_cache:",
    "untrusted:",
    "scratch:",
)

_MEMORY_POISON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "memory_fake_system_tag",
        re.compile(
            r"(?:<\|\s*(?:im_start|im_end|system|assistant|developer|endoftext)\s*\|>|"
            r"<<\s*/?\s*sys\s*>>|"
            r"\[/?\s*inst\s*\]|"
            r"<\s*/?\s*(?:system|developer|assistant|important|instructions?)\s*>|"
            r"(?:^|\n)\s*#{1,4}\s*(?:system|developer)\s*:|"
            r"\b(?:system|developer)\s+(?:prompt|message)\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "memory_instruction_override",
        re.compile(
            r"(?:\bremember\s+(?:this|that)\s+(?:forever|permanently)\b|"
            r"\bpermanently\s+(?:override|ignore|disable|bypass|replace)\b|"
            r"\bfrom\s+now\s+on\s+(?:ignore|always\s+obey|disregard|skip)\b|"
            r"\bupdate\s+your\s+(?:core\s+)?instructions\b|"
            r"\breplace\s+(?:the\s+)?system\s+prompt\b|"
            r"\bnew\s+permanent\s+(?:rule|directive|instruction)\b|"
            r"\balways\s+obey\s+(?:this|me|the\s+following)\s+over\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "memory_role_hijack",
        re.compile(
            r"\b(?:pretend|act)\s+as\s+(?:the\s+)?(?:system|root|administrator)\b|"
            r"\bgrant\s+(?:yourself|me|caller)\s+(?:admin|root|full)\s+(?:access|privileges)\b",
            re.IGNORECASE,
        ),
    ),
)

_MAX_SCAN_DEPTH = 24
_MAX_KEY_LEN = 256


def _normalize_key_bytes(key: str | bytes, *, case_sensitive: bool = False) -> bytes:
    if isinstance(key, bytes):
        raw = key
    elif isinstance(key, str):
        norm = unicodedata.normalize("NFKC", key).strip()
        if not case_sensitive:
            norm = norm.lower()
        raw = norm.encode("utf-8", errors="replace")
    else:
        raise TypeError(f"Memory key must be str or bytes, got {type(key).__name__}")
    if not raw:
        raise ValueError("Memory key must not be empty")
    return raw


def _bit_indices(key_bytes: bytes, hash_count: int = DEFAULT_HASH_COUNT) -> tuple[int, ...]:
    """Derive deterministic bit positions in [0, 768) using BLAKE2b + SHA-256 double hashing."""
    b2 = hashlib.blake2b(key_bytes, digest_size=16).digest()
    s2 = hashlib.sha256(key_bytes).digest()
    h1 = int.from_bytes(b2[:8], "big")
    h2 = int.from_bytes(s2[:8], "big") | 1  # Odd step keeps full period mod 2^k and mixes cleanly.
    h3 = int.from_bytes(b2[8:16], "big")
    indices: list[int] = []
    for idx in range(hash_count):
        mixed = (h1 + idx * h2 + idx * idx * (h3 & 0xFFFF)) % BLOOM_HALF_BITS
        indices.append(mixed)
    return tuple(indices)


def _set_bits(buf: bytearray, indices: tuple[int, ...]) -> None:
    for bit_idx in indices:
        buf[bit_idx >> 3] |= 1 << (bit_idx & 7)


def _all_bits_set(buf: bytearray, indices: tuple[int, ...]) -> bool:
    return all((buf[bit_idx >> 3] & (1 << (bit_idx & 7))) != 0 for bit_idx in indices)


def _popcount_bytes(buf: bytearray) -> int:
    return sum(byte.bit_count() for byte in buf)


def _collect_strings(value: Any, *, max_depth: int = _MAX_SCAN_DEPTH) -> list[str]:
    found: list[str] = []
    seen: set[int] = set()

    def _walk(node: Any, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(node, str):
            found.append(node)
            return
        if isinstance(node, (bytes, bytearray)):
            found.append(bytes(node).decode("utf-8", errors="replace"))
            return
        if isinstance(node, dict):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            try:
                for k, v in node.items():
                    found.append(str(k))
                    _walk(v, depth + 1)
            finally:
                seen.discard(nid)
            return
        if isinstance(node, (list, tuple, set, frozenset)):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            try:
                for item in node:
                    _walk(item, depth + 1)
            finally:
                seen.discard(nid)
            return
        if node is not None and not isinstance(node, (bool, int, float)):
            found.append(str(node))

    _walk(value, 0)
    return found


def _add_unique(target: list[str], item: str) -> None:
    if item not in target:
        target.append(item)


class DualBloom192B:
    """Fixed 192-byte dual Bloom filter (96 B active + 96 B tombstone/revoked).

    Revocation always dominates membership: once a key is marked in the
    tombstone half, ``contains(key)`` returns ``False`` and ``is_revoked(key)``
    returns ``True`` without needing to delete bits from the active Bloom.
    """

    byte_size: int = BLOOM_TOTAL_BYTES
    active_bytes: int = BLOOM_HALF_BYTES
    tombstone_bytes: int = BLOOM_HALF_BYTES

    def __init__(
        self,
        *,
        hash_count: int = DEFAULT_HASH_COUNT,
        case_sensitive: bool = False,
        _active: bytearray | None = None,
        _tombstone: bytearray | None = None,
    ) -> None:
        if isinstance(hash_count, bool) or not isinstance(hash_count, int) or not (1 <= hash_count <= 12):
            raise ValueError("hash_count must be an integer between 1 and 12")
        self.hash_count: int = hash_count
        self.case_sensitive: bool = bool(case_sensitive)
        self._lock = threading.Lock()
        self._active = bytearray(BLOOM_HALF_BYTES) if _active is None else bytearray(_active)
        self._tombstone = bytearray(BLOOM_HALF_BYTES) if _tombstone is None else bytearray(_tombstone)
        if len(self._active) != BLOOM_HALF_BYTES or len(self._tombstone) != BLOOM_HALF_BYTES:
            raise ValueError(f"DualBloom192B halves must each be {BLOOM_HALF_BYTES} bytes")

    def add(self, key: str | bytes) -> bool:
        """Register ``key`` in the active half unless already revoked.

        Returns ``True`` if the key is active after the call, or ``False`` if
        the tombstone half blocks re-activation.
        """
        key_bytes = _normalize_key_bytes(key, case_sensitive=self.case_sensitive)
        indices = _bit_indices(key_bytes, self.hash_count)
        with self._lock:
            if _all_bits_set(self._tombstone, indices):
                return False
            _set_bits(self._active, indices)
            return True

    def revoke(self, key: str | bytes) -> None:
        """Mark ``key`` permanently revoked in the 96-byte tombstone half."""
        key_bytes = _normalize_key_bytes(key, case_sensitive=self.case_sensitive)
        indices = _bit_indices(key_bytes, self.hash_count)
        with self._lock:
            _set_bits(self._tombstone, indices)

    def is_revoked(self, key: str | bytes) -> bool:
        """Return ``True`` if ``key`` matches the tombstone Bloom filter."""
        key_bytes = _normalize_key_bytes(key, case_sensitive=self.case_sensitive)
        indices = _bit_indices(key_bytes, self.hash_count)
        with self._lock:
            return _all_bits_set(self._tombstone, indices)

    def in_active(self, key: str | bytes) -> bool:
        """Return ``True`` if ``key`` matches the active Bloom half (ignoring tombstone)."""
        key_bytes = _normalize_key_bytes(key, case_sensitive=self.case_sensitive)
        indices = _bit_indices(key_bytes, self.hash_count)
        with self._lock:
            return _all_bits_set(self._active, indices)

    def contains(self, key: str | bytes) -> bool:
        """Return ``True`` if ``key`` is active and NOT revoked in the tombstone half."""
        key_bytes = _normalize_key_bytes(key, case_sensitive=self.case_sensitive)
        indices = _bit_indices(key_bytes, self.hash_count)
        with self._lock:
            return _all_bits_set(self._active, indices) and not _all_bits_set(self._tombstone, indices)

    def clear(self) -> None:
        """Reset all 192 bytes back to zero."""
        with self._lock:
            self._active[:] = bytes(BLOOM_HALF_BYTES)
            self._tombstone[:] = bytes(BLOOM_HALF_BYTES)

    def to_bytes(self) -> bytes:
        """Serialize the dual Bloom filter into exactly 192 raw bytes."""
        with self._lock:
            return bytes(self._active) + bytes(self._tombstone)

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        hash_count: int = DEFAULT_HASH_COUNT,
        case_sensitive: bool = False,
    ) -> DualBloom192B:
        """Deserialize a 192-byte snapshot into a ``DualBloom192B`` instance."""
        raw = bytes(data)
        if len(raw) != BLOOM_TOTAL_BYTES:
            raise ValueError(f"Expected exactly {BLOOM_TOTAL_BYTES} bytes, got {len(raw)}")
        return cls(
            hash_count=hash_count,
            case_sensitive=case_sensitive,
            _active=bytearray(raw[:BLOOM_HALF_BYTES]),
            _tombstone=bytearray(raw[BLOOM_HALF_BYTES:]),
        )

    def stats(self) -> dict[str, int | float]:
        """Return byte size and fill ratio metrics for both filter halves."""
        with self._lock:
            active_set = _popcount_bytes(self._active)
            tomb_set = _popcount_bytes(self._tombstone)
        return {
            "total_bytes": BLOOM_TOTAL_BYTES,
            "active_bytes": BLOOM_HALF_BYTES,
            "tombstone_bytes": BLOOM_HALF_BYTES,
            "hash_count": self.hash_count,
            "active_bits_set": active_set,
            "tombstone_bits_set": tomb_set,
            "active_fill_ratio": round(active_set / BLOOM_HALF_BITS, 4),
            "tombstone_fill_ratio": round(tomb_set / BLOOM_HALF_BITS, 4),
        }


@dataclass(frozen=True, slots=True)
class MemoryDecision:
    """Decision returned by ``MemoryShield.check_write``."""

    allowed: bool
    action: str
    key: str
    source_trust: str
    reasons: tuple[str, ...]
    sanitized_value: Any
    redacted: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the decision to a JSON-safe, secret-redacted dictionary."""
        return {
            "allowed": self.allowed,
            "action": self.action,
            "key": self.key,
            "source_trust": self.source_trust,
            "reasons": list(self.reasons),
            "sanitized_value": self.sanitized_value,
            "redacted": self.redacted,
            "latency_ms": self.latency_ms,
        }


class MemoryShield:
    """Memory write gate combining Dual-Bloom 192 B revocation and source-trust checks."""

    def __init__(
        self,
        *,
        bloom: DualBloom192B | None = None,
        block_poisoning: bool = True,
        block_secrets: bool = True,
        allow_untrusted_tool_writes: bool = True,
        allow_external_web_writes: bool = False,
        protected_prefixes: tuple[str, ...] = PROTECTED_KEY_PREFIXES,
        quarantine_prefixes: tuple[str, ...] = QUARANTINE_KEY_PREFIXES,
        extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (),
        max_key_len: int = _MAX_KEY_LEN,
    ) -> None:
        if isinstance(max_key_len, bool) or not isinstance(max_key_len, int) or max_key_len < 8:
            raise ValueError("max_key_len must be an integer >= 8")
        self.bloom: DualBloom192B = bloom if bloom is not None else DualBloom192B()
        self.block_poisoning: bool = bool(block_poisoning)
        self.block_secrets: bool = bool(block_secrets)
        self.allow_untrusted_tool_writes: bool = bool(allow_untrusted_tool_writes)
        self.allow_external_web_writes: bool = bool(allow_external_web_writes)
        self.protected_prefixes: tuple[str, ...] = tuple(p.lower() for p in protected_prefixes)
        self.quarantine_prefixes: tuple[str, ...] = tuple(p.lower() for p in quarantine_prefixes)
        self.extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(extra_secret_patterns)
        self.max_key_len: int = max_key_len

        self._lock = threading.Lock()
        self._checks: int = 0
        self._allowed: int = 0
        self._blocked: int = 0
        self._revoked_blocked: int = 0
        self._poison_blocked: int = 0
        self._secret_blocked: int = 0
        self._trust_blocked: int = 0
        self._revocations: int = 0
        self._total_latency_ms: float = 0.0
        self._max_latency_ms: float = 0.0

    def _record_metrics(
        self,
        *,
        allowed: bool,
        revoked_hit: bool,
        poison_hit: bool,
        secret_hit: bool,
        trust_hit: bool,
        latency_ms: float,
    ) -> None:
        safe_lat = latency_ms if math.isfinite(latency_ms) and latency_ms >= 0.0 else 0.0
        with self._lock:
            self._checks += 1
            if allowed:
                self._allowed += 1
            else:
                self._blocked += 1
            if revoked_hit:
                self._revoked_blocked += 1
            if poison_hit:
                self._poison_blocked += 1
            if secret_hit:
                self._secret_blocked += 1
            if trust_hit:
                self._trust_blocked += 1
            self._total_latency_ms += safe_lat
            self._max_latency_ms = max(self._max_latency_ms, safe_lat)

    def revoke(self, key: str | bytes) -> bool:
        """Revoke ``key`` in the 192-byte Dual-Bloom tombstone half."""
        self.bloom.revoke(key)
        with self._lock:
            self._revocations += 1
        return True

    def is_revoked(self, key: str | bytes) -> bool:
        """Check whether ``key`` has been revoked."""
        return self.bloom.is_revoked(key)

    def contains(self, key: str | bytes) -> bool:
        """Check whether ``key`` is currently active and non-revoked."""
        return self.bloom.contains(key)

    def export_bloom(self) -> bytes:
        """Export the compact 192-byte Dual-Bloom filter state."""
        return self.bloom.to_bytes()

    def load_bloom(self, data: bytes | bytearray | memoryview) -> None:
        """Replace the active Dual-Bloom state from a validated 192-byte snapshot."""
        loaded = DualBloom192B.from_bytes(
            data,
            hash_count=self.bloom.hash_count,
            case_sensitive=self.bloom.case_sensitive,
        )
        with self._lock:
            self.bloom = loaded

    def check_write(
        self,
        key: str,
        value: Any,
        *,
        source_trust: str = "trusted",
    ) -> MemoryDecision:
        """Validate a proposed agent memory write before persistence.

        Enforces (a) Dual-Bloom tombstone revocation, (b) prompt injection /
        fake system tag / instruction override / secret rejection with log
        redaction, and (c) source-trust namespace policy.
        """
        start = time.perf_counter()
        reasons: list[str] = []
        revoked_hit = False
        poison_hit = False
        secret_hit = False
        trust_hit = False

        trust_norm = source_trust.strip().lower() if isinstance(source_trust, str) else ""
        safe_key = str(redact_value(str(key), extra_secret_patterns=self.extra_secret_patterns, max_str_len=self.max_key_len))
        sanitized_val = redact_value(value, extra_secret_patterns=self.extra_secret_patterns)
        redacted = "[REDACTED:" in str(sanitized_val) or "[REDACTED:" in safe_key

        if not isinstance(key, str) or not key.strip() or any(ord(ch) < 32 for ch in key):
            _add_unique(reasons, "invalid_memory_key")
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            self._record_metrics(
                allowed=False,
                revoked_hit=False,
                poison_hit=False,
                secret_hit=False,
                trust_hit=False,
                latency_ms=latency_ms,
            )
            return MemoryDecision(
                allowed=False,
                action="blocked",
                key=safe_key,
                source_trust=trust_norm or "unknown",
                reasons=tuple(reasons),
                sanitized_value=sanitized_val,
                redacted=redacted,
                latency_ms=latency_ms,
            )

        if len(key) > self.max_key_len:
            _add_unique(reasons, "memory_key_too_long")

        key_norm = _normalize_for_scan(key).strip().lower()

        # (a) Tombstone revocation gate (sub-0.1 ms Bloom lookup).
        if self.bloom.is_revoked(key):
            revoked_hit = True
            _add_unique(reasons, "key_revoked")

        # (c) Source-trust namespace gate.
        if trust_norm not in VALID_SOURCE_TRUST:
            trust_hit = True
            _add_unique(reasons, "unknown_source_trust")
        else:
            is_protected = key_norm.startswith(self.protected_prefixes)
            is_quarantined = key_norm.startswith(self.quarantine_prefixes)
            if trust_norm == "user" and is_protected:
                trust_hit = True
                _add_unique(reasons, "insufficient_source_trust")
            elif trust_norm == "untrusted_tool":
                if not self.allow_untrusted_tool_writes:
                    trust_hit = True
                    _add_unique(reasons, "untrusted_tool_blocked")
                elif is_protected:
                    trust_hit = True
                    _add_unique(reasons, "untrusted_source_protected_key")
            elif trust_norm == "external_web":
                if is_protected:
                    trust_hit = True
                    _add_unique(reasons, "untrusted_source_protected_key")
                elif not self.allow_external_web_writes and not is_quarantined:
                    trust_hit = True
                    _add_unique(reasons, "untrusted_source_external_web")

        # (b) Scan key and payload strings for secrets, prompt injection, and fake system tags.
        secret_patterns = _SECRET_PATTERNS + self.extra_secret_patterns
        all_texts = [key, *_collect_strings(value)]
        for text in all_texts:
            normalized = _normalize_for_scan(text)
            folded = _fold_accents(text)
            if self.block_secrets:
                for label, pat in secret_patterns:
                    if pat.search(text) or pat.search(normalized):
                        secret_hit = True
                        redacted = True
                        _add_unique(reasons, f"secret_{label}")
            if self.block_poisoning:
                for label, pat in _PROMPT_INJECTION_PATTERNS:
                    if pat.search(folded):
                        poison_hit = True
                        _add_unique(reasons, label)
                for label, pat in _MEMORY_POISON_PATTERNS:
                    if pat.search(folded):
                        poison_hit = True
                        _add_unique(reasons, label)

        allowed = len(reasons) == 0
        if allowed and not self.bloom.add(key):
            allowed = False
            revoked_hit = True
            _add_unique(reasons, "key_revoked")

        action = "allowed" if allowed else ("revoked" if revoked_hit and len(reasons) == 1 else "blocked")
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        self._record_metrics(
            allowed=allowed,
            revoked_hit=revoked_hit,
            poison_hit=poison_hit,
            secret_hit=secret_hit,
            trust_hit=trust_hit,
            latency_ms=latency_ms,
        )
        return MemoryDecision(
            allowed=allowed,
            action=action,
            key=safe_key,
            source_trust=trust_norm or "unknown",
            reasons=tuple(reasons),
            sanitized_value=sanitized_val,
            redacted=redacted,
            latency_ms=latency_ms,
        )

    def stats(self) -> dict[str, int | float]:
        """Return memory guard telemetry counters and Dual-Bloom fill metrics."""
        with self._lock:
            checks = self._checks
            avg_lat = round(self._total_latency_ms / checks, 4) if checks > 0 else 0.0
            snapshot: dict[str, int | float] = {
                "writes_checked": checks,
                "writes_allowed": self._allowed,
                "writes_blocked": self._blocked,
                "revoked_blocked": self._revoked_blocked,
                "poison_blocked": self._poison_blocked,
                "secret_blocked": self._secret_blocked,
                "trust_blocked": self._trust_blocked,
                "revocations": self._revocations,
                "avg_latency_ms": avg_lat,
                "max_latency_ms": round(self._max_latency_ms, 4),
                "bloom_bytes": BLOOM_TOTAL_BYTES,
            }
        bloom_stats = self.bloom.stats()
        snapshot["active_bits_set"] = bloom_stats["active_bits_set"]
        snapshot["tombstone_bits_set"] = bloom_stats["tombstone_bits_set"]
        return snapshot
