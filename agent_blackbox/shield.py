"""Zero-token deterministic JSON repair and lightweight schema validation."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JsonShield",
    "ShieldOutcome",
    "repair_json",
    "validate_schema",
]

_FENCE_TAG_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*")
_OPENING_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)[ \t]*(?:\r?\n)?")
_CLOSING_FENCE_LINE_RE = re.compile(r"(?:\r?\n)[ \t]*```[ \t]*(?=\r?\n|\Z)")
_TRAILING_FENCE_RE = re.compile(r"(?:\r?\n)?```[ \t]*\Z")
_TRUNCATED_TOKEN_RE = re.compile(r"(?P<prefix>[:,\[]\s*)(?P<tok>[A-Za-z0-9_.+-]+)\s*\Z")
_TRUNCATED_DECIMAL_RE = re.compile(r"\A(-?(?:0|[1-9][0-9]*))\.\Z")
_TRUNCATED_EXPONENT_RE = re.compile(r"\A(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?)[eE][+-]?\Z")
_JSON_FENCE_TAGS = frozenset({"json", "jsonc", "json5"})
DEFAULT_MAX_JSON_CHARS = 1_000_000
_MAX_SCHEMA_DEPTH = 64


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {token}")
    return value


def _loads_strict(raw: str) -> Any:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def _add_repair(repairs: list[str], tag: str) -> None:
    if tag not in repairs:
        repairs.append(tag)


def _find_json_start(text: str) -> int:
    obj_idx = text.find("{")
    arr_idx = text.find("[")
    if obj_idx == -1:
        return arr_idx
    if arr_idx == -1:
        return obj_idx
    return min(obj_idx, arr_idx)


def _next_non_ws(text: str, start: int) -> str:
    idx = start
    length = len(text)
    while idx < length and text[idx] in " \t\r\n":
        idx += 1
    return text[idx] if idx < length else ""


def _transition_after_value(stack: list[list[str]], *, from_string: bool) -> None:
    if not stack:
        return
    frame = stack[-1]
    if frame[0] == "{":
        if from_string and frame[1] in ("KEY_OR_END", "EXPECT_KEY"):
            frame[1] = "EXPECT_COLON"
        elif frame[1] == "EXPECT_VALUE":
            frame[1] = "AFTER_VALUE"
    elif frame[1] in ("VALUE_OR_END", "EXPECT_VALUE"):
        frame[1] = "AFTER_VALUE"


def _complete_truncated_value(repaired: str, stack: list[list[str]], repairs: list[str]) -> str:
    if not stack:
        return repaired
    match = _TRUNCATED_TOKEN_RE.search(repaired)
    if match is None:
        return repaired
    sep = match.group("prefix")[0]
    container = stack[-1][0]
    if sep == "," and container != "[":
        return repaired
    if sep == ":" and container != "{":
        return repaired
    if sep == "[" and container != "[":
        return repaired

    tok = match.group("tok")
    replacement: str | None = None
    repair_tag: str | None = None
    if tok in ("t", "tr", "tru"):
        replacement, repair_tag = "true", "completed_literal"
    elif tok in ("f", "fa", "fal", "fals"):
        replacement, repair_tag = "false", "completed_literal"
    elif tok in ("n", "nu", "nul"):
        replacement, repair_tag = "null", "completed_literal"
    elif tok == "-":
        replacement, repair_tag = "null", "filled_missing_value"
    else:
        dec_match = _TRUNCATED_DECIMAL_RE.match(tok)
        if dec_match is not None:
            replacement, repair_tag = dec_match.group(1), "completed_number"
        else:
            exp_match = _TRUNCATED_EXPONENT_RE.match(tok)
            if exp_match is not None:
                replacement, repair_tag = exp_match.group(1), "completed_number"

    if replacement is None or repair_tag is None:
        return repaired
    _add_repair(repairs, repair_tag)
    return repaired[: match.start("tok")] + replacement


def _strip_closing_fence(repaired: str, repairs: list[str]) -> str | None:
    line_match = _CLOSING_FENCE_LINE_RE.search(repaired)
    if line_match is not None:
        trailing = repaired[line_match.end() :]
        _add_repair(repairs, "stripped_markdown_fence")
        if trailing.strip():
            _add_repair(repairs, "stripped_trailing_text")
        return repaired[: line_match.start()]
    if _TRAILING_FENCE_RE.search(repaired):
        _add_repair(repairs, "stripped_markdown_fence")
        return _TRAILING_FENCE_RE.sub("", repaired)
    return None


def _scan_and_repair_container(candidate: str, had_opening_fence: bool, repairs: list[str]) -> str:
    out: list[str] = []
    stack: list[list[str]] = []
    in_string = False
    escape = False
    root_end: int | None = None

    for idx, ch in enumerate(candidate):
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
                _transition_after_value(stack, from_string=True)
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            continue

        if ch == "{":
            stack.append(["{", "KEY_OR_END"])
            out.append(ch)
            continue

        if ch == "[":
            stack.append(["[", "VALUE_OR_END"])
            out.append(ch)
            continue

        if ch in ("}", "]"):
            expected_open = "{" if ch == "}" else "["
            if stack and stack[-1][0] == expected_open:
                stack.pop()
                out.append(ch)
                _transition_after_value(stack, from_string=False)
                if not stack:
                    root_end = idx
                    break
            else:
                out.append(ch)
                break
            continue

        if ch == ",":
            nxt = _next_non_ws(candidate, idx + 1)
            if nxt in ("}", "]", ""):
                _add_repair(repairs, "removed_trailing_comma")
                continue
            out.append(ch)
            if stack:
                stack[-1][1] = "EXPECT_KEY" if stack[-1][0] == "{" else "EXPECT_VALUE"
            continue

        if ch == ":":
            out.append(ch)
            if stack and stack[-1][0] == "{":
                stack[-1][1] = "EXPECT_VALUE"
            continue

        if ch not in " \t\r\n" and stack and stack[-1][1] in ("EXPECT_VALUE", "VALUE_OR_END"):
            stack[-1][1] = "AFTER_VALUE"
        out.append(ch)

    if root_end is not None:
        trailing = candidate[root_end + 1 :]
        if trailing.strip():
            if _FENCE_TAG_RE.search(trailing):
                _add_repair(repairs, "stripped_markdown_fence")
                trailing_no_fence = _FENCE_TAG_RE.sub("", trailing)
                if trailing_no_fence.strip():
                    _add_repair(repairs, "stripped_trailing_text")
            else:
                _add_repair(repairs, "stripped_trailing_text")
        return "".join(out)

    repaired = "".join(out)
    if had_opening_fence:
        stripped = _strip_closing_fence(repaired, repairs)
        if stripped is not None:
            sub_repairs: list[str] = []
            repaired = _scan_and_repair_container(stripped, False, sub_repairs)
            for tag in sub_repairs:
                _add_repair(repairs, tag)
            return repaired

    if in_string:
        if escape and repaired.endswith("\\"):
            repaired = repaired[:-1]
            _add_repair(repairs, "dropped_dangling_escape")
        repaired += '"'
        _add_repair(repairs, "closed_string")
        _transition_after_value(stack, from_string=True)
    elif stack:
        repaired = _complete_truncated_value(repaired, stack, repairs)

    if stack:
        suffix_parts: list[str] = []
        while stack:
            delim, state = stack.pop()
            if delim == "{":
                if state == "EXPECT_COLON":
                    suffix_parts.append(": null")
                    _add_repair(repairs, "completed_dangling_key")
                elif state == "EXPECT_VALUE":
                    suffix_parts.append(" null")
                    _add_repair(repairs, "filled_missing_value")
                suffix_parts.append("}")
            else:
                suffix_parts.append("]")
            _transition_after_value(stack, from_string=False)
        repaired += "".join(suffix_parts)
        _add_repair(repairs, "closed_containers")

    return repaired


def _record_preamble_repairs(preamble: str, repairs: list[str]) -> bool:
    had_opening_fence = False
    if _FENCE_TAG_RE.search(preamble):
        had_opening_fence = True
        _add_repair(repairs, "stripped_markdown_fence")
        remaining = _FENCE_TAG_RE.sub("", preamble)
        if remaining.strip():
            _add_repair(repairs, "stripped_preamble")
    elif preamble.strip():
        _add_repair(repairs, "stripped_preamble")
    return had_opening_fence


def _try_repair_from(raw: str, start_idx: int, *, force_opening_fence: bool = False) -> tuple[Any, list[str]]:
    repairs: list[str] = []
    had_opening_fence = _record_preamble_repairs(raw[:start_idx], repairs) or force_opening_fence
    repaired = _scan_and_repair_container(raw[start_idx:], had_opening_fence, repairs)
    try:
        parsed = _loads_strict(repaired)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Unable to repair JSON: {exc.msg} at position {exc.pos}") from exc
    return parsed, repairs


def _iter_fenced_json_starts(raw: str) -> list[int]:
    json_starts: list[int] = []
    plain_starts: list[int] = []
    for match in _OPENING_FENCE_RE.finditer(raw):
        tag = match.group(1).lower()
        after_fence = raw[match.end() :]
        rel_start = _find_json_start(after_fence)
        if rel_start == -1:
            continue
        if _CLOSING_FENCE_LINE_RE.search(after_fence[:rel_start]) is not None:
            continue
        abs_start = match.end() + rel_start
        if tag in _JSON_FENCE_TAGS:
            json_starts.append(abs_start)
        elif tag == "":
            plain_starts.append(abs_start)
    return json_starts + plain_starts


def _iter_prose_container_starts(raw: str) -> list[int]:
    return [idx for idx, ch in enumerate(raw) if ch in "{["]


def repair_json(raw: str, *, max_chars: int = DEFAULT_MAX_JSON_CHARS) -> tuple[Any, list[str]]:
    """Deterministically repair malformed or truncated LLM JSON in <1 ms.

    Strictly rejects ``NaN``, ``Infinity``, ``-Infinity``, empty input, non-string
    input, and payloads exceeding ``max_chars``.
    """
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")  # noqa: TRY004
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if len(raw) > max_chars:
        raise ValueError(f"Response exceeds max_chars limit ({len(raw)} > {max_chars})")
    if not raw.strip():
        raise ValueError("Empty response")

    try:
        return _loads_strict(raw), []
    except json.JSONDecodeError:
        pass

    start_idx = _find_json_start(raw)
    if start_idx == -1:
        raise ValueError("No JSON object or array found")

    stripped = raw.lstrip()
    if stripped and stripped[0] in "{[":
        return _try_repair_from(raw, start_idx)

    last_error: ValueError | None = None
    for f_start in _iter_fenced_json_starts(raw):
        try:
            return _try_repair_from(raw, f_start, force_opening_fence=True)
        except ValueError as exc:
            last_error = exc

    for p_start in _iter_prose_container_starts(raw):
        try:
            return _try_repair_from(raw, p_start)
        except ValueError as exc:
            last_error = exc
        if raw[p_start] == "{" and _next_non_ws(raw, p_start + 1) == '"':
            break

    if last_error is not None:
        raise last_error
    raise ValueError("Unable to repair JSON")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "infinity"
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return _is_strict_int(value)
    if expected == "number":
        return _is_strict_number(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return bool(left == right)


def _validate_node(
    value: Any,
    schema: dict[str, Any],
    path: str,
    strict_keys: bool,
    violations: list[str],
    depth: int = 0,
) -> None:
    if depth > _MAX_SCHEMA_DEPTH:
        violations.append(f"{path}: maximum schema nesting depth exceeded")
        return

    if "type" in schema:
        expected = schema["type"]
        if isinstance(expected, str):
            if not _matches_type(value, expected):
                violations.append(f"{path}: expected {expected}, got {_type_name(value)}")
                return
        elif isinstance(expected, list) and not any(_matches_type(value, t) for t in expected):
            allowed = "|".join(str(t) for t in expected)
            violations.append(f"{path}: expected {allowed}, got {_type_name(value)}")
            return

    if "enum" in schema and isinstance(schema["enum"], list) and not any(_json_equal(value, opt) for opt in schema["enum"]):
        violations.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    violations.append(f"{path}: missing required property {key!r}")

        properties = schema.get("properties")
        props_dict = properties if isinstance(properties, dict) else None
        if props_dict is not None:
            for key, subschema in props_dict.items():
                if key in value and isinstance(subschema, dict):
                    _validate_node(value[key], subschema, f"{path}.{key}", strict_keys, violations, depth + 1)

        has_additional = "additionalProperties" in schema
        additional_rule = schema.get("additionalProperties")
        if not has_additional and strict_keys and props_dict is not None:
            additional_rule = False

        extra_keys = [k for k in value if props_dict is None or k not in props_dict]
        if additional_rule is False:
            for key in extra_keys:
                violations.append(f"{path}: unexpected property {key!r}")
        elif isinstance(additional_rule, dict):
            for key in extra_keys:
                _validate_node(value[key], additional_rule, f"{path}.{key}", strict_keys, violations, depth + 1)

    elif isinstance(value, list):
        min_items = schema.get("minItems")
        if _is_strict_int(min_items) and len(value) < min_items:
            violations.append(f"{path}: expected at least {min_items} items, got {len(value)}")

        max_items = schema.get("maxItems")
        if _is_strict_int(max_items) and len(value) > max_items:
            violations.append(f"{path}: expected at most {max_items} items, got {len(value)}")

        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_node(item, item_schema, f"{path}[{idx}]", strict_keys, violations, depth + 1)

    elif isinstance(value, str):
        min_length = schema.get("minLength")
        if _is_strict_int(min_length) and len(value) < min_length:
            violations.append(f"{path}: expected string length >= {min_length}, got {len(value)}")

        max_length = schema.get("maxLength")
        if _is_strict_int(max_length) and len(value) > max_length:
            violations.append(f"{path}: expected string length <= {max_length}, got {len(value)}")

    elif _is_strict_number(value):
        minimum = schema.get("minimum")
        if _is_strict_number(minimum) and value < minimum:
            violations.append(f"{path}: expected value >= {minimum}, got {value}")

        maximum = schema.get("maximum")
        if _is_strict_number(maximum) and value > maximum:
            violations.append(f"{path}: expected value <= {maximum}, got {value}")


def validate_schema(data: Any, schema: dict[str, Any], *, strict_keys: bool = True) -> list[str]:
    """Validate decoded JSON against a compact JSON Schema subset."""
    if not isinstance(schema, dict):
        raise TypeError("schema must be a dict")
    violations: list[str] = []
    _validate_node(data, schema, "$", strict_keys, violations)
    return violations


@dataclass(frozen=True, slots=True)
class ShieldOutcome:
    """Result returned by ``JsonShield.inspect``."""

    ok: bool
    data: Any
    repaired: bool
    repairs: tuple[str, ...]
    violations: tuple[str, ...]
    latency_ms: float


class JsonShield:
    """Stateless, thread-safe local JSON repair and schema validation shield."""

    def __init__(self, *, max_chars: int = DEFAULT_MAX_JSON_CHARS, strict_keys: bool = True) -> None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        self.max_chars: int = max_chars
        self.strict_keys: bool = bool(strict_keys)

    def inspect(
        self,
        raw: str,
        schema: dict[str, Any] | None = None,
        *,
        strict_keys: bool | None = None,
    ) -> ShieldOutcome:
        """Parse, repair locally if needed, and validate against ``schema``."""
        start = time.perf_counter()
        use_strict = self.strict_keys if strict_keys is None else bool(strict_keys)

        if not isinstance(raw, str):
            return ShieldOutcome(
                ok=False,
                data=None,
                repaired=False,
                repairs=(),
                violations=(f"Expected string response, got {type(raw).__name__}",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )
        if len(raw) > self.max_chars:
            return ShieldOutcome(
                ok=False,
                data=None,
                repaired=False,
                repairs=(),
                violations=(f"Response exceeds max_chars limit ({len(raw)} > {self.max_chars})",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )
        if not raw.strip():
            return ShieldOutcome(
                ok=False,
                data=None,
                repaired=False,
                repairs=(),
                violations=("Empty response",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )

        repaired = False
        repairs: list[str] = []
        try:
            parsed = _loads_strict(raw)
        except json.JSONDecodeError:
            try:
                parsed, repairs = repair_json(raw, max_chars=self.max_chars)
                repaired = bool(repairs)
            except ValueError as exc:
                return ShieldOutcome(
                    ok=False,
                    data=None,
                    repaired=False,
                    repairs=(),
                    violations=(str(exc),),
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
                )
        except ValueError as exc:
            return ShieldOutcome(
                ok=False,
                data=None,
                repaired=False,
                repairs=(),
                violations=(str(exc),),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )

        violations = validate_schema(parsed, schema, strict_keys=use_strict) if schema is not None else []
        return ShieldOutcome(
            ok=(len(violations) == 0),
            data=parsed if not violations else None,
            repaired=repaired,
            repairs=tuple(repairs),
            violations=tuple(violations),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )
