"""Structural surprise gate for LLM agent tool-output filtering.

Filters repetitive routine logs (``SUPPRESS_ROUTINE``) and repeated known
failures (``BLOCK_LOOP``) while escalating turns that carry critical errors,
state contradictions, rare numeric spikes, gradual drift, silent semantic
changes (ports, paths, URLs, counts), false successes, or invalid/empty JSON
(``PASS_HEAVY``).

Pure Python 3.10+ stdlib only — zero third-party dependencies.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import zlib
from collections import defaultdict, deque
from typing import Any

WINDOW_TURNS = 8
NOVELTY_RATIO = 0.15
COMPRESSION_DELTA_RATIO = 0.40
COMPRESSION_MIN_NOVEL_FRACTION = 0.05
ANOMALY_JACCARD = 0.50
PEAK_MIN_VALUES = 5
PEAK_MIN_ABS = 100.0
PEAK_MIN_FACTOR = 10.0
PEAK_LOW_QUANTILE = 0.10
CHARS_PER_TOKEN = 4.0

LOOP_SIMILARITY = 1.0
LOOP_MAX_PROTOTYPES = 8
DRIFT_MIN_TURNS = 4
DRIFT_MAX_TURNS = 8
DRIFT_MIN_RATIO = 0.25
DRIFT_MIN_ABS = 20.0
LINE_COUNT_OVERLAP = 0.90

PASS_HEAVY = "PASS_HEAVY"
SUPPRESS_ROUTINE = "SUPPRESS_ROUTINE"
BLOCK_LOOP = "BLOCK_LOOP"
DECISIONS = (PASS_HEAVY, SUPPRESS_ROUTINE, BLOCK_LOOP)

# --------------------------------------------------------------------------- #
# Regexes and normalization helpers
# --------------------------------------------------------------------------- #
_TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?z?",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
_HEX_RE = re.compile(r"\b[0-9a-f]{16,}\b")
_NUM_RE = re.compile(r"(?<![a-z0-9])\d+(?:\.\d+)?(?![a-z0-9])")
_WS_RE = re.compile(r"\s+")

_ZERO_ERR_RE1 = re.compile(
    r"\b(?:errors?|failures?|falhas?|erros?)\s*[=:]\s*"
    r"0(?:\.0+(?![.,\-]\d|\d))?(?![.,\-]\d|\d)"
)
_ZERO_ERR_RE2 = re.compile(
    r"(?<![.,\-\d])0(?:\.0+)?\s+(?:errors?|failures?|falhas?|erros?)\b"
)
_CRITICAL_RE = re.compile(
    r"(?:\b(?:traceback|exception|exceptions|fatal|panic|critical|timeout|timed\s+out|"
    r"failed|failures?|fail|failing|falha|falhas|falhou|falhando|erro|erros|"
    r"denied|refused|unavailable|degraded|corrupt\w*|oom|oomkilled|killed|"
    r"segfault|mismatch|expired|no\s+space\s+left|could\s+not\s+resolve|"
    r"exit\s+code\s+[1-9]\d*|exit_code\s*[=:]\s*[1-9]\d*|"
    r"returncode\s*[=:]\s*[1-9]\d*|"
    r"unable\s+to|cannot|can't|could\s+not|not\s+possible|"
    r"no\s+such|not\s+found|not\s+available|missing|invalid\w*|rejected|"
    r"aborted|terminated|unreachable|reset\s+by\s+peer|broken\s+pipe|"
    r"connection\s+(?:reset|closed|dropped|refused|aborted)|"
    r"out\s+of\s+memory|out\s+of\s+space|core\s+dumped|assertion|"
    r"unhealthy|offline|empty\s+response|no\s+response|no\s+output|"
    r"retries?\s+exhausted|gave\s+up|took\s+too\s+long|stuck|"
    r"still\s+pending|dead\s+letter|rolled\s+back|rollback|"
    r"diverg\w*|inconsisten\w*|truncat\w*|incomplete|"
    r"non-zero|exceeded|over\s+limit|limit\s+reached|"
    r"disk\s+full|queue\s+full|"
    r"returned\s+[45]\d\d|http[_ ]?(?:status)?\s*[=:]?\s*[45]\d\d|"
    r"status[_ ]?code\s*[=:]\s*[45]\d\d|response[_ ]?code\s*[=:]\s*[45]\d\d|"
    r"status\s*[=:]\s*[45]\d\d|"
    r"não\s+foi\s+possível|nao\s+foi\s+possivel|"
    r"não\s+conseguiu|nao\s+conseguiu|"
    r"não\s+encontrad\w*|nao\s+encontrad\w*|"
    r"não\s+disponível|nao\s+disponivel|indisponível|indisponivel|"
    r"negad\w*|recusad\w*|rejeitad\w*|bloquead\w*|travad\w*|travou|"
    r"esgotad\w*|estourou|estourad\w*|excedeu|excedid\w*|"
    r"sem\s+espaço|sem\s+espaco|disco\s+cheio|sem\s+resposta|"
    r"resposta\s+vazia|saída\s+vazia|saida\s+vazia|"
    r"inacessível|inacessivel|fora\s+do\s+ar|fora\s+de\s+serviço|"
    r"interrompid\w*|abortad\w*|cancelad\w*|corromp\w*|truncad\w*|"
    r"incomplet\w*|ausente|faltando|inválid\w*|tempo\s+esgotado|"
    r"acesso\s+negado|permissão\s+negada|permissao\s+negada|"
    r"conexão\s+(?:caiu|encerrada|recusada|perdida)|"
    r"conexao\s+(?:caiu|encerrada|recusada|perdida)|"
    r"encerrou\s+a\s+conexão|encerrou\s+a\s+conexao|"
    r"não\s+subiu|nao\s+subiu|não\s+iniciou|nao\s+iniciou|"
    r"não\s+respondeu|nao\s+respondeu|não\s+retornou|nao\s+retornou)\b"
    r"|\b\w*(?:errors?|exceptions?)\b)",
    re.IGNORECASE,
)

_KV_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*[=:]\s*([a-z0-9_.\-]+)")
_NUM_KV_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*[=:]\s*(-?\d+(?:\.\d+)?)(?![.\d])")
_WORD_RE = re.compile(r"[a-z]{2,}")

_HASH_KEY_PARTS = ("checksum", "sha", "hash", "md5", "digest", "uuid", "key", "etag")

TRACKED_KEYS = {
    "status",
    "state",
    "health",
    "service_status",
    "node_status",
    "phase",
    "mode",
    "result",
    "version",
    "exit_code",
    "returncode",
    "schema_version",
    "migration",
    "config_sha",
    "cert_days_left",
    "disk_free_gb",
    "error_rate",
    "queue_depth",
    "replicas",
    "replicas_ready",
    "build",
    "deploy_status",
}

# Keys carrying identity, configuration, or count values where a silent change
# between near-identical logs must not be erased by numeric normalization.
SEMANTIC_KEYS = {
    "port", "porta", "listen_port", "host", "hostname", "server", "upstream",
    "url", "uri", "endpoint", "base_url", "address", "endereco",
    "path", "pathname", "file", "filename", "filepath", "dir", "directory",
    "cwd", "source", "target", "destination", "caminho", "arquivo", "pasta",
    "records", "record_count", "records_count", "rows", "row_count",
    "count", "total", "total_records", "items", "items_count",
    "registros", "contagem", "linhas", "total_registros",
    "passed", "skipped", "tests", "test_count", "passaram", "pulados",
    "ignorados", "exit_code", "returncode",
    "image", "container", "table", "database", "db", "bucket", "region",
    "schema", "migration", "version", "tag", "branch",
}

_SEM_KV_RE = re.compile(
    r"\b([a-z_][a-z0-9_]*)\s*[=:]\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_URL_TOKEN_RE = re.compile(r"https?://[^\s\"'<>]+")
_PATH_TOKEN_RE = re.compile(
    r"(?<![\w:/])(?:[a-z]:\\[^\s\"']+|/(?:[\w.\-]+/)*[\w.\-]+|[a-z][\w.\-]*(?:/[\w.\-]+)+)"
)
_RATE_UNIT_PATHS = frozenset({
    "it/s", "s/it", "it/sec", "examples/s", "samples/s", "steps/s",
    "frames/s", "tok/s", "tokens/s", "b/s", "kb/s", "mb/s", "gb/s", "tb/s",
})
_PROGRESS_BAR_RE = re.compile(
    r"\d+%\|[\u2580-\u259f\s=#>\-\.]+\|\s*[\d.?]+[a-z]*/[\d.?]+[a-z]*\s*\[[^\]]*\]"
)

_FALSE_SUCCESS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b0\s+passed\b"), "zero_passed"),
    (re.compile(r"\bpassed\s*[=:]\s*0\b"), "zero_passed"),
    (re.compile(r"\bno\s+tests?\s+ran\b"), "no_tests_ran"),
    (re.compile(r"\bcollected\s+0\s+items?\b"), "zero_tests_collected"),
    (
        re.compile(r"\b0\s+tests?\s+(?:collected|found|run|ran|executed)\b"),
        "zero_tests",
    ),
    (
        re.compile(
            r"\b0\s+(?:files?|targets?|modules?|records?|rows?|items?|artifacts?)\s+"
            r"(?:compiled|built|processed|uploaded|synced|written|indexed|"
            r"tested|validated|checked|produced)\b"
        ),
        "zero_processed",
    ),
    (
        re.compile(
            r"\b(?:compiled|built|processed|uploaded|synced|indexed|validated|tested|"
            r"produced|generated|emitted)\s*[=:]\s*0\b"
        ),
        "zero_processed",
    ),
    (
        re.compile(
            r"\b(?:compiled|built|processed|uploaded|synced|indexed|validated|tested|"
            r"produced|generated|emitted)\s+0\s+"
            r"(?:artifacts?|files?|targets?|modules?|records?|rows?|items?)\b"
        ),
        "zero_processed",
    ),
    (
        re.compile(
            r"\b0\s+(?:artifacts?|files?|records?|rows?|outputs?)\s+"
            r"(?:produced|generated|emitted|written)\b"
        ),
        "zero_output",
    ),
    (re.compile(r"\btest\s*suite\s+empty\b"), "empty_suite"),
    (
        re.compile(r"\bnothing\s+to\s+(?:compile|build|test|deploy|process|sync)\b"),
        "nothing_done",
    ),
]
_FALSE_SKIPPED_RE = re.compile(r"\ball\s+\d*\s*(?:tests?\s+)?(?:were\s+)?skipped\b")
_PASSED_N_RE = re.compile(r"\b(\d+)\s+passed\b")
_SKIPPED_N_RE = re.compile(r"\b(\d+)\s+skipped\b")
_PASSED_KV_RE = re.compile(r"\bpassed\s*[=:]\s*(\d+)\b")

_DRIFT_KEY_PARTS = (
    "latency", "time", "duration", "memory", "mem", "ram", "cpu",
    "disk", "storage", "temp", "usage", "load", "queue", "depth",
    "error_rate", "rate", "percent", "pct", "ms", "mb", "gb", "seconds",
)


def normalize_line(line: str) -> str:
    """Normalize volatile timestamps, IDs, progress bars, and numbers in a line."""
    s = line.lower()
    s = _TS_RE.sub("<ts>", s)
    s = _TIME_RE.sub("<time>", s)
    s = _DATE_RE.sub("<date>", s)
    s = _UUID_RE.sub("<hex>", s)
    s = _HEX_RE.sub("<hex>", s)
    s = _PROGRESS_BAR_RE.sub("<progress>", s)
    s = _NUM_RE.sub("<n>", s)
    return _WS_RE.sub(" ", s).strip()


def jaccard(a: set[str], b: set[str]) -> float:
    """Return Jaccard similarity between two token sets."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def has_critical_signal(line_lower: str) -> bool:
    """Return True if a lowercased line contains an error or failure marker."""
    s = _ZERO_ERR_RE1.sub(" ", line_lower)
    s = _ZERO_ERR_RE2.sub(" ", s)
    return bool(_CRITICAL_RE.search(s))


def line_tokens(normalized_line: str) -> frozenset[str]:
    """Extract lowercase word tokens of length >= 2 from a normalized line."""
    return frozenset(_WORD_RE.findall(normalized_line))


def estimate_tokens(text: str) -> int:
    """Estimate token count using a lightweight character-ratio heuristic."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def loop_normalize_line(line: str) -> str:
    """Normalize temporal and hex noise while preserving significant numbers.

    Timestamps will not defeat exact-loop detection, while genuine changes to
    versions, ports, or counts remain distinct.
    """
    s = line.lower()
    s = _TS_RE.sub("<ts>", s)
    s = _TIME_RE.sub("<time>", s)
    s = _DATE_RE.sub("<date>", s)
    s = _UUID_RE.sub("<hex>", s)
    s = _HEX_RE.sub("<hex>", s)
    return _WS_RE.sub(" ", s).strip()


def semantic_profile_line(line: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Extract ``(normalized_skeleton, semantic_slots)`` from a single line."""
    s = line.lower()
    s = _TS_RE.sub("<ts>", s)
    s = _TIME_RE.sub("<time>", s)
    s = _DATE_RE.sub("<date>", s)
    s = _UUID_RE.sub("<hex>", s)
    s = _HEX_RE.sub("<hex>", s)
    slots: list[tuple[str, str]] = []

    def _kv_repl(match: re.Match[str]) -> str:
        key, value = match.group(1), match.group(2)
        if key not in SEMANTIC_KEYS:
            return match.group(0)
        val = value.strip().strip("\"'")
        slots.append((key, val))
        return f"{key}=<sem>"

    s = _SEM_KV_RE.sub(_kv_repl, s)

    def _url_repl(match: re.Match[str]) -> str:
        val = match.group(0).rstrip(".,;:)]")
        slots.append(("url", val))
        return "<url>"

    s = _URL_TOKEN_RE.sub(_url_repl, s)

    def _path_repl(match: re.Match[str]) -> str:
        val = match.group(0).rstrip(".,;:)]")
        if not val or val in _RATE_UNIT_PATHS:
            return match.group(0)
        slots.append(("path", val))
        return "<path>"

    s = _PATH_TOKEN_RE.sub(_path_repl, s)
    s = _NUM_RE.sub("<n>", s)
    s = _WS_RE.sub(" ", s).strip()
    return s, tuple(sorted(slots))


def detect_false_success(content_lower: str) -> str | None:
    """Detect zero-work or all-skipped success messages in lowercased text."""
    for pattern, reason in _FALSE_SUCCESS_PATTERNS:
        if pattern.search(content_lower):
            return reason
    if _FALSE_SKIPPED_RE.search(content_lower):
        return "all_skipped"
    passed_matches = _PASSED_N_RE.findall(content_lower) + _PASSED_KV_RE.findall(
        content_lower
    )
    skipped_matches = _SKIPPED_N_RE.findall(content_lower)
    has_nonzero_skipped = any(any(ch != "0" for ch in x) for x in skipped_matches)
    has_nonzero_passed = any(any(ch != "0" for ch in x) for x in passed_matches)
    if has_nonzero_skipped and not has_nonzero_passed:
        return "all_skipped"
    return None


def _looks_like_json_start(text: str) -> bool:
    return bool(re.match(r"^[\{\[]\s*(?:\"|\{|\[)", text))


def _single_json_issue(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped in ("{}", "[]", "null"):
        return "empty_json"
    if stripped[:1] in "{[" and _looks_like_json_start(stripped):
        try:
            obj = json.loads(stripped)
        except (ValueError, RecursionError):
            # JSONDecodeError subclasses ValueError; also guards huge ints.
            return "json_invalid_or_truncated"
        if isinstance(obj, (dict, list)) and len(obj) == 0:
            return "empty_json"
    return None


def detect_json_issue(content: str) -> str | None:
    """Detect empty, invalid, or truncated JSON payloads and fenced blocks."""
    direct = _single_json_issue(content)
    if direct:
        return direct

    fence_count = len(re.findall(r"```", content))
    for match in re.finditer(
        r"```(?:json)?\s*\n?(.*?)```",
        content,
        re.DOTALL | re.IGNORECASE,
    ):
        block = match.group(1).strip()
        if block[:1] in "{[":
            res = _single_json_issue(block)
            if res:
                return res
            try:
                obj = json.loads(block)
            except (ValueError, RecursionError):
                return "json_invalid_or_truncated"
            if isinstance(obj, (dict, list)) and len(obj) == 0:
                return "empty_json"
    if "```json" in content.lower() and fence_count % 2 == 1:
        return "json_truncated"

    for line in content.splitlines():
        s = line.strip()
        if s in ("{}", "[]"):
            return "empty_json"
        if _looks_like_json_start(s):
            try:
                obj = json.loads(s)
            except (ValueError, RecursionError):
                return "json_invalid_or_truncated"
            if isinstance(obj, (dict, list)) and len(obj) == 0:
                return "empty_json"
    return None


def _is_drift_key(key: str) -> bool:
    return any(part in key for part in _DRIFT_KEY_PARTS)


def _trailing_drift(series: list[float]) -> bool:
    if len(series) < DRIFT_MIN_TURNS:
        return False
    tail = series[-DRIFT_MAX_TURNS:]
    for direction in (1, -1):
        run = [tail[-1]]
        for idx in range(len(tail) - 2, -1, -1):
            delta = tail[idx + 1] - tail[idx]
            if delta * direction > 0:
                run.append(tail[idx])
            else:
                break
        if len(run) >= DRIFT_MIN_TURNS:
            first = run[-1]
            last = run[0]
            diff = abs(last - first)
            ratio = diff / max(abs(first), 1e-9)
            if diff >= DRIFT_MIN_ABS and ratio >= DRIFT_MIN_RATIO:
                return True
    return False


class SurpriseGate:
    """Stateful structural novelty filter with loop blocking.

    Call :meth:`evaluate` with a turn string or dict to receive a structured
    decision dictionary containing ``decision``, ``reason``, ``tokens_saved``,
    and ``tokens_estimate``. Detailed per-turn trigger flags are recorded on
    ``self.last_signals``.
    """

    def __init__(self) -> None:
        self.last_state: dict[str, str] = {}
        self.num_history: dict[str, list[float]] = defaultdict(list)
        self.turn_series: dict[str, list[float]] = defaultdict(list)
        self.semantic_history: dict[str, frozenset[tuple[str, str]]] = {}
        self.window: deque[tuple[set[str], bytes, list[frozenset[str]]]] = deque(
            maxlen=WINDOW_TURNS
        )
        self.loop_prototypes: deque[frozenset[str]] = deque(maxlen=LOOP_MAX_PROTOTYPES)
        self.prev_norm_set: set[str] | None = None
        self.prev_line_count = 0
        self.turns = 0
        self.last_signals: dict[str, Any] = {}

    @staticmethod
    def _extract_content(turn: Any) -> str:
        if isinstance(turn, str):
            return turn
        if isinstance(turn, dict):
            for key in ("content", "output", "text", "result", "log", "message"):
                val = turn.get(key)
                if isinstance(val, str):
                    return val
            return json.dumps(turn, ensure_ascii=False, sort_keys=True, default=str)
        if turn is None:
            return ""
        return str(turn)

    def decide(self, content: str) -> bool:
        """Return True when the turn should escalate (``PASS_HEAVY``)."""
        return self.evaluate(content)["decision"] == PASS_HEAVY

    def evaluate(self, turn: Any) -> dict[str, Any]:
        """Evaluate a turn and return decision, reason, and token savings."""
        content = self._extract_content(turn)
        if not content.strip():
            self.turns += 1
            reason = "empty_response"
            self.last_signals = {
                "decision": PASS_HEAVY,
                "reason": reason,
                "escalate": True,
                "critical_kw": False,
                "contradiction": False,
                "peak": False,
                "novelty": False,
                "anomalous": False,
                "semantic_change": False,
                "semantic_change_keys": [],
                "drift": False,
                "drift_key": None,
                "false_success": False,
                "false_success_reason": None,
                "json_issue": False,
                "json_reason": None,
                "line_count_change": False,
                "loop_match": False,
                "loop_similarity": 0.0,
                "loop_block": False,
                "novel_count": 0,
            }
            return {
                "decision": PASS_HEAVY,
                "reason": reason,
                "tokens_saved": 0,
                "tokens_estimate": 0,
            }

        tokens = estimate_tokens(content)
        content_lower = content.lower()
        raw_lines = content.splitlines() or [content]

        critical_kw = False
        contradiction = False
        peak = False
        effective_state = dict(self.last_state)
        cur_num_values: dict[str, list[float]] = defaultdict(list)
        cur_sem_profiles: dict[str, set[tuple[tuple[str, str], ...]]] = defaultdict(set)

        for line in raw_lines:
            low = line.lower()
            if not critical_kw and has_critical_signal(low):
                critical_kw = True
            for match in _KV_RE.finditer(low):
                key, value = match.group(1), match.group(2)
                if key in TRACKED_KEYS:
                    previous = effective_state.get(key)
                    if previous is not None and previous != value:
                        contradiction = True
                    effective_state[key] = value
            for match in _NUM_KV_RE.finditer(low):
                key = match.group(1)
                if any(part in key for part in _HASH_KEY_PARTS):
                    continue
                try:
                    value_f = float(match.group(2))
                except ValueError:
                    continue
                if not math.isfinite(value_f):
                    continue
                cur_num_values[key].append(value_f)
            if line.strip():
                skeleton, sig = semantic_profile_line(line)
                if skeleton:
                    cur_sem_profiles[skeleton].add(sig)

        semantic_change_keys: set[str] = set()
        for skeleton, sigs in cur_sem_profiles.items():
            current_frozen = frozenset(sigs)
            previous_frozen = self.semantic_history.get(skeleton)
            if previous_frozen is not None and previous_frozen != current_frozen:
                prev_slots = {slot for sig in previous_frozen for slot in sig}
                cur_slots = {slot for sig in current_frozen for slot in sig}
                changed_keys = {key for key, _ in (prev_slots ^ cur_slots)}
                if not changed_keys:
                    changed_keys = {"line"}
                semantic_change_keys |= changed_keys
        semantic_change = bool(semantic_change_keys)

        if not peak:
            for key, values in cur_num_values.items():
                hist = self.num_history.get(key)
                if not hist or len(hist) < PEAK_MIN_VALUES:
                    continue
                ordered = sorted(hist)
                baseline_idx = min(
                    len(ordered) - 1,
                    int(len(ordered) * PEAK_LOW_QUANTILE),
                )
                baseline = ordered[baseline_idx]
                if baseline <= 0:
                    continue
                for value_f in values:
                    if value_f >= PEAK_MIN_ABS and value_f > PEAK_MIN_FACTOR * baseline:
                        peak = True
                        break
                if peak:
                    break

        cur_turn_medians: dict[str, float] = {}
        drift_key: str | None = None
        for key, values in cur_num_values.items():
            if not values:
                continue
            median = float(statistics.median(values))
            cur_turn_medians[key] = median
            if (
                drift_key is None
                and _is_drift_key(key)
                and _trailing_drift(self.turn_series.get(key, []) + [median])
            ):
                drift_key = key
        drift = drift_key is not None

        false_success = detect_false_success(content_lower)
        json_issue = detect_json_issue(content)

        norm_lines = [normalize_line(line) for line in raw_lines]
        cur_set = set(norm_lines)
        novelty = False
        anomalous = False
        novel_count = 0

        if self.window:
            seen: set[str] = set()
            for turn_set, _, _ in self.window:
                seen |= turn_set
            novel = cur_set - seen
            novel_count = len(novel)
            novel_fraction = novel_count / max(1, len(cur_set))

            if cur_set and novel_fraction >= NOVELTY_RATIO:
                novelty = True

            if (
                not novelty
                and novel_count > 0
                and novel_fraction >= COMPRESSION_MIN_NOVEL_FRACTION
            ):
                hist_bytes = b"\n".join(turn_bytes for _, turn_bytes, _ in self.window)
                cur_bytes = "\n".join(norm_lines).encode("utf-8")
                z_prev = len(zlib.compress(hist_bytes, 1))
                z_both = len(zlib.compress(hist_bytes + b"\n" + cur_bytes, 1))
                z_cur = len(zlib.compress(cur_bytes, 1))
                delta_ratio = (z_both - z_prev) / max(1, z_cur)
                if delta_ratio >= COMPRESSION_DELTA_RATIO:
                    novelty = True

            if not (critical_kw or contradiction or peak or novelty) and novel:
                hist_tokens: list[frozenset[str]] = []
                for _, _, turn_tokens in self.window:
                    hist_tokens.extend(turn_tokens)
                for norm_line in novel:
                    toks = line_tokens(norm_line)
                    if len(toks) < 3:
                        continue
                    best = 0.0
                    for hist_tok in hist_tokens:
                        sim = jaccard(set(toks), set(hist_tok))
                        best = max(best, sim)
                        if best >= ANOMALY_JACCARD:
                            break
                    if best < ANOMALY_JACCARD:
                        anomalous = True
                        break

        non_empty_norm = [normalize_line(line) for line in raw_lines if line.strip()]
        cur_non_set = set(non_empty_norm)
        line_count = len(non_empty_norm)
        line_count_change = False
        if (
            self.prev_norm_set is not None
            and self.prev_line_count > 0
            and cur_non_set
            and self.prev_norm_set
            and line_count != self.prev_line_count
            and jaccard(cur_non_set, self.prev_norm_set) >= LINE_COUNT_OVERLAP
        ):
            line_count_change = True

        loop_line_set = frozenset(
            loop_normalize_line(line) for line in raw_lines if line.strip()
        )
        loop_match = False
        loop_similarity = 0.0
        if loop_line_set and self.loop_prototypes:
            for proto in reversed(self.loop_prototypes):
                sim = jaccard(set(loop_line_set), set(proto))
                loop_similarity = max(loop_similarity, sim)
                if sim >= LOOP_SIMILARITY:
                    loop_match = True
                    break

        fresh_for_loop = bool(
            contradiction
            or semantic_change
            or drift
            or novelty
            or anomalous
            or line_count_change
        )
        loop_block = bool(loop_match and not fresh_for_loop)

        any_signal = bool(
            critical_kw
            or contradiction
            or peak
            or novelty
            or anomalous
            or semantic_change
            or drift
            or false_success
            or json_issue
            or line_count_change
        )
        if loop_block:
            decision = BLOCK_LOOP
            reason = "loop_repeat"
        elif any_signal:
            decision = PASS_HEAVY
            if false_success:
                reason = f"false_success:{false_success}"
            elif json_issue:
                reason = f"json:{json_issue}"
            elif critical_kw:
                reason = "critical_signal"
            elif contradiction:
                reason = "state_contradiction"
            elif drift:
                reason = f"drift:{drift_key}"
            elif peak:
                reason = "numeric_peak"
            elif semantic_change:
                keys = ",".join(sorted(semantic_change_keys)[:3])
                reason = f"semantic_change:{keys}"
            elif line_count_change:
                reason = "line_count_change"
            elif anomalous:
                reason = "anomalous_line"
            else:
                reason = "novelty"
        else:
            decision = SUPPRESS_ROUTINE
            reason = "routine"

        self.last_signals = {
            "critical_kw": critical_kw,
            "contradiction": contradiction,
            "peak": peak,
            "novelty": novelty,
            "anomalous": anomalous,
            "semantic_change": semantic_change,
            "semantic_change_keys": sorted(semantic_change_keys),
            "drift": drift,
            "drift_key": drift_key,
            "false_success": false_success is not None,
            "false_success_reason": false_success,
            "json_issue": json_issue is not None,
            "json_reason": json_issue,
            "line_count_change": line_count_change,
            "loop_match": loop_match,
            "loop_similarity": round(loop_similarity, 4),
            "loop_block": loop_block,
            "decision": decision,
            "reason": reason,
            "escalate": decision == PASS_HEAVY,
            "novel_count": novel_count,
        }

        if decision == PASS_HEAVY and (
            critical_kw or false_success or json_issue or peak or anomalous
        ):
            self.loop_prototypes.append(loop_line_set)

        self.last_state = effective_state
        for key, values in cur_num_values.items():
            hist = self.num_history[key]
            hist.extend(values)
            if len(hist) > 512:
                del hist[: len(hist) - 512]
        for key, median in cur_turn_medians.items():
            series = self.turn_series[key]
            series.append(median)
            if len(series) > 64:
                del series[: len(series) - 64]
        for skeleton, sigs in cur_sem_profiles.items():
            self.semantic_history[skeleton] = frozenset(sigs)

        token_sets = [line_tokens(nl) for nl in norm_lines]
        self.window.append((cur_set, "\n".join(norm_lines).encode("utf-8"), token_sets))
        self.prev_norm_set = cur_non_set
        self.prev_line_count = line_count
        self.turns += 1

        tokens_saved = tokens if decision != PASS_HEAVY else 0
        return {
            "decision": decision,
            "reason": reason,
            "tokens_saved": tokens_saved,
            "tokens_estimate": tokens,
        }
