# Agent Blackbox

Zero-dependency Python runtime guard that stops runaway AI agent spend, blocks unsafe tool calls, repairs malformed JSON locally at 0 extra tokens, and records an offline visual replay of every dollar spent and saved.

- **Python 3.10+ stdlib only** — no third-party packages, no telemetry, no cloud lock-in.
- **Sub-millisecond enforcement** — deterministic firewall, loop breaker, and hard USD ceiling.
- **Audit-ready session replay** — writes `blackbox.jsonl` and exports a standalone offline `dashboard.html` (Obsidian / Amber / Red theme, zero CDNs).

## Why It Exists

Autonomous agents silently burn money in three predictable ways:

1. **Retry storms & stuck loops** — an agent repeats the same paid tool call or fails consecutively without progress.
2. **Malformed structured outputs** — markdown fences, trailing commas, or truncated JSON trigger expensive LLM retry calls.
3. **Unsafe tool actions & leaks** — shell injection, path traversal (`../../.env`), prompt injection, or credentials leaking into outbound calls and logs.

Agent Blackbox wraps every tool call and LLM JSON response in one small, thread-safe local guard.

## Quickstart

```python
from agent_blackbox import AgentBlackbox, BlackboxConfig

bb = AgentBlackbox(
    BlackboxConfig(
        log_path="blackbox.jsonl",
        max_budget_usd=2.00,
        max_identical_calls=3,
        max_consecutive_failures=3,
        raise_on_block=True,
    )
)

# 1. Guard tool calls before execution
verdict = bb.guard_tool_call("search_docs", {"query": "refund policy"}, cost_usd=0.03)

# 2. Repair malformed/truncated JSON locally (0 tokens) and validate schema
schema = {
    "type": "object",
    "required": ["status", "approved"],
    "properties": {
        "status": {"type": "string", "enum": ["ok", "pending"]},
        "approved": {"type": "boolean"},
    },
}
llm_verdict = bb.guard_llm_output(
    'Sure!\n```json\n{"status": "ok", "approved": tru',
    schema,
    retry_cost_usd=0.04,
)
print(llm_verdict.data)     # {'status': 'ok', 'approved': True}
print(llm_verdict.repaired) # True

# 3. Inspect savings and export standalone offline replay dashboard
print(bb.summary())
bb.export_dashboard("dashboard.html")
```

Set `raise_on_block=False` if you prefer `TurnVerdict(allowed=False, ...)` instead of `ToolBlockedError`, `LoopDetectedError`, or `BudgetExceededError`.

## Run the Built-In Demo

```bash
python -m agent_blackbox --demo --out ./demo_out
```

The demo simulates:
- Safe tool and JSON calls
- Blocked path traversal + `.env` exfiltration attempt
- Blocked prompt injection + API key leak (redacted before logging)
- Blocked denied shell tool (`rm -rf`)
- Truncated, markdown-fenced JSON repaired locally at 0 tokens
- Identical-call retry storm killed on the 3rd attempt

It writes `./demo_out/blackbox.jsonl` and `./demo_out/dashboard.html`.

## Package Layout

| Module | Responsibility |
| --- | --- |
| `agent_blackbox/firewall.py` | Allowlist/denylist tool policy, shell/traversal/injection blocking, secret detection & redaction |
| `agent_blackbox/shield.py` | Zero-token JSON repair (fences, preamble, trailing commas, EOF truncation), strict `NaN`/`Infinity` rejection, schema subset validation |
| `agent_blackbox/watchdog.py` | Sliding-window identical-call & ping-pong loop breaker, consecutive-failure breaker, hard USD session budget cap |
| `agent_blackbox/recorder.py` | Thread-safe JSONL recorder, spent/saved accounting, standalone XSS-safe offline HTML replay dashboard |
| `agent_blackbox/core.py` | `AgentBlackbox` facade, `BlackboxConfig`, `TurnVerdict`, and `demo()` runner |

## Security Notes

- Blocked secrets are redacted (`[REDACTED:...]`) before being written to `blackbox.jsonl` or `dashboard.html`.
- `dashboard.html` enforces a strict offline Content Security Policy (`default-src 'none'`) and escapes embedded JSON against script-tag injection.
- `NaN`, `Infinity`, and `-Infinity` are strictly rejected by JSON parsing and numeric validation.
- All counters, replay buffers, and JSONL writes are synchronized with locks for multi-threaded agents.

## Run Tests

```bash
python -B -W error -m py_compile agent_blackbox/*.py tests/*.py
python -B -W error -m unittest discover -s tests -v
```

## License

MIT License — Copyright (c) 2026 HISEKKEN Labs. See [LICENSE](LICENSE).
