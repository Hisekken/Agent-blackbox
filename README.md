# Agent Blackbox

[![Support on Ko-fi](https://img.shields.io/badge/Support-Ko--fi-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/hisekkenlabs)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)

Zero-dependency Python runtime guard that stops runaway AI agent spend, blocks unsafe tool calls, repairs malformed JSON locally at 0 extra tokens, and records an offline visual replay of every **dollar** and **token / quota turn** spent and saved.

- **Python 3.10+ stdlib only** — no third-party packages, no telemetry, no cloud lock-in.
- **Built for both billing models** — tracks **USD Saved** for pay-as-you-go APIs and **Tokens / Quota Turns Saved** for fixed-quota monthly subscriptions.
- **Sub-millisecond enforcement** — deterministic firewall, loop breaker, 2 ms spinal reflex arc, 15-canary integrity suite, and hard USD ceiling.
- **Zero-token failure reduction** — built-in deterministic delta-debugging (`ddmin`) shrinks failing payloads and tracebacks to minimal reproducers before any fallback model is called.
- **Audit-ready session replay** — writes `blackbox.jsonl` and exports a standalone offline `dashboard.html` (Obsidian / Amber / Red theme, zero CDNs) with side-by-side USD and Token/Quota scoreboards.

## Two Billing Models Covered

1. **Pay-as-you-go APIs (`usd_spent`, `usd_saved`, `avoided_loss_ratio`)** — see exact dollars spent versus avoided losses from blocked calls, local JSON repairs, retry loops, and budget caps.
2. **Fixed-quota monthly plans (`tokens_spent`, `tokens_saved`, `quota_turns_saved`, `avoided_tokens_ratio`)** — if you already pay a flat subscription, every wasted retry or loop steals your message/token allowance. Agent Blackbox estimates saved tokens and quota turns automatically whenever an event is `blocked`, `repaired`, `loop_killed`, or `budget_exceeded` using configurable defaults in `BlackboxConfig`:
   - `estimated_tokens_per_retry: int = 1200` (configurable estimate — override per call with exact counts or set to `0` to disable)
   - `estimated_tokens_per_loop_step: int = 1500` (configurable estimate for `loop_killed` and tool `budget_exceeded` events)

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
        estimated_tokens_per_retry=1200,
        estimated_tokens_per_loop_step=1500,
        max_identical_calls=3,
        max_consecutive_failures=3,
        raise_on_block=True,
    )
)

# 1. Guard tool calls before execution (pass optional tokens_spent for quota tracking)
verdict = bb.guard_tool_call(
    "search_docs",
    {"query": "refund policy"},
    cost_usd=0.03,
    tokens_spent=320,
)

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
    tokens_spent=580,
)
print(llm_verdict.data)               # {'status': 'ok', 'approved': True}
print(llm_verdict.repaired)           # True
print(llm_verdict.tokens_saved)       # 1200 (configurable estimate)
print(llm_verdict.quota_turns_saved)  # 1

# 3. Inspect both USD & Token/Quota savings and export offline replay dashboard
print(bb.summary())
bb.export_dashboard("dashboard.html")
```

Set `raise_on_block=False` if you prefer `TurnVerdict(allowed=False, ...)` instead of `ToolBlockedError`, `LoopDetectedError`, or `BudgetExceededError`.

## What's New in v0.7.0

Two zero-dependency CPU modules add stateful tool-output attention filtering with full backward compatibility:

1. **Structural Surprise Gate (`agent_blackbox/surprise_gate.py`)** — evaluates agent tool outputs and returns `PASS_HEAVY`, `SUPPRESS_ROUTINE`, or `BLOCK_LOOP` with token-savings estimates. Routine logs and normalized progress bars are suppressed; critical errors, tracked-state contradictions, numeric spikes, gradual drift, silent semantic changes (ports, paths, URLs, counts), false successes (including arbitrary-length integer counts without `int()` conversion limits), empty/invalid/truncated JSON, and anomalous lines escalate; repeated known failures are blocked as loops.
2. **Bounded LRU Session Store (`agent_blackbox/surprise_gate_sessions.py`)** — `SurpriseGateSessionStore` manages thread-safe, isolated per-session `SurpriseGate` instances with bounded LRU eviction (`max_sessions=64` default, up to `1024`), strict input/batch limits (`max_text_chars=2_000_000`, `max_batch_items=500`, `max_batch_total_chars=20_000_000`), compact summaries for suppressed turns, optional text omission (`include_text=False`), stateful or stateless `evaluate_batch()`, `reset()`, and `stats()`.

```python
from agent_blackbox import SurpriseGate, SurpriseGateSessionStore

gate = SurpriseGate()
result = gate.evaluate("2026-06-01T12:00:01Z INFO status=ok latency_ms=12")
print(result["decision"], result["tokens_saved"])

store = SurpriseGateSessionStore(max_sessions=64)
turn = store.evaluate(
    "2026-06-01T12:00:02Z ERROR connection refused",
    session_id="build-1",
)
print(turn["decision"], turn["escalate"], turn["reason"])
```

## What's New in v0.4.0

Two zero-dependency CPU modules build on top of v0.3.0 with full backward compatibility:

1. **Memory Poisoning & Revocation Shield (`agent_blackbox/memory_shield.py`)** — protects agent memory writes using a fixed **`192-byte` Dual-Bloom filter** (`96 B` active + `96 B` tombstone/revoked, deterministic BLAKE2b + SHA-256 double hashing, compact `to_bytes()`/`from_bytes()` serialization) paired with a **Source-Trust Gate** (`trusted`, `user`, `untrusted_tool`, `external_web`). Revoked keys are blocked permanently, fake system tags / instruction overrides / secrets are rejected (with secret redaction before logging), and latency stays sub-millisecond.
2. **Modular CPU Cinema Exporter (`agent_blackbox/cinema_export.py`)** — turns any `blackbox.jsonl` replay into a crisp `1080x1080` `24 fps` Obsidian / Amber / Red MP4 (`~10s`) with a synthesized **48 kHz stereo soundtrack** (100% Python stdlib `wave`/`array`/`math`), tension curve, rolling USD/Token scoreboards, and an exact **`0.50 s` surgical silence cut** right before the final sub-bass drop. Uses `ffmpeg` via a safe argument list only when `--cinema` is invoked.

## What's New in v0.3.0

Three zero-dependency CPU modules integrate cleanly on top of v0.2.0 with full backward compatibility:

1. **Spinal Reflex & Watchdog (`agent_blackbox/spinal_reflex.py`)** — detects repeated errors on `2x` consecutive occurrences within a `2 ms` reflex budget (plus a `280 ms` watchdog escalation timer) and deterministically emits `REPAIR_JSON`, `ESCALATE_FALLBACK`, or `HALT_LOOP` so small local agents do not burn context turns retrying dead ends.
2. **Delta-Debugging Minimal Reproducer (`agent_blackbox/ddmin_reducer.py`)** — deterministic Zeller & Hildebrandt `ddmin` reducer that compresses failing payloads or tracebacks to a 1-minimal subset (target `<= 5` lines when possible) using `0` LLM tokens, strict iteration/timeout caps, and built-in token-savings estimation (~90–95% fewer tokens sent to fallback models).
3. **15-Canary Healthcheck (`agent_blackbox/mcp_canaries.py`)** — runs `13` adversarial boundary/schema/injection probes and `2` benign control guards in `< 1 ms` at boot or tool reload to verify firewall policy, secret redaction, and schema strictness before any agent spends a single token.

## Run the Built-In Demo, Canary Check, or Cinema Replay

```bash
python -m agent_blackbox --canaries
python -m agent_blackbox --demo --out ./demo_out
python -m agent_blackbox --cinema --input ./demo_out/blackbox.jsonl --out ./demo_out/blackbox_cinema.mp4
```

The demo simulates:
- Safe tool and JSON calls (with `tokens_spent` tracked)
- Blocked path traversal + `.env` exfiltration attempt (saves USD, tokens, and 1 quota turn)
- Blocked prompt injection + API key leak (redacted before logging)
- Blocked denied shell tool (`rm -rf`)
- Truncated, markdown-fenced JSON repaired locally at 0 extra tokens
- Identical-call retry storm killed on the 3rd attempt (saves estimated loop tokens and 1 quota turn)
- 15-canary integrity healthcheck (`13` probes + `2` benign guards) in `< 1 ms`
- Sub-2 ms spinal reflex decisions (`REPAIR_JSON` and `2x` repeated error → `ESCALATE_FALLBACK`)
- Deterministic `ddmin` traceback reduction from 39 lines down to 2 minimal lines (`0` LLM tokens)
- Memory shield (`Dual-Bloom 192 B`): revoked-key block, poisoned `<|system|>` override + secret redaction, and `external_web` persistence block

It writes `./demo_out/blackbox.jsonl` and `./demo_out/dashboard.html` showing both **USD Saved** and **Tokens / Quota Turns Saved** side by side with a USD/Tokens chart toggle. Passing `--cinema` renders `./demo_out/blackbox_cinema.mp4` (`1080x1080`, `24 fps`, `48 kHz` stereo AAC).

## Package Layout

| Module | Responsibility |
| --- | --- |
| `agent_blackbox/firewall.py` | Allowlist/denylist tool policy, shell/traversal/injection blocking, secret detection & redaction |
| `agent_blackbox/shield.py` | Zero-token JSON repair (fences, preamble, trailing commas, EOF truncation), strict `NaN`/`Infinity` rejection, schema subset validation |
| `agent_blackbox/watchdog.py` | Sliding-window identical-call & ping-pong loop breaker, consecutive-failure breaker, hard USD session budget cap |
| `agent_blackbox/spinal_reflex.py` | Fast-path error signature tracker (`2x` repeat / `2 ms` budget / `280 ms` watchdog) returning `ALLOW`, `REPAIR_JSON`, `ESCALATE_FALLBACK`, or `HALT_LOOP` |
| `agent_blackbox/ddmin_reducer.py` | Deterministic `ddmin` minimal reproducer with iteration/timeout caps and token-savings estimator (`0` LLM tokens) |
| `agent_blackbox/mcp_canaries.py` | Sub-millisecond boot/reload healthcheck (`13` adversarial probes + `2` benign control guards) verifying enforcement & redaction |
| `agent_blackbox/memory_shield.py` | Fixed 192-byte Dual-Bloom revocation filter (`96 B` active + `96 B` tombstone), poisoning/secret rejection, and source-trust gate |
| `agent_blackbox/cinema_export.py` | Modular CPU cinema exporter: tension timeline, 48 kHz stdlib stereo audio with `0.50 s` surgical silence, and `1080x1080` MP4 renderer via `ffmpeg` |
| `agent_blackbox/surprise_gate.py` | Stateful structural novelty filter (`PASS_HEAVY`, `SUPPRESS_ROUTINE`, `BLOCK_LOOP`) with semantic-slot, drift, false-success, JSON-issue, progress-bar, and loop checks |
| `agent_blackbox/surprise_gate_sessions.py` | Thread-safe bounded LRU `SurpriseGateSessionStore` with per-session isolation, batch evaluation, input limits, compact summaries, `reset()`, and `stats()` |
| `agent_blackbox/recorder.py` | Thread-safe JSONL recorder, USD + token/quota accounting, standalone XSS-safe offline HTML replay dashboard |
| `agent_blackbox/core.py` | `AgentBlackbox` facade, `BlackboxConfig`, `TurnVerdict`, `--canaries`/`--demo`/`--cinema` CLI, and `demo()` runner |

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

## Related Local AI Tools (HISEKKEN Labs)

- **[MCP Firewall](https://github.com/Hisekken/mcp-firewall)** — Local security layer that blocks dangerous tool calls and secret leaks before MCP agents execute them.
- **[Schema Shield](https://github.com/Hisekken/Schema-shield)** — Lightweight deterministic JSON schema validator and repairer for LLM structured outputs.

## License

MIT License — Copyright (c) 2026 HISEKKEN Labs. See [LICENSE](LICENSE).
