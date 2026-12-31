"""JSONL session recorder and standalone offline Obsidian/Amber/Red dashboard."""

from __future__ import annotations

import html
import json
import math
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .firewall import redact_value

__all__ = [
    "SessionRecorder",
    "load_events_from_jsonl",
    "render_dashboard_html",
]


def _safe_usd(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    rounded = round(max(0.0, float(value)), 6)
    return 0.0 if rounded == 0.0 else rounded


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _sanitize_for_json(value: Any, *, max_depth: int = 32) -> Any:
    seen: set[int] = set()

    def _walk(obj: Any, depth: int) -> Any:
        if depth > max_depth:
            return "[MAX_DEPTH]"
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, float):
            if math.isnan(obj):
                return "[NAN]"
            if math.isinf(obj):
                return "[POS_INF]" if obj > 0 else "[NEG_INF]"
            return obj
        if isinstance(obj, (bytes, bytearray)):
            return bytes(obj).decode("utf-8", errors="replace")
        obj_id = id(obj)
        if isinstance(obj, dict):
            if obj_id in seen:
                return "[CYCLE]"
            seen.add(obj_id)
            try:
                return {str(k): _walk(v, depth + 1) for k, v in obj.items()}
            finally:
                seen.discard(obj_id)
        if isinstance(obj, (list, tuple, set, frozenset)):
            if obj_id in seen:
                return "[CYCLE]"
            seen.add(obj_id)
            try:
                return [_walk(item, depth + 1) for item in obj]
            finally:
                seen.discard(obj_id)
        return repr(obj)

    return _walk(value, 0)


def _escape_script_json(raw_json: str) -> str:
    return (
        raw_json.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def load_events_from_jsonl(log_path: str | Path) -> list[dict[str, Any]]:
    """Load recorded session events from a JSONL file."""
    path = Path(log_path)
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


_DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #09090B;
    --panel: #111114;
    --panel-alt: #18181B;
    --border: #27272A;
    --text: #FAFAFA;
    --muted: #A1A1AA;
    --amber: #F59E0B;
    --amber-soft: rgba(245, 158, 11, 0.14);
    --red: #EF4444;
    --red-soft: rgba(239, 68, 68, 0.14);
    --green: #10B981;
    --green-soft: rgba(16, 185, 129, 0.12);
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --font-sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    min-height: 100vh;
  }
  .shell {
    max-width: 1220px;
    margin: 0 auto;
    padding: 24px 20px 44px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .dot {
    width: 12px;
    height: 12px;
    border-radius: 999px;
    background: var(--amber);
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.7);
  }
  h1 {
    margin: 0;
    font-size: 1.25rem;
    letter-spacing: -0.02em;
  }
  .meta {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--muted);
  }
  .scoreboards {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin: 20px 0 12px;
  }
  @media (max-width: 760px) {
    .scoreboards { grid-template-columns: 1fr; }
  }
  .scoreboard {
    background: linear-gradient(180deg, #141418 0%, var(--panel) 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
  }
  .scoreboard-usd { border-top: 2px solid var(--amber); }
  .scoreboard-tokens { border-top: 2px solid var(--green); }
  .scoreboard-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }
  .scoreboard-tag {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
  }
  .scoreboard-main {
    margin-top: 8px;
    font-family: var(--font-mono);
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.1;
  }
  .scoreboard-sub {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--muted);
  }
  .scoreboard-sub strong { color: var(--text); font-weight: 600; }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    margin: 0 0 20px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }
  .kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .kpi-value {
    margin-top: 6px;
    font-family: var(--font-mono);
    font-size: 1.45rem;
    font-weight: 700;
  }
  .val-amber { color: var(--amber); }
  .val-red { color: var(--red); }
  .val-green { color: var(--green); }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .replay-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 0.82rem;
    font-family: var(--font-mono);
    cursor: pointer;
  }
  button:hover { border-color: var(--amber); }
  button.active {
    background: var(--amber-soft);
    border-color: var(--amber);
    color: var(--amber);
  }
  input[type="range"] {
    flex: 1 1 220px;
    accent-color: var(--amber);
  }
  select {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    font-family: var(--font-mono);
    font-size: 0.8rem;
  }
  .filters {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  .chart-wrap {
    width: 100%;
    height: 180px;
    margin-top: 10px;
  }
  svg {
    width: 100%;
    height: 100%;
    display: block;
    background: #0C0C0F;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .grid-main {
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 16px;
  }
  @media (max-width: 900px) {
    .grid-main { grid-template-columns: 1fr; }
  }
  .timeline {
    max-height: 460px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding-right: 4px;
  }
  .event-row {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-left: 3px solid var(--green);
    border-radius: 8px;
    padding: 10px 12px;
    cursor: pointer;
    transition: border-color 120ms ease;
  }
  .event-row.action-repaired { border-left-color: var(--amber); }
  .event-row.action-blocked,
  .event-row.action-loop_killed,
  .event-row.action-budget_exceeded,
  .event-row.action-failed { border-left-color: var(--red); }
  .event-row.selected {
    border-color: var(--amber);
    box-shadow: inset 0 0 0 1px rgba(245, 158, 11, 0.35);
  }
  .row-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-family: var(--font-mono);
    font-size: 0.78rem;
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .badge-allowed { background: var(--green-soft); color: var(--green); }
  .badge-repaired { background: var(--amber-soft); color: var(--amber); }
  .badge-blocked,
  .badge-loop_killed,
  .badge-budget_exceeded,
  .badge-failed { background: var(--red-soft); color: var(--red); }
  .row-summary {
    margin-top: 5px;
    font-size: 0.84rem;
    color: var(--text);
  }
  .inspector pre {
    margin: 10px 0 0;
    padding: 12px;
    background: #09090B;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: #E4E4E7;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 330px;
    overflow-y: auto;
  }
  .section-title {
    margin: 0 0 10px;
    font-size: 0.84rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 8px;
  }
  .legend-items {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
  }
  .chart-toggle {
    display: flex;
    gap: 6px;
  }
  .chart-toggle button {
    padding: 4px 10px;
    font-size: 0.72rem;
  }
  .empty {
    color: var(--muted);
    font-size: 0.86rem;
    padding: 18px 0;
  }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="brand">
      <div class="dot"></div>
      <div>
        <h1>__HEADER_TITLE__</h1>
        <div class="meta" id="session-meta"></div>
      </div>
    </div>
    <div class="meta">Offline Replay &middot; Zero External Requests</div>
  </header>

  <section class="scoreboards" aria-label="Primary savings scoreboards">
    <div class="scoreboard scoreboard-usd">
      <div class="scoreboard-head">
        <div class="kpi-label">USD Saved</div>
        <span class="scoreboard-tag">Pay-as-you-go API</span>
      </div>
      <div class="scoreboard-main val-amber" id="kpi-saved">$0.0000</div>
      <div class="scoreboard-sub">
        <span>USD Spent: <strong id="kpi-spent">$0.0000</strong></span>
        <span>Avoided Loss: <strong id="kpi-loss-ratio">0.0%</strong></span>
      </div>
    </div>
    <div class="scoreboard scoreboard-tokens">
      <div class="scoreboard-head">
        <div class="kpi-label">Tokens / Quota Turns Saved</div>
        <span class="scoreboard-tag">Monthly Plans (Est. Configurable)</span>
      </div>
      <div class="scoreboard-main val-green" id="kpi-tokens-saved">0 tok</div>
      <div class="scoreboard-sub">
        <span>Quota Turns Saved: <strong id="kpi-quota-turns">0</strong></span>
        <span>Tokens Spent: <strong id="kpi-tokens-spent">0</strong></span>
        <span>Avoided Tokens: <strong id="kpi-tokens-ratio">0.0%</strong></span>
      </div>
    </div>
  </section>

  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Blocked Attacks</div><div class="kpi-value val-red" id="kpi-blocked">0</div></div>
    <div class="kpi"><div class="kpi-label">JSON Repaired</div><div class="kpi-value val-amber" id="kpi-repaired">0</div></div>
    <div class="kpi"><div class="kpi-label">Loops Killed</div><div class="kpi-value val-red" id="kpi-loops">0</div></div>
    <div class="kpi"><div class="kpi-label">Events</div><div class="kpi-value val-green" id="kpi-events">0</div></div>
  </section>

  <section class="panel">
    <div class="replay-bar">
      <button id="btn-play" type="button">Play</button>
      <button id="btn-prev" type="button">&larr; Prev</button>
      <button id="btn-next" type="button">Next &rarr;</button>
      <input id="scrubber" type="range" min="0" max="0" value="0" aria-label="Replay cursor">
      <span class="meta" id="cursor-label">0 / 0</span>
      <select id="speed-select" aria-label="Replay speed">
        <option value="1200">0.5x</option>
        <option value="700" selected>1x</option>
        <option value="350">2x</option>
        <option value="160">4x</option>
      </select>
    </div>
    <div class="filters" id="filter-bar"></div>
    <div class="chart-wrap">
      <svg id="usd-chart" viewBox="0 0 1000 180" preserveAspectRatio="none" role="img" aria-label="Cumulative saved versus spent"></svg>
    </div>
    <div class="legend">
      <div class="legend-items">
        <span class="val-amber" id="legend-saved">&#9632; Cumulative USD Saved</span>
        <span class="val-red" id="legend-spent">&#9632; Cumulative USD Spent</span>
      </div>
      <div class="chart-toggle" role="group" aria-label="Chart metric">
        <button id="chart-mode-usd" type="button" class="active">USD</button>
        <button id="chart-mode-tokens" type="button">Tokens</button>
      </div>
    </div>
  </section>

  <section class="grid-main">
    <div class="panel">
      <h2 class="section-title">Event Timeline</h2>
      <div class="timeline" id="timeline"></div>
    </div>
    <div class="panel inspector">
      <h2 class="section-title">Event Inspector (Redacted)</h2>
      <div id="inspector-meta" class="meta">Select any event to inspect details.</div>
      <pre id="inspector-json">{}</pre>
    </div>
  </section>
</div>

<script id="blackbox-data" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function () {
  "use strict";
  const payloadEl = document.getElementById("blackbox-data");
  const payload = JSON.parse(payloadEl.textContent || "{}");
  const events = Array.isArray(payload.events) ? payload.events : [];
  const metaEl = document.getElementById("session-meta");
  metaEl.textContent = "Session " + (payload.session_id || "unknown") + " · Generated " + (payload.exported_at || "");

  const filters = [
    ["all", "All"],
    ["allowed", "Allowed"],
    ["repaired", "Repaired"],
    ["blocked", "Blocked"],
    ["loop_killed", "Loop Killed"],
    ["budget_exceeded", "Budget Cap"],
    ["failed", "Failed"]
  ];

  let activeFilter = "all";
  let chartMode = "usd";
  let cursor = events.length;
  let selectedSeq = events.length ? events[events.length - 1].seq : null;
  let timerId = null;

  const scrubber = document.getElementById("scrubber");
  scrubber.max = String(events.length);
  scrubber.value = String(cursor);

  const btnPlay = document.getElementById("btn-play");
  const btnPrev = document.getElementById("btn-prev");
  const btnNext = document.getElementById("btn-next");
  const btnModeUsd = document.getElementById("chart-mode-usd");
  const btnModeTokens = document.getElementById("chart-mode-tokens");
  const legendSaved = document.getElementById("legend-saved");
  const legendSpent = document.getElementById("legend-spent");
  const speedSelect = document.getElementById("speed-select");
  const cursorLabel = document.getElementById("cursor-label");
  const filterBar = document.getElementById("filter-bar");
  const timelineEl = document.getElementById("timeline");
  const inspectorMeta = document.getElementById("inspector-meta");
  const inspectorJson = document.getElementById("inspector-json");
  const chartSvg = document.getElementById("usd-chart");

  function safeNum(val) {
    const num = Number(val);
    return Number.isFinite(num) && num > 0 ? num : 0;
  }

  function safeInt(val) {
    return Math.round(safeNum(val));
  }

  function fmtUsd(val) {
    return "$" + safeNum(val).toFixed(4);
  }

  function fmtInt(val) {
    return safeInt(val).toLocaleString("en-US");
  }

  function fmtPct(savedVal, spentVal) {
    const denom = savedVal + spentVal;
    const pct = denom > 0 ? (savedVal / denom) * 100 : 0;
    return pct.toFixed(1) + "%";
  }

  function clearEl(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function renderFilters() {
    clearEl(filterBar);
    filters.forEach(function (pair) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = pair[1];
      if (pair[0] === activeFilter) {
        btn.className = "active";
      }
      btn.addEventListener("click", function () {
        activeFilter = pair[0];
        renderFilters();
        renderAll();
      });
      filterBar.appendChild(btn);
    });
  }

  function renderChart(visible) {
    clearEl(chartSvg);
    const ns = "http://www.w3.org/2000/svg";
    const width = 1000;
    const height = 180;
    const padX = 24;
    const padY = 20;

    const isTokens = chartMode === "tokens";
    btnModeUsd.className = isTokens ? "" : "active";
    btnModeTokens.className = isTokens ? "active" : "";
    legendSaved.textContent = isTokens ? "■ Cumulative Tokens Saved" : "■ Cumulative USD Saved";
    legendSpent.textContent = isTokens ? "■ Cumulative Tokens Spent" : "■ Cumulative USD Spent";

    let cumSpent = 0;
    let cumSaved = 0;
    const points = [{ spent: 0, saved: 0 }];
    visible.forEach(function (ev) {
      if (isTokens) {
        cumSpent += safeInt(ev.tokens_spent);
        cumSaved += safeInt(ev.tokens_saved);
      } else {
        cumSpent += safeNum(ev.usd_spent);
        cumSaved += safeNum(ev.usd_saved);
      }
      points.push({ spent: cumSpent, saved: cumSaved });
    });

    const floorVal = isTokens ? 100 : 0.1;
    const maxVal = Math.max(floorVal, ...points.map(function (p) { return Math.max(p.spent, p.saved); }));
    const stepX = points.length > 1 ? (width - padX * 2) / (points.length - 1) : 0;

    for (let i = 0; i <= 3; i += 1) {
      const y = padY + ((height - padY * 2) * i) / 3;
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", String(padX));
      line.setAttribute("x2", String(width - padX));
      line.setAttribute("y1", String(y));
      line.setAttribute("y2", String(y));
      line.setAttribute("stroke", "#27272A");
      line.setAttribute("stroke-width", "1");
      chartSvg.appendChild(line);
    }

    function buildPath(key) {
      return points.map(function (pt, idx) {
        const x = padX + idx * stepX;
        const ratio = pt[key] / maxVal;
        const y = height - padY - ratio * (height - padY * 2);
        return (idx === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1);
      }).join(" ");
    }

    const spentPath = document.createElementNS(ns, "path");
    spentPath.setAttribute("d", buildPath("spent"));
    spentPath.setAttribute("fill", "none");
    spentPath.setAttribute("stroke", "#EF4444");
    spentPath.setAttribute("stroke-width", "2.5");
    chartSvg.appendChild(spentPath);

    const savedPath = document.createElementNS(ns, "path");
    savedPath.setAttribute("d", buildPath("saved"));
    savedPath.setAttribute("fill", "none");
    savedPath.setAttribute("stroke", isTokens ? "#10B981" : "#F59E0B");
    savedPath.setAttribute("stroke-width", "3");
    chartSvg.appendChild(savedPath);
  }

  function renderInspector(ev) {
    if (!ev) {
      inspectorMeta.textContent = "Select any event to inspect details.";
      inspectorJson.textContent = "{}";
      return;
    }
    const tokSaved = safeInt(ev.tokens_saved);
    const tokSpent = safeInt(ev.tokens_spent);
    const turnsSaved = safeInt(ev.quota_turns_saved);
    const tokSummary = tokSaved > 0 || turnsSaved > 0
      ? "saved " + fmtInt(tokSaved) + " tok (" + fmtInt(turnsSaved) + "t)"
      : "spent " + fmtInt(tokSpent) + " tok";
    inspectorMeta.textContent =
      "#" + ev.seq + " · " + ev.action + " · " + ev.target + " · " + tokSummary + " · " + safeNum(ev.latency_ms).toFixed(3) + " ms";
    inspectorJson.textContent = JSON.stringify(ev, null, 2);
  }

  function renderAll() {
    const visible = events.slice(0, cursor);
    let spent = 0;
    let saved = 0;
    let tokensSpent = 0;
    let tokensSaved = 0;
    let quotaTurnsSaved = 0;
    let blocked = 0;
    let repaired = 0;
    let loops = 0;

    visible.forEach(function (ev) {
      spent += safeNum(ev.usd_spent);
      saved += safeNum(ev.usd_saved);
      tokensSpent += safeInt(ev.tokens_spent);
      tokensSaved += safeInt(ev.tokens_saved);
      quotaTurnsSaved += safeInt(ev.quota_turns_saved);
      if (ev.action === "blocked") blocked += 1;
      if (ev.action === "repaired") repaired += 1;
      if (ev.action === "loop_killed") loops += 1;
    });

    document.getElementById("kpi-saved").textContent = fmtUsd(saved);
    document.getElementById("kpi-spent").textContent = fmtUsd(spent);
    document.getElementById("kpi-loss-ratio").textContent = fmtPct(saved, spent);
    document.getElementById("kpi-tokens-saved").textContent = fmtInt(tokensSaved) + " tok";
    document.getElementById("kpi-quota-turns").textContent = fmtInt(quotaTurnsSaved);
    document.getElementById("kpi-tokens-spent").textContent = fmtInt(tokensSpent);
    document.getElementById("kpi-tokens-ratio").textContent = fmtPct(tokensSaved, tokensSpent);
    document.getElementById("kpi-blocked").textContent = String(blocked);
    document.getElementById("kpi-repaired").textContent = String(repaired);
    document.getElementById("kpi-loops").textContent = String(loops);
    document.getElementById("kpi-events").textContent = String(visible.length);
    cursorLabel.textContent = cursor + " / " + events.length;
    scrubber.value = String(cursor);

    renderChart(visible);

    const filtered = activeFilter === "all"
      ? visible
      : visible.filter(function (ev) { return ev.action === activeFilter; });

    clearEl(timelineEl);
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "empty";
      empty.textContent = "No events in this replay window for the selected filter.";
      timelineEl.appendChild(empty);
      renderInspector(null);
      return;
    }

    let selectedEvent = null;
    filtered.forEach(function (ev) {
      if (ev.seq === selectedSeq) selectedEvent = ev;
      const row = document.createElement("div");
      row.className = "event-row action-" + String(ev.action || "allowed");
      if (ev.seq === selectedSeq) row.className += " selected";

      const top = document.createElement("div");
      top.className = "row-top";

      const left = document.createElement("div");
      const badge = document.createElement("span");
      badge.className = "badge badge-" + String(ev.action || "allowed");
      badge.textContent = String(ev.action || "allowed").replace(/_/g, " ");
      left.appendChild(badge);
      left.appendChild(document.createTextNode(" #" + ev.seq + " · " + String(ev.target || "")));

      const right = document.createElement("div");
      const usdSavedEv = safeNum(ev.usd_saved);
      const usdSpentEv = safeNum(ev.usd_spent);
      const tokSavedEv = safeInt(ev.tokens_saved);
      const tokSpentEv = safeInt(ev.tokens_spent);
      const turnsSavedEv = safeInt(ev.quota_turns_saved);
      const parts = [];
      if (usdSavedEv > 0) {
        parts.push("saved " + fmtUsd(usdSavedEv));
      } else {
        parts.push("spent " + fmtUsd(usdSpentEv));
      }
      if (tokSavedEv > 0 || turnsSavedEv > 0) {
        const turnTag = turnsSavedEv > 0 ? " (" + fmtInt(turnsSavedEv) + (turnsSavedEv === 1 ? " turn)" : " turns)") : "";
        parts.push("+" + fmtInt(tokSavedEv) + " tok" + turnTag);
      } else if (tokSpentEv > 0) {
        parts.push(fmtInt(tokSpentEv) + " tok");
      }
      parts.push(safeNum(ev.latency_ms).toFixed(2) + " ms");
      right.textContent = parts.join(" · ");

      top.appendChild(left);
      top.appendChild(right);

      const summary = document.createElement("div");
      summary.className = "row-summary";
      summary.textContent = String(ev.summary || "");

      row.appendChild(top);
      row.appendChild(summary);
      row.addEventListener("click", function () {
        selectedSeq = ev.seq;
        renderAll();
      });
      timelineEl.appendChild(row);
    });

    renderInspector(selectedEvent || filtered[filtered.length - 1]);
  }

  function stopReplay() {
    if (timerId !== null) {
      window.clearInterval(timerId);
      timerId = null;
    }
    btnPlay.textContent = "Play";
  }

  btnPlay.addEventListener("click", function () {
    if (timerId !== null) {
      stopReplay();
      return;
    }
    if (cursor >= events.length) cursor = 0;
    btnPlay.textContent = "Pause";
    const interval = Number(speedSelect.value || 700);
    timerId = window.setInterval(function () {
      if (cursor >= events.length) {
        stopReplay();
        return;
      }
      cursor += 1;
      selectedSeq = events[cursor - 1].seq;
      renderAll();
    }, interval);
  });

  btnPrev.addEventListener("click", function () {
    stopReplay();
    cursor = Math.max(0, cursor - 1);
    selectedSeq = cursor > 0 ? events[cursor - 1].seq : null;
    renderAll();
  });

  btnNext.addEventListener("click", function () {
    stopReplay();
    cursor = Math.min(events.length, cursor + 1);
    selectedSeq = cursor > 0 ? events[cursor - 1].seq : null;
    renderAll();
  });

  scrubber.addEventListener("input", function () {
    stopReplay();
    cursor = Number(scrubber.value);
    selectedSeq = cursor > 0 ? events[cursor - 1].seq : null;
    renderAll();
  });

  btnModeUsd.addEventListener("click", function () {
    chartMode = "usd";
    renderChart(events.slice(0, cursor));
  });

  btnModeTokens.addEventListener("click", function () {
    chartMode = "tokens";
    renderChart(events.slice(0, cursor));
  });

  renderFilters();
  renderAll();
})();
</script>
</body>
</html>
"""


def render_dashboard_html(
    events: list[dict[str, Any]],
    *,
    session_id: str = "session",
    title: str = "Agent Blackbox — Session Replay",
) -> str:
    """Render a standalone offline HTML replay dashboard from event records."""
    safe_title = html.escape(title, quote=True)
    payload = {
        "session_id": _sanitize_for_json(session_id),
        "exported_at": datetime.now(UTC).isoformat(),
        "events": _sanitize_for_json(events),
    }
    raw_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    safe_json = _escape_script_json(raw_json)
    return (
        _DASHBOARD_TEMPLATE.replace("__PAGE_TITLE__", safe_title)
        .replace("__HEADER_TITLE__", safe_title)
        .replace("__PAYLOAD_JSON__", safe_json)
    )


class SessionRecorder:
    """Thread-safe JSONL event recorder with savings totals and HTML export."""

    def __init__(
        self,
        *,
        log_path: str | Path | None = "blackbox.jsonl",
        session_id: str | None = None,
        max_events_in_memory: int = 10_000,
        extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (),
    ) -> None:
        if isinstance(max_events_in_memory, bool) or max_events_in_memory < 1:
            raise ValueError("max_events_in_memory must be an integer >= 1")
        self.log_path: Path | None = Path(log_path) if log_path is not None else None
        self.session_id: str = session_id or uuid.uuid4().hex[:12]
        self.max_events_in_memory: int = int(max_events_in_memory)
        self.extra_secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(extra_secret_patterns)

        self._lock = threading.Lock()
        self._seq: int = 0
        self._events: list[dict[str, Any]] = []
        self._usd_spent: float = 0.0
        self._usd_saved: float = 0.0
        self._tokens_spent: int = 0
        self._tokens_saved: int = 0
        self._quota_turns_saved: int = 0
        self._allowed_count: int = 0
        self._blocked_count: int = 0
        self._repaired_count: int = 0
        self._loops_killed: int = 0
        self._budget_exceeded_count: int = 0
        self._failed_count: int = 0

    def record(
        self,
        *,
        kind: str,
        action: str,
        target: str,
        usd_spent: float = 0.0,
        usd_saved: float = 0.0,
        tokens_spent: int = 0,
        tokens_saved: int = 0,
        quota_turns_saved: int = 0,
        latency_ms: float = 0.0,
        reasons: tuple[str, ...] | list[str] = (),
        summary: str = "",
        payload_preview: Any = None,
    ) -> dict[str, Any]:
        """Append a redacted event atomically to memory and optional JSONL log."""
        clean_spent = _safe_usd(usd_spent)
        clean_saved = _safe_usd(usd_saved)
        clean_tokens_spent = _safe_nonneg_int(tokens_spent)
        clean_tokens_saved = _safe_nonneg_int(tokens_saved)
        clean_quota_turns_saved = _safe_nonneg_int(quota_turns_saved)
        clean_latency = round(max(0.0, float(latency_ms)) if math.isfinite(latency_ms) else 0.0, 3)
        clean_target = redact_value(
            target,
            extra_secret_patterns=self.extra_secret_patterns,
            max_str_len=0,
        )
        clean_reasons = [
            str(redact_value(r, extra_secret_patterns=self.extra_secret_patterns, max_str_len=0))
            for r in reasons
        ]
        clean_summary = redact_value(
            summary,
            extra_secret_patterns=self.extra_secret_patterns,
            max_str_len=0,
        )
        clean_payload = _sanitize_for_json(
            redact_value(
                payload_preview,
                extra_secret_patterns=self.extra_secret_patterns,
                max_str_len=0,
            )
        )

        with self._lock:
            next_seq = self._seq + 1
            event: dict[str, Any] = {
                "seq": next_seq,
                "session_id": self.session_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "kind": kind,
                "action": action,
                "target": clean_target,
                "usd_spent": clean_spent,
                "usd_saved": clean_saved,
                "tokens_spent": clean_tokens_spent,
                "tokens_saved": clean_tokens_saved,
                "quota_turns_saved": clean_quota_turns_saved,
                "latency_ms": clean_latency,
                "reasons": clean_reasons,
                "summary": clean_summary,
                "payload_preview": clean_payload,
            }

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
                with self.log_path.open("a", encoding="utf-8", errors="replace", newline="\n") as handle:
                    handle.write(line)

            self._seq = next_seq
            self._usd_spent += clean_spent
            self._usd_saved += clean_saved
            self._tokens_spent += clean_tokens_spent
            self._tokens_saved += clean_tokens_saved
            self._quota_turns_saved += clean_quota_turns_saved
            if action == "allowed":
                self._allowed_count += 1
            elif action == "blocked":
                self._blocked_count += 1
            elif action == "repaired":
                self._repaired_count += 1
            elif action == "loop_killed":
                self._loops_killed += 1
            elif action == "budget_exceeded":
                self._budget_exceeded_count += 1
            elif action == "failed":
                self._failed_count += 1

            self._events.append(event)
            if len(self._events) > self.max_events_in_memory:
                del self._events[: len(self._events) - self.max_events_in_memory]

            return dict(event)

    def events(self) -> list[dict[str, Any]]:
        """Return a shallow snapshot list of in-memory events."""
        with self._lock:
            return [dict(ev) for ev in self._events]

    def summary(self) -> dict[str, int | float | str]:
        """Return cumulative session financial and protection counters."""
        with self._lock:
            spent = round(self._usd_spent, 6)
            saved = round(self._usd_saved, 6)
            denom = spent + saved
            ratio = round(saved / denom, 4) if denom > 0 else 0.0
            tok_spent = self._tokens_spent
            tok_saved = self._tokens_saved
            tok_denom = tok_spent + tok_saved
            tok_ratio = round(tok_saved / tok_denom, 4) if tok_denom > 0 else 0.0
            return {
                "session_id": self.session_id,
                "total_events": self._seq,
                "allowed_count": self._allowed_count,
                "blocked_count": self._blocked_count,
                "repaired_count": self._repaired_count,
                "loops_killed": self._loops_killed,
                "budget_exceeded_count": self._budget_exceeded_count,
                "failed_count": self._failed_count,
                "usd_spent": spent,
                "usd_saved": saved,
                "avoided_loss_ratio": ratio,
                "tokens_spent": tok_spent,
                "tokens_saved": tok_saved,
                "quota_turns_saved": self._quota_turns_saved,
                "avoided_tokens_ratio": tok_ratio,
            }

    def export_dashboard(
        self,
        output_path: str | Path = "dashboard.html",
        *,
        title: str = "Agent Blackbox — Session Replay",
    ) -> Path:
        """Write a self-contained offline HTML replay dashboard atomically."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snapshot = [dict(ev) for ev in self._events]
            sid = self.session_id
        html_doc = render_dashboard_html(snapshot, session_id=sid, title=title)
        tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp_path.write_text(html_doc, encoding="utf-8", newline="\n")
            os.replace(tmp_path, dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return dest
