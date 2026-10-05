"""Aggregate a batch of mini-SWE-agent runs: outcomes, regime shares, and LLM stats.

uv run python -m regal.analysis.batch --prefix coder2
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from regal.analysis.timeline import load, regime_totals
from regal.events import Phase

COLUMNS = ["GPU_INFER", "CPU_TOOL", "IO_TOOL", "ORCHESTRATION"]


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "    -"


def report(traces: Path, prefix: str, llm_events: Path) -> str:
    runs = sorted(d for d in traces.glob(f"{prefix}*") if (d / "result.json").exists())
    if not runs:
        return f"no runs matching {traces}/{prefix}*"
    head = f"{'session':14} {'solved':6} {'exit':16} {'calls':>5} {'wall_s':>7} " + " ".join(
        f"{c[:9]:>9}" for c in COLUMNS
    )
    rows = [head]
    pooled: Counter[str] = Counter()
    pooled_wall = 0.0
    labels: Counter[str] = Counter()
    completion, ttft, cache_frac, tool_ms, harness_ms = [], [], [], [], []
    for run in runs:
        res = json.loads((run / "result.json").read_text())
        events = load([llm_events, run / "tool_events.jsonl"], res["session"])
        totals, wall = regime_totals(events)
        pooled.update(totals)
        pooled_wall += wall
        rows.append(
            f"{res['session']:14} {str(res['solved']):6} {str(res['exit_status'])[:16]:16} "
            f"{res['llm_calls']:>5} {wall / 1000:7.1f} "
            + " ".join(f"{_pct(totals.get(c, 0.0), wall):>9}" for c in COLUMNS)
        )
        for ev in events:
            if ev.kind == "tool":
                labels[str(ev.observed.regime) if ev.observed else "none"] += 1
                tool_ms.append(ev.duration_ms() or 0.0)
                if ev.observed and ev.observed.harness_cpu_s is not None:
                    harness_ms.append(1000 * ev.observed.harness_cpu_s)
            elif ev.llm and ev.llm.completion_tokens is not None:
                completion.append(ev.llm.completion_tokens)
                if ev.llm.prompt_tokens:
                    cache_frac.append((ev.llm.cached_tokens or 0) / ev.llm.prompt_tokens)
                fb, recv = ev.stamps.get(Phase.FIRST_BYTE), ev.stamps[Phase.RECV]
                if fb and ev.llm.stream:
                    ttft.append((fb.mono_ns - recv.mono_ns) / 1e6)
    solved = sum(json.loads((r / "result.json").read_text())["solved"] is True for r in runs)
    rows += [
        "",
        f"solved {solved}/{len(runs)}; pooled wall {pooled_wall / 1000:.1f} s: "
        + ", ".join(f"{c} {_pct(pooled.get(c, 0.0), pooled_wall).strip()}" for c in COLUMNS),
        f"tool steps: {sum(labels.values())}, observed labels {dict(labels)}, "
        f"median {statistics.median(tool_ms):.0f} ms"
        if tool_ms
        else "tool steps: 0",
    ]
    if harness_ms:
        rows.append(
            f"harness CPU per tool call (MCP server + podman exec): median "
            f"{statistics.median(harness_ms):.0f} ms, total {sum(harness_ms) / 1000:.1f} s"
        )
    if completion:
        rows.append(
            f"llm calls: {len(completion)}, completion tokens median "
            f"{statistics.median(completion):.0f} (max {max(completion)}), prompt cached median "
            f"{100 * statistics.median(cache_frac):.0f}%"
            + (f", TTFT median {statistics.median(ttft):.0f} ms" if ttft else "")
        )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", required=True, help="session prefix, e.g. coder2")
    ap.add_argument("--traces", type=Path, default=Path("traces"))
    ap.add_argument("--llm-events", type=Path, default=Path("traces/llm_events.jsonl"))
    args = ap.parse_args()
    print(report(args.traces, args.prefix, args.llm_events))


if __name__ == "__main__":
    main()
