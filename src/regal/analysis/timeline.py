r"""Merge LLM and tool StepEvents for one session into a timeline and regime breakdown.

    uv run python -m regal.analysis.timeline --session S \
        traces/llm_events.jsonl traces/S/tool_events.jsonl

Both proxies run on the same node here, so events are ordered by their monotonic
RECV stamps. Across nodes, use wall_ns instead.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from . import regal_stats
from regal.events import Phase, Regime, StepEvent


def load(paths: list[Path], session: str | None = None) -> list[StepEvent]:
    events = []
    for path in paths:
        for line in path.read_text().splitlines():
            ev = StepEvent.from_dict(json.loads(line))
            if session is None or ev.session_id == session:
                events.append(ev)
    return sorted(events, key=lambda e: e.stamps[Phase.RECV].mono_ns)


def regime_of(ev: StepEvent) -> Regime:
    if ev.observed is not None and ev.observed.regime != Regime.UNKNOWN:
        return ev.observed.regime
    return ev.predicted.regime if ev.predicted else Regime.UNKNOWN


def _gaps(events: list[StepEvent]) -> list[float | None]:
    """Gap before each step, recomputed across both event streams (each proxy only
    knows about its own previous step)."""
    gaps: list[float | None] = []
    prev_ret = None
    for ev in events:
        recv, ret = ev.stamps[Phase.RECV], ev.stamps.get(Phase.RETURN)
        gaps.append((recv.mono_ns - prev_ret.mono_ns) / 1e6 if prev_ret else None)
        if ret is not None:
            prev_ret = ret
    return gaps


def regime_totals(events: list[StepEvent]) -> tuple[dict[str, float], float]:
    """Milliseconds per regime (plus ORCHESTRATION gaps), and end-to-end wall ms."""
    totals: dict[str, float] = defaultdict(float)
    for ev, gap in zip(events, _gaps(events), strict=True):
        totals[regime_of(ev)] += ev.duration_ms() or 0.0
        if gap is not None and gap > 0:
            totals["ORCHESTRATION"] += gap
    if not events:
        return totals, 0.0
    first = events[0].stamps[Phase.RECV].mono_ns
    last = max(e.stamps.get(Phase.RETURN, e.stamps[Phase.RECV]).mono_ns for e in events)
    return totals, (last - first) / 1e6


def summarize(events: list[StepEvent]) -> str:
    if not events:
        return "no events"
    rows = [
        f"{'#':>3} {'kind':4} {'name':22} {'ms':>8} {'gap_ms':>7} {'pred':9} {'obs':9} {'cpu':>5}"
    ]

    num_cpu_tool = 0
    num_io_tool = 0
    num_gpu_tool = 0

    for i, (ev, gap) in enumerate(zip(events, _gaps(events), strict=True)):
        dur = ev.duration_ms() or 0.0
        obs = ev.observed
        name = ev.name if ev.kind == "tool" else f"llm {ev.llm.completion_tokens or '?'} tok"
        if ev.kind == "tool" and ev.tool and ev.tool.is_error:
            name += " (err)"
        rows.append(
            f"{i:>3} {ev.kind:4} {name[:22]:22} {dur:8.1f} "
            f"{'' if gap is None else f'{gap:7.1f}':>7} "
            f"{(ev.predicted.regime if ev.predicted else '-'):9} "
            f"{(obs.regime if obs else '-'):9} "
            f"{'' if not obs or obs.cpu_ratio is None else f'{obs.cpu_ratio:5.2f}':>5}"
        )

        # Collect data on observed types
        if ev.predicted.regime == "GPU_INFER":
            num_gpu_tool += 1 
        if obs is not None and obs.regime == "CPU_TOOL":
            num_cpu_tool += 1
        elif obs is not None and obs.regime == "IO_TOOL":
            num_io_tool += 1

    # Generate Statistics
    print(f"GPU: {num_gpu_tool}, CPU: {num_cpu_tool}, IO: {num_io_tool}")
    regal_stats.generate_type_occurance_graph(num_gpu_tool, num_cpu_tool, num_io_tool)


    totals, wall = regime_totals(events)
    rows.append("")
    rows.append(f"end-to-end {wall / 1000:.1f} s over {len(events)} steps")
    for key, ms in sorted(totals.items(), key=lambda kv: -kv[1]):
        rows.append(f"  {key:14} {ms / 1000:7.2f} s  {100 * ms / wall:5.1f}%")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--session")
    args = ap.parse_args()
    print(summarize(load(args.paths, args.session)))


if __name__ == "__main__":
    main()
