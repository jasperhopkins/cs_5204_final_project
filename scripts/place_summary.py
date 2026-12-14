"""Aggregate placement-benchmark runs over seeds: mean (min-max) per regime and policy.

    uv run python scripts/place_summary.py traces/sweep

Each run directory holds the ``summary.json`` written by ``place_bench.py``. Runs are
grouped by directory name without its ``-s<seed>`` suffix (e.g. ``cpu06-s1`` -> ``cpu06``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = [  # key, header, format
    ("sess_p50", "sess P50", "{:.1f}"),
    ("sess_p90", "sess P90", "{:.1f}"),
    ("build_p90", "build P90", "{:.1f}"),
    ("chat_p90", "chat P90", "{:.1f}"),
    ("scan_p90", "scan P90", "{:.1f}"),
    ("stage_s", "staging s", "{:.1f}"),
    ("queue_p90", "queue P90", "{:.1f}"),
    ("throughput_per_min", "thru/min", "{:.1f}"),
    ("llm_p50", "LLM P50", "{:.2f}"),
    ("llm_p90", "LLM P90", "{:.2f}"),
    ("burst_p90", "burst P90", "{:.2f}"),
    ("gpu_busy", "GPU busy", "{:.0%}"),
    ("stretch_max", "stretch", "{:.2f}"),
]
POLICY_ORDER = [
    "round_robin",
    "least_load",
    "central_fifo",
    "regal_noadmit",
    "regal_nod1",
    "regal_sesscap",
    "regal_nodata",
    "regal",
    "regal_calls",
]


def cell(values: list[float], fmt: str) -> str:
    if not values:
        return "-"
    mean = fmt.format(statistics.mean(values))
    if len(values) == 1:
        return mean
    return f"{mean} ({fmt.format(min(values))}-{fmt.format(max(values))})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--markdown", action="store_true", help="Markdown tables")
    args = ap.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(args.root.glob("*/summary.json")):
        regime = re.sub(r"-s\d+$", "", path.parent.name)
        groups[regime].append(json.loads(path.read_text()))
    for regime, runs in groups.items():
        a = runs[0]["args"]
        seeds = sorted(r["args"]["seed"] for r in runs)
        print(f"\n## {regime}: rate {a['rate']}/s, mix {a['mix']}, token scale "
              f"{a['token_scale']}, {a['max_num_seqs']} decode slots, burst {a['burst_s']} s; "
              f"seeds {seeds}\n")  # fmt: skip
        by_policy: dict[str, list[dict]] = defaultdict(list)
        for run in runs:
            for p in run["policies"]:
                by_policy[p["policy"]].append(p)
        failed = {pol: sum(p["n"] - p["ok"] for p in ps) for pol, ps in by_policy.items()}
        headers = ["policy", *(h for _, h, _ in METRICS)]
        rows = []
        for pol in [p for p in POLICY_ORDER if p in by_policy]:
            ps = by_policy[pol]
            rows.append([pol, *(cell(_values(ps, k), f) for k, _, f in METRICS)])
        if args.markdown:
            print("| " + " | ".join(headers) + " |")
            print("|" + "---|" * len(headers))
            for row in rows:
                print("| " + " | ".join(row) + " |")
        else:
            widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=True)]
            for row in [headers, *rows]:
                print("  ".join(str(x).rjust(w) for x, w in zip(row, widths, strict=True)))
        print(f"\nfailed sessions: {failed}")
        builds, peaks = [], []
        for pol in [p for p in POLICY_ORDER if p in by_policy]:
            ps = by_policy[pol]
            placed = _sum([p["placed"]["build"] for p in ps])
            builds.append(f"{pol} " + " ".join(f"{n}:{c}" for n, c in sorted(placed.items())))
            peak = {
                n: statistics.mean(p["node_busy_max"].get(n, 0.0) for p in ps)
                for n in ("gpu0", "gpu1")
            }
            peaks.append(f"{pol} " + " ".join(f"{n}:{v:.1f}" for n, v in peak.items()))
        print("build placements (summed over seeds): " + "; ".join(builds))
        print("peak busy cores on GPU nodes (mean over seeds): " + "; ".join(peaks))


def _values(ps: list[dict], key: str) -> list[float]:
    """The metric over seeds, skipping NaN (no such sessions) and older runs without it."""
    return [v for p in ps if (v := p.get(key)) is not None and v == v]


def _sum(dicts: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            out[k] += v
    return out


if __name__ == "__main__":
    main()
