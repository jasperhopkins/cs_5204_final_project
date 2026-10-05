"""Replay recorded sessions to score the dispatch-time predictors (approaches A, C, E).

    uv run python -m regal.analysis.predict_eval --prefix coder3 [--prefix real ...]

Sessions are replayed in the order they ran, as the online system would see them:
each step is first predicted from history only, then learned from. Profiles and the
sequence model carry over from session to session (like the shared profile log).

Truth is approach B's observed label (A's label for LLM steps), not eBPF ground
truth, so this measures how well the *prediction* anticipates what detection later
reports. Old traces have no ``profile_key``; tool keys are then rebuilt from the
commands in ``trajectory.json``, which are in the same order as the tool events.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from regal.analysis.timeline import load, regime_of
from regal.classify.profile import Profiles, context_key, llm_key, profile_key, refine
from regal.classify.rules import predict_tool
from regal.classify.sequence import NextStepModel
from regal.collector import is_tool_token
from regal.events import Phase, Regime, StepEvent

TOOL_REGIMES = (Regime.CPU_TOOL, Regime.IO_TOOL)


def macro_f1(pairs: Sequence[tuple[Regime, Regime]], labels=TOOL_REGIMES) -> float:
    """Macro-F1 over ``labels``; a predicted UNKNOWN counts as a miss for its true class."""
    f1s = []
    for lab in labels:
        tp = sum(p == lab and t == lab for p, t in pairs)
        fp = sum(p == lab and t != lab for p, t in pairs)
        fn = sum(p != lab and t == lab for p, t in pairs)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    return sum(f1s) / len(f1s)


def _trajectory_commands(run: Path) -> list[str]:
    path = run / "trajectory.json"
    if not path.exists():
        return []
    cmds = []
    for msg in json.loads(path.read_text()).get("messages", []):
        for action in (msg.get("extra") or {}).get("actions") or []:
            if isinstance(action, dict) and "command" in action:
                cmds.append(action["command"])
    return cmds


def load_session(run: Path, llm_events: Path) -> list[StepEvent]:
    session = run.name
    if (run / "result.json").exists():
        session = json.loads((run / "result.json").read_text()).get("session", session)
    paths = [p for p in (llm_events, run / "tool_events.jsonl") if p.exists()]
    events = load(paths, session)
    tools = sorted((e for e in events if e.kind == "tool"), key=lambda e: e.step_idx)
    cmds = _trajectory_commands(run)
    for i, ev in enumerate(tools):
        if ev.profile_key is None and i < len(cmds):
            ev.profile_key = profile_key(ev.name, {"command": cmds[i]})
    for ev in events:
        if ev.profile_key is None:
            ev.profile_key = llm_key(ev.llm.model) if ev.kind == "llm" else (ev.name or "?")
    return events


def _ape(est: float | None, actual: float | None) -> float | None:
    if est is None or not actual:
        return None
    return abs(est - actual) / actual


def _dur_line(name: str, apes: list[float]) -> str:
    if not apes:
        return f"  {name:34} n=0"
    within2 = sum(a <= 1.0 for a in apes) / len(apes)  # est within [0, 2x] of actual
    return (
        f"  {name:34} n={len(apes):<4} median APE {100 * statistics.median(apes):5.0f}%  "
        f"MAPE {100 * statistics.mean(apes):6.0f}%  within 2x {100 * within2:4.0f}%"
    )


def evaluate(runs: list[tuple[str, list[StepEvent]]], orders=(1, 2, 4)) -> str:
    profiles = Profiles()
    models = {k: NextStepModel(order=k) for k in orders}
    c_pairs: list[tuple[Regime, Regime]] = []
    c_keys: list[str] = []
    a_pairs: list[tuple[Regime, Regime]] = []
    majority_pairs: list[tuple[Regime, Regime]] = []
    seen_regimes: Counter[Regime] = Counter()
    tool_ape, base_ape, llm_ape, llm_base_ape, llm_ctx_ape = [], [], [], [], []
    tool_durs, llm_durs = [], []
    e_hits: dict[str, list[bool]] = {f"E order {k}": [] for k in orders}
    e_hits["persistence (same as last tool)"] = []
    e_hits["global majority"] = []
    token_hits = {k: [] for k in orders}

    for _, events in runs:
        hist: list[str] = []
        pending: dict[str, Regime] = {}  # next-tool predictions made at the last tool step
        pending_tok: dict[int, str | None] = {}
        last_tool_regime: Regime | None = None
        for ev in events:
            token, truth, dur = ev.profile_key, regime_of(ev), ev.duration_ms()
            if ev.kind == "tool":
                rule = predict_tool(ev.name or "", {})
                pred = refine(rule, profiles.predict(token, ev.name))
                a_pairs.append((rule.regime, truth))
                c_pairs.append((pred.regime, truth))
                c_keys.append(token)
                maj = seen_regimes.most_common(1)[0][0] if seen_regimes else Regime.UNKNOWN
                majority_pairs.append((maj, truth))
                if (a := _ape(pred.est_duration_ms, dur)) is not None:
                    tool_ape.append(a)
                    base_ape.append(_ape(statistics.mean(tool_durs), dur))
                for name, regime in pending.items():
                    e_hits[name].append(regime == truth)
                for k, tok in pending_tok.items():
                    token_hits[k].append(tok == token)
            elif ev.kind == "llm":
                est = profiles.predict(token, "llm")
                if est is not None and (a := _ape(est.est_duration_ms, dur)) is not None:
                    llm_ape.append(a)
                    llm_base_ape.append(_ape(statistics.mean(llm_durs), dur))
                    # Context-keyed variant: LLM time after a given tool (e.g. a reply
                    # after `cat` rewrites a file; after a test run it is short).
                    ctx = profiles.predict(context_key(token, hist[-1] if hist else None), "llm")
                    llm_ctx_ape.append(_ape((ctx or est).est_duration_ms, dur))

            # learn
            cpu = ev.observed.cpu_ratio if ev.observed else None
            profiles.update(token, ev.name, truth, dur or 0.0, cpu)
            if ev.kind == "llm":
                profiles.update(
                    context_key(token, hist[-1] if hist else None), None, truth, dur or 0.0
                )
            for m in models.values():
                m.update(hist, token)
            hist.append(token)
            if ev.kind == "llm":
                llm_durs.append(dur or 0.0)
                continue
            tool_durs.append(dur or 0.0)
            if truth in TOOL_REGIMES:
                seen_regimes[truth] += 1
                last_tool_regime = truth

            # predict the next tool step, a whole LLM call ahead
            pending, pending_tok = {}, {}
            for k, m in models.items():
                found = m.predict_next_matching(hist, is_tool_token)
                tok = found[0] if found else None
                p = profiles.predict(tok) if tok else None
                pending[f"E order {k}"] = p.regime if p else Regime.UNKNOWN
                pending_tok[k] = tok
            pending["persistence (same as last tool)"] = last_tool_regime or Regime.UNKNOWN
            pending["global majority"] = seen_regimes.most_common(1)[0][0]

    n = len(c_pairs)
    rows = [
        f"replayed {len(runs)} sessions: {n} tool steps, "
        f"{sum(len(e) for _, e in runs) - n} LLM steps; "
        f"truth labels {dict(Counter(str(t) for _, t in c_pairs))}",
        "",
        "Regime of the tool step, predicted at dispatch:",
        f"  {'predictor':34} {'coverage':>9} {'acc(covered)':>13} {'acc(all)':>9} {'macro-F1':>9}",
    ]
    for name, pairs in (
        ("A (rules, no tool table)", a_pairs),
        ("A+C (per-tool profile)", c_pairs),
        ("majority-so-far baseline", majority_pairs),
    ):
        cov = [(p, t) for p, t in pairs if p != Regime.UNKNOWN]
        rows.append(
            f"  {name:34} {len(cov) / n if n else 0:9.0%} "
            f"{(sum(p == t for p, t in cov) / len(cov)) if cov else 0:13.0%} "
            f"{(sum(p == t for p, t in pairs) / n) if n else 0:9.0%} {macro_f1(pairs):9.2f}"
        )
    wrong = Counter(
        (key, str(p), str(t))
        for key, (p, t) in zip(c_keys, c_pairs, strict=True)
        if p not in (Regime.UNKNOWN, t)
    )
    if wrong:
        rows.append(
            "  A+C misses (key, predicted, observed): "
            + ", ".join(f"{k} {p}->{t} x{c}" for (k, p, t), c in wrong.most_common(6))
        )
    rows += [
        "",
        "Duration estimate at dispatch (APE = |est - actual| / actual):",
        _dur_line("tool, C (EWMA per key)", tool_ape),
        _dur_line("tool, baseline (mean of all tools)", base_ape),
        _dur_line("llm, C (EWMA per model)", llm_ape),
        _dur_line("llm, C (EWMA per model + prev tool)", llm_ctx_ape),
        _dur_line("llm, baseline (mean of all calls)", llm_base_ape),
        "",
        "Next tool step's regime, predicted when the previous tool step returns:",
    ]
    for name, hits in e_hits.items():
        rows.append(
            f"  {name:34} n={len(hits):<4} accuracy {sum(hits) / len(hits) if hits else 0:5.0%}"
        )
    for k, hits in token_hits.items():
        rows.append(
            f"  {f'E order {k}: exact next tool key':34} n={len(hits):<4} "
            f"accuracy {sum(hits) / len(hits) if hits else 0:5.0%}"
        )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", action="append", required=True, help="session prefix (repeat)")
    ap.add_argument("--traces", type=Path, default=Path("traces"))
    ap.add_argument("--llm-events", type=Path, default=Path("traces/llm_events.jsonl"))
    args = ap.parse_args()
    dirs = {d for p in args.prefix for d in args.traces.glob(f"{p}*")}
    dirs = sorted(d for d in dirs if (d / "tool_events.jsonl").exists())
    runs = [(d.name, load_session(d, args.llm_events)) for d in dirs]
    runs = [(n, evs) for n, evs in runs if evs]
    runs.sort(key=lambda r: r[1][0].stamps[Phase.RECV].wall_ns)
    print(evaluate(runs))


if __name__ == "__main__":
    main()
