r"""Mock deployment: the full Phase 1 stack on one node, driven by a scripted LLM.

    uv run python scripts/mock_deploy.py [--sequential 3] [--parallel 2]

Starts, as separate processes, exactly what a real deployment runs, except that vLLM
is replaced by ``regal-mock-llm`` (no GPU needed):

    mini-SWE-agent ──► regal-llm-proxy ──► regal-mock-llm (scripted replies)
          │                 │ --profile, --bus
          └──► regal-mcp-proxy ──► bash_server ──podman exec──► task container
                    │ --profile, --bus, --node-agent               (--network=none)
                    ▼
               regal-collector (approach E) ──► merged.jsonl
               regal-node-agent (in-flight tool calls, node headroom)

With ``--tool-node``, every sandbox and its MCP proxy run behind ``regal-tool-node``
instead, reached over MCP Streamable HTTP, as they would be on a remote tool node. The
same checks apply, plus checks on the client-side call log and the network handoff.

With ``--scheduler`` (implies ``--tool-node``), each session is first admitted by
``regal-scheduler``, and LLM calls go proxy -> ``regal-router`` -> mock with the
session's assigned worker in ``x-regal-pin``. Extra checks: every session is admitted
and released, the router honoured every pin, and the scheduler learned the task's demand.

Sessions run first one after another (profiles warm up), then concurrently (session
isolation, per-container attribution under contention). Every scripted reply carries
the ground-truth regime of its command, so the driver checks each component's output
and exits non-zero if any check fails. Everything lands in ``traces/mock-<time>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import httpx

from regal.analysis.timeline import regime_totals
from regal.classify.profile import MIN_N, command_key
from regal.events import IoClass, Phase, Regime, StepEvent

ROOT = Path(__file__).resolve().parent.parent
ORDER = [Phase.RECV, Phase.FORWARD, Phase.FIRST_BYTE, Phase.LAST_BYTE, Phase.RETURN]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def podman_containers() -> set[str]:
    out = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True, check=True)
    return set(out.stdout.split())


class Service:
    def __init__(self, name: str, argv: list[str], log_dir: Path) -> None:
        self.name = name
        self.log = (log_dir / f"{name}.log").open("w")
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT)

    def stop(self) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()
        return self.proc.returncode


def wait_until(pred, what: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if pred():
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise SystemExit(f"timed out waiting for {what}")


class NodeWatch:
    """Polls the node agent while sessions run and keeps the peak in-flight calls."""

    def __init__(self, url: str, interval_s: float = 0.1) -> None:
        self.url = url
        self.peak: Counter[str] = Counter()
        self.peak_total = 0
        self.polls = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(interval_s,), daemon=True)
        self._thread.start()

    def _run(self, interval_s: float) -> None:
        while not self._stop.wait(interval_s):
            try:
                inflight = httpx.get(self.url, timeout=2).json()["tools"]["inflight"]
            except (httpx.HTTPError, KeyError, ValueError):
                continue
            self.polls += 1
            counts = {r: v["count"] for r, v in inflight.items()}
            self.peak_total = max(self.peak_total, sum(counts.values()))
            for r, n in counts.items():
                self.peak[r] = max(self.peak[r], n)

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join()
        return httpx.get(self.url, timeout=2).json()


def load_events(path: Path) -> list[StepEvent]:
    if not path.exists():
        return []
    return [StepEvent.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def add(self, ok: bool, name: str, detail: str = "") -> None:
        self.rows.append((bool(ok), name, detail))

    @property
    def ok(self) -> bool:
        return all(ok for ok, _, _ in self.rows)

    def render(self) -> str:
        return "\n".join(
            f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else "")
            for ok, name, detail in self.rows
        )


def ms(a, b) -> float:
    return (b.mono_ns - a.mono_ns) / 1e6


def validate(out: Path, script: dict, seq: list[str], par: list[str], lines: list[str]) -> Checks:
    c = Checks()
    replies = script["replies"]
    expect = [Regime(r["expect"]) for r in replies]
    expect_io = [IoClass(r["expect_io"]) for r in replies]
    keys = [f"bash:{command_key(r['command'])}" for r in replies]
    sessions = seq + par
    llm_all = load_events(out / "llm_events.jsonl")
    tools = {
        s: sorted(load_events(out / s / "tool_events.jsonl"), key=lambda e: e.step_idx)
        for s in sessions
    }
    llms = {
        s: sorted((e for e in llm_all if e.session_id == s), key=lambda e: e.step_idx)
        for s in sessions
    }

    # 1. Agent outcomes
    missing = {"exit_status": "no result.json", "solved": None}
    results = {
        s: json.loads(p.read_text()) if (p := out / s / "result.json").exists() else missing
        for s in sessions
    }
    bad = {
        s: (r["exit_status"], r["solved"])
        for s, r in results.items()
        if not (r["solved"] is True and r["exit_status"] == "Submitted")
    }
    c.add(
        not bad,
        "every session submitted and passed check.sh",
        str(bad) if bad else f"{len(sessions)}/{len(sessions)}",
    )

    # 2. Step accounting: one LLM and one tool event per scripted reply, numbered 0..n-1
    n = len(replies)
    counts = {s: (len(llms[s]), len(tools[s])) for s in sessions}
    c.add(
        all(v == (n, n) for v in counts.values()),
        "one LLM + one tool event per step",
        f"expected ({n}, {n}) per session, got {set(counts.values())}",
    )
    contiguous = all(
        [e.step_idx for e in evs] == list(range(len(evs)))
        for d in (llms, tools)
        for evs in d.values()
    )
    c.add(contiguous, "step indices contiguous per session and proxy")

    # 3. Relay correctness: the commands the MCP proxy saw are the scripted ones, in order
    seen_keys = {s: [e.profile_key for e in tools[s]] for s in sessions}
    c.add(all(v == keys for v in seen_keys.values()), "tool calls match the script in order")

    # 4. Timestamps
    every = [e for s in sessions for e in llms[s] + tools[s]]
    unordered = [
        e
        for e in every
        if [e.stamps[p].mono_ns for p in ORDER] != sorted(e.stamps[p].mono_ns for p in ORDER)
    ]
    c.add(
        not unordered,
        "stamps ordered RECV<=FORWARD<=FIRST_BYTE<=LAST_BYTE<=RETURN",
        f"{len(every) - len(unordered)}/{len(every)} events",
    )

    # 5. Approach B (observed) vs ground truth
    confusion: Counter[tuple[str, str]] = Counter()
    mismatches = []
    for s in sessions:
        for e, want in zip(tools[s], expect, strict=False):
            got = e.observed.regime if e.observed else Regime.UNKNOWN
            confusion[(str(want), str(got))] += 1
            if got != want:
                mismatches.append(
                    f"{s}#{e.step_idx} {e.profile_key} want {want} got {got} "
                    f"cpu={e.observed.cpu_ratio if e.observed else None}"
                )
    total = sum(confusion.values())
    correct = sum(v for (w, g), v in confusion.items() if w == g)
    c.add(
        correct == total,
        "approach B labels match ground truth",
        f"{correct}/{total}" + (f"; {mismatches[:4]}" if mismatches else ""),
    )

    # 5b. Bandwidth class (approach B) vs ground truth: bulk transfers vs trivial I/O
    io_miss = [
        f"{s}#{e.step_idx} {e.profile_key} want {want} got "
        f"{e.observed.io_class if e.observed else None} disk={e.observed.disk_bytes}"
        for s in sessions
        for e, want in zip(tools[s], expect_io, strict=False)
        if (e.observed.io_class if e.observed else None) != want
    ]
    n_io = sum(len(tools[s]) for s in sessions)
    c.add(
        not io_miss,
        "bandwidth class (light/disk/net) matches ground truth",
        f"{n_io - len(io_miss)}/{n_io}" + (f"; {io_miss[:4]}" if io_miss else ""),
    )

    # 6. Approach A on LLM steps + LLM accounting
    llm_ok = all(
        e.predicted.regime == Regime.GPU_INFER
        and e.llm.status_code == 200
        and e.llm.prompt_tokens
        and e.llm.completion_tokens
        and e.llm.finish_reason == "stop"
        for e in every
        if e.kind == "llm"
    )
    c.add(llm_ok, "LLM steps: GPU_INFER, 200, tokens and finish_reason recorded")
    warm = [e for s in sessions for e in llms[s][1:]]
    cache_frac = [e.llm.cached_tokens / e.llm.prompt_tokens for e in warm]
    c.add(
        all(f > 0 for f in cache_frac),
        "prefix-cache hits reported after the first call",
        f"median cached {100 * statistics.median(cache_frac):.0f}% of prompt",
    )

    # 7. Approach C predictions at dispatch. A key needs MIN_N observations, and some
    # commands occur once per episode, so profiles are warm from session MIN_N on.
    later = sessions[1:]
    warmed = sessions[MIN_N:]
    preds = [(e.predicted, want) for s in warmed for e, want in zip(tools[s], expect, strict=False)]
    covered = [(p, w) for p, w in preds if p.regime != Regime.UNKNOWN]
    acc = sum(p.regime == w for p, w in covered) / max(1, len(covered))
    c.add(
        len(covered) == len(preds) and acc >= 0.95,
        f"approach C predicts every tool step once warmed (sessions {MIN_N}+)",
        f"coverage {len(covered)}/{len(preds)}, accuracy {acc:.2f}",
    )
    io_preds = [
        (e.predicted.io_class, want)
        for s in warmed
        for e, want in zip(tools[s], expect_io, strict=False)
    ]
    io_cov = [(p, w) for p, w in io_preds if p is not None]
    io_acc = sum(p == w for p, w in io_cov) / max(1, len(io_cov))
    c.add(
        len(io_cov) == len(io_preds) and io_acc >= 0.95,
        f"approach C predicts the bandwidth class once warmed (sessions {MIN_N}+)",
        f"coverage {len(io_cov)}/{len(io_preds)}, accuracy {io_acc:.2f}",
    )
    first = [e.predicted for e in tools[seq[0]]]
    c.add(
        first[0].regime == Regime.UNKNOWN,
        "cold start falls back to UNKNOWN (approach A)",
        f"first session: {sum(p.regime != Regime.UNKNOWN for p in first)}/{len(first)} "
        "steps predicted (keys repeat within the session)",
    )
    ape_tool = [
        abs(e.predicted.est_duration_ms - e.duration_ms()) / e.duration_ms()
        for s in later
        for e in tools[s]
        if e.predicted.est_duration_ms
    ]
    ape_llm = [
        abs(e.predicted.est_duration_ms - e.duration_ms()) / e.duration_ms()
        for s in later
        for e in llms[s]
        if e.predicted.est_duration_ms
    ]
    c.add(
        bool(ape_tool) and bool(ape_llm),
        "duration estimates attached at dispatch",
        f"median APE tool {100 * statistics.median(ape_tool):.0f}%, "
        f"llm {100 * statistics.median(ape_llm):.0f}%",
    )

    # 8. Collector (bus + approach E)
    merged = [json.loads(line) for line in (out / "merged.jsonl").read_text().splitlines()]
    merged = [r for r in merged if r["event"]["session_id"] in sessions]  # drop the preflight
    by_session = Counter(r["event"]["session_id"] for r in merged)
    c.add(
        all(by_session[s] == 2 * n for s in sessions) and len(merged) == len(every),
        "collector received every event over the bus",
        f"{len(merged)} records, {len(every)} events",
    )
    hits = lead = total_e = 0
    llm_next_ape = []
    for s in later:
        recs = sorted(
            (r for r in merged if r["event"]["session_id"] == s),
            key=lambda r: r["event"]["stamps"]["recv"]["mono_ns"],
        )
        for i, r in enumerate(recs):
            nxt_step = recs[i + 1] if i + 1 < len(recs) else None
            if r["next"] and nxt_step and nxt_step["event"]["kind"] == "llm":
                ev = StepEvent.from_dict(nxt_step["event"])
                llm_next_ape.append(
                    abs(r["next"]["est_duration_ms"] - ev.duration_ms()) / ev.duration_ms()
                )
            if r["event"]["kind"] != "tool" or not r["next_tool"]:
                continue
            nxt = next((x for x in recs[i + 1 :] if x["event"]["kind"] == "tool"), None)
            if nxt is None:
                continue
            total_e += 1
            obs = nxt["event"]["observed"]["regime"]
            hits += r["next_tool"]["regime"] == obs
            lead += nxt["event"]["stamps"]["recv"]["mono_ns"] > r["collected"]["mono_ns"]
    c.add(
        total_e > 0 and hits / total_e >= 0.9,
        "approach E predicts the next tool's regime",
        f"{hits}/{total_e} correct; {lead}/{total_e} made before that tool was dispatched",
    )
    c.add(
        bool(llm_next_ape),
        "collector estimates the next LLM call's duration (model + previous tool)",
        f"median APE {100 * statistics.median(llm_next_ape):.0f}% (n={len(llm_next_ape)})",
    )

    # 9. Concurrency: parallel sessions overlapped, and stayed separate
    if len(par) > 1:
        spans = [
            (llms[s][0].stamps[Phase.RECV].wall_ns, tools[s][-1].stamps[Phase.RETURN].wall_ns)
            for s in par
        ]
        overlap = min(b for _, b in spans) - max(a for a, _ in spans)
        c.add(overlap > 0, "parallel sessions overlapped in time", f"{overlap / 1e9:.1f} s")

    # 10. Overheads
    llm_fwd = [ms(e.stamps[Phase.RECV], e.stamps[Phase.FORWARD]) for e in every if e.kind == "llm"]
    mcp_fwd = [ms(e.stamps[Phase.RECV], e.stamps[Phase.FORWARD]) for e in every if e.kind == "tool"]
    c.add(
        statistics.median(llm_fwd) < 2 and statistics.median(mcp_fwd) < 2,
        "proxy-added latency < 2 ms (median RECV->FORWARD)",
        f"llm {statistics.median(llm_fwd):.2f} ms, mcp {statistics.median(mcp_fwd):.2f} ms",
    )

    # 11. Process hygiene
    for line in lines:
        c.add("FAIL" not in line, line.split(":")[0], line.split(":", 1)[1].strip())
    return c


def remote_checks(out: Path, sessions: list[str]) -> list[str]:
    """Tool-node mode: every call the client made has a server-side event with the same
    JSON-RPC id, and the network handoff (client round trip minus the node's RECV to
    RETURN) is reported."""
    lines, missing, handoff = [], [], []
    for s in sessions:
        path = out / s / "tool_client.jsonl"
        calls = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        events = {e.tool.request_id: e for e in load_events(out / s / "tool_events.jsonl")}
        if not calls or len(calls) != len(events):
            missing.append(f"{s}: {len(calls)} calls vs {len(events)} events")
            continue
        for call in calls:
            ev = events.get(call["request_id"])
            if ev is None:
                missing.append(f"{s}: no event for request {call['request_id']}")
                continue
            handoff.append(call["client_ms"] - ev.duration_ms())
    lines.append(
        "client call log matches the node's tool events: "
        + ("ok" if not missing else f"FAIL {missing[:3]}")
    )
    if handoff:
        handoff.sort()
        p50 = statistics.median(handoff)
        p90 = handoff[min(len(handoff) - 1, int(0.9 * len(handoff)))]
        lines.append(
            f"network handoff per call is positive and small: "
            f"{'ok' if 0 <= handoff[0] and p50 < 50 else 'FAIL'} "
            f"(client minus node RECV->RETURN over {len(handoff)} calls: "
            f"min {handoff[0]:.1f} ms, P50 {p50:.1f} ms, P90 {p90:.1f} ms)"
        )
    return lines


def scheduler_checks(out: Path, sessions: list[str]) -> list[str]:
    log = [json.loads(x) for x in (out / "sched.jsonl").read_text().splitlines()]
    admitted = sorted(r["session"] for r in log if r["event"] == "admit")
    released = sorted(r["session"] for r in log if r["event"] == "release")
    learned = [r["learned_cores"] for r in log if r["event"] == "release"]
    routes = [json.loads(x) for x in (out / "router.jsonl").read_text().splitlines()]
    mine = [r for r in routes if r["session_id"] in sessions]
    pinned = sum(r["reason"] == "pinned" for r in mine)
    return [
        "scheduler admitted and released every session: "
        + ("ok" if admitted == released == sorted(sessions) else f"FAIL {admitted} {released}"),
        "scheduler learned the task's CPU demand from every sandbox: "
        + ("ok" if len(learned) == len(sessions) and all(x is not None for x in learned)
           else "FAIL")
        + f" (cores per session: {', '.join(f'{x:.2f}' for x in learned if x is not None)})",
        f"router honoured the session's pinned worker: "
        f"{'ok' if mine and pinned == len(mine) else 'FAIL'} ({pinned}/{len(mine)} calls)",
    ]  # fmt: skip


def summary(out: Path, sessions: list[str]) -> str:
    rows = [
        f"{'session':12} {'wall_s':>7} {'GPU_INFER':>9} {'CPU_TOOL':>9} {'IO_TOOL':>9} {'ORCH':>6}"
    ]
    llm_all = load_events(out / "llm_events.jsonl")
    for s in sessions:
        evs = [e for e in llm_all if e.session_id == s] + load_events(out / s / "tool_events.jsonl")
        evs.sort(key=lambda e: e.stamps[Phase.RECV].mono_ns)
        totals, wall = regime_totals(evs)
        rows.append(
            f"{s:12} {wall / 1000:7.1f} "
            + " ".join(
                f"{100 * totals.get(k, 0) / wall:8.1f}%"
                for k in ("GPU_INFER", "CPU_TOOL", "IO_TOOL")
            )
            + f" {100 * totals.get('ORCHESTRATION', 0) / wall:5.1f}%"
        )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", type=Path, default=ROOT / "scripts/mock/toy_primes.json")
    ap.add_argument("--task-dir", type=Path, default=ROOT / "tasks/toy_primes")
    ap.add_argument("--sequential", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--tool-node", action="store_true", help="run sandboxes through regal-tool-node"
    )
    ap.add_argument(
        "--scheduler",
        action="store_true",
        help="admit sessions through regal-scheduler and route LLM calls via regal-router",
    )
    args = ap.parse_args()
    args.tool_node = args.tool_node or args.scheduler
    if args.sequential < 2 or args.sequential + args.parallel <= MIN_N:
        ap.error(f"need --sequential >= 2 and more than {MIN_N} sessions in total")

    out = args.out or ROOT / "traces" / time.strftime("mock-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    script = json.loads(args.script.read_text())
    py = sys.executable
    llm_port, proxy_port = free_port(), free_port()
    sock, profile = out / "regal.sock", out / "profile.jsonl"
    node_sock, node_port = out / "node.sock", free_port()
    before = podman_containers()

    services = [
        Service(
            "mock_llm",
            [
                py,
                "-m",
                "regal.harness.mock_llm",
                "--script",
                str(args.script),
                "--port",
                str(llm_port),
            ],
            out,
        ),
        Service(
            "collector",
            [
                py,
                "-m",
                "regal.collector",
                "--socket",
                str(sock),
                "--out",
                str(out / "merged.jsonl"),
            ],
            out,
        ),
    ]
    services.append(
        Service(
            "node_agent",
            [
                py,
                "-m",
                "regal.node.agent",
                "--port",
                str(node_port),
                "--socket",
                str(node_sock),
                "--interval",
                "0.5",
            ],
            out,
        )
    )
    node_url = f"http://127.0.0.1:{node_port}/v1/node"
    wait_until(lambda: sock.exists(), "collector socket")
    wait_until(lambda: node_sock.exists() and httpx.get(node_url).status_code == 200, "node agent")
    tool_url = None
    if args.tool_node:
        tool_port = free_port()
        tool_url = f"http://127.0.0.1:{tool_port}"
        services.append(
            Service(
                "tool_node",
                [
                    py,
                    "-m",
                    "regal.tools.node",
                    "--port",
                    str(tool_port),
                    "--out",
                    str(out / "tool-node"),
                    "--profile",
                    str(profile),
                    "--bus",
                    str(sock),
                    "--node-agent",
                    str(node_sock),
                ],
                out,
            )  # fmt: skip
        )
        wait_until(lambda: httpx.get(f"{tool_url}/healthz").status_code == 200, "tool node")
    upstream = f"http://127.0.0.1:{llm_port}"
    sched_url = None
    if args.scheduler:
        router_port, sched_port = free_port(), free_port()
        services.append(
            Service(
                "router",
                [
                    py,
                    "-m",
                    "regal.router.gateway",
                    "--worker",
                    upstream,
                    "--policy",
                    "round_robin",
                    "--port",
                    str(router_port),
                    "--log",
                    str(out / "router.jsonl"),
                ],
                out,
            )  # fmt: skip
        )
        cluster = {"worker_max_sessions": 0, "nodes": [
            {"name": "node0", "class": "gpu", "tool_node": tool_url, "workers": [upstream]},
        ]}  # fmt: skip
        (out / "cluster.json").write_text(json.dumps(cluster, indent=2))
        services.append(
            Service(
                "scheduler",
                [
                    py,
                    "-m",
                    "regal.sched.service",
                    "--cluster",
                    str(out / "cluster.json"),
                    "--policy",
                    "regal",
                    "--port",
                    str(sched_port),
                    "--log",
                    str(out / "sched.jsonl"),
                ],
                out,
            )  # fmt: skip
        )
        router = f"http://127.0.0.1:{router_port}"
        sched_url = f"http://127.0.0.1:{sched_port}"
        wait_until(lambda: httpx.get(f"{router}/readyz").status_code == 200, "router")
        wait_until(lambda: httpx.get(f"{sched_url}/healthz").status_code == 200, "scheduler")
        upstream = router
    services.append(
        Service(
            "llm_proxy",
            [
                py,
                "-m",
                "regal.proxy",
                *(["--forward-session"] if args.scheduler else []),
                "--upstream",
                upstream,
                "--port",
                str(proxy_port),
                "--events",
                str(out / "llm_events.jsonl"),
                "--profile",
                str(profile),
                "--bus",
                str(sock),
            ],
            out,
        )
    )
    base = f"http://127.0.0.1:{proxy_port}/v1"
    wait_until(lambda: httpx.get(f"{base}/models").status_code == 200, "LLM proxy")
    # Preflight: one completion through proxy -> mock, so a broken upstream fails fast
    # instead of inside LiteLLM's retry loop. Uses its own session id.
    model = httpx.get(f"{base}/models").json()["data"][0]["id"]
    pre = httpx.post(
        f"{base}/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "preflight"}]},
        headers={"x-regal-session": "preflight"},
        timeout=30,
    )
    if pre.status_code != 200:
        for svc in services:
            svc.stop()
        raise SystemExit(f"preflight completion failed: {pre.status_code} {pre.text[:300]}")

    common = [
        "--task-dir",
        str(args.task_dir),
        "--llm-proxy",
        base,
        "--actions",
        "text",
        "--out",
        str(out),
        *(
            ["--scheduler", sched_url, "--workload", "toy_primes"]
            if sched_url
            else ["--tool-node", tool_url]
            if tool_url
            else ["--profile", str(profile), "--bus", str(sock), "--node-agent", str(node_sock)]
        ),
        "--step-limit",
        str(len(script["replies"]) + 5),
    ]
    runner = [py, "-m", "regal.harness.run_mswea"]
    env = os.environ | {"MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "2"}
    per_session_s = 300
    seq = [f"seq-{i}" for i in range(args.sequential)]
    par = [f"par-{i}" for i in range(args.parallel)]
    t0 = time.monotonic()
    hygiene: list[str] = []
    watch = NodeWatch(node_url)
    node_state: dict = {}
    try:
        print(f"[mock] {out.relative_to(ROOT)}: {len(seq)} sequential sessions", flush=True)
        log = (out / "runner.log").open("w")
        try:
            rc = subprocess.run(
                [*runner, *common, "--session", "seq", "--repeat", str(len(seq))],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=per_session_s * len(seq),
            ).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        hygiene.append(f"sequential runner exit: {'ok' if rc == 0 else f'FAIL {rc}'}")
        print(f"[mock] {len(par)} concurrent sessions", flush=True)
        procs = [
            subprocess.Popen(
                [*runner, *common, "--session", s],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            for s in par
        ]
        codes = []
        for proc in procs:
            try:
                codes.append(proc.wait(timeout=per_session_s))
            except subprocess.TimeoutExpired:
                proc.kill()
                codes.append("timeout")
        hygiene.append(f"concurrent runners exit: {'ok' if not any(codes) else f'FAIL {codes}'}")
        log.close()
    finally:
        wall = time.monotonic() - t0
        try:
            node_state = watch.stop()
        except (httpx.HTTPError, ValueError):
            pass
        codes = {s.name: s.stop() for s in reversed(services)}
    hygiene.append(
        "services stopped cleanly: "
        + ("ok" if all(c in (0, -signal.SIGTERM) for c in codes.values()) else f"FAIL {codes}")
    )
    left = podman_containers() - before
    hygiene.append(f"no task containers left behind: {'ok' if not left else f'FAIL {left}'}")
    if left:  # created by this run (e.g. a killed runner skipped its cleanup)
        subprocess.run(["podman", "rm", "-f", "-t", "0", *left], capture_output=True)
    hygiene.append(f"collector socket removed: {'ok' if not sock.exists() else 'FAIL'}")
    logs = [out / "runner.log", *(out / f"{s.name}.log" for s in services)]
    dropped = [f.name for f in logs if "unreachable" in f.read_text()]
    hygiene.append(f"no events dropped on the bus: {'ok' if not dropped else f'FAIL {dropped}'}")
    crashed = [f.name for f in logs if "Traceback" in f.read_text()]
    hygiene.append(
        f"no tracebacks in any component log: {'ok' if not crashed else f'FAIL {crashed}'}"
    )

    tools = node_state.get("tools", {})
    n_tool = sum(len(load_events(out / s / "tool_events.jsonl")) for s in seq + par)
    left_inflight = sum(v["count"] for v in tools.get("inflight", {}).values())
    hygiene.append(
        f"node agent counted every tool call: "
        f"{'ok' if sum(tools.get('completed', {}).values()) == n_tool else 'FAIL'} "
        f"({dict(tools.get('completed', {}))} vs {n_tool} tool events)"
    )
    hygiene.append(
        f"node agent saw calls in flight, none left over: "
        f"{'ok' if watch.peak_total >= 1 and left_inflight == 0 else 'FAIL'} "
        f"(peak {watch.peak_total} {dict(watch.peak)} over {watch.polls} polls, "
        f"{left_inflight} left)"
    )
    hygiene.append(f"node socket removed: {'ok' if not node_sock.exists() else 'FAIL'}")
    if tool_url:
        hygiene += remote_checks(out, seq + par)
    if sched_url:
        hygiene += scheduler_checks(out, seq + par)

    checks = validate(out, script, seq, par, hygiene)
    report = (
        f"REGAL mock deployment: {out.relative_to(ROOT)} ({wall:.0f} s, "
        f"{len(seq)} sequential + {len(par)} concurrent sessions, "
        f"{len(script['replies'])} steps each, "
        f"{'sandboxes on regal-tool-node' if tool_url else 'local sandboxes'}"
        f"{', admitted by regal-scheduler' if sched_url else ''})\n\n"
        f"{summary(out, seq + par)}\n\nChecks:\n{checks.render()}\n\n"
        f"RESULT: {'PASS' if checks.ok else 'FAIL'}\n"
    )
    (out / "report.txt").write_text(report)
    print(report)
    sys.exit(0 if checks.ok else 1)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
