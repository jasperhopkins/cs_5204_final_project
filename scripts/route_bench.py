r"""Routing benchmark: the router's policies on a pool of mock vLLM workers.

    uv run python scripts/route_bench.py [--workers 3] [--sessions 24] [--rate 0.5]

For each policy, starts fresh ``regal-mock-llm`` workers (bounded prefix cache, a cap
on concurrent decodes, vLLM's ``/metrics``) and a ``regal-router`` in front of them,
then replays the same open-loop workload through the router:

* sessions arrive as a Poisson process (``--rate`` per second);
* each is an agent loop of ``--turns`` LLM calls. Every prompt is a shared system
  prompt, a unique task, and the session's history so far; between calls the "tool"
  runs (an exponential think time), and its output is appended to the history.

The workload is generated once from ``--seed``, so every policy sees identical
sessions. The mock's latency model charges prefill only for uncached prompt tokens, so
cache reuse shows up as TTFT. Results are in ``traces/route-bench-<time>/``: the
report, ``results.json``, and each router's decision log.

What the mock leaves out: prefill does not delay other requests' decode the way it does
on a GPU, and there is no chunked prefill or preemption, so absolute latencies are only
indicative. Cache reuse (prompt tokens served from cache) is the robust metric.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ["round_robin", "least_load", "session", "cache_aware"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    def __init__(self, name: str, argv: list[str], log_dir: Path) -> None:
        self.name = name
        self.log = (log_dir / f"{name}.log").open("w")
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def wait_http(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise SystemExit(f"timed out waiting for {url}")


# --- Workload ----------------------------------------------------------------------------


def words(rng: random.Random, n_tokens: int) -> str:
    """~n_tokens of unique text (the mock counts 4 characters per token)."""
    return " ".join(f"{rng.getrandbits(24):06x}"[:3] for _ in range(n_tokens))


@dataclass
class SessionSpec:
    sid: str
    start_s: float
    task: str
    outputs: list[str]  # tool output appended after each LLM call
    think_s: list[float]  # tool time after each LLM call


def make_workload(args: argparse.Namespace) -> tuple[str, list[SessionSpec]]:
    rng = random.Random(args.seed)
    system = "You are a software engineering agent. " + words(rng, args.system_tokens)
    sessions, t = [], 0.0
    for i in range(args.sessions):
        t += rng.expovariate(args.rate)
        sessions.append(
            SessionSpec(
                sid=f"s{i:03d}",
                start_s=t,
                task=words(rng, args.task_tokens),
                outputs=[words(rng, rng.randint(*args.output_tokens)) for _ in range(args.turns)],
                think_s=[rng.expovariate(1 / args.think_s) for _ in range(args.turns)],
            )
        )
    return system, sessions


@dataclass
class CallResult:
    sid: str
    turn: int
    worker: str
    route: str
    ttft_s: float
    latency_s: float
    prompt_tokens: int
    cached_tokens: int
    status: int


@dataclass
class SessionResult:
    sid: str
    duration_s: float
    calls: list[CallResult] = field(default_factory=list)


async def run_session(
    client: httpx.AsyncClient, system: str, spec: SessionSpec, t0: float, model: str
) -> SessionResult:
    await asyncio.sleep(max(0.0, t0 + spec.start_s - time.monotonic()))
    started = time.monotonic()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": spec.task}]
    res = SessionResult(spec.sid, 0.0)
    for turn in range(len(spec.outputs)):
        body = {"model": model, "messages": msgs, "stream": True,
                "stream_options": {"include_usage": True}}  # fmt: skip
        t = time.monotonic()
        ttft, reply, usage, status, worker, route = None, "", {}, 0, "?", "?"
        async with client.stream("POST", "/v1/chat/completions", json=body,
                                 headers={"x-regal-session": spec.sid}) as r:  # fmt: skip
            status = r.status_code
            worker = r.headers.get("x-regal-worker", "?")
            route = r.headers.get("x-regal-route", "?")
            async for line in r.aiter_lines():
                if ttft is None:
                    ttft = time.monotonic() - t
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                for ch in chunk.get("choices") or []:
                    reply += (ch.get("delta") or {}).get("content") or ""
                usage = chunk.get("usage") or usage
        latency = time.monotonic() - t
        details = usage.get("prompt_tokens_details") or {}
        res.calls.append(
            CallResult(spec.sid, turn, worker, route, ttft or latency, latency,
                       usage.get("prompt_tokens", 0), details.get("cached_tokens", 0), status)
        )  # fmt: skip
        msgs = [*msgs, {"role": "assistant", "content": reply},
                {"role": "user", "content": spec.outputs[turn]}]  # fmt: skip
        await asyncio.sleep(spec.think_s[turn])
    res.duration_s = time.monotonic() - started
    return res


# --- One policy ------------------------------------------------------------------------


def run_policy(policy: str, args, system: str, specs: list[SessionSpec], out: Path) -> dict:
    script = out / "bench_script.json"
    reply = {"thought": "Inspect the output and decide the next command. " * 3,
             "command": "python -m pytest -q tests/test_module.py"}  # fmt: skip
    script.write_text(json.dumps({"model": "mock/bench", "replies": [reply]}))
    logs = out / policy
    logs.mkdir()
    services, urls = [], []
    try:
        for i in range(args.workers):
            port = free_port()
            services.append(Service(f"worker{i}", [
                sys.executable, "-m", "regal.harness.mock_llm", "--script", str(script),
                "--port", str(port), "--cache-tokens", str(args.cache_tokens),
                "--max-num-seqs", str(args.max_num_seqs),
                "--prefill-ms-per-1k", str(args.prefill_ms_per_1k),
            ], logs))  # fmt: skip
            urls.append(f"http://127.0.0.1:{port}")
        for u in urls:
            wait_http(u + "/health")
        rport = free_port()
        services.append(Service("router", [
            sys.executable, "-m", "regal.router.gateway", "--policy", policy,
            "--port", str(rport), "--log", str(logs / "decisions.jsonl"),
            "--max-tree-chars", str(4 * args.cache_tokens),
            "--balance-abs", str(args.balance_abs),
            *[a for u in urls for a in ("--worker", u)],
        ], logs))  # fmt: skip
        router = f"http://127.0.0.1:{rport}"
        wait_http(router + "/readyz")

        async def drive() -> list[SessionResult]:
            limits = httpx.Limits(max_connections=None)
            timeout = httpx.Timeout(120.0)
            async with httpx.AsyncClient(base_url=router, limits=limits, timeout=timeout) as c:
                t0 = time.monotonic()
                return await asyncio.gather(
                    *(run_session(c, system, s, t0, "mock/bench") for s in specs)
                )

        t = time.monotonic()
        results = asyncio.run(drive())
        wall = time.monotonic() - t
        state = httpx.get(router + "/v1/router", timeout=5).json()
    finally:
        for s in reversed(services):
            s.stop()
    decisions = [json.loads(x) for x in (logs / "decisions.jsonl").read_text().splitlines()]
    return summarize(policy, results, decisions, state, wall)


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def summarize(policy, results, decisions, state, wall) -> dict:
    calls = [c for r in results for c in r.calls]
    prompt = sum(c.prompt_tokens for c in calls)
    cached = sum(c.cached_tokens for c in calls)
    per_worker = Counter(c.worker for c in calls)
    spread = [len({c.worker for c in r.calls}) for r in results]
    first = [c for c in calls if c.turn == 0]
    later = [c for c in calls if c.turn > 0]
    return {
        "policy": policy,
        "calls": len(calls),
        "errors": sum(c.status != 200 for c in calls),
        "wall_s": wall,
        "throughput_calls_per_s": len(calls) / wall,
        "cached_share": cached / prompt if prompt else 0.0,
        "cached_share_later_turns": (
            sum(c.cached_tokens for c in later) / max(1, sum(c.prompt_tokens for c in later))
        ),
        "prefill_tokens": prompt - cached,
        "ttft_p50_ms": 1000 * pct([c.ttft_s for c in calls], 0.5),
        "ttft_p90_ms": 1000 * pct([c.ttft_s for c in calls], 0.9),
        "latency_p50_ms": 1000 * pct([c.latency_s for c in calls], 0.5),
        "latency_p90_ms": 1000 * pct([c.latency_s for c in calls], 0.9),
        "first_turn_ttft_p50_ms": 1000 * pct([c.ttft_s for c in first], 0.5),
        "session_p50_s": pct([r.duration_s for r in results], 0.5),
        "session_p90_s": pct([r.duration_s for r in results], 0.9),
        "workers_per_session": statistics.mean(spread),
        "calls_per_worker": dict(sorted(per_worker.items())),
        "max_worker_share": max(per_worker.values()) / len(calls),
        "reasons": dict(Counter(d["reason"] for d in decisions)),
        "retries": state.get("retries", 0),
    }


def render(rows: list[dict], args) -> str:
    cols = [
        ("policy", "policy", "{:<12}"),
        ("cached", "cached_share", "{:>6.0%}"),
        ("cached>1", "cached_share_later_turns", "{:>8.0%}"),
        ("prefill_tok", "prefill_tokens", "{:>11,}"),
        ("ttft50", "ttft_p50_ms", "{:>7.0f}"),
        ("ttft90", "ttft_p90_ms", "{:>7.0f}"),
        ("lat50", "latency_p50_ms", "{:>7.0f}"),
        ("lat90", "latency_p90_ms", "{:>7.0f}"),
        ("sess50", "session_p50_s", "{:>7.1f}"),
        ("sess90", "session_p90_s", "{:>7.1f}"),
        ("w/sess", "workers_per_session", "{:>6.2f}"),
        ("maxshare", "max_worker_share", "{:>8.0%}"),
    ]
    head = " ".join(f"{h:>{len(f.format(rows[0][k]))}}" for h, k, f in cols)
    lines = [
        f"REGAL routing benchmark: {args.workers} mock workers, {args.sessions} sessions x "
        f"{args.turns} turns, arrival {args.rate}/s, KV {args.cache_tokens:,} tokens/worker, "
        f"{args.max_num_seqs} decode slots/worker, seed {args.seed}",
        "",
        head,
        *(" ".join(f.format(r[k]) for _, k, f in cols) for r in rows),
        "",
        "cached = prompt tokens served from the worker's prefix cache (cached>1: turns after the",
        "first); prefill_tok = prompt tokens recomputed; ttft/lat in ms, sess in s (P50/P90);",
        "w/sess = distinct workers a session touched; maxshare = busiest worker's share of calls.",
        "",
        *(f"{r['policy']:<12} reasons {r['reasons']}  calls/worker {r['calls_per_worker']}"
          + (f"  errors {r['errors']}" if r["errors"] else "") for r in rows),
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sessions", type=int, default=24)
    ap.add_argument("--rate", type=float, default=0.5, help="session arrivals per second")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--system-tokens", type=int, default=1500)
    ap.add_argument("--task-tokens", type=int, default=300)
    ap.add_argument("--output-tokens", type=int, nargs=2, default=(100, 1200))
    ap.add_argument("--think-s", type=float, default=0.3, help="mean tool time per turn")
    ap.add_argument("--cache-tokens", type=int, default=33_000, help="KV capacity per worker")
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=40.0)
    ap.add_argument("--balance-abs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or ROOT / "traces" / time.strftime("route-bench-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    system, specs = make_workload(args)
    rows = []
    for policy in args.policies.split(","):
        print(f"[bench] {policy}", flush=True)
        rows.append(run_policy(policy, args, system, specs, out))
    report = render(rows, args)
    (out / "report.txt").write_text(report)
    (out / "results.json").write_text(json.dumps(
        {"args": {k: v for k, v in vars(args).items() if k != "out"}, "results": rows},
        indent=2, default=str))  # fmt: skip
    print(report)
    print(f"[bench] {out}")
    if any(r["errors"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
