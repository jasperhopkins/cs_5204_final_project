r"""Placement benchmark: every scheduler policy on the same open-loop agent workload,
on a small cluster emulated on this host with real CPU contention.

    uv run python scripts/place_bench.py [--sessions 40 --rate 0.8 --seed 0]
        [--policies round_robin,least_load,central_fifo,regal_noadmit,regal]
        [--mix build=0.3,debug=0.2,chat=0.2,scan=0.3 --datasets 4 --dataset-mb 300]

Emulated cluster (default; needs >= 24 CPUs): four 4-core "nodes" on disjoint CPU sets.

    gpu0  CPUs  8-11   inference worker (mock LLM, engine mode) + tool node
    gpu1  CPUs 12-15   inference worker + tool node
    cpu0  CPUs 16-19   tool node
    cpu1  CPUs 20-23   tool node
    control plane (scheduler, tool-node processes, MCP proxies, this driver): CPUs 0-7

Each tool node pins its sandboxes to its node's CPUs, and each worker runs pinned to its
node's CPUs, so tools placed on a GPU node compete with that node's engine, and tools
placed on the same node compete with each other, as on real hardware. GPU work is
simulated (sleep); host CPU work is real.

Workload: sessions arrive as a Poisson process. Each session asks ``regal-scheduler``
for a placement, creates its sandbox on the chosen tool node, and alternates LLM calls
with tool calls over MCP. LLM calls go through a ``regal-router`` in front of both
workers with the scheduler's worker as ``x-regal-pin``, so the pairing is honoured and
the router counts each session's tokens (the scheduler learns GPU demand from them).
Types:

    build   tool-heavy:   CPU bursts of 4 processes x ``--burst-s`` CPU seconds, short replies
    debug   mixed:        single-process CPU steps, medium replies
    chat    inference-heavy: trivial tools, long replies
    spiky   tool-heavy, short: 0.4 CPU s x 4-process bursts between trivial steps; off
            unless --mix gives it a weight
    scan    data-heavy:   reads one of ``--datasets`` datasets (``--dataset-mb`` MB each) at
                          /data/<name>, plus a CPU step; medium replies. Off unless --mix
                          gives it a weight.

Dataset i lives on node i mod 4 (``regal-tool-node --dataset``). A scan session placed
on a node without its dataset first stages it there (a tar upload, ``--dataset-cache-mb``
of staged data kept per node, LRU), which is counted in its latency. Uploads are paced at
``--link-gbps`` to emulate the network between nodes (loopback is far faster), which is
also the bandwidth the scheduler's cost model assumes.

Each tool node's MCP proxies share an approach-C profile, so in-flight calls carry
predicted cores (D1). Under ``regal_calls`` the tool nodes also ask the scheduler about
every call predicted to use ``--offload-min-cores`` or more, and sandboxes are created
with ``offload: true`` (every session keeps its state under its working directory), so a
heavy call may wait for CPU at home or run in a satellite sandbox on another node; the
report adds what the calls did. No session tells the scheduler its demand: it learns each type's
demand from released sandboxes (a workload never seen counts as ``--prior-cores``).
Report: ``traces/place-bench-<time>/report.txt``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from regal.harness.mcp_client import McpHttpClient  # noqa: E402
from regal.tools.node import parse_cpuset  # noqa: E402
from regal.tools.node_client import ToolNodeClient  # noqa: E402

CONTROL_CPUS = "0-7"
NODES = [  # name, class, cpuset, runs an inference worker
    ("gpu0", "gpu", "8-11", True),
    ("gpu1", "gpu", "12-15", True),
    ("cpu0", "cpu", "16-19", False),
    ("cpu1", "cpu", "20-23", False),
]
SYSTEM = "You are a software agent working in a sandbox. " * 120  # shared prefix
BURN = (
    "python3 -c 'import multiprocessing as m, time\n"
    "def f(_):\n"
    "    e = time.process_time() + {s}\n"
    "    while time.process_time() < e: pass\n"
    'if __name__ == "__main__":\n'
    "    with m.Pool({n}) as p: p.map(f, range({n}))'"
)


@dataclass(slots=True)
class SessionType:
    name: str
    steps: int
    max_tokens: int
    tools: list[str]  # cycled over the steps; {data} is the session's dataset
    weight: float
    data: bool = False  # reads a dataset


def session_types(burst_s: float, mix: dict[str, float], token_scale: float) -> list[SessionType]:
    types = _base_types(burst_s)
    for t in types:
        t.weight = mix.get(t.name, 0.0)  # types the mix doesn't name don't run
        t.max_tokens = max(1, round(t.max_tokens * token_scale))
    return types


def _base_types(burst_s: float) -> list[SessionType]:
    return [
        SessionType(
            "build",
            8,
            40,
            [
                BURN.format(s=burst_s, n=4),
                "ls -la /",
                BURN.format(s=burst_s, n=4),
                "cat /etc/os-release",
            ],
            0.35,
        ),  # fmt: skip
        SessionType("debug", 8, 120, [BURN.format(s=0.6, n=1), "ls /usr/lib"], 0.30),
        SessionType("chat", 8, 300, ["ls /", "echo ok"], 0.35),
        # Short, spiky 4-process bursts: a node's 5 s busy-core window lags them, the
        # classifier's in-flight predictions (D1) don't.
        SessionType(
            "spiky",
            10,
            40,
            [BURN.format(s=0.4, n=4), "ls /", BURN.format(s=0.4, n=4), "echo ok"],
            0.0,
        ),
        SessionType(
            "scan",
            8,
            120,
            ["cat /data/{data}/* | sha256sum", BURN.format(s=0.6, n=1), "ls -la /data/{data}"],
            0.0,
            data=True,
        ),
    ]


@dataclass
class SessionResult:
    session: str
    kind: str
    arrival: float
    admitted: float = 0.0
    done: float = 0.0
    node: str = ""
    worker_node: str = ""
    reason: str = ""
    queued_ms: float = 0.0
    demand: float = 0.0
    demand_source: str = ""
    dataset: str | None = None
    staged: bool = False  # this session uploaded its dataset
    stage_ms: float = 0.0  # time getting the dataset onto the node (upload or waiting)
    llm_ms: list[float] = field(default_factory=list)
    tool_ms: list[tuple[str, float]] = field(default_factory=list)
    error: str | None = None
    offloaded: int = 0  # tool calls that ran on another node (regal_calls)
    sync_s: float = 0.0  # ... and the time spent copying the working directory


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pin(cpus: str):
    cpuset = parse_cpuset(cpus)
    return lambda: os.sched_setaffinity(0, cpuset)


class Service:
    def __init__(self, name: str, argv: list[str], log_dir: Path, cpus: str) -> None:
        self.name = name
        self.log = (log_dir / f"{name}.log").open("w")
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT,
                                     cwd=ROOT, preexec_fn=pin(cpus))  # fmt: skip

    def stop(self) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()
        return self.proc.returncode


def wait_http(url: str, what: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise SystemExit(f"timed out waiting for {what} ({url})")


def metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


class LoadWatch:
    """Polls each tool node's measured busy cores once a second."""

    def __init__(self, tool_nodes: dict[str, str]) -> None:
        self.tool_nodes = tool_nodes
        self.samples: dict[str, list[float]] = defaultdict(list)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        with httpx.Client(timeout=2) as c:
            while not self._stop.wait(1.0):
                for name, url in self.tool_nodes.items():
                    try:
                        busy = c.get(f"{url}/v1/node").json().get("busy_cores")
                    except (httpx.HTTPError, ValueError):
                        continue
                    if busy is not None:
                        self.samples[name].append(busy)

    def stop(self) -> None:
        self._stop.set()
        self._t.join()


def run_session(
    r: SessionResult,
    st: SessionType,
    sched: str,
    router: str,
    t0: float,
    image: str,
    model: str,
    archives: Path,
    link_bps: float | None = None,
    offload: bool = False,
) -> None:
    time.sleep(max(0.0, t0 + r.arrival - time.monotonic()))
    sandbox = None
    try:
        body = {"session": r.session, "workload": st.name, "timeout_s": 1800}
        if r.dataset:
            body["data"] = [r.dataset]
        resp = httpx.post(f"{sched}/v1/sessions", json=body, timeout=1900)
        resp.raise_for_status()
        p = resp.json()
        r.admitted = time.monotonic() - t0
        r.node, r.worker_node, r.reason = p["node"], p["worker_node"], p["reason"]
        r.queued_ms, r.demand, r.demand_source = (
            p["queued_ms"],
            p["demand_cores"],
            p["demand_source"],
        )
        node = ToolNodeClient(p["tool_node"])
        try:
            if r.dataset:
                a = time.monotonic()
                r.staged = node.ensure_dataset(r.dataset, archives / f"{r.dataset}.tar",
                                               limit_bps=link_bps)  # fmt: skip
                r.stage_ms = (time.monotonic() - a) * 1000
            sandbox = node.create(r.session, image=image, cpus=4, memory="1g",
                                  datasets=[r.dataset] if r.dataset else None,
                                  offload=offload or None)["id"]  # fmt: skip
            mcp = McpHttpClient(node.mcp_url(sandbox))
            mcp.initialize()
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Task {r.session}: fix the build."}]  # fmt: skip
            headers = {"x-regal-session": r.session, "x-regal-pin": p["worker"]}
            with httpx.Client(base_url=router, timeout=600, headers=headers) as llm:
                for i in range(st.steps):
                    a = time.monotonic()
                    out = llm.post("/v1/chat/completions", json={
                        "model": model, "messages": msgs, "max_tokens": st.max_tokens,
                    })  # fmt: skip
                    out.raise_for_status()
                    r.llm_ms.append((time.monotonic() - a) * 1000)
                    reply = out.json()["choices"][0]["message"]["content"][:200]
                    cmd = st.tools[i % len(st.tools)].replace("{data}", r.dataset or "")
                    a = time.monotonic()
                    res = mcp.call_tool("bash", {"command": cmd, "cwd": "/", "timeout": 600},
                                        timeout=700)  # fmt: skip
                    label = f"burn{_procs(cmd)}" if "Pool" in cmd else cmd.split()[0]
                    r.tool_ms.append((label, (time.monotonic() - a) * 1000))
                    data = res.get("structuredContent") or {}
                    if data.get("returncode", 0) != 0:
                        raise RuntimeError(f"tool failed: {data}")
                    output = str(data.get("output", ""))[:400]
                    msgs += [
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": output},
                    ]
            mcp.close()
            if offload:
                off = node.http.get(f"/v1/sandboxes/{sandbox}").json().get("offloads") or {}
                r.offloaded, r.sync_s = off.get("calls", 0), off.get("sync_s", 0.0)
        finally:
            if sandbox:
                node.delete(sandbox)
            node.close()
    except Exception as e:  # recorded; the report counts failures
        r.error = f"{type(e).__name__}: {e}"[:300]
    finally:
        r.done = time.monotonic() - t0
        if r.admitted:
            try:
                httpx.delete(
                    f"{sched}/v1/sessions/{r.session}",
                    params={"sandbox": sandbox} if sandbox else None,
                    timeout=30,
                )
            except httpx.HTTPError:
                pass


KINDS = ("build", "debug", "chat", "spiky", "scan")


def make_datasets(root: Path, n: int, mb: int) -> None:
    """``n`` datasets of incompressible data (the laptop's btrfs compresses), each as a
    directory (pinned on its node) and a tar archive (staged on others)."""
    for i in range(n):
        d = root / f"ds{i}"
        d.mkdir(parents=True, exist_ok=True)
        for j in range(4):
            with (d / f"part{j}.bin").open("wb") as f:
                for _ in range(mb // 4):
                    f.write(os.urandom(1 << 20))
        with tarfile.open(root / f"ds{i}.tar", "w") as tar:
            for f in sorted(d.iterdir()):
                tar.add(f, arcname=f.name)


def _procs(cmd: str) -> int:
    return int(cmd.split("m.Pool(")[1].split(")")[0])


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run_policy(policy: str, args, out: Path, schedule, types: dict[str, SessionType]) -> dict:
    pdir = out / policy
    pdir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    services: list[Service] = []
    rport = free_port()
    router = f"http://127.0.0.1:{rport}"
    cluster = {
        "worker_max_sessions": args.worker_max_sessions,
        "worker_slots": args.max_num_seqs,
        "worker_kv_sessions": args.kv_sessions,
        "worker_tpot_ms": args.tpot_ms,
        "worker_prefill_ms_per_1k": args.prefill_ms_per_1k,
        "router": router,
        "link_bps": args.link_gbps * 125e6,
        "nodes": [],
    }
    tool_nodes, workers = {}, {}
    datasets = out / "datasets"
    sport = free_port()
    sched = f"http://127.0.0.1:{sport}"
    calls = policy == "regal_calls"  # call-level placement: tool nodes ask the scheduler
    try:
        for idx, (name, cls, cpus, has_worker) in enumerate(NODES):
            tport = free_port()
            call_opts = []
            if calls:
                call_opts = ["--scheduler", sched, "--advertise", f"http://127.0.0.1:{tport}",
                             "--offload-min-cores", str(args.offload_min_cores)]  # fmt: skip
            pinned = [a for i in range(args.datasets) if i % len(NODES) == idx
                      for a in ("--dataset", f"ds{i}={datasets / f'ds{i}'}")]  # fmt: skip
            services.append(Service(f"tool-{name}", [
                py, "-m", "regal.tools.node", "--port", str(tport), "--node-id", name,
                "--out", str(pdir / f"tool-{name}"), "--cpuset", cpus, "--max-sandboxes", "24",
                "--interval-ms", "50", "--profile", str(pdir / "profile.jsonl"),
                "--dataset-cache", f"{args.dataset_cache_mb}m", *pinned, *call_opts,
            ], pdir, CONTROL_CPUS))  # fmt: skip
            tool_nodes[name] = f"http://127.0.0.1:{tport}"
            node = {"name": name, "class": cls, "tool_node": tool_nodes[name]}
            if has_worker:
                wport = free_port()
                services.append(Service(f"worker-{name}", [
                    py, "-m", "regal.harness.mock_llm", "--script", str(out / "script.json"),
                    "--port", str(wport), "--host-cpu-ms", str(args.host_cpu_ms),
                    "--tpot-ms", str(args.tpot_ms), "--max-num-seqs", str(args.max_num_seqs),
                    "--prefill-ms-per-1k", str(args.prefill_ms_per_1k),
                    "--cache-tokens", "33000", "--cpuset", cpus,
                ], pdir, cpus))  # fmt: skip
                workers[name] = f"http://127.0.0.1:{wport}"
                node |= {"workers": [workers[name]], "reserve_cores": args.reserve_cores}
            cluster["nodes"].append(node)
        for name, url in tool_nodes.items():
            wait_http(f"{url}/healthz", f"tool node {name}")
        for name, url in workers.items():
            wait_http(f"{url}/v1/models", f"worker {name}")
        services.append(Service("router", [
            py, "-m", "regal.router.gateway", "--port", str(rport), "--policy", "session",
            *(a for u in workers.values() for a in ("--worker", u)),
            "--log", str(pdir / "router.jsonl"),
        ], pdir, CONTROL_CPUS))  # fmt: skip
        wait_http(f"{router}/readyz", "router")
        (pdir / "cluster.json").write_text(json.dumps(cluster, indent=2))
        services.append(Service("scheduler", [
            py, "-m", "regal.sched.service", "--cluster", str(pdir / "cluster.json"),
            "--policy", policy, "--port", str(sport), "--log", str(pdir / "sched.jsonl"),
            "--prior-cores", str(args.prior_cores), "--overcommit", str(args.overcommit),
            "--light-cores", str(args.light_cores), "--gpu-overcommit", str(args.gpu_overcommit),
            *(["--max-call-wait-s", str(args.max_call_wait_s)]
              if args.max_call_wait_s is not None else []),
        ], pdir, CONTROL_CPUS))  # fmt: skip
        wait_http(f"{sched}/healthz", "scheduler")
        time.sleep(2)  # a couple of tool-node polls

        before = {n: httpx.get(f"{u}/metrics").text for n, u in workers.items()}
        results = [SessionResult(s, k, a, dataset=d) for s, k, a, d in schedule]
        watch = LoadWatch(tool_nodes)
        t0 = time.monotonic()
        threads = [threading.Thread(target=run_session, daemon=True,
                                    args=(r, types[r.kind], sched, router, t0, args.image,
                                          "mock/bench", datasets, args.link_gbps * 125e6,
                                          calls))
                   for r in results]  # fmt: skip
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        makespan = max(r.done for r in results) - min(r.arrival for r in results)
        watch.stop()
        after = {n: httpx.get(f"{u}/metrics").text for n, u in workers.items()}
        state = httpx.get(f"{sched}/v1/cluster").json()
    finally:
        codes = {s.name: s.stop() for s in reversed(services)}

    def delta(n: str, name: str) -> float:
        return metric(after[n], name) - metric(before[n], name)

    busy = {n: delta(n, "regal:engine_busy_seconds_total") for n in workers}
    host_cpu = {n: delta(n, "regal:engine_host_cpu_seconds_total") for n in workers}
    host_wall = {n: delta(n, "regal:engine_host_wall_seconds_total") for n in workers}
    with (pdir / "sessions.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r.__dict__) + "\n")
    return {
        "policy": policy,
        "results": results,
        "makespan": makespan,
        "gpu_busy": {n: busy[n] / makespan for n in workers},
        "stretch": {n: host_wall[n] / host_cpu[n] if host_cpu[n] else 1.0 for n in workers},
        "node_busy": {
            n: (statistics.mean(v) if v else 0.0, max(v, default=0.0))
            for n, v in watch.samples.items()
        },  # fmt: skip
        "learned": state.get("demand", {}),
        "calls": state.get("calls", {}),
        "stopped_cleanly": all(c in (0, -signal.SIGTERM) for c in codes.values()),
    }


def summarize(run: dict) -> dict:
    """The report's numbers for one policy, for aggregating seeds."""
    ok = [r for r in run["results"] if r.error is None]

    def lat(kind: str | None = None) -> list[float]:
        return [r.done - r.arrival for r in ok if kind is None or r.kind == kind]

    llm = [x / 1000 for r in ok for x in r.llm_ms]
    burst = [ms / 1000 for r in ok for k, ms in r.tool_ms if k == "burn4"]
    scans = [r for r in ok if r.dataset]
    return {
        "policy": run["policy"],
        "ok": len(ok),
        "n": len(run["results"]),
        "sess_p50": pct(lat(), 0.5),
        "sess_p90": pct(lat(), 0.9),
        **{f"{k}_p50": pct(lat(k), 0.5) for k in KINDS},
        **{f"{k}_p90": pct(lat(k), 0.9) for k in KINDS},
        "stage_n": sum(r.staged for r in scans),
        "stage_s": sum(r.stage_ms for r in scans) / 1000,
        "data_local": (sum(r.stage_ms < 50 for r in scans) / len(scans)) if scans else None,
        "queue_p90": pct([r.queued_ms / 1000 for r in ok], 0.9),
        "throughput_per_min": 60 * len(ok) / run["makespan"],
        "llm_p50": pct(llm, 0.5),
        "llm_p90": pct(llm, 0.9),
        "burst_p50": pct(burst, 0.5),
        "burst_p90": pct(burst, 0.9),
        "gpu_busy": statistics.mean(run["gpu_busy"].values()),
        "stretch_max": max(run["stretch"].values()),
        "node_busy_mean": {n: m for n, (m, _) in run["node_busy"].items()},
        "node_busy_max": {n: x for n, (_, x) in run["node_busy"].items()},
        "placed": {k: dict(Counter(r.node for r in ok if r.kind == k)) for k in KINDS},
        "learned": run["learned"],
        "calls": run.get("calls", {}).get("admitted", {}),
        "offloaded": sum(r.offloaded for r in ok),
        "sync_s": sum(r.sync_s for r in ok),
    }


def report(runs: list[dict], args, n: int) -> str:
    lines = [
        f"REGAL placement benchmark: {n} sessions, Poisson {args.rate}/s, seed {args.seed}; "
        f"4 nodes x 4 cores (gpu0, gpu1 with workers; cpu0, cpu1), "
        f"reserve {args.reserve_cores} core(s) on GPU nodes; worker cap "
        f"{args.worker_max_sessions} sessions, {args.max_num_seqs} decode slots; "
        f"engine host {args.host_cpu_ms} ms + GPU {args.tpot_ms} ms per step; "
        f"mix {args.mix}, token scale {args.token_scale}, burst {args.burst_s} CPU s x 4; "
        f"light < {args.light_cores} cores, overcommit {args.overcommit}, GPU overcommit "
        f"{args.gpu_overcommit}; {args.datasets} datasets x {args.dataset_mb} MB, "
        f"cache {args.dataset_cache_mb} MB/node, link {args.link_gbps} Gb/s",
        "",
        f"{'policy':14} {'ok':>5} {'sess P50':>9} {'sess P90':>9} {'queue P90':>9} "
        f"{'thru/min':>8} {'LLM P50':>8} {'LLM P90':>8} {'burst P50':>9} {'burst P90':>9} "
        f"{'GPU busy':>8} {'stretch':>7}",
    ]
    for run in runs:
        rs = [r for r in run["results"] if r.error is None]
        sess = [r.done - r.arrival for r in rs]
        queue = [r.queued_ms / 1000 for r in rs]
        llm = [x for r in rs for x in r.llm_ms]
        burst = [ms for r in rs for k, ms in r.tool_ms if k == "burn4"]
        lines.append(
            f"{run['policy']:14} {len(rs):>2}/{len(run['results']):<2} "
            f"{pct(sess, 0.5):8.1f}s {pct(sess, 0.9):8.1f}s {pct(queue, 0.9):8.1f}s "
            f"{60 * len(rs) / run['makespan']:8.1f} {pct(llm, 0.5) / 1000:7.2f}s "
            f"{pct(llm, 0.9) / 1000:7.2f}s "
            f"{pct(burst, 0.5) / 1000:8.2f}s {pct(burst, 0.9) / 1000:8.2f}s "
            f"{statistics.mean(run['gpu_busy'].values()):8.0%} "
            f"{max(run['stretch'].values()):7.2f}"
        )
    lines += ["", "Session latency P50 / P90 by type (s), and where each type was placed:"]
    for run in runs:
        parts = []
        for kind in KINDS:
            rs = [r for r in run["results"] if r.kind == kind and r.error is None]
            if not rs:
                continue
            s = [r.done - r.arrival for r in rs]
            where = Counter(r.node for r in rs)
            parts.append(f"{kind} {pct(s, .5):5.1f}/{pct(s, .9):5.1f} "
                         f"[{' '.join(f'{k}:{v}' for k, v in sorted(where.items()))}]")  # fmt: skip
        lines.append(f"  {run['policy']:14} " + " | ".join(parts))
    scans = any(r.dataset for run in runs for r in run["results"])
    if scans:
        lines += ["", "Scan sessions: data on the node at placement (no staging or wait), "
                  "sessions that staged, staging time P50 / P90 / total (s):"]  # fmt: skip
        for run in runs:
            rs = [r for r in run["results"] if r.dataset and r.error is None]
            st = [r.stage_ms / 1000 for r in rs]
            local = sum(r.stage_ms < 50 for r in rs)
            lines.append(f"  {run['policy']:14} local {local}/{len(rs)}  staged "
                         f"{sum(r.staged for r in rs)}  stage {pct(st, .5):.2f} / "
                         f"{pct(st, .9):.2f} / {sum(st):.1f}")  # fmt: skip
    if any((run.get("calls") or {}).get("admitted") for run in runs):
        lines += ["", "Tool calls placed by the scheduler (regal_calls): by reason; calls run "
                  "on another node; time copying working directories (s):"]  # fmt: skip
        for run in runs:
            adm = (run.get("calls") or {}).get("admitted") or {}
            if not adm:
                continue
            rs = [r for r in run["results"] if r.error is None]
            reasons = " ".join(f"{k}:{v}" for k, v in sorted(adm.items()))
            moved, sync = sum(r.offloaded for r in rs), sum(r.sync_s for r in rs)
            lines.append(f"  {run['policy']:14} {reasons}  offloaded {moved}  sync {sync:.1f}")
    lines += ["", "Node CPU busy (cores, mean / max of 1 s samples) and learned demand "
              "(cores; gpu = decode slots):"]  # fmt: skip
    for run in runs:
        nb = " ".join(f"{n} {m:.1f}/{x:.1f}" for n, (m, x) in sorted(run["node_busy"].items()))
        learned = " ".join(
            f"{w}={v['cores']}" + (f"/gpu {v['gpu']}" if v.get("gpu") is not None else "")
            for w, v in sorted(run["learned"].items())
        )
        lines.append(f"  {run['policy']:14} {nb}   learned: {learned or '-'}")
    errors = [
        (run["policy"], r.session, r.error) for run in runs for r in run["results"] if r.error
    ]
    lines += ["", f"Failed sessions: {len(errors)}"]
    lines += [f"  {p} {s}: {e}" for p, s, e in errors[:10]]
    lines.append(
        "Services stopped cleanly: "
        + ", ".join(f"{r['policy']}={'ok' if r['stopped_cleanly'] else 'FAIL'}" for r in runs)
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policies", default="round_robin,least_load,central_fifo,regal_noadmit,regal")
    ap.add_argument("--sessions", type=int, default=40)
    ap.add_argument("--rate", type=float, default=0.8, help="session arrivals per second")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burst-s", type=float, default=1.0, help="CPU s per process per build burst")
    ap.add_argument("--host-cpu-ms", type=float, default=4.0)
    ap.add_argument("--tpot-ms", type=float, default=12.0)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=40.0)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--worker-max-sessions", type=int, default=8,
                    help="session cap (central_fifo, regal_sesscap)")  # fmt: skip
    ap.add_argument("--kv-sessions", type=int, default=0,
                    help="regal: hard session cap per worker from KV memory (0: none)")  # fmt: skip
    ap.add_argument("--gpu-overcommit", type=float, default=2.0,
                    help="regal: expected decode slots admitted per slot")  # fmt: skip
    ap.add_argument("--reserve-cores", type=float, default=1.0)
    ap.add_argument("--prior-cores", type=float, default=1.0)
    ap.add_argument("--overcommit", type=float, default=1.0)
    ap.add_argument("--light-cores", type=float, default=1.0,
                    help="regal: heavy if tools use this many cores while running")  # fmt: skip
    ap.add_argument("--mix", default="build=0.35,debug=0.30,chat=0.35",
                    help="session type weights")  # fmt: skip
    ap.add_argument("--token-scale", type=float, default=1.0,
                    help="scale every type's reply length (GPU load)")  # fmt: skip
    ap.add_argument("--datasets", type=int, default=4, help="scan datasets (ds0, ds1, ...)")
    ap.add_argument("--dataset-mb", type=int, default=300)
    ap.add_argument("--dataset-cache-mb", type=int, default=400,
                    help="staged datasets each tool node keeps")  # fmt: skip
    ap.add_argument("--link-gbps", type=float, default=1.0,
                    help="bandwidth the scheduler assumes for fetching a dataset")  # fmt: skip
    ap.add_argument("--keep-datasets", action="store_true",
                    help="keep the generated datasets in the output directory")  # fmt: skip
    ap.add_argument("--offload-min-cores", type=float, default=1.5,
                    help="regal_calls: calls predicted to use this many cores ask the "
                    "scheduler where to run")  # fmt: skip
    ap.add_argument("--max-call-wait-s", type=float,
                    help="regal_calls: longest a call may wait for room (0: never wait; "
                    "run at home or on another node)")  # fmt: skip
    ap.add_argument("--image", default="docker.io/library/python:3.12-slim")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if (os.cpu_count() or 0) < 24:
        raise SystemExit("the emulated cluster needs 24 CPUs (see NODES)")
    os.sched_setaffinity(0, parse_cpuset(CONTROL_CPUS))

    out = args.out or ROOT / "traces" / time.strftime("place-bench-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "script.json").write_text(json.dumps({
        "model": "mock/bench",
        "replies": [{"thought": "Let me think about this. " * 80, "command": "true"}],
    }))  # fmt: skip
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
    types = {t.name: t for t in session_types(args.burst_s, mix, args.token_scale)}
    rng = random.Random(args.seed)
    data_rng = random.Random(f"data-{args.seed}")  # keeps the old schedules without scans
    t, schedule = 0.0, []
    for i in range(args.sessions):
        t += rng.expovariate(args.rate)
        kind = rng.choices(list(types), weights=[x.weight for x in types.values()])[0]
        ds = f"ds{data_rng.randrange(args.datasets)}" if types[kind].data else None
        schedule.append((f"{kind}-{i:03d}", kind, round(t, 3), ds))
    (out / "schedule.json").write_text(json.dumps(schedule, indent=1))
    if args.datasets and any(d for *_, d in schedule):
        make_datasets(out / "datasets", args.datasets, args.dataset_mb)
    else:
        args.datasets = 0  # no scan sessions: no datasets to pin

    runs = []
    for policy in args.policies.split(","):
        print(f"[bench] {policy} ...", flush=True)
        runs.append(run_policy(policy, args, out, schedule, types))
        print(report(runs[-1:], args, len(schedule)).splitlines()[3], flush=True)
    if not args.keep_datasets:
        shutil.rmtree(out / "datasets", ignore_errors=True)
    text = report(runs, args, len(schedule))
    (out / "report.txt").write_text(text)
    (out / "summary.json").write_text(
        json.dumps({"args": vars(args) | {"out": str(out)},
                    "policies": [summarize(r) for r in runs]}, indent=1)
    )  # fmt: skip
    print(text)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
