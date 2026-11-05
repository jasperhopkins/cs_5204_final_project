"""Node agent: per-node resource headroom and in-flight tool load, for tool placement.

    regal-node-agent --port 9100 --socket /run/regal/node.sock

Serves ``GET /metrics`` (Prometheus text) and ``GET /v1/node`` (the same values as
JSON, for a router that reads the agent directly). Values are averaged over a sliding
window (``--window``, default 10 s) of samples taken every ``--interval`` seconds:

* CPU: cores, busy and free cores, PSI.
* Memory: total and available bytes, PSI.
* I/O: PSI, and per disk the throughput, IOPS, average latency per request, average
  queue depth, and busy fraction.
* Network: per physical interface rx/tx throughput and link speed.
* Tools: calls in flight on this node by predicted regime, the CPU cores they are
  expected to use, and their expected remaining time; in flight by predicted bandwidth
  class, with the disk and network throughput they are expected to use; completed calls
  by observed regime and bandwidth class, with their work and harness CPU seconds and
  the disk and network bytes they moved.
* Sandboxes: each session's container PSI and CPU-quota throttling.

The kernel's own PSI averages (``avg10``, ``avg60``) are exported as is, as fractions.

MCP proxies report calls over a Unix socket (``regal-mcp-proxy --node-agent SOCK``),
one JSON line per message::

    {"op": "tool_start", "session_id", "step_idx", "profile_key", "regime",
     "est_cpu_ratio", "est_duration_ms", "io_class", "est_disk_bps", "est_net_bps",
     "cgroups": [...]}
    {"op": "tool_end", "session_id", "step_idx", "regime", "cpu_s", "harness_cpu_s",
     "io_class", "disk_bytes", "net_bytes"}

A call counts as in flight from its start until its end message or until its proxy's
connection closes, so a crashed proxy can't leave phantom load behind. Calls that have
started but whose work hasn't shown up in CPU usage yet are why the expected cores are
exported next to the measured ones.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import socket
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from regal.events import IoClass, Regime
from regal.node import cgroup
from regal.node.host import (
    PROC,
    SYS,
    CpuTimes,
    DiskStats,
    NetStats,
    read_cpu,
    read_diskstats,
    read_meminfo,
    read_net,
    read_pressure,
)

RESOURCES = ("cpu", "io", "memory")
# Expected cores of a call whose profile has no CPU ratio yet. UNKNOWN is budgeted
# like CPU_TOOL: underestimating a CPU-bound call is the costlier mistake.
DEFAULT_CORES = {Regime.CPU_TOOL: 1.0, Regime.IO_TOOL: 0.1, Regime.UNKNOWN: 1.0}
# Bandwidth classes of in-flight calls; "unknown" is a call with no class predicted yet.
IO_CLASSES = (*(str(c) for c in IoClass), "unknown")


@dataclass(slots=True)
class HostSample:
    mono_s: float
    cpu: CpuTimes
    disks: dict[str, DiskStats]
    net: dict[str, NetStats]


class HostWindow:
    """Recent host samples; rates are taken between the oldest and newest."""

    def __init__(self, window_s: float = 10.0, proc: Path = PROC, sys: Path = SYS) -> None:
        self.window_s = window_s
        self.proc, self.sys = proc, sys
        self.samples: deque[HostSample] = deque()

    def sample(self) -> None:
        now = time.monotonic()
        self.samples.append(
            HostSample(
                now,
                read_cpu(self.proc),
                read_diskstats(self.proc, self.sys),
                read_net(self.proc, self.sys),
            )
        )
        # Keep one sample at or beyond the window edge as the baseline.
        while len(self.samples) > 2 and now - self.samples[1].mono_s >= self.window_s:
            self.samples.popleft()

    def rates(self) -> dict[str, Any] | None:
        if len(self.samples) < 2:
            return None
        a, b = self.samples[0], self.samples[-1]
        dt = b.mono_s - a.mono_s
        dtotal = b.cpu.total - a.cpu.total
        busy = b.cpu.cores * (b.cpu.busy - a.cpu.busy) / dtotal if dtotal > 0 else 0.0
        disks = {}
        for name, d1 in b.disks.items():
            d0 = a.disks.get(name)
            if d0 is None:
                continue
            ops = (d1.reads - d0.reads) + (d1.writes - d0.writes)
            ms = (d1.read_ms - d0.read_ms) + (d1.write_ms - d0.write_ms)
            disks[name] = {
                "read_bytes_per_s": (d1.read_bytes - d0.read_bytes) / dt,
                "write_bytes_per_s": (d1.write_bytes - d0.write_bytes) / dt,
                "iops": ops / dt,
                "await_s": ms / ops / 1000 if ops else 0.0,
                "queue_depth": (d1.weighted_ms - d0.weighted_ms) / (dt * 1000),
                "busy": min(1.0, (d1.io_ms - d0.io_ms) / (dt * 1000)),
                "in_flight": d1.in_flight,
            }
        net = {}
        for name, n1 in b.net.items():
            n0 = a.net.get(name)
            if n0 is None:
                continue
            net[name] = {
                "rx_bytes_per_s": (n1.rx_bytes - n0.rx_bytes) / dt,
                "tx_bytes_per_s": (n1.tx_bytes - n0.tx_bytes) / dt,
                "speed_bytes_per_s": n1.speed_bps,
            }
        return {
            "window_s": dt,
            "cpu": {"cores": b.cpu.cores, "busy_cores": busy, "free_cores": b.cpu.cores - busy},
            "disks": disks,
            "net": net,
        }


@dataclass(slots=True)
class InflightCall:
    session_id: str
    step_idx: int
    profile_key: str | None
    regime: Regime
    est_cores: float
    est_duration_s: float | None
    started_s: float
    io_class: str = "unknown"
    est_disk_bps: float = 0.0
    est_net_bps: float = 0.0


@dataclass(slots=True)
class Sandbox:
    conn: int
    cgroups: list[Path]


@dataclass
class ToolRegistry:
    """Tool calls in flight on this node, plus totals of the finished ones."""

    calls: dict[tuple[int, str, int], InflightCall] = field(default_factory=dict)
    sandboxes: dict[str, Sandbox] = field(default_factory=dict)
    completed: Counter[str] = field(default_factory=Counter)
    completed_io: Counter[str] = field(default_factory=Counter)
    work_cpu_s: float = 0.0
    harness_cpu_s: float = 0.0
    disk_bytes: int = 0
    net_bytes: int = 0
    sys: Path = SYS

    def handle(self, conn: int, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        key = (conn, str(msg.get("session_id")), int(msg.get("step_idx", -1)))
        if op == "tool_start":
            regime = Regime(msg.get("regime") or Regime.UNKNOWN)
            ratio, dur = msg.get("est_cpu_ratio"), msg.get("est_duration_ms")
            self.calls[key] = InflightCall(
                session_id=key[1],
                step_idx=key[2],
                profile_key=msg.get("profile_key"),
                regime=regime,
                est_cores=ratio if ratio is not None else DEFAULT_CORES.get(regime, 1.0),
                est_duration_s=None if dur is None else dur / 1000,
                started_s=time.monotonic(),
                io_class=msg.get("io_class") or "unknown",
                est_disk_bps=msg.get("est_disk_bps") or 0.0,
                est_net_bps=msg.get("est_net_bps") or 0.0,
            )
            if msg.get("cgroups"):
                self.sandboxes[key[1]] = Sandbox(conn, [self._host_path(c) for c in msg["cgroups"]])
        elif op == "tool_end":
            if self.calls.pop(key, None) is None:
                return
            self.completed[str(msg.get("regime") or Regime.UNKNOWN)] += 1
            self.work_cpu_s += msg.get("cpu_s") or 0.0
            self.harness_cpu_s += msg.get("harness_cpu_s") or 0.0
            self.completed_io[msg.get("io_class") or "unknown"] += 1
            self.disk_bytes += msg.get("disk_bytes") or 0
            self.net_bytes += msg.get("net_bytes") or 0

    def drop(self, conn: int) -> None:
        """A proxy disconnected: its calls are over and its sandbox is gone."""
        for key in [k for k in self.calls if k[0] == conn]:
            del self.calls[key]
        for sid in [s for s, sb in self.sandboxes.items() if sb.conn == conn]:
            del self.sandboxes[sid]

    def _host_path(self, path: str) -> Path:
        """Proxies report host paths under /sys; read them under this agent's sys root."""
        p = Path(path)
        return self.sys / p.relative_to("/sys") if p.is_relative_to("/sys") else p

    def inflight(self) -> dict[str, dict[str, float]]:
        now = time.monotonic()
        out = {
            str(r): {"count": 0, "expected_cores": 0.0, "expected_remaining_s": 0.0}
            for r in DEFAULT_CORES
        }
        for c in self.calls.values():
            o = out.setdefault(
                str(c.regime), {"count": 0, "expected_cores": 0.0, "expected_remaining_s": 0.0}
            )
            o["count"] += 1
            o["expected_cores"] += c.est_cores
            if c.est_duration_s is not None:
                o["expected_remaining_s"] += max(0.0, c.est_duration_s - (now - c.started_s))
        return out

    def inflight_io(self) -> dict[str, dict[str, float]]:
        """In-flight calls by predicted bandwidth class, with their expected throughput:
        the bandwidth demand a placement decision adds to, next to the measured rates."""
        out = {c: {"count": 0, "expected_disk_bps": 0.0, "expected_net_bps": 0.0}
               for c in IO_CLASSES}  # fmt: skip
        for c in self.calls.values():
            o = out.setdefault(
                c.io_class, {"count": 0, "expected_disk_bps": 0.0, "expected_net_bps": 0.0}
            )
            o["count"] += 1
            o["expected_disk_bps"] += c.est_disk_bps
            o["expected_net_bps"] += c.est_net_bps
        return out

    def sandbox_state(self) -> dict[str, dict[str, Any]]:
        out = {}
        for sid, sb in self.sandboxes.items():
            pressure: dict[str, dict[str, dict[str, float]]] = {}
            throttled = None
            for cg in sb.cgroups:
                for res in RESOURCES:
                    for kind, vals in _psi(cgroup.read_pressure(cg, res)).items():
                        cur = pressure.setdefault(res, {}).setdefault(kind, {})
                        for k, v in vals.items():
                            cur[k] = max(cur.get(k, 0.0), v)
                t = cgroup.read_throttle(cg)
                if t is not None:
                    throttled = (throttled or 0.0) + t[1]
            out[sid] = {"pressure": pressure, "cpu_throttled_s": throttled}
        return out


def _psi(raw: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Kernel PSI percentages as fractions; only the averages a router can use."""
    return {
        kind: {k: vals[k] / 100 for k in ("avg10", "avg60") if k in vals}
        for kind, vals in raw.items()
    }


class NodeAgent:
    def __init__(
        self,
        node_id: str,
        window_s: float = 10.0,
        proc: Path = PROC,
        sys: Path = SYS,
    ) -> None:
        self.node_id = node_id
        self.proc = proc
        self.host = HostWindow(window_s, proc, sys)
        self.tools = ToolRegistry(sys=sys)
        self._conns = 0

    def state(self) -> dict[str, Any]:
        rates = self.host.rates() or {"window_s": 0.0, "cpu": {}, "disks": {}, "net": {}}
        mem = read_meminfo(self.proc)
        psi = {res: _psi(read_pressure(res, self.proc)) for res in RESOURCES}
        return {
            "node_id": self.node_id,
            "window_s": rates["window_s"],
            "cpu": rates["cpu"] | {"pressure": psi["cpu"]},
            "memory": {
                "total_bytes": mem.get("MemTotal"),
                "available_bytes": mem.get("MemAvailable"),
                "pressure": psi["memory"],
            },
            "io": {"pressure": psi["io"], "disks": rates["disks"]},
            "net": rates["net"],
            "tools": {
                "inflight": self.tools.inflight(),
                "inflight_io": self.tools.inflight_io(),
                "completed": dict(self.tools.completed),
                "completed_io": dict(self.tools.completed_io),
                "work_cpu_s": self.tools.work_cpu_s,
                "harness_cpu_s": self.tools.harness_cpu_s,
                "disk_bytes": self.tools.disk_bytes,
                "net_bytes": self.tools.net_bytes,
            },
            "sandboxes": self.tools.sandbox_state(),
        }

    def handle_line(self, conn: int, line: bytes) -> None:
        try:
            msg = json.loads(line)
            if isinstance(msg, dict):
                self.tools.handle(conn, msg)
        except (ValueError, TypeError, UnicodeDecodeError):
            pass

    async def serve_socket(self, path: Path) -> asyncio.Server:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)  # stale socket from a previous run

        async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            self._conns += 1
            conn = self._conns
            try:
                while line := await reader.readline():
                    self.handle_line(conn, line)
            except (ConnectionError, ValueError):
                pass
            finally:
                self.tools.drop(conn)
                writer.close()

        server = await asyncio.start_unix_server(client, path=str(path))
        # Proxies run as the agent's user on a bare node; in Kubernetes they share the
        # socket through a hostPath directory.
        os.chmod(path, 0o660)
        return server

    def app(self) -> Starlette:
        async def metrics(_: Request) -> PlainTextResponse:
            return PlainTextResponse(
                render_prometheus(self.state()), media_type="text/plain; version=0.0.4"
            )

        async def node(_: Request) -> JSONResponse:
            return JSONResponse(self.state())

        async def healthz(_: Request) -> PlainTextResponse:
            return PlainTextResponse("ok")

        return Starlette(
            routes=[
                Route("/metrics", metrics),
                Route("/v1/node", node),
                Route("/healthz", healthz),
            ]
        )


def render_prometheus(state: dict[str, Any]) -> str:
    lines: list[str] = []

    def metric(name: str, kind: str, help_: str, samples: list[tuple[dict, Any]]) -> None:
        samples = [(labels, v) for labels, v in samples if v is not None]
        if not samples:
            return
        lines.append(f"# HELP {name} {help_}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, v in samples:
            lab = ",".join(f'{k}="{_escape(str(x))}"' for k, x in labels.items())
            lines.append(f"{name}{{{lab}}} {_num(v)}" if lab else f"{name} {_num(v)}")

    def psi(pressure: dict[str, dict[str, float]], **labels: str) -> list[tuple[dict, float]]:
        return [
            (labels | {"kind": kind, "window": k.removeprefix("avg") + "s"}, v)
            for kind, vals in pressure.items()
            for k, v in vals.items()
        ]

    cpu, mem, disks, tools = state["cpu"], state["memory"], state["io"]["disks"], state["tools"]
    metric(
        "regal_node_window_seconds", "gauge", "Span of the rate window.", [({}, state["window_s"])]
    )
    metric("regal_node_cpu_cores", "gauge", "Logical CPUs.", [({}, cpu.get("cores"))])
    metric(
        "regal_node_cpu_busy_cores",
        "gauge",
        "CPUs busy (not idle or iowait), averaged.",
        [({}, cpu.get("busy_cores"))],
    )
    metric(
        "regal_node_cpu_free_cores",
        "gauge",
        "Cores minus busy cores.",
        [({}, cpu.get("free_cores"))],
    )
    metric("regal_node_memory_total_bytes", "gauge", "MemTotal.", [({}, mem["total_bytes"])])
    metric(
        "regal_node_memory_available_bytes",
        "gauge",
        "MemAvailable.",
        [({}, mem["available_bytes"])],
    )
    metric(
        "regal_node_pressure_ratio",
        "gauge",
        "Kernel PSI average: share of time tasks stalled on the resource.",
        [s for res in RESOURCES for s in psi(state[res]["pressure"], resource=res)],
    )
    for key, name, help_ in [
        ("read_bytes_per_s", "read_bytes_per_second", "Disk read throughput."),
        ("write_bytes_per_s", "write_bytes_per_second", "Disk write throughput."),
        ("iops", "iops", "Completed disk requests per second."),
        ("await_s", "await_seconds", "Average latency per completed request, queueing included."),
        ("queue_depth", "queue_depth", "Average requests in flight."),
        ("busy", "busy_ratio", "Share of time with a request in flight (saturates early on SSDs)."),
    ]:
        metric(
            f"regal_node_disk_{name}",
            "gauge",
            help_,
            [({"device": d}, v[key]) for d, v in disks.items()],
        )
    net = state["net"]
    metric(
        "regal_node_net_rx_bytes_per_second",
        "gauge",
        "Receive throughput.",
        [({"interface": n}, v["rx_bytes_per_s"]) for n, v in net.items()],
    )
    metric(
        "regal_node_net_tx_bytes_per_second",
        "gauge",
        "Transmit throughput.",
        [({"interface": n}, v["tx_bytes_per_s"]) for n, v in net.items()],
    )
    metric(
        "regal_node_net_speed_bytes_per_second",
        "gauge",
        "Link speed.",
        [({"interface": n}, v["speed_bytes_per_s"]) for n, v in net.items()],
    )
    inflight = tools["inflight"]
    metric(
        "regal_tool_inflight",
        "gauge",
        "Tool calls in flight, by predicted regime.",
        [({"regime": r}, v["count"]) for r, v in inflight.items()],
    )
    metric(
        "regal_tool_inflight_expected_cores",
        "gauge",
        "CPU cores the in-flight calls are expected to use.",
        [({"regime": r}, v["expected_cores"]) for r, v in inflight.items()],
    )
    metric(
        "regal_tool_inflight_expected_remaining_seconds",
        "gauge",
        "Sum of expected remaining time of in-flight calls with a duration estimate.",
        [({"regime": r}, v["expected_remaining_s"]) for r, v in inflight.items()],
    )
    inflight_io = tools["inflight_io"]
    metric(
        "regal_tool_inflight_by_io_class",
        "gauge",
        "Tool calls in flight, by predicted bandwidth class.",
        [({"io_class": c}, v["count"]) for c, v in inflight_io.items()],
    )
    metric(
        "regal_tool_inflight_expected_disk_bytes_per_second",
        "gauge",
        "Disk throughput the in-flight calls are expected to use.",
        [({"io_class": c}, v["expected_disk_bps"]) for c, v in inflight_io.items()],
    )
    metric(
        "regal_tool_inflight_expected_net_bytes_per_second",
        "gauge",
        "Network throughput the in-flight calls are expected to use.",
        [({"io_class": c}, v["expected_net_bps"]) for c, v in inflight_io.items()],
    )
    metric(
        "regal_tool_calls_by_io_class_total",
        "counter",
        "Finished tool calls, by observed bandwidth class.",
        [({"io_class": c}, n) for c, n in tools["completed_io"].items()],
    )
    metric(
        "regal_tool_disk_bytes_total",
        "counter",
        "Disk bytes moved by finished calls (sandbox cgroup, dirty page cache included).",
        [({}, tools["disk_bytes"])],
    )
    metric(
        "regal_tool_net_bytes_total",
        "counter",
        "Network bytes moved by finished calls (sandbox network namespace).",
        [({}, tools["net_bytes"])],
    )
    metric(
        "regal_tool_calls_total",
        "counter",
        "Finished tool calls, by observed regime.",
        [({"regime": r}, n) for r, n in tools["completed"].items()],
    )
    metric(
        "regal_tool_work_cpu_seconds_total",
        "counter",
        "CPU seconds of finished calls' work (sandbox cgroup).",
        [({}, tools["work_cpu_s"])],
    )
    metric(
        "regal_tool_harness_cpu_seconds_total",
        "counter",
        "CPU seconds of the tool harness (MCP server, podman exec client).",
        [({}, tools["harness_cpu_s"])],
    )
    sb = state["sandboxes"]
    metric(
        "regal_sandbox_pressure_ratio",
        "gauge",
        "PSI average of a session's sandbox.",
        [
            s
            for sid, v in sb.items()
            for res, p in v["pressure"].items()
            for s in psi(p, session=sid, resource=res)
        ],
    )
    metric(
        "regal_sandbox_cpu_throttled_seconds_total",
        "counter",
        "Time a session's sandbox was throttled by its CPU quota.",
        [({"session": sid}, v["cpu_throttled_s"]) for sid, v in sb.items()],
    )
    return "\n".join(lines) + "\n"  # fmt: skip


def _num(v: float) -> str:
    """Exact integers (byte counts) stay exact; other values get 6 significant digits."""
    v = float(v)
    return str(int(v)) if v.is_integer() and abs(v) < 2**53 else f"{v:.6g}"


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class _Server(uvicorn.Server):
    """uvicorn re-raises the signal after shutdown, which would kill the process before
    the socket is cleaned up; main() installs its own handlers instead."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--socket", type=Path, default=Path("traces/node.sock"),
                    help="Unix socket the MCP proxies report tool calls to")  # fmt: skip
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    ap.add_argument("--window", type=float, default=10.0, help="rate window, seconds")
    ap.add_argument("--proc", type=Path, default=PROC, help="host /proc mount")
    ap.add_argument("--sys", type=Path, default=SYS, help="host /sys mount")
    args = ap.parse_args()
    agent = NodeAgent(args.node_id, args.window, args.proc, args.sys)

    async def sample_loop() -> None:
        while True:
            await asyncio.to_thread(agent.host.sample)
            await asyncio.sleep(args.interval)

    async def amain() -> None:
        unix = await agent.serve_socket(args.socket)
        sampler = asyncio.create_task(sample_loop())
        server = _Server(
            uvicorn.Config(agent.app(), host=args.host, port=args.port, log_level="warning")
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, server.handle_exit, sig, None)
        try:
            await server.serve()  # returns on SIGINT/SIGTERM
        finally:
            sampler.cancel()
            unix.close()
            args.socket.unlink(missing_ok=True)

    asyncio.run(amain())


if __name__ == "__main__":
    main()
