"""MCP stdio proxy that timestamps every ``tools/call``.

The harness launches this in place of the real MCP server::

    regal-mcp-proxy --session s1 -- python my_server.py --flag

It spawns the server, relays newline-delimited JSON-RPC in both directions byte for
byte, and emits one ``kind="tool"`` StepEvent per ``tools/call``. Each call is
predicted at dispatch (approach A, refined by the per-tool profile of approach C), and
the server's process tree is sampled so it also gets an observed regime (approach B),
which in turn updates the profile.

stdout carries the protocol, so this module never prints; diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from regal.classify.join import observe
from regal.classify.profile import IoSample, ProfileStore, profile_key, refine
from regal.classify.rules import predict_tool
from regal.events import Phase, Regime, StepEvent, ToolInfo
from regal.node.cgroup import container_cgroup, snapshot_cgroup
from regal.node.gpu import GpuSampler
from regal.node.procfs import TreeSnapshot
from regal.node.sampler import Sampler, tree_target
from regal.sessions import SessionTracker
from regal.sinks import EventSink, JsonlSink, SocketSink, TeeSink

# Sampler keys: the MCP server's process tree, and the extra cgroups where work runs.
HARNESS = "harness"
WORK = "work"

# Tool results can be large (file contents, test logs); asyncio's default is 64 KiB.
LINE_LIMIT = 256 * 1024 * 1024


@dataclass(slots=True)
class McpProxyConfig:
    session_id: str
    node_id: str = "node0"
    server_cmd: list[str] = field(default_factory=list)
    tool_table: dict[str, Regime] = field(default_factory=dict)
    catalog_path: Path | None = None
    # Extra cgroups whose work counts toward this server's tool calls, e.g. the
    # container a bash server reaches with `podman exec`.
    cgroups: list[Path] = field(default_factory=list)


class McpProxy:
    def __init__(
        self,
        config: McpProxyConfig,
        sink: EventSink,
        sampler: Sampler,
        sessions: SessionTracker | None = None,
        profiles: ProfileStore | None = None,
        node_agent: SocketSink | None = None,
    ) -> None:
        self.config = config
        self.sink = sink
        self.sampler = sampler
        self.sessions = sessions or SessionTracker()
        self.profiles = profiles or ProfileStore()
        self.node_agent = node_agent  # tells the node agent which calls are in flight
        self.server_pid: int | None = None
        self.catalog: dict[str, dict[str, Any]] = {}  # tool name -> MCP tool definition
        self._pending: dict[Any, StepEvent] = {}  # JSON-RPC id -> in-flight tools/call
        self._list_ids: set[Any] = set()  # ids of in-flight tools/list requests
        self._finishing: set[asyncio.Task] = set()

    async def run(
        self,
        client_in: asyncio.StreamReader,
        client_out: asyncio.StreamWriter,
    ) -> int:
        server = await asyncio.create_subprocess_exec(
            *self.config.server_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=LINE_LIMIT,
        )
        self.server_pid = server.pid
        self.sampler.watch(HARNESS, tree_target(server.pid))
        if self.config.cgroups:
            self.sampler.watch(WORK, self._cgroups_fn())
        self.sampler.start()
        try:
            to_server = asyncio.create_task(self._pump_requests(client_in, server.stdin))
            await self._pump_responses(server.stdout, client_out)
            to_server.cancel()
            code = await server.wait()
        finally:
            if server.returncode is None:
                server.terminate()
                await server.wait()
            if self._finishing:
                await asyncio.gather(*self._finishing)
            self._abandon_pending()
            self.sampler.stop()
            self.sampler.unwatch(HARNESS)
            self.sampler.unwatch(WORK)
        return code

    def _cgroups_fn(self):
        cgroups = list(self.config.cgroups)

        def snap() -> TreeSnapshot:
            total = TreeSnapshot()
            for cg in cgroups:
                total.merge(snapshot_cgroup(cg))
            return total

        return snap

    # client -> server

    async def _pump_requests(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        try:
            while line := await src.readline():
                events = self._on_client_line(line)
                dst.write(line)
                # Stamp before drain() yields, so a fast response can't overtake FORWARD.
                for ev in events:
                    ev.mark(Phase.FORWARD)
                await dst.drain()
        except (ConnectionError, BrokenPipeError):
            pass
        finally:
            # Client hung up: close the server's stdin so it can exit cleanly.
            if not dst.is_closing():
                dst.close()

    def _on_client_line(self, line: bytes) -> list[StepEvent]:
        started = []
        for msg in _messages(line):
            method = msg.get("method")
            if method == "tools/call" and "id" in msg:
                started.append(self._start_call(msg))
            elif method == "tools/list" and "id" in msg:
                self._list_ids.add(msg["id"])
            elif method == "notifications/cancelled":
                ev = self._pending.get((msg.get("params") or {}).get("requestId"))
                if ev is not None:
                    ev.tool.cancelled = True
        return started

    def _start_call(self, msg: dict[str, Any]) -> StepEvent:
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        step_idx, prev_return = self.sessions.begin_step(self.config.session_id)
        key = profile_key(name, args)
        ev = StepEvent(
            session_id=self.config.session_id,
            step_idx=step_idx,
            node_id=self.config.node_id,
            kind="tool",
            name=name,
            profile_key=key,
            pids=[self.server_pid] if self.server_pid else [],
            prev_return=prev_return,
            tool=ToolInfo(
                server=shlex.join(self.config.server_cmd),
                request_id=msg["id"],
                args_bytes=len(json.dumps(args, separators=(",", ":"))),
                args_keys=sorted(args) if isinstance(args, dict) else [],
            ),
        )
        ev.mark(Phase.RECV)
        ev.predicted = refine(
            predict_tool(name or "", self.config.tool_table), self.profiles.predict(key, name)
        )
        self._pending[msg["id"]] = ev
        if self.node_agent is not None:
            p = ev.predicted
            self.node_agent.send({
                "op": "tool_start", "session_id": ev.session_id, "step_idx": ev.step_idx,
                "profile_key": key, "regime": str(p.regime), "est_cpu_ratio": p.est_cpu_ratio,
                "est_duration_ms": p.est_duration_ms, "io_class": p.io_class,
                "est_disk_bps": p.est_disk_bps, "est_net_bps": p.est_net_bps,
                "cgroups": [str(c) for c in self.config.cgroups],
            })  # fmt: skip
        inflight = len(self._pending)
        for other in self._pending.values():
            other.tool.concurrent = max(other.tool.concurrent, inflight)
        return ev

    # server -> client

    async def _pump_responses(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        while line := await src.readline():
            done = self._on_server_line(line)
            try:
                dst.write(line)
                await dst.drain()
            except (ConnectionError, BrokenPipeError):
                return
            for ev in done:
                ret = ev.mark(Phase.RETURN)
                self.sessions.end_step(ev.session_id, ret)
                task = asyncio.create_task(self._finish(ev))
                self._finishing.add(task)
                task.add_done_callback(self._finishing.discard)

    def _on_server_line(self, line: bytes) -> list[StepEvent]:
        done = []
        for msg in _messages(line):
            if "method" in msg or "id" not in msg:
                continue  # server-initiated request or notification
            rid = msg["id"]
            if rid in self._list_ids:
                self._list_ids.discard(rid)
                self._record_catalog(msg.get("result") or {})
            ev = self._pending.pop(rid, None)
            if ev is None:
                continue
            # stdio delivers a response as one line, so first and last byte coincide.
            ev.mark(Phase.FIRST_BYTE)
            ev.stamps[Phase.LAST_BYTE] = ev.stamps[Phase.FIRST_BYTE]
            result = msg.get("result")
            ev.tool.is_error = "error" in msg or bool(
                isinstance(result, dict) and result.get("isError")
            )
            done.append(ev)
        return done

    async def _finish(self, ev: StepEvent) -> None:
        # Off the relay path: take a closing sample, classify, emit.
        if self.server_pid is not None:
            await asyncio.to_thread(self.sampler.sample_once)
            if self.config.cgroups:
                # The tool's work runs in the container cgroups; the server's own tree
                # (including the `podman exec` client) is harness overhead.
                observe(
                    ev,
                    self.sampler.samples(WORK),
                    harness_samples=self.sampler.samples(HARNESS),
                )
            else:
                observe(ev, self.sampler.samples(HARNESS))
            self._learn(ev)
        self._report_end(ev)
        self.sink.emit(ev)

    def _report_end(self, ev: StepEvent) -> None:
        if self.node_agent is None:
            return
        obs = ev.observed
        self.node_agent.send({
            "op": "tool_end", "session_id": ev.session_id, "step_idx": ev.step_idx,
            "regime": str(obs.regime) if obs else None,
            "cpu_s": obs.cpu_s if obs else None,
            "harness_cpu_s": obs.harness_cpu_s if obs else None,
            "io_class": obs.io_class if obs else None,
            "disk_bytes": obs.disk_bytes if obs else None,
            "net_bytes": obs.net_bytes if obs else None,
        })  # fmt: skip

    def _learn(self, ev: StepEvent) -> None:
        """Approach C: fold the observed label into the profile. Calls that failed at the
        protocol level, were cancelled, or overlapped others (shared samples) are skipped."""
        obs, dur = ev.observed, ev.duration_ms()
        if obs is None or dur is None or obs.regime == Regime.UNKNOWN:
            return
        if ev.tool.is_error or ev.tool.cancelled or ev.tool.concurrent > 1:
            return
        io = None
        if obs.io_class is not None:
            secs = dur / 1000
            io = IoSample(
                obs.io_class,
                None if obs.disk_bytes is None else obs.disk_bytes / secs,
                None if obs.net_bytes is None else obs.net_bytes / secs,
            )
        self.profiles.record(ev.profile_key, ev.name, obs.regime, dur, obs.cpu_ratio, io)

    def _record_catalog(self, result: dict[str, Any]) -> None:
        for tool in result.get("tools") or []:
            if isinstance(tool, dict) and tool.get("name"):
                self.catalog[tool["name"]] = tool
        if self.config.catalog_path is not None:
            self.config.catalog_path.parent.mkdir(parents=True, exist_ok=True)
            self.config.catalog_path.write_text(json.dumps(self.catalog, indent=2))

    def _abandon_pending(self) -> None:
        """Server exited with calls still in flight: emit them as errors, unclassified."""
        for ev in self._pending.values():
            ev.tool.is_error = True
            self._report_end(ev)
            self.sink.emit(ev)
        self._pending.clear()


def _messages(line: bytes) -> list[dict[str, Any]]:
    try:
        payload = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return []
    items = payload if isinstance(payload, list) else [payload]  # JSON-RPC batch
    return [m for m in items if isinstance(m, dict)]


async def _stdio() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=LINE_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    transport, protocol = await loop.connect_write_pipe(
        asyncio.streams.FlowControlMixin, sys.stdout
    )
    writer = asyncio.StreamWriter(transport, protocol, reader, loop)
    return reader, writer


def _load_tool_table(path: str | None) -> dict[str, Regime]:
    if not path:
        return {}
    return {name: Regime(r) for name, r in json.loads(Path(path).read_text()).items()}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="REGAL MCP stdio proxy", usage="%(prog)s [options] -- server_cmd [args...]"
    )
    ap.add_argument("--session", default=os.environ.get("REGAL_SESSION_ID"))
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--events", default="traces/tool_events.jsonl", help="JSONL output path")
    ap.add_argument("--catalog", help="write the tools/list catalog here (JSON)")
    ap.add_argument("--tool-table", help='JSON {"tool_name": "CPU_TOOL" | "IO_TOOL" | ...}')
    ap.add_argument(
        "--container",
        action="append",
        default=[],
        help="attribute this container's cgroup to tool calls too (repeatable)",
    )
    ap.add_argument("--cgroup", action="append", default=[], help="extra cgroup path (repeatable)")
    ap.add_argument("--container-runtime", default="podman")
    ap.add_argument("--interval-ms", type=float, default=20.0)
    ap.add_argument("--gpu", action="store_true", help="also sample NVML device utilization")
    ap.add_argument(
        "--profile", help="shared approach-C observation log (JSONL); default: in memory"
    )
    ap.add_argument("--bus", help="also publish events to this collector socket")
    ap.add_argument("--node-agent", help="report in-flight calls to this node agent socket")
    ap.add_argument("server_cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.server_cmd[1:] if args.server_cmd[:1] == ["--"] else args.server_cmd
    if not cmd:
        ap.error("missing server command after --")

    config = McpProxyConfig(
        session_id=args.session or f"mcp-{os.getpid()}",
        node_id=args.node_id,
        server_cmd=cmd,
        tool_table=_load_tool_table(args.tool_table),
        catalog_path=Path(args.catalog) if args.catalog else None,
        cgroups=[Path(c) for c in args.cgroup]
        + [container_cgroup(c, args.container_runtime) for c in args.container],
    )
    sampler = Sampler(
        interval_s=args.interval_ms / 1000,
        gpu=GpuSampler.try_create() if args.gpu else None,
    )
    sink: EventSink = JsonlSink(args.events)
    if args.bus:
        sink = TeeSink(sink, SocketSink(args.bus))
    proxy = McpProxy(
        config,
        sink,
        sampler,
        profiles=ProfileStore(args.profile),
        node_agent=SocketSink(args.node_agent) if args.node_agent else None,
    )

    async def amain() -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, _forward_signal, proxy, sig)
        reader, writer = await _stdio()
        return await proxy.run(reader, writer)

    sys.exit(asyncio.run(amain()))


def _forward_signal(proxy: McpProxy, sig: int) -> None:
    if proxy.server_pid is not None:
        try:
            os.kill(proxy.server_pid, sig)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    main()
