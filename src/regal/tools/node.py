"""Tool node: session sandboxes on this node, each behind an MCP Streamable HTTP endpoint.

    regal-tool-node --port 9200 [--profile P] [--bus SOCK] [--node-agent SOCK]

A harness on another node asks for a sandbox, uploads its task files, and then sends
MCP requests over HTTP. For every sandbox the tool node runs a rootless Podman
container and an unchanged ``regal-mcp-proxy --container <id> -- bash_server``, and
bridges the proxy's stdio to HTTP. The proxy has to run here because it samples the
container's cgroup; its events, the approach-C profile, the event bus and the node
agent are all node-local, exactly as when the harness runs on this node.

Endpoints (JSON unless noted):

    POST   /v1/sandboxes                 create {session, image, cwd, cpus, memory,
                                         network, env, interpreter}
    GET    /v1/sandboxes                 list
    GET    /v1/node                      load: cores, busy cores, sandboxes (for placement)
    GET    /v1/sandboxes/{id}            one sandbox, live or retired, with its CPU use
    PUT    /v1/sandboxes/{id}/files      tar archive body, extracted at ?path= (default cwd)
    POST   /v1/sandboxes/{id}/mcp        MCP Streamable HTTP (JSON responses only)
    POST   /v1/sandboxes/{id}/exec       untraced command, for graders {command, cwd, timeout}
    GET    /v1/sandboxes/{id}/events     the sandbox's tool StepEvents (JSONL)
    GET    /v1/sandboxes/{id}/catalog    its tools/list catalog
    DELETE /v1/sandboxes/{id}            stop the proxy, remove the container
    GET    /v1/sandboxes/{id}/manifest   files under cwd: {path: [size, mtime]}   (peers)
    POST   /v1/sandboxes/{id}/pack       {paths} -> tar of those files under cwd   (peers)
    PUT    /v1/sandboxes/{id}/tree       tar archive body, extracted under cwd      (peers)
    POST   /v1/sandboxes/{id}/remove     {paths}: delete those files under cwd      (peers)
    GET    /v1/datasets                  datasets held here (pinned and staged)
    GET    /v1/datasets/{name}           one dataset, 404 if not held
    PUT    /v1/datasets/{name}           tar archive body: stage a dataset here
    GET    /healthz

**D1 signals.** Each sandbox's proxy reports its calls to the tool node's own socket
(the node-agent protocol; relayed to the real node agent with ``--node-agent``), so
``GET /v1/node`` carries the cores that calls in flight are *predicted* to use, and each
sandbox carries its tool steps by observed regime and bandwidth class (``d1``). The
scheduler learns from these (:mod:`regal.tools.d1`).

**Datasets** (D3b, :mod:`regal.tools.datasets`): a sandbox created with
``datasets: [name]`` gets each one mounted read-only at ``/data/<name>``. Pinned ones come
from ``--dataset NAME=PATH``; others are staged by harnesses and cached up to
``--dataset-cache`` bytes.

**Tool calls** (:mod:`regal.tools.offload`): with ``--scheduler URL``, a tool call D1
predicts to be heavy is first put to the scheduler, which may hold it until there is CPU
for it (call-level admission) or send it to a *satellite* of the sandbox on another node
that holds the session's datasets, for sandboxes created with ``offload: true``. The
working directory is copied over and back around such a call with the peer endpoints
above. Every single-call MCP response carries ``x-regal-call-cpu-s``, the container CPU
the call used, and ``x-regal-ran-on``, the tool node it ran on.

With ``--cpuset``, every sandbox is pinned to those CPUs (``podman run --cpuset-cpus``),
so several tool nodes on one host behave like separate nodes for CPU contention, and
the node reports its cores as the size of that set. Each sandbox's CPU use is read from
its container cgroup (``cpu.stat``) once a second; ``GET /v1/node`` reports the cores
the node's sandboxes kept busy over the last ``LOAD_WINDOW_S`` seconds.

Events and the catalog stay readable after DELETE (the proxy writes its last events
while it shuts down), for the most recent ``RETIRED_KEEP`` sandboxes.

Safety: the node, not the client, decides sandbox policy. Clients cannot pass raw
``podman run`` arguments; the network is off unless the node allows it, CPUs and
memory are capped, images are allow-listed, idle sandboxes are reaped, and an
optional bearer token guards every endpoint except ``/healthz``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from regal.classify.profile import profile_key
from regal.node.cgroup import container_cgroup
from regal.tools.d1 import D1Tracker
from regal.tools.datasets import NAME as DATASET_NAME
from regal.tools.datasets import DatasetError, DatasetStore
from regal.tools.offload import (
    Decision,
    Offloader,
    OffloadUnavailable,
    manifest,
    merge_d1,
    pack,
    remove,
    unpack,
)

DEFAULT_IMAGE = "docker.io/library/python:3.12-slim"
LINE_LIMIT = 256 * 1024 * 1024  # same as the MCP proxy: tool results can be large
RETIRED_KEEP = 256
LOAD_WINDOW_S = 5.0

_SESSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MEMORY = re.compile(r"^(\d+)([kmg]?)b?$", re.IGNORECASE)
_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}


class BadRequest(ValueError):
    pass


def parse_cpuset(value: str) -> set[int]:
    """``"8-11,14"`` -> {8, 9, 10, 11, 14}, the format of cgroup ``cpuset.cpus``."""
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _cgroup_cpu_s(cg: Path) -> float | None:
    try:
        for line in (cg / "cpu.stat").read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "usage_usec":
                return int(value) / 1e6
    except (OSError, ValueError):
        return None
    return None


def parse_memory(value: str | int) -> int:
    if isinstance(value, int):
        return value
    m = _MEMORY.match(str(value).strip())
    if not m:
        raise BadRequest(f"bad memory size {value!r}")
    return int(m.group(1)) * _UNITS[m.group(2).lower()]


@dataclass(slots=True)
class NodePolicy:
    runtime: str = "podman"
    images: list[str] = field(default_factory=lambda: [DEFAULT_IMAGE])  # empty = any
    allow_network: bool = False
    max_cpus: float = 4.0
    max_memory: int = 8 << 30
    max_sandboxes: int = 16
    idle_timeout_s: float = 1800.0
    container_timeout: str = "2h"
    max_upload_bytes: int = 512 << 20
    max_exec_timeout_s: int = 600
    cpuset: str | None = None  # pin every sandbox to these CPUs

    def cores(self) -> int:
        return len(parse_cpuset(self.cpuset)) if self.cpuset else (os.cpu_count() or 1)


@dataclass(slots=True)
class ProxyOptions:
    """Node-local options for each sandbox's regal-mcp-proxy."""

    node_id: str = field(default_factory=socket.gethostname)
    profile: str | None = None
    bus: str | None = None
    node_agent: str | None = None
    interval_ms: float | None = None

    def args(self) -> list[str]:
        out = ["--node-id", self.node_id]
        for flag, value in (
            ("--profile", self.profile),
            ("--bus", self.bus),
            ("--node-agent", self.node_agent),
            ("--interval-ms", self.interval_ms),
        ):
            if value is not None:
                out += [flag, str(value)]
        return out


@dataclass(slots=True)
class SandboxSpec:
    session: str
    image: str = DEFAULT_IMAGE
    cwd: str = "/work"
    cpus: float = 4.0
    memory: int = 4 << 30
    network: bool = False
    env: dict[str, str] = field(default_factory=dict)
    interpreter: list[str] = field(default_factory=lambda: ["bash", "-lc"])
    datasets: list[str] = field(default_factory=list)  # mounted read-only at /data/<name>
    # tool calls may run on other nodes; the session's state is under cwd (see offload)
    offload: bool = False

    @classmethod
    def parse(cls, body: Any, policy: NodePolicy) -> SandboxSpec:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise BadRequest(f"unknown fields: {sorted(unknown)}")
        spec = cls(session=str(body.get("session", "")))
        if not _SESSION.match(spec.session):
            raise BadRequest("session must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
        spec.image = str(body.get("image", DEFAULT_IMAGE))
        if policy.images and spec.image not in policy.images:
            raise BadRequest(f"image {spec.image!r} is not allowed on this node")
        spec.cwd = str(body.get("cwd", spec.cwd))
        if not spec.cwd.startswith("/"):
            raise BadRequest("cwd must be absolute")
        try:
            spec.cpus = float(body.get("cpus", spec.cpus))
        except (TypeError, ValueError):
            raise BadRequest("cpus must be a number") from None
        if not 0 < spec.cpus <= policy.max_cpus:
            raise BadRequest(f"cpus must be in (0, {policy.max_cpus}]")
        spec.memory = parse_memory(body.get("memory", spec.memory))
        if not 64 << 20 <= spec.memory <= policy.max_memory:
            raise BadRequest(f"memory must be between 64m and {policy.max_memory} bytes")
        spec.network = bool(body.get("network", False))
        if spec.network and not policy.allow_network:
            raise BadRequest("this node does not allow sandboxes with network access")
        env = body.get("env") or {}
        if not isinstance(env, dict) or not all(
            isinstance(k, str) and _ENV_KEY.match(k) and isinstance(v, str) for k, v in env.items()
        ):
            raise BadRequest("env must map variable names to strings")
        spec.env = env
        interp = body.get("interpreter", spec.interpreter)
        if not (isinstance(interp, list) and interp and all(isinstance(a, str) for a in interp)):
            raise BadRequest("interpreter must be a non-empty list of strings")
        spec.interpreter = interp
        sets = body.get("datasets") or []
        if not (isinstance(sets, list) and all(isinstance(d, str) and DATASET_NAME.match(d)
                                               for d in sets)):  # fmt: skip
            raise BadRequest("datasets must be a list of dataset names")
        spec.datasets = list(dict.fromkeys(sets))
        spec.offload = bool(body.get("offload", False))
        return spec


async def _run(*argv: str, stdin: bytes | None = None, timeout: float = 120) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode, out.decode("utf-8", "replace")


class Sandbox:
    """One container plus its MCP proxy, with the proxy's stdio bridged to requests."""

    def __init__(self, sid: str, spec: SandboxSpec, container: str, out_dir: Path) -> None:
        self.id = sid
        self.spec = spec
        self.container = container
        self.dir = out_dir
        self.events_path = out_dir / "tool_events.jsonl"
        self.catalog_path = out_dir / "tool_catalog.json"
        self.created = time.time()
        self.last_used = time.monotonic()
        self.proc: asyncio.subprocess.Process | None = None
        self._pending: dict[Any, asyncio.Future] = {}
        self._write_lock = asyncio.Lock()
        self._reader: asyncio.Task | None = None
        self.dead: str | None = None
        self.cgroup: Path | None = None
        self.cpu_s = 0.0  # container CPU seconds, last read
        self.tool_s = 0.0  # wall seconds spent in tools/call requests
        self.closed: float | None = None  # wall time of DELETE
        # calls run on other nodes (satellites): counts, transfer, and their usage
        self.offloads = {"calls": 0, "push_bytes": 0, "pull_bytes": 0, "sync_s": 0.0,
                         "satellites": 0, "fallbacks": 0}  # fmt: skip
        self.remote_cpu_s = 0.0
        self.remote_d1: dict[str, Any] | None = None

    def read_cpu(self) -> float:
        if self.cgroup is not None and (v := _cgroup_cpu_s(self.cgroup)) is not None:
            self.cpu_s = v
        return self.cpu_s

    async def start_proxy(self, runtime: str, opts: ProxyOptions) -> None:
        py = sys.executable
        argv = [
            py, "-m", "regal.proxy.mcp_proxy",
            "--session", self.spec.session,
            "--events", str(self.events_path),
            "--catalog", str(self.catalog_path),
            "--container", self.container,
            "--container-runtime", runtime,
            *opts.args(),
            "--",
            py, "-m", "regal.tools.bash_server",
            "--container", self.container,
            "--runtime", runtime,
            "--interpreter", shlex.join(self.spec.interpreter),
            *(a for k, v in self.spec.env.items() for a in ("--env", f"{k}={v}")),
        ]  # fmt: skip
        # stderr is inherited, so a proxy traceback shows up in the tool node's log.
        self.proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=LINE_LIMIT,
        )
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while line := await self.proc.stdout.readline():
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                for msg in payload if isinstance(payload, list) else [payload]:
                    # Responses only; server notifications and requests have nowhere to go
                    # without an SSE stream, and the bash server sends none.
                    if isinstance(msg, dict) and "id" in msg and "method" not in msg:
                        fut = self._pending.pop(msg["id"], None)
                        if fut is not None and not fut.done():
                            fut.set_result(msg)
        finally:
            self.dead = f"MCP proxy exited (code {await self.proc.wait()})"
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError(self.dead))
            self._pending.clear()

    async def send(self, msg: dict[str, Any]) -> asyncio.Future | None:
        """Write one message to the proxy. For a request, returns the future of its
        response."""
        if self.dead or self.proc is None or self.proc.stdin is None:
            raise RuntimeError(self.dead or "sandbox is not running")
        self.last_used = time.monotonic()
        fut = None
        if "method" in msg and "id" in msg:
            key = msg["id"]
            if key in self._pending:
                raise BadRequest(f"request id {key!r} is already in flight")
            fut = asyncio.get_running_loop().create_future()
            self._pending[key] = fut
        async with self._write_lock:
            self.proc.stdin.write(json.dumps(msg, separators=(",", ":")).encode() + b"\n")
            await self.proc.stdin.drain()
        return fut

    async def close(self, runtime: str) -> None:
        if self.proc is not None and self.proc.returncode is None:
            # EOF on stdin: the proxy stops its server, writes its last events, and exits.
            with contextlib.suppress(ConnectionError, BrokenPipeError):
                self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), 15)
            except TimeoutError:
                self.proc.terminate()
                await self.proc.wait()
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)
        self.read_cpu()  # last reading, before the cgroup goes away
        self.closed = time.time()
        await _run(runtime, "rm", "-f", "-t", "0", self.container, timeout=60)

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session": self.spec.session,
            "image": self.spec.image,
            "cwd": self.spec.cwd,
            "cpus": self.spec.cpus,
            "memory": self.spec.memory,
            "network": self.spec.network,
            "container": self.container,
            "created": self.created,
            "idle_s": round(time.monotonic() - self.last_used, 1),
            "alive": self.dead is None and self.closed is None,
            "cpu_s": round(self.cpu_s, 3),
            "tool_s": round(self.tool_s, 3),
            "active_s": round((self.closed or time.time()) - self.created, 3),
            "mcp": f"/v1/sandboxes/{self.id}/mcp",
        }


class ToolNode:
    def __init__(
        self,
        policy: NodePolicy,
        proxy: ProxyOptions,
        out_dir: Path,
        token: str | None = None,
        datasets: DatasetStore | None = None,
        offload: Offloader | None = None,
    ) -> None:
        self.offload = offload
        self.policy = policy
        self.proxy = proxy
        self.out_dir = out_dir
        self.token = token
        self.datasets = datasets or DatasetStore()
        # The proxies report calls here; the tool node relays them to the node agent.
        self.d1 = D1Tracker(upstream=proxy.node_agent)
        self._sock_dir = Path(tempfile.mkdtemp(prefix="regal-tn-"))  # short: AF_UNIX limit
        self.d1_socket = self._sock_dir / "d1.sock"
        self._proxy_opts = replace(proxy, node_agent=str(self.d1_socket))
        self.sandboxes: dict[str, Sandbox] = {}
        self.retired: OrderedDict[str, Sandbox] = OrderedDict()
        self._reserved = 0  # creates in progress, counted against max_sandboxes
        # (monotonic time, cumulative CPU seconds of all sandboxes ever) samples
        self._cpu_samples: list[tuple[float, float]] = []
        self._retired_cpu_s = 0.0
        # Sandboxes being deleted: out of `sandboxes` (no new calls) but their CPU still
        # counts toward the node's total until it moves into `_retired_cpu_s`.
        self._closing: dict[str, Sandbox] = {}

    # lifecycle

    async def create(self, spec: SandboxSpec) -> Sandbox:
        if len(self.sandboxes) + self._reserved >= self.policy.max_sandboxes:
            raise BadRequest(f"node is full ({self.policy.max_sandboxes} sandboxes)")
        try:
            mounts = self.datasets.acquire(spec.datasets)
        except DatasetError as e:
            raise BadRequest(str(e)) from None
        self._reserved += 1
        try:
            return await self._create(spec, mounts)
        except BaseException:
            self.datasets.release(spec.datasets)
            raise
        finally:
            self._reserved -= 1

    async def _create(self, spec: SandboxSpec, mounts: list | None = None) -> Sandbox:
        sid = uuid.uuid4().hex[:12]
        rt = self.policy.runtime
        net = [] if spec.network else ["--network=none"]
        vols = [a for d in mounts or [] for a in ("-v", f"{d.path}:/data/{d.name}:ro")]
        code, out = await _run(
            rt, "run", "-d", "--rm",
            "--name", f"regal-sbx-{sid}",
            "--label", f"regal.session={spec.session}",
            "--label", f"regal.tool-node={self.proxy.node_id}",
            "-w", "/",  # Podman refuses a -w that doesn't exist in the image
            *net,
            f"--cpus={spec.cpus:g}",
            *([f"--cpuset-cpus={self.policy.cpuset}"] if self.policy.cpuset else []),
            f"--memory={spec.memory}",
            *vols,
            spec.image, "sleep", self.policy.container_timeout,
            timeout=600,  # may pull the image
        )  # fmt: skip
        if code != 0:
            raise RuntimeError(f"podman run failed: {out.strip()[-500:]}")
        container = out.strip().splitlines()[-1]
        sbx = Sandbox(sid, spec, container, self.out_dir / sid)
        try:
            sbx.dir.mkdir(parents=True, exist_ok=True)
            code, out = await _run(rt, "exec", container, "mkdir", "-p", spec.cwd)
            if code != 0:
                raise RuntimeError(f"mkdir {spec.cwd} failed: {out.strip()[-500:]}")
            with contextlib.suppress(OSError, RuntimeError, subprocess.SubprocessError):
                sbx.cgroup = await asyncio.to_thread(container_cgroup, container, rt)
            await sbx.start_proxy(rt, self._proxy_opts)
        except BaseException:
            await sbx.close(rt)
            raise
        self.sandboxes[sid] = sbx
        return sbx

    async def delete(self, sid: str) -> bool:
        sbx = self.sandboxes.pop(sid, None)
        if sbx is None:
            return False
        self._closing[sid] = sbx
        try:
            if self.offload is not None:
                for used in await self.offload.close(sid):  # satellites go with it
                    sbx.remote_cpu_s += float(used.get("cpu_s") or 0.0)
                    sbx.remote_d1 = merge_d1(sbx.remote_d1, used.get("d1"))
            await sbx.close(self.policy.runtime)
        finally:
            # Same event-loop turn: the CPU moves from closing to retired at once.
            del self._closing[sid]
            self._retired_cpu_s += sbx.cpu_s
            self.datasets.release(sbx.spec.datasets)
        self.retired[sid] = sbx
        while len(self.retired) > RETIRED_KEEP:
            old = self.retired.popitem(last=False)[1]
            if not self._session_live(old.spec.session):
                self.d1.forget(old.spec.session)
                if self.offload is not None:
                    self.offload.history.forget(old.spec.session)
        return True

    def _session_live(self, session: str) -> bool:
        return any(s.spec.session == session for s in self.sandboxes.values()) or any(
            s.spec.session == session for s in self.retired.values()
        )

    def info(self, sbx: Sandbox) -> dict[str, Any]:
        out = sbx.info()
        out["datasets"] = sbx.spec.datasets
        out["d1"] = self.d1.session(sbx.spec.session)
        if sbx.spec.offload:
            # What the session used anywhere: here, and in its satellites once deleted.
            out["cpu_s"] = round(sbx.cpu_s + sbx.remote_cpu_s, 3)
            out["d1"] = merge_d1(out["d1"], sbx.remote_d1)
            out["offloads"] = dict(sbx.offloads, sync_s=round(sbx.offloads["sync_s"], 3))
        if sbx.closed is None:
            out["inflight"] = self.d1.inflight(sbx.spec.session)
        return out

    async def shutdown(self) -> None:
        await asyncio.gather(*(self.delete(sid) for sid in list(self.sandboxes)))
        self.datasets.clear()

    def sample_load(self) -> None:
        """Runs on the event loop (a few small cgroup reads), so it never sees a sandbox
        halfway between live, closing and retired."""
        now = time.monotonic()
        live = [*self.sandboxes.values(), *self._closing.values()]
        total = self._retired_cpu_s + sum(s.read_cpu() for s in live)
        self._cpu_samples.append((now, total))
        while len(self._cpu_samples) > 2 and now - self._cpu_samples[1][0] >= LOAD_WINDOW_S:
            self._cpu_samples.pop(0)

    def busy_cores(self) -> float | None:
        if len(self._cpu_samples) < 2:
            return None
        (t0, c0), (t1, c1) = self._cpu_samples[0], self._cpu_samples[-1]
        return max(0.0, (c1 - c0) / (t1 - t0)) if t1 > t0 else None

    def load(self) -> dict[str, Any]:
        busy = self.busy_cores()
        return {
            "node_id": self.proxy.node_id,
            "cores": self.policy.cores(),
            "cpuset": self.policy.cpuset,
            "busy_cores": None if busy is None else round(busy, 3),
            "window_s": LOAD_WINDOW_S,
            "sandboxes": len(self.sandboxes) + self._reserved,
            "max_sandboxes": self.policy.max_sandboxes,
            # D1: what the calls running now are predicted to use (approach A/C at
            # dispatch), ahead of the measured window above
            "inflight": self.d1.inflight(),
            "datasets": self.datasets.held(),
        }

    async def load_loop(self, interval_s: float = 1.0) -> None:
        while True:
            self.sample_load()
            await asyncio.sleep(interval_s)

    async def reap_loop(self, interval_s: float = 30.0) -> None:
        while True:
            await asyncio.sleep(interval_s)
            now = time.monotonic()
            idle = [
                sid
                for sid, s in self.sandboxes.items()
                if now - s.last_used > self.policy.idle_timeout_s
            ]
            for sid in idle:
                print(f"[tool-node] reaping idle sandbox {sid}", file=sys.stderr, flush=True)
                await self.delete(sid)

    # HTTP

    def app(self) -> Starlette:
        @contextlib.asynccontextmanager
        async def lifespan(app: Starlette):
            d1_server = await self.d1.serve(self.d1_socket)
            reaper = asyncio.create_task(self.reap_loop())
            sampler = asyncio.create_task(self.load_loop())
            try:
                yield
            finally:
                reaper.cancel()
                sampler.cancel()
                await self.shutdown()
                if self.offload is not None:
                    await self.offload.aclose()
                d1_server.close()
                shutil.rmtree(self._sock_dir, ignore_errors=True)

        routes = [
            Route("/healthz", self._healthz),
            Route("/v1/node", self._node, methods=["GET"]),
            Route("/v1/sandboxes", self._list, methods=["GET"]),
            Route("/v1/sandboxes", self._create_route, methods=["POST"]),
            Route("/v1/sandboxes/{sid}", self._get, methods=["GET"]),
            Route("/v1/sandboxes/{sid}", self._delete_route, methods=["DELETE"]),
            Route("/v1/sandboxes/{sid}/files", self._files, methods=["PUT"]),
            Route("/v1/sandboxes/{sid}/exec", self._exec, methods=["POST"]),
            Route("/v1/sandboxes/{sid}/events", self._events, methods=["GET"]),
            Route("/v1/sandboxes/{sid}/catalog", self._catalog, methods=["GET"]),
            Route("/v1/sandboxes/{sid}/mcp", self._mcp, methods=["GET", "POST", "DELETE"]),
            Route("/v1/sandboxes/{sid}/manifest", self._manifest, methods=["GET"]),
            Route("/v1/sandboxes/{sid}/pack", self._pack, methods=["POST"]),
            Route("/v1/sandboxes/{sid}/tree", self._tree, methods=["PUT"]),
            Route("/v1/sandboxes/{sid}/remove", self._remove, methods=["POST"]),
            Route("/v1/datasets", self._datasets, methods=["GET"]),
            Route("/v1/datasets/{name}", self._dataset, methods=["GET"]),
            Route("/v1/datasets/{name}", self._stage, methods=["PUT"]),
        ]
        app = Starlette(routes=routes, lifespan=lifespan)
        if self.token:
            app.add_middleware(_BearerAuth, token=self.token)
        return app

    def _sandbox(self, request: Request) -> Sandbox | None:
        return self.sandboxes.get(request.path_params["sid"])

    async def _healthz(self, request: Request) -> Response:
        return PlainTextResponse("ok")

    async def _list(self, request: Request) -> Response:
        return JSONResponse(
            {
                "node_id": self.proxy.node_id,
                "max_sandboxes": self.policy.max_sandboxes,
                "sandboxes": [self.info(s) for s in self.sandboxes.values()],
            }
        )

    async def _node(self, request: Request) -> Response:
        return JSONResponse(self.load())

    async def _get(self, request: Request) -> Response:
        sbx = self._known(request.path_params["sid"])
        if sbx is None:
            return _not_found()
        if sbx.closed is None:
            sbx.read_cpu()
        return JSONResponse(self.info(sbx))

    async def _create_route(self, request: Request) -> Response:
        try:
            spec = SandboxSpec.parse(await _json(request), self.policy)
            sbx = await self.create(spec)
        except BadRequest as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except (RuntimeError, TimeoutError) as e:
            return JSONResponse({"error": str(e) or "timed out"}, status_code=502)
        return JSONResponse(self.info(sbx) | {"node_id": self.proxy.node_id}, status_code=201)

    async def _delete_route(self, request: Request) -> Response:
        ok = await self.delete(request.path_params["sid"])
        return Response(status_code=204) if ok else _not_found()

    async def _files(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        path = request.query_params.get("path", sbx.spec.cwd)
        if not path.startswith("/"):
            return JSONResponse({"error": "path must be absolute"}, status_code=400)
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > self.policy.max_upload_bytes:
                return JSONResponse({"error": "archive too large"}, status_code=413)
        sbx.last_used = time.monotonic()
        rt = self.policy.runtime
        code, out = await _run(rt, "exec", sbx.container, "mkdir", "-p", path)
        if code == 0:
            code, out = await _run(rt, "cp", "-", f"{sbx.container}:{path}", stdin=bytes(body))
        if code != 0:
            return JSONResponse({"error": out.strip()[-500:]}, status_code=400)
        return Response(status_code=204)

    async def _exec(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        try:
            body = await _json(request)
            command = body["command"]
            cwd = body.get("cwd", sbx.spec.cwd)
            timeout = min(float(body.get("timeout", 60)), self.policy.max_exec_timeout_s)
            if not isinstance(command, str) or not isinstance(cwd, str):
                raise BadRequest("command and cwd must be strings")
        except (BadRequest, KeyError, TypeError, ValueError, AttributeError) as e:
            return JSONResponse({"error": f"bad exec request: {e}"}, status_code=400)
        sbx.last_used = time.monotonic()
        argv = [self.policy.runtime, "exec", "-w", cwd]
        for k, v in sbx.spec.env.items():
            argv += ["-e", f"{k}={v}"]
        argv += [sbx.container, *sbx.spec.interpreter, command]
        try:
            code, out = await _run(*argv, timeout=timeout)
        except TimeoutError:
            return JSONResponse({"output": "", "returncode": -1, "timed_out": True})
        return JSONResponse({"output": out, "returncode": code, "timed_out": False})

    async def _datasets(self, request: Request) -> Response:
        return JSONResponse({"node_id": self.proxy.node_id, "datasets": self.datasets.state(),
                             "cache_bytes": self.datasets.cache_bytes,
                             "evicted": self.datasets.evicted})  # fmt: skip

    async def _dataset(self, request: Request) -> Response:
        name = request.path_params["name"]
        d = self.datasets.sets.get(name)
        if d is None and name in self.datasets.staging:
            return JSONResponse({"staging": True}, status_code=202)
        if d is None:
            return JSONResponse({"error": "no such dataset"}, status_code=404)
        return JSONResponse(d.info())

    async def _stage(self, request: Request) -> Response:
        try:
            staged, d = await self.datasets.stage(request.path_params["name"], request.stream())
        except (DatasetError, tarfile.TarError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return JSONResponse(d.info() | {"staged": staged}, status_code=201 if staged else 200)

    def _known(self, sid: str) -> Sandbox | None:
        return self.sandboxes.get(sid) or self.retired.get(sid)

    async def _events(self, request: Request) -> Response:
        sbx = self._known(request.path_params["sid"])
        if sbx is None:
            return _not_found()
        text = sbx.events_path.read_text() if sbx.events_path.exists() else ""
        return PlainTextResponse(text, media_type="application/x-ndjson")

    async def _catalog(self, request: Request) -> Response:
        sbx = self._known(request.path_params["sid"])
        if sbx is None or not sbx.catalog_path.exists():
            return _not_found()
        return PlainTextResponse(sbx.catalog_path.read_text(), media_type="application/json")

    async def _mcp(self, request: Request) -> Response:
        """MCP Streamable HTTP, answering every POST with a JSON body. The spec allows a
        server to refuse GET (no server-initiated stream) and DELETE with 405."""
        if request.method != "POST":
            return Response(status_code=405, headers={"allow": "POST"})
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        sent_id = request.headers.get("mcp-session-id")
        if sent_id is not None and sent_id != sbx.id:
            return _not_found()
        try:
            payload = json.loads(await request.body())
        except ValueError:
            return _rpc_error(None, -32700, "parse error", status=400)
        batch = isinstance(payload, list)
        msgs = payload if batch else [payload]
        if not msgs or not all(isinstance(m, dict) for m in msgs):
            return _rpc_error(None, -32600, "invalid request", status=400)
        one_call = not batch and msgs[0].get("method") == "tools/call" and "id" in msgs[0]
        # A call a home node forwarded here has been placed already: run it as it is.
        if one_call and self.offload is not None and "x-regal-placed" not in request.headers:
            return await self._placed_call(sbx, msgs[0])

        cpu0 = sbx.read_cpu()
        results: list[asyncio.Future | dict] = []
        tool_calls = []
        try:
            for msg in msgs:
                try:
                    fut = await sbx.send(msg)
                except BadRequest as e:
                    results.append(_rpc_error_body(msg.get("id"), -32600, str(e)))
                    continue
                if fut is not None:
                    results.append(fut)
                    if msg.get("method") == "tools/call":
                        tool_calls.append(fut)
            if not results:
                return Response(status_code=202)  # only notifications or responses
            t0 = time.monotonic()
            if tool_calls:  # time spent in tools: the scheduler's CPU-intensity signal
                await asyncio.gather(*tool_calls, return_exceptions=True)
                sbx.tool_s += time.monotonic() - t0
            replies = [r if isinstance(r, dict) else await r for r in results]
        except RuntimeError as e:  # the proxy died
            return _rpc_error(msgs[0].get("id"), -32603, str(e), status=502)
        headers = {"mcp-session-id": sbx.id}
        if one_call:
            headers["x-regal-call-cpu-s"] = f"{max(0.0, sbx.read_cpu() - cpu0):.4f}"
            headers["x-regal-ran-on"] = self.proxy.node_id
        return JSONResponse(replies if batch else replies[0], headers=headers)

    async def _placed_call(self, sbx: Sandbox, msg: dict[str, Any]) -> Response:
        """One tools/call, run where the scheduler places it (see regal.tools.offload)."""
        off = self.offload
        assert off is not None
        lock = off.lock(sbx.id) if sbx.spec.offload else contextlib.nullcontext()
        async with lock:
            pred = off.predict(sbx.spec.session, msg)
            decision: Decision | None = None
            home_m = None
            if off.heavy(pred):
                assert pred is not None
                decision = await off.ask(sbx, pred, off.offloadable(sbx, msg))
                if decision is not None and decision.tool_node:
                    # Listed only now: most heavy calls stay home and never need it.
                    with contextlib.suppress(RuntimeError, TimeoutError):
                        home_m = await manifest(self.policy.runtime, sbx.container, sbx.spec.cwd)
            ran_on, cpu, observed = self.proxy.node_id, None, {}
            reply = None
            t0 = time.monotonic()
            try:
                if decision is not None and decision.tool_node and home_m is None:
                    sbx.offloads["fallbacks"] += 1
                    observed = {"fallback": "could not list the working directory"}
                elif decision is not None and decision.tool_node:
                    assert home_m is not None
                    try:
                        reply, cpu, wall, sync = await off.run_remote(
                            self, sbx, decision.tool_node, msg, home_m
                        )
                        ran_on = decision.tool_node
                        sbx.offloads["calls"] += 1
                        sbx.offloads["satellites"] += sync.created
                        sbx.offloads["push_bytes"] += sync.push_bytes
                        sbx.offloads["pull_bytes"] += sync.pull_bytes
                        sbx.offloads["sync_s"] += sync.push_s + sync.pull_s
                        observed = {"sync_s": round(sync.push_s + sync.pull_s, 3),
                                    "sync_bytes": sync.push_bytes + sync.pull_bytes,
                                    "created": sync.created}  # fmt: skip
                    except OffloadUnavailable as e:
                        print(f"[tool-node] running at home: {e}", file=sys.stderr, flush=True)
                        sbx.offloads["fallbacks"] += 1
                        observed = {"fallback": str(e)[:200]}
                    except httpx.HTTPError as e:
                        reply = _rpc_error_body(msg.get("id"), -32603, f"offloaded call: {e}")
                        wall = time.monotonic() - t0
                if reply is None:  # at home
                    cpu0 = sbx.read_cpu()
                    t0 = time.monotonic()
                    try:
                        fut = await sbx.send(msg)
                    except BadRequest as e:
                        return JSONResponse(_rpc_error_body(msg.get("id"), -32600, str(e)))
                    except RuntimeError as e:  # the proxy died
                        return _rpc_error(msg.get("id"), -32603, str(e), status=502)
                    assert fut is not None
                    try:
                        reply = await fut
                    except RuntimeError as e:
                        return _rpc_error(msg.get("id"), -32603, str(e), status=502)
                    wall = time.monotonic() - t0
                    cpu = max(0.0, sbx.read_cpu() - cpu0)
                sbx.tool_s += wall
                sbx.last_used = time.monotonic()
                if cpu is not None:  # this session's history of the command
                    params = msg.get("params") or {}
                    key = (
                        pred.key
                        if pred
                        else profile_key(params.get("name"), params.get("arguments") or {})
                    )
                    off.history.record(sbx.spec.session, key, cpu, wall)
                observed |= {"wall_s": round(wall, 3),
                             "cpu_s": None if cpu is None else round(cpu, 3)}  # fmt: skip
            finally:
                if decision is not None:
                    await off.done(decision, observed)
        headers = {"mcp-session-id": sbx.id, "x-regal-ran-on": str(ran_on)}
        if cpu is not None:
            headers["x-regal-call-cpu-s"] = f"{cpu:.4f}"
        return JSONResponse(reply, headers=headers)

    # peers: keeping a satellite's working directory in step (regal.tools.offload)

    async def _manifest(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        try:
            m = await manifest(self.policy.runtime, sbx.container, sbx.spec.cwd)
        except (RuntimeError, TimeoutError) as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        sbx.last_used = time.monotonic()
        return JSONResponse({"files": m, "bytes": sum(v[0] for v in m.values())})

    async def _paths(self, request: Request) -> list[str]:
        body = await _json(request)
        paths = body.get("paths") if isinstance(body, dict) else None
        if not (isinstance(paths, list) and all(isinstance(p, str) for p in paths)):
            raise BadRequest("paths must be a list of strings")
        return paths

    async def _pack(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        try:
            paths = await self._paths(request)
            data = await pack(self.policy.runtime, sbx.container, sbx.spec.cwd, paths)
        except BadRequest as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except (RuntimeError, TimeoutError) as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        sbx.last_used = time.monotonic()
        return Response(data, media_type="application/x-tar")

    async def _tree(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > self.policy.max_upload_bytes:
                return JSONResponse({"error": "archive too large"}, status_code=413)
        try:
            await unpack(self.policy.runtime, sbx.container, sbx.spec.cwd, bytes(body))
        except (RuntimeError, TimeoutError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        sbx.last_used = time.monotonic()
        return Response(status_code=204)

    async def _remove(self, request: Request) -> Response:
        sbx = self._sandbox(request)
        if sbx is None:
            return _not_found()
        try:
            paths = await self._paths(request)
            await remove(self.policy.runtime, sbx.container, sbx.spec.cwd, paths)
        except BadRequest as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except (RuntimeError, TimeoutError) as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        sbx.last_used = time.monotonic()
        return Response(status_code=204)


class _BearerAuth:
    def __init__(self, app, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/healthz":
            got = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(got, self.expected):
                await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def _json(request: Request) -> Any:
    try:
        return json.loads(await request.body())
    except ValueError:
        raise BadRequest("body is not valid JSON") from None


def _not_found() -> Response:
    return JSONResponse({"error": "no such sandbox"}, status_code=404)


def _rpc_error_body(rid: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _rpc_error(rid: Any, code: int, message: str, status: int) -> Response:
    return JSONResponse(_rpc_error_body(rid, code, message), status_code=status)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9200)
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--out", type=Path, default=Path("traces/tool-node"),
                    help="per-sandbox tool events and catalogs")  # fmt: skip
    ap.add_argument("--token", default=os.environ.get("REGAL_TOOL_NODE_TOKEN"),
                    help="require this bearer token (env REGAL_TOOL_NODE_TOKEN)")  # fmt: skip
    p = NodePolicy()
    g = ap.add_argument_group("sandbox policy")
    g.add_argument("--runtime", default=p.runtime)
    g.add_argument("--image", action="append", default=[],
                   help=f"allowed image (repeatable; default {DEFAULT_IMAGE})")  # fmt: skip
    g.add_argument("--any-image", action="store_true", help="allow any image")
    g.add_argument("--allow-network", action="store_true",
                   help="let clients request sandboxes with network access")  # fmt: skip
    g.add_argument("--max-cpus", type=float, default=p.max_cpus)
    g.add_argument("--max-memory", default="8g")
    g.add_argument("--max-sandboxes", type=int, default=p.max_sandboxes)
    g.add_argument("--cpuset", help="pin sandboxes to these CPUs, e.g. 8-11")
    g.add_argument("--idle-timeout", type=float, default=p.idle_timeout_s, help="seconds")
    g = ap.add_argument_group("datasets (mounted read-only at /data/<name>)")
    g.add_argument("--dataset", action="append", default=[], metavar="NAME=PATH",
                   help="a dataset that lives on this node (repeatable)")  # fmt: skip
    g.add_argument("--dataset-cache", default="0",
                   help="staged datasets to keep, e.g. 20g (0: refuse staging)")  # fmt: skip
    g = ap.add_argument_group("node-local services for each sandbox's MCP proxy")
    g.add_argument("--profile", help="approach-C observation log (JSONL)")
    g.add_argument("--bus", help="collector socket")
    g.add_argument("--node-agent", help="node agent socket")
    g.add_argument("--interval-ms", type=float, help="sampling interval")
    g = ap.add_argument_group("call-level placement (regal_calls; see regal.tools.offload)")
    g.add_argument("--scheduler", help="regal-scheduler URL: ask it where heavy calls run")
    g.add_argument("--advertise", help="this tool node's URL as the scheduler's cluster file "
                   "has it (default http://HOST:PORT)")  # fmt: skip
    g.add_argument("--offload-min-cores", type=float, default=1.5,
                   help="a call is heavy from this many predicted cores")  # fmt: skip
    g.add_argument("--offload-min-s", type=float, default=0.5,
                   help="... and this predicted duration (s)")  # fmt: skip
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "::1", "localhost") and not args.token:
        print(
            "[tool-node] WARNING: listening beyond loopback without --token; anyone who "
            "can reach this port can run commands in sandboxes",
            file=sys.stderr,
            flush=True,
        )
    policy = NodePolicy(
        runtime=args.runtime,
        images=[] if args.any_image else (args.image or [DEFAULT_IMAGE]),
        allow_network=args.allow_network,
        max_cpus=args.max_cpus,
        max_memory=parse_memory(args.max_memory),
        max_sandboxes=args.max_sandboxes,
        idle_timeout_s=args.idle_timeout,
        cpuset=args.cpuset,
    )
    if args.cpuset:
        parse_cpuset(args.cpuset)  # fail fast on a malformed set
    proxy = ProxyOptions(
        node_id=args.node_id,
        profile=args.profile,
        bus=args.bus,
        node_agent=args.node_agent,
        interval_ms=args.interval_ms,
    )
    try:
        pinned = dict(d.split("=", 1) for d in args.dataset)
        datasets = DatasetStore(
            {k: Path(v) for k, v in pinned.items()},
            cache_dir=args.out / "datasets",
            cache_bytes=parse_memory(args.dataset_cache) if args.dataset_cache != "0" else 0,
        )
    except (ValueError, DatasetError) as e:
        raise SystemExit(f"--dataset: {e}") from None
    offload = None
    if args.scheduler:
        offload = Offloader(
            args.scheduler,
            args.advertise or f"http://{args.host}:{args.port}",
            token=args.token,
            profile=args.profile,
            min_cores=args.offload_min_cores,
            min_s=args.offload_min_s,
            runtime=args.runtime,
        )
    node = ToolNode(policy, proxy, args.out, token=args.token, datasets=datasets,
                    offload=offload)  # fmt: skip
    uvicorn.run(node.app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
