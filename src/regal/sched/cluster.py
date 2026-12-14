"""The scheduler's view of the cluster: nodes, their tool nodes and inference workers.

A cluster file (JSON) lists the nodes::

    {"worker_max_sessions": 6,
     "worker_slots": 4, "worker_tpot_ms": 20, "worker_prefill_ms_per_1k": 50,
     "router": "http://10.0.0.1:8080", "link_bps": 125000000,
     "nodes": [
       {"name": "gpu0", "class": "gpu", "tool_node": "http://10.0.0.1:9200",
        "workers": ["http://10.0.0.1:8000"], "reserve_cores": 1},
       {"name": "cpu0", "class": "cpu", "tool_node": "http://10.0.0.2:9200"}]}

``reserve_cores`` keeps cores free for the inference engine's host side on GPU nodes.
Each tool node is polled (``GET /v1/node``) for its cores, the cores its sandboxes kept
busy, the cores its in-flight tool calls are predicted to use (D1), its sandbox count and
the datasets it holds. The scheduler adds its own accounting: which sessions it placed
where, and the CPU and decode slots each is expected to use.

Workers: ``worker_max_sessions`` is the session cap used by session-count admission;
``worker_slots`` (decode slots, vLLM's ``max_num_seqs``) is what GPU-demand admission
fills, and ``worker_kv_sessions`` an optional hard cap on sessions from KV memory. TPOT and
prefill time per 1k uncached tokens convert a session's token counts into GPU seconds.
A worker entry may be a URL or an object with ``url`` and any of these keys (``slots``,
``kv_sessions``, ``tpot_ms``, ``prefill_ms_per_1k``, ``max_sessions``). ``router`` is the
``regal-router`` whose per-session usage teaches GPU demand. ``link_bps`` is the bandwidth
a dataset is fetched at when a node doesn't hold it, and the bandwidth a sandbox's
working directory is copied at when one tool call runs on another node.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass(slots=True)
class NodeState:
    name: str
    node_class: str  # "gpu" or "cpu"
    tool_node: str | None
    reserve_cores: float = 0.0
    cores: float | None = None  # from the tool node
    busy_cores: float | None = None  # measured over the tool node's window
    sandboxes: int = 0
    max_sandboxes: int = 16
    healthy: bool = False
    checked_s: float = 0.0
    sessions: dict[str, float] = field(default_factory=dict)  # session -> expected cores
    # session -> (CPU s, active s, tool s, D1 summary) of its live sandboxes, last poll
    live: dict[str, tuple] = field(default_factory=dict)
    inflight_cores: float | None = None  # D1: predicted cores of tool calls in flight
    datasets: dict[str, int] = field(default_factory=dict)  # held, bytes
    # datasets sessions placed here will fetch: name -> monotonic time of placement
    incoming: dict[str, float] = field(default_factory=dict)
    # tool calls the scheduler admitted here and that haven't finished: call -> cores
    calls: dict[str, float] = field(default_factory=dict)
    # ... and when each is expected to finish (monotonic)
    call_ends: dict[str, float] = field(default_factory=dict)

    def holds(self, dataset: str) -> bool:
        return dataset in self.datasets or dataset in self.incoming

    def call_load(self) -> float:
        """Cores busy with tool calls right now, for call-level placement. The sandboxes'
        CPU is all tool calls, so the freshest signals win: the calls admitted here and
        not finished (exact, this scheduler's own ledger) and the cores the node's calls
        in flight are predicted to use (D1, last poll). The 5 s measurement is the
        fallback for tool nodes without D1."""
        ledger = sum(self.calls.values())
        if self.inflight_cores is None:
            return max(ledger, self.busy_cores or 0.0)
        return max(ledger, self.inflight_cores)

    @property
    def predicted_cores(self) -> float:
        return sum(self.sessions.values())

    @property
    def capacity(self) -> float:
        """Cores sandboxes may use: the node's cores minus the inference reserve."""
        return max(0.0, (self.cores or 0.0) - self.reserve_cores)

    def can_host_sandbox(self) -> bool:
        # Sandboxes being created count on the tool node; sessions placed here but whose
        # sandbox isn't up yet count here.
        return (
            self.healthy
            and self.tool_node is not None
            and max(self.sandboxes, len(self.sessions)) < self.max_sandboxes
        )

    def state(self) -> dict[str, Any]:
        return {
            "class": self.node_class,
            "tool_node": self.tool_node,
            "healthy": self.healthy,
            "cores": self.cores,
            "reserve_cores": self.reserve_cores,
            "busy_cores": self.busy_cores,
            "predicted_cores": round(self.predicted_cores, 3),
            "sandboxes": self.sandboxes,
            "sessions": len(self.sessions),
            "inflight_cores": self.inflight_cores,
            "datasets": sorted(self.datasets),
            "incoming": sorted(self.incoming),
            "calls": len(self.calls),
            "call_cores": round(sum(self.calls.values()), 3),
        }


@dataclass(slots=True)
class WorkerState:
    url: str
    node: str
    max_sessions: int
    sessions: set[str] = field(default_factory=set)
    slots: int = 0  # decode slots (0: unknown, admit by session count)
    kv_sessions: int = 0  # hard cap from KV memory (0: none)
    tpot_ms: float = 20.0
    prefill_ms_per_1k: float = 50.0
    gpu: dict[str, float] = field(default_factory=dict)  # session -> expected slots

    def has_slot(self) -> bool:
        return self.max_sessions <= 0 or len(self.sessions) < self.max_sessions

    @property
    def expected_slots(self) -> float:
        return sum(self.gpu.get(s, 0.0) for s in self.sessions)

    def load(self) -> float:
        """Expected fraction of the decode slots in use."""
        return self.expected_slots / self.slots if self.slots > 0 else float(len(self.sessions))

    def gpu_seconds(self, usage: dict[str, Any]) -> float:
        """GPU time a session's LLM calls take on an idle worker."""
        uncached = max(0, (usage.get("prompt_tokens") or 0) - (usage.get("cached_tokens") or 0))
        decode = (usage.get("completion_tokens") or 0) * self.tpot_ms / 1000
        return decode + uncached * self.prefill_ms_per_1k / 1e6

    def state(self) -> dict[str, Any]:
        return {"node": self.node, "sessions": len(self.sessions), "max": self.max_sessions,
                "slots": self.slots, "expected_slots": round(self.expected_slots, 3)}  # fmt: skip


@dataclass(slots=True)
class Usage:
    """What a session's sandbox used, from its tool node."""

    cpu_s: float
    active_s: float
    tool_s: float | None
    d1: dict[str, Any] | None = None


class Cluster:
    def __init__(
        self,
        nodes: list[NodeState],
        workers: list[WorkerState],
        token: str | None = None,
        client: httpx.AsyncClient | None = None,
        router: str | None = None,
        link_bps: float = 125e6,
    ) -> None:
        self.nodes = {n.name: n for n in nodes}
        self.workers = {w.url: w for w in workers}
        self.router = router.rstrip("/") if router else None
        self.link_bps = link_bps
        self.incoming_ttl_s = 120.0
        headers = {"authorization": f"Bearer {token}"} if token else {}
        self.client = client or httpx.AsyncClient(timeout=2.0, headers=headers)

    @classmethod
    def from_config(cls, config: dict[str, Any], token: str | None = None) -> Cluster:
        nodes, workers = [], []
        max_sessions = int(config.get("worker_max_sessions", 0))
        defaults = {
            "max_sessions": max_sessions,
            "slots": int(config.get("worker_slots", 0)),
            "kv_sessions": int(config.get("worker_kv_sessions", 0)),
            "tpot_ms": float(config.get("worker_tpot_ms", 20.0)),
            "prefill_ms_per_1k": float(config.get("worker_prefill_ms_per_1k", 50.0)),
        }
        for n in config["nodes"]:
            nodes.append(
                NodeState(
                    name=n["name"],
                    node_class=n.get("class", "cpu"),
                    tool_node=(n.get("tool_node") or "").rstrip("/") or None,
                    reserve_cores=float(n.get("reserve_cores", 0.0)),
                )
            )
            for w in n.get("workers", []):
                spec = {"url": w} if isinstance(w, str) else dict(w)
                kw = {k: type(v)(spec.get(k, v)) for k, v in defaults.items()}
                workers.append(WorkerState(spec["url"].rstrip("/"), n["name"], **kw))
        if len({n.name for n in nodes}) != len(nodes):
            raise ValueError("node names must be unique")
        return cls(nodes, workers, token, router=config.get("router"),
                   link_bps=float(config.get("link_bps", 125e6)))  # fmt: skip

    def node_of(self, tool_node: str | None) -> NodeState | None:
        """The node whose tool node has this base URL."""
        url = (tool_node or "").rstrip("/")
        return next((n for n in self.nodes.values() if n.tool_node == url), None)

    def dataset_bytes(self, name: str) -> int:
        """Size of a dataset, as reported by any node holding it (0 if none does)."""
        return max((n.datasets.get(name, 0) for n in self.nodes.values()), default=0)

    @classmethod
    def from_file(cls, path: str | Path, token: str | None = None) -> Cluster:
        return cls.from_config(json.loads(Path(path).read_text()), token)

    async def poll_once(self) -> None:
        await asyncio.gather(*(self._poll(n) for n in self.nodes.values() if n.tool_node))

    async def _poll(self, node: NodeState) -> None:
        try:
            resp = await self.client.get(f"{node.tool_node}/v1/node")
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            node.healthy = False
            return
        node.healthy = True
        node.cores = data.get("cores")
        node.busy_cores = data.get("busy_cores")
        node.sandboxes = int(data.get("sandboxes", 0))
        node.max_sandboxes = int(data.get("max_sandboxes", node.max_sandboxes))
        node.checked_s = time.monotonic()
        inflight = data.get("inflight")
        node.inflight_cores = (
            float(inflight["expected_cores"]) if isinstance(inflight, dict) else None
        )
        if isinstance(data.get("datasets"), dict):
            node.datasets = {str(k): int(v) for k, v in data["datasets"].items()}
        now = node.checked_s
        node.incoming = {d: t for d, t in node.incoming.items()
                         if d not in node.datasets and now - t < self.incoming_ttl_s}  # fmt: skip
        node.live = await self._live_usage(node)

    async def _live_usage(self, node: NodeState) -> dict[str, tuple]:
        """What each session's live sandboxes have used so far, so the scheduler can
        estimate a workload before any of its sessions has finished."""
        try:
            resp = await self.client.get(f"{node.tool_node}/v1/sandboxes")
            resp.raise_for_status()
            boxes = resp.json().get("sandboxes", [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return node.live
        live: dict[str, tuple] = {}
        for b in boxes:
            try:
                usage = (float(b["cpu_s"]), float(b["active_s"]), float(b.get("tool_s") or 0))
            except (KeyError, TypeError, ValueError):
                continue  # an older tool node without usage fields
            # One sandbox per session in practice; the D1 summary is per session anyway.
            old = live.get(b.get("session"), (0.0, 0.0, 0.0, None))
            summed = tuple(x + y for x, y in zip(old[:3], usage, strict=True))
            live[b.get("session")] = (*summed, b.get("d1") or old[3])
        return live

    async def sandbox_usage(self, node: NodeState, sandbox: str) -> Usage | None:
        """What a sandbox used, live or retired, with its D1 summary if reported."""
        if not node.tool_node:
            return None
        try:
            resp = await self.client.get(f"{node.tool_node}/v1/sandboxes/{sandbox}")
            resp.raise_for_status()
            data = resp.json()
            tool_s = data.get("tool_s")
            d1 = data.get("d1")
            return Usage(
                float(data["cpu_s"]),
                float(data["active_s"]),
                None if tool_s is None else float(tool_s),
                d1 if isinstance(d1, dict) else None,
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    async def router_usage(self, session: str) -> dict[str, Any] | None:
        """The session's LLM usage from the router (tokens, calls, seconds)."""
        if not self.router:
            return None
        try:
            resp = await self.client.get(f"{self.router}/v1/sessions/{session}")
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    def state(self) -> dict[str, Any]:
        return {
            "nodes": {n: s.state() for n, s in self.nodes.items()},
            "workers": {u: w.state() for u, w in self.workers.items()},
        }
