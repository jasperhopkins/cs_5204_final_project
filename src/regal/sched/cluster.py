"""The scheduler's view of the cluster: nodes, their tool nodes and inference workers.

A cluster file (JSON) lists the nodes::

    {"worker_max_sessions": 6,
     "nodes": [
       {"name": "gpu0", "class": "gpu", "tool_node": "http://10.0.0.1:9200",
        "workers": ["http://10.0.0.1:8000"], "reserve_cores": 1},
       {"name": "cpu0", "class": "cpu", "tool_node": "http://10.0.0.2:9200"}]}

``reserve_cores`` keeps cores free for the inference engine's host side on GPU nodes.
Each tool node is polled (``GET /v1/node``) for its cores, the cores its sandboxes kept
busy, and its sandbox count. The scheduler adds its own accounting: which sessions it
placed where, and the CPU each is expected to use.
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
    # session -> (CPU s, active s, tool s) of its live sandboxes, from the last poll
    live: dict[str, tuple[float, float, float]] = field(default_factory=dict)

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
        }


@dataclass(slots=True)
class WorkerState:
    url: str
    node: str
    max_sessions: int
    sessions: set[str] = field(default_factory=set)

    def has_slot(self) -> bool:
        return self.max_sessions <= 0 or len(self.sessions) < self.max_sessions

    def state(self) -> dict[str, Any]:
        return {"node": self.node, "sessions": len(self.sessions), "max": self.max_sessions}


class Cluster:
    def __init__(
        self,
        nodes: list[NodeState],
        workers: list[WorkerState],
        token: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.nodes = {n.name: n for n in nodes}
        self.workers = {w.url: w for w in workers}
        headers = {"authorization": f"Bearer {token}"} if token else {}
        self.client = client or httpx.AsyncClient(timeout=2.0, headers=headers)

    @classmethod
    def from_config(cls, config: dict[str, Any], token: str | None = None) -> Cluster:
        nodes, workers = [], []
        max_sessions = int(config.get("worker_max_sessions", 0))
        for n in config["nodes"]:
            nodes.append(
                NodeState(
                    name=n["name"],
                    node_class=n.get("class", "cpu"),
                    tool_node=(n.get("tool_node") or "").rstrip("/") or None,
                    reserve_cores=float(n.get("reserve_cores", 0.0)),
                )
            )
            for url in n.get("workers", []):
                workers.append(WorkerState(url.rstrip("/"), n["name"], max_sessions))
        if len({n.name for n in nodes}) != len(nodes):
            raise ValueError("node names must be unique")
        return cls(nodes, workers, token)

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
        node.live = await self._live_usage(node)

    async def _live_usage(self, node: NodeState) -> dict[str, tuple[float, float, float]]:
        """What each session's live sandboxes have used so far, so the scheduler can
        estimate a workload before any of its sessions has finished."""
        try:
            resp = await self.client.get(f"{node.tool_node}/v1/sandboxes")
            resp.raise_for_status()
            boxes = resp.json().get("sandboxes", [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return node.live
        live: dict[str, tuple[float, float, float]] = {}
        for b in boxes:
            try:
                usage = (float(b["cpu_s"]), float(b["active_s"]), float(b.get("tool_s") or 0))
            except (KeyError, TypeError, ValueError):
                continue  # an older tool node without usage fields
            old = live.get(b.get("session"), (0.0, 0.0, 0.0))
            live[b.get("session")] = tuple(a + b for a, b in zip(old, usage, strict=True))
        return live

    async def sandbox_usage(
        self, node: NodeState, sandbox: str
    ) -> tuple[float, float, float | None] | None:
        """(CPU seconds, active seconds, seconds in tool calls) of a sandbox, live or
        retired."""
        if not node.tool_node:
            return None
        try:
            resp = await self.client.get(f"{node.tool_node}/v1/sandboxes/{sandbox}")
            resp.raise_for_status()
            data = resp.json()
            tool_s = data.get("tool_s")
            return (
                float(data["cpu_s"]),
                float(data["active_s"]),
                None if tool_s is None else float(tool_s),
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    def state(self) -> dict[str, Any]:
        return {
            "nodes": {n: s.state() for n, s in self.nodes.items()},
            "workers": {u: w.state() for u, w in self.workers.items()},
        }
