"""Session demand estimates and placement policies.

**Demand.** Two numbers per *workload* label (a task family, a benchmark, a tenant's
agent), learned as EWMAs from every finished session's sandbox, the session-level
analogue of approach C's per-command profile:

* ``cores``: average cores the sandbox kept busy over its life (CPU s / active s). By
  Little's law this is the session's share of a node's concurrent CPU use, so it is what
  capacity accounting adds up. It depends on everything else the session waits for: the
  same build looks lighter when the LLM is slow.
* ``intensity``: cores used while its tools run (CPU s / tool-call s). It doesn't depend
  on LLM speed, so it decides the request type: *heavy* when >= ``light_cores``.

Until a workload's first session finishes, its *live* sandboxes stand in: what they have
used so far, once their tools have run for ``min_live_tool_s``. That matters under load,
when sessions arrive faster than they finish. Then a caller's hint (cores), then a prior;
without an intensity the type falls back to comparing ``cores``.

**Placement** picks a node for the sandbox and an inference worker, as a pair, once per
session (design note §3.2). Policies:

* ``round_robin``: cycle over nodes and over workers. Locality- and load-blind.
* ``least_load``: fewest active sessions, for both. The load-only baseline.
* ``regal``: regime-aware (design note §3.3). The worker is the one with the fewest
  sessions among those with a free slot (GPU-side admission). A *heavy* session goes to
  the node with the most CPU headroom left after it,
  CPU-class nodes first on ties; GPU nodes keep ``reserve_cores`` for the engine. A
  *light* session goes to its worker's node when that fits (no extra hop, no need to
  spend a CPU node on it), else to the most headroom. A node fits when its expected cores
  plus the session's stay within ``overcommit`` x its capacity and its measured busy
  cores are below its cores. If nothing fits, the session waits (``admission``); the
  ``regal_noadmit`` ablation places it on the best node anyway.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from regal.sched.cluster import Cluster, NodeState, WorkerState


@dataclass(slots=True)
class Demand:
    cores: float
    source: str  # "learned", "live", "hint", "prior"
    n: int = 0  # sessions the estimate is based on
    intensity: float | None = None  # cores while tools run, once learned


@dataclass(slots=True)
class _Estimate:
    cores: float
    intensity: float | None
    n: int


def _ewma(old: float | None, new: float | None, alpha: float) -> float | None:
    if new is None:
        return old
    return new if old is None else old + alpha * (new - old)


class DemandModel:
    def __init__(
        self, prior_cores: float = 1.0, alpha: float = 0.3, min_live_tool_s: float = 1.0
    ) -> None:
        self.prior_cores = prior_cores
        self.alpha = alpha
        self.min_live_tool_s = min_live_tool_s
        self.est: dict[str, _Estimate] = {}
        self.live: dict[str, _Estimate] = {}  # from running sessions, replaced each poll

    def known(self, workload: str | None) -> bool:
        return bool(workload) and (workload in self.est or workload in self.live)

    def predict(self, workload: str | None, hint: float | None = None) -> Demand:
        if workload and workload in self.est:
            e = self.est[workload]
            return Demand(e.cores, "learned", e.n, e.intensity)
        if workload and workload in self.live:
            e = self.live[workload]
            return Demand(e.cores, "live", e.n, e.intensity)
        if hint is not None:
            return Demand(max(0.0, hint), "hint")
        return Demand(self.prior_cores, "prior")

    def record(
        self, workload: str | None, cpu_s: float, active_s: float, tool_s: float | None = None
    ) -> float | None:
        """Fold one finished session in; returns its average cores."""
        if not workload or active_s <= 0:
            return None
        cores = max(0.0, cpu_s / active_s)
        intensity = max(0.0, cpu_s / tool_s) if tool_s else None
        old = self.est.get(workload)
        if old is None:
            self.est[workload] = _Estimate(cores, intensity, 1)
        else:
            old.cores = _ewma(old.cores, cores, self.alpha)
            old.intensity = _ewma(old.intensity, intensity, self.alpha)
            old.n += 1
        return cores

    def observe_live(self, usage: dict[str, list[tuple[float, float, float]]]) -> None:
        """Running sessions' (CPU s, active s, tool s) by workload. Only workloads with no
        finished session use this, and only once their tools have run long enough."""
        self.live = {}
        for workload, rows in usage.items():
            if workload in self.est:
                continue
            cpu = sum(r[0] for r in rows)
            active = sum(r[1] for r in rows)
            tool = sum(r[2] for r in rows)
            if tool >= self.min_live_tool_s and active > 0:
                self.live[workload] = _Estimate(cpu / active, cpu / tool, len(rows))

    def state(self) -> dict[str, dict[str, float | None]]:
        return {
            w: {
                "cores": round(e.cores, 3),
                "intensity": None if e.intensity is None else round(e.intensity, 3),
                "n": e.n,
                **({} if w in self.est else {"live": True}),
            }
            for w, e in (self.live | self.est).items()
        }


@dataclass(slots=True)
class SessionRequest:
    session: str
    workload: str | None
    demand: Demand

    def heavy(self, light_cores: float) -> bool:
        d = self.demand
        return (d.intensity if d.intensity is not None else d.cores) >= light_cores


@dataclass(slots=True)
class Placement:
    node: NodeState
    worker: WorkerState | None
    reason: str


class PlacementPolicy(Protocol):
    name: str
    light_cores: float

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        """A placement, or None if the session must wait."""


def _open_nodes(cluster: Cluster) -> list[NodeState]:
    return [n for n in cluster.nodes.values() if n.can_host_sandbox()]


class RoundRobin:
    name = "round_robin"

    def __init__(self, light_cores: float = 1.0) -> None:
        self.light_cores = light_cores
        self._node_rr = itertools.count()
        self._worker_rr = itertools.count()

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        nodes = sorted(_open_nodes(cluster), key=lambda n: n.name)
        if not nodes:
            return None  # every node is at its sandbox cap
        workers = sorted(cluster.workers.values(), key=lambda w: w.url)
        node = nodes[next(self._node_rr) % len(nodes)]
        worker = workers[next(self._worker_rr) % len(workers)] if workers else None
        return Placement(node, worker, "rr")


class LeastLoad:
    name = "least_load"

    def __init__(self, light_cores: float = 1.0) -> None:
        self.light_cores = light_cores

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        nodes = _open_nodes(cluster)
        if not nodes:
            return None
        node = min(nodes, key=lambda n: (len(n.sessions), n.busy_cores or 0.0, n.name))
        worker = min(cluster.workers.values(), key=lambda w: (len(w.sessions), w.url), default=None)
        return Placement(node, worker, "least_load")


class Regal:
    def __init__(
        self,
        admission: bool = True,
        overcommit: float = 1.0,
        light_cores: float = 1.0,
        colocate_light: bool = True,
    ) -> None:
        self.admission = admission
        self.name = "regal" if admission else "regal_noadmit"
        self.overcommit = overcommit
        self.light_cores = light_cores
        self.colocate_light = colocate_light

    def headroom(self, node: NodeState, demand: float) -> float:
        """Cores left on the node after placing this demand there (negative: over). A
        demand larger than the whole node counts as the whole node, so such a session
        still fits on an otherwise empty node instead of waiting forever."""
        budget = node.capacity * self.overcommit
        return budget - node.predicted_cores - min(demand, budget)

    def fits(self, node: NodeState, demand: float) -> bool:
        measured_ok = (
            node.busy_cores is None or node.cores is None or (node.busy_cores < node.cores)
        )
        return self.headroom(node, demand) >= 0 and measured_ok

    def _worker(self, cluster: Cluster) -> WorkerState | None:
        open_ = [w for w in cluster.workers.values() if w.has_slot()]
        pool: Sequence[WorkerState] = open_ or (
            [] if self.admission else list(cluster.workers.values())
        )
        return min(pool, key=lambda w: (len(w.sessions), w.url), default=None)

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        nodes = _open_nodes(cluster)
        if not nodes:
            return None
        worker = self._worker(cluster)
        if worker is None and cluster.workers:
            return None  # every worker is at its session cap: wait for a GPU slot
        d = req.demand.cores

        def rank(n: NodeState):  # most headroom first; CPU nodes win ties
            return (-self.headroom(n, d), n.node_class != "cpu", n.name)

        fitting = [n for n in nodes if self.fits(n, d)]
        if not req.heavy(self.light_cores):
            home = next((n for n in fitting if worker and n.name == worker.node), None)
            if self.colocate_light and home is not None:
                return Placement(home, worker, "light_colocated")
            if fitting:
                return Placement(min(fitting, key=rank), worker, "light_headroom")
        elif fitting:
            return Placement(min(fitting, key=rank), worker, "heavy_headroom")
        if self.admission:
            return None
        return Placement(min(nodes, key=rank), worker, "overcommitted")


POLICIES = ("round_robin", "least_load", "regal", "regal_noadmit")


def build_policy(name: str, overcommit: float = 1.0, light_cores: float = 1.0) -> PlacementPolicy:
    if name == "round_robin":
        return RoundRobin(light_cores)
    if name == "least_load":
        return LeastLoad(light_cores)
    if name in ("regal", "regal_noadmit"):
        return Regal(name == "regal", overcommit, light_cores)
    raise ValueError(f"unknown policy {name!r}; choose from {POLICIES}")
