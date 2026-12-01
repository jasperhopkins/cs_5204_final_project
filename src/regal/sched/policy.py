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

Both come from the regime classifier (D1) when the tool node reports it: the work CPU
seconds and wall time of the session's tool steps, as labelled by approach B, which
excludes harness CPU (``podman exec``, the MCP server). Raw cgroup counters are the
fallback for tool nodes without D1 summaries, and the whole source for the
``regal_nod1`` ablation.

A third number, ``gpu``, is the session's expected *decode-slot occupancy*: the GPU
seconds its LLM calls would take on an idle worker (completion tokens x TPOT plus
uncached prompt tokens x prefill time, from the router's per-session usage) over that
plus its tool seconds. A chat that never leaves the GPU is ~1; a build that mostly runs
tools is ~0.1. Like ``intensity``, it doesn't stretch when the GPUs are slow. Summed over
a worker's sessions it is the decode slots they keep busy, which is what GPU-side
admission should cap (design note §7.6), rather than the session count.

Until a workload's first session finishes, its *live* sandboxes stand in: what they have
used so far, once their tools have run for ``min_live_tool_s`` or, with D1, once they
have ``min_live_steps`` classified tool steps. That matters under load, when sessions
arrive faster than they finish. Then a caller's hint (cores), then a prior; without an
intensity the type falls back to comparing ``cores``.

**Placement** picks a node for the sandbox and an inference worker, as a pair, once per
session (design note §3.2). Policies:

* ``round_robin``: cycle over nodes and over workers. Locality- and load-blind.
* ``least_load``: fewest active sessions, for both. The load-only baseline.
* ``central_fifo``: the centralized baseline. One global FIFO queue and one dispatcher
  with a global view of load, but no regime, demand or locality signals: the head of
  the queue is admitted when some worker has a session slot and some node's measured
  busy cores are below its cores, onto the least busy node and the worker with the
  fewest sessions. It has admission control, so it separates what *admission* buys
  from what REGAL's request-type queues and regime-aware placement buy.
* ``regal``: regime-aware (design note §3.3). The worker is the least loaded one whose
  expected decode-slot occupancy (``gpu`` summed over its sessions) stays within its
  decode slots x ``gpu_overcommit`` (GPU-side admission). A *heavy* session goes to
  the node with the most CPU headroom left after it,
  CPU-class nodes first on ties; GPU nodes keep ``reserve_cores`` for the engine. A
  *light* session goes to its worker's node when that fits (no extra hop, no need to
  spend a CPU node on it), else to the most headroom. A node fits when its expected cores
  plus the session's stay within ``overcommit`` x its capacity and its measured busy
  cores are below its cores. If nothing fits, the session waits (``admission``); the
  ``regal_noadmit`` ablation places it on the best node anyway.

  With D1, a node's measured busy cores are raised to the cores its in-flight tool calls
  are *predicted* to use (approach C at dispatch): a burst that has just started counts
  before it shows up in the 5 s measurement window.

  **Data** (D3b): a session that names datasets prefers nodes that hold them. Moving the
  missing bytes costs ``bytes / link_bps`` seconds; among nodes that fit, the one with
  the least to fetch wins, then headroom. If only nodes that would have to fetch fit but
  a node holding the data exists, the session waits for it, but no longer than fetching
  would take (the ski-rental rule: never pay more than twice the better choice).

Ablations: ``regal_nod1`` (cgroup counters only, no in-flight predictions),
``regal_sesscap`` (GPU-side cap by session count, as before), ``regal_nodata`` (ignores
where data is).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from regal.sched.cluster import Cluster, NodeState, WorkerState


@dataclass(slots=True)
class Demand:
    cores: float
    source: str  # "learned", "live", "hint", "prior"
    n: int = 0  # sessions the estimate is based on
    intensity: float | None = None  # cores while tools run, once learned
    gpu: float | None = None  # expected decode slots kept busy, once learned
    disk_bps: float | None = None  # bytes/s read or written over the session's life


@dataclass(slots=True)
class _Estimate:
    cores: float
    intensity: float | None
    n: int
    gpu: float | None = None
    disk_bps: float | None = None


def d1_usage(d1: dict[str, Any] | None) -> tuple[float, float] | None:
    """(work CPU s, tool s) of a session's classified tool steps, if it has any."""
    if not d1 or not d1.get("steps") or not d1.get("tool_s"):
        return None
    return float(d1.get("work_cpu_s") or 0.0), float(d1["tool_s"])


def _ewma(old: float | None, new: float | None, alpha: float) -> float | None:
    if new is None:
        return old
    return new if old is None else old + alpha * (new - old)


class DemandModel:
    def __init__(
        self,
        prior_cores: float = 1.0,
        alpha: float = 0.3,
        min_live_tool_s: float = 1.0,
        use_d1: bool = True,
        min_live_steps: int = 2,
    ) -> None:
        self.prior_cores = prior_cores
        self.alpha = alpha
        self.min_live_tool_s = min_live_tool_s
        self.use_d1 = use_d1
        self.min_live_steps = min_live_steps
        self.est: dict[str, _Estimate] = {}
        self.live: dict[str, _Estimate] = {}  # from running sessions, replaced each poll

    def known(self, workload: str | None) -> bool:
        return bool(workload) and (workload in self.est or workload in self.live)

    def predict(self, workload: str | None, hint: float | None = None) -> Demand:
        if workload and workload in self.est:
            e = self.est[workload]
            return Demand(e.cores, "learned", e.n, e.intensity, e.gpu, e.disk_bps)
        if workload and workload in self.live:
            e = self.live[workload]
            return Demand(e.cores, "live", e.n, e.intensity)
        if hint is not None:
            return Demand(max(0.0, hint), "hint")
        return Demand(self.prior_cores, "prior")

    def record(
        self,
        workload: str | None,
        cpu_s: float,
        active_s: float,
        tool_s: float | None = None,
        d1: dict[str, Any] | None = None,
        gpu: float | None = None,
    ) -> float | None:
        """Fold one finished session in; returns its average cores. ``d1`` is the tool
        node's summary of the session's classified steps; with ``use_d1`` its work CPU and
        step time replace the cgroup counters."""
        if not workload or active_s <= 0:
            return None
        labelled = d1_usage(d1) if self.use_d1 else None
        if labelled is not None:
            cpu_s, tool_s = labelled
        cores = max(0.0, cpu_s / active_s)
        intensity = max(0.0, cpu_s / tool_s) if tool_s else None
        disk = (d1 or {}).get("disk_bytes") if self.use_d1 else None
        disk_bps = None if disk is None else disk / active_s
        old = self.est.get(workload)
        if old is None:
            self.est[workload] = _Estimate(cores, intensity, 1, gpu, disk_bps)
        else:
            old.cores = _ewma(old.cores, cores, self.alpha)
            old.intensity = _ewma(old.intensity, intensity, self.alpha)
            old.gpu = _ewma(old.gpu, gpu, self.alpha)
            old.disk_bps = _ewma(old.disk_bps, disk_bps, self.alpha)
            old.n += 1
        return cores

    def observe_live(self, usage: dict[str, list[tuple]]) -> None:
        """Running sessions' (CPU s, active s, tool s[, D1 summary]) by workload. Only
        workloads with no finished session use this, and only once their tools have run
        long enough, or (D1) have enough classified steps."""
        self.live = {}
        for workload, rows in usage.items():
            if workload in self.est:
                continue
            active = sum(r[1] for r in rows)
            labelled = [d1_usage(r[3]) if len(r) > 3 else None for r in rows]
            steps = sum((r[3] or {}).get("steps", 0) for r in rows if len(r) > 3)
            if self.use_d1 and all(x is not None for x in labelled) and active > 0:
                cpu = sum(x[0] for x in labelled)
                tool = sum(x[1] for x in labelled)
                if steps >= self.min_live_steps and tool > 0:
                    self.live[workload] = _Estimate(cpu / active, cpu / tool, len(rows))
                    continue
            cpu = sum(r[0] for r in rows)
            tool = sum(r[2] for r in rows)
            if tool >= self.min_live_tool_s and active > 0:
                self.live[workload] = _Estimate(cpu / active, cpu / tool, len(rows))

    def state(self) -> dict[str, dict[str, float | None]]:
        def one(w: str, e: _Estimate) -> dict[str, float | None]:
            out: dict[str, Any] = {
                "cores": round(e.cores, 3),
                "intensity": None if e.intensity is None else round(e.intensity, 3),
                "n": e.n,
            }
            if e.gpu is not None:
                out["gpu"] = round(e.gpu, 3)
            if e.disk_bps is not None:
                out["disk_bps"] = round(e.disk_bps)
            if w not in self.est:
                out["live"] = True
            return out

        return {w: one(w, e) for w, e in (self.live | self.est).items()}


@dataclass(slots=True)
class SessionRequest:
    session: str
    workload: str | None
    demand: Demand
    data: list[str] = field(default_factory=list)  # datasets its tools read
    arrived: float = field(default_factory=time.monotonic)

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
    single_queue: bool  # one FIFO for every request type

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        """A placement, or None if the session must wait."""


def _open_nodes(cluster: Cluster) -> list[NodeState]:
    return [n for n in cluster.nodes.values() if n.can_host_sandbox()]


class RoundRobin:
    name = "round_robin"
    single_queue = False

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
    single_queue = False

    def __init__(self, light_cores: float = 1.0) -> None:
        self.light_cores = light_cores

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        nodes = _open_nodes(cluster)
        if not nodes:
            return None
        node = min(nodes, key=lambda n: (len(n.sessions), n.busy_cores or 0.0, n.name))
        worker = min(cluster.workers.values(), key=lambda w: (len(w.sessions), w.url), default=None)
        return Placement(node, worker, "least_load")


class CentralFifo:
    """The centralized baseline: one global queue, global load view, no signals."""

    name = "central_fifo"
    single_queue = True

    def __init__(self, light_cores: float = 1.0) -> None:
        self.light_cores = light_cores

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        workers = [w for w in cluster.workers.values() if w.has_slot()]
        if cluster.workers and not workers:
            return None
        nodes = [n for n in _open_nodes(cluster)
                 if n.busy_cores is None or n.cores is None or n.busy_cores < n.cores]  # fmt: skip
        if not nodes:
            return None
        node = min(nodes, key=lambda n: (n.busy_cores or 0.0, len(n.sessions), n.name))
        worker = min(workers, key=lambda w: (len(w.sessions), w.url), default=None)
        return Placement(node, worker, "central")


class Regal:
    single_queue = False

    def __init__(
        self,
        admission: bool = True,
        overcommit: float = 1.0,
        light_cores: float = 1.0,
        colocate_light: bool = True,
        use_d1: bool = True,
        gpu_demand: bool = True,
        use_data: bool = True,
        gpu_overcommit: float = 2.0,
        name: str | None = None,
    ) -> None:
        self.admission = admission
        self.name = name or ("regal" if admission else "regal_noadmit")
        self.overcommit = overcommit
        self.light_cores = light_cores
        self.colocate_light = colocate_light
        self.use_d1 = use_d1
        self.gpu_demand = gpu_demand
        self.use_data = use_data
        self.gpu_overcommit = gpu_overcommit

    def busy(self, node: NodeState) -> float | None:
        """Measured busy cores, raised to what the calls in flight are predicted to use."""
        if not self.use_d1 or node.inflight_cores is None:
            return node.busy_cores
        return max(node.busy_cores or 0.0, node.inflight_cores)

    def headroom(self, node: NodeState, demand: float) -> float:
        """Cores left on the node after placing this demand there (negative: over). A
        demand larger than the whole node counts as the whole node, so such a session
        still fits on an otherwise empty node instead of waiting forever."""
        budget = node.capacity * self.overcommit
        return budget - node.predicted_cores - min(demand, budget)

    def fits(self, node: NodeState, demand: float) -> bool:
        busy = self.busy(node)
        measured_ok = busy is None or node.cores is None or busy < node.cores
        return self.headroom(node, demand) >= 0 and measured_ok

    # GPU side

    def gpu_fits(self, w: WorkerState, gpu: float) -> bool:
        if not self.gpu_demand or w.slots <= 0:
            return w.has_slot()
        if w.kv_sessions > 0 and len(w.sessions) >= w.kv_sessions:
            return False  # KV memory, not decode slots, is the limit
        # A session bigger than the whole budget still fits an idle worker.
        budget = w.slots * self.gpu_overcommit
        return w.expected_slots + min(gpu, budget) <= budget + 1e-9

    def _worker(self, cluster: Cluster, gpu: float) -> WorkerState | None:
        open_ = [w for w in cluster.workers.values() if self.gpu_fits(w, gpu)]
        pool: Sequence[WorkerState] = open_ or (
            [] if self.admission else list(cluster.workers.values())
        )
        if self.gpu_demand:
            return min(pool, key=lambda w: (w.load(), len(w.sessions), w.url), default=None)
        return min(pool, key=lambda w: (len(w.sessions), w.url), default=None)

    def gpu_of(self, req: SessionRequest, cluster: Cluster) -> float:
        """Expected decode slots; a workload never seen is assumed to fill a slot."""
        return req.demand.gpu if req.demand.gpu is not None else 1.0

    # data side

    def fetch_s(self, req: SessionRequest, node: NodeState, cluster: Cluster) -> float:
        """Seconds to bring the session's missing datasets to this node."""
        if not self.use_data or not req.data:
            return 0.0
        missing = sum(cluster.dataset_bytes(d) for d in req.data if not node.holds(d))
        return missing / cluster.link_bps

    def place(self, req: SessionRequest, cluster: Cluster) -> Placement | None:
        nodes = _open_nodes(cluster)
        if not nodes:
            return None
        worker = self._worker(cluster, self.gpu_of(req, cluster))
        if worker is None and cluster.workers:
            return None  # no worker has decode capacity left: wait for the GPU
        d = req.demand.cores
        fetch = {n.name: self.fetch_s(req, n, cluster) for n in nodes}

        def rank(n: NodeState):  # least to fetch, most headroom; CPU nodes win ties
            return (fetch[n.name], -self.headroom(n, d), n.node_class != "cpu", n.name)

        fitting = [n for n in nodes if self.fits(n, d)]
        best = min(fitting, key=rank, default=None)
        if best is not None and fetch[best.name] > 0 and self.admission:
            # Ski rental: a node holding the data exists but is full. Wait for it, but
            # not longer than fetching would take.
            holders = [n for n in nodes if fetch[n.name] == 0]
            if holders and time.monotonic() - req.arrived < fetch[best.name]:
                return None
        if not req.heavy(self.light_cores):
            home = next((n for n in fitting if worker and n.name == worker.node), None)
            if (self.colocate_light and home is not None
                    and fetch[home.name] <= fetch[best.name]):  # fmt: skip
                return Placement(home, worker, "light_colocated")
            if best is not None:
                return Placement(best, worker, _reason("light", fetch[best.name], req))
        elif best is not None:
            return Placement(best, worker, _reason("heavy", fetch[best.name], req))
        if self.admission:
            return None
        return Placement(min(nodes, key=rank), worker, "overcommitted")


def _reason(kind: str, fetch_s: float, req: SessionRequest) -> str:
    if not req.data:
        return f"{kind}_headroom"
    return f"{kind}_data_local" if fetch_s == 0 else f"{kind}_data_fetch"


POLICIES = (
    "round_robin", "least_load", "central_fifo",
    "regal", "regal_noadmit", "regal_nod1", "regal_sesscap", "regal_nodata",
)  # fmt: skip


def build_policy(
    name: str, overcommit: float = 1.0, light_cores: float = 1.0, gpu_overcommit: float = 2.0
) -> PlacementPolicy:
    if name == "round_robin":
        return RoundRobin(light_cores)
    if name == "least_load":
        return LeastLoad(light_cores)
    if name == "central_fifo":
        return CentralFifo(light_cores)
    if name in POLICIES and name.startswith("regal"):
        return Regal(
            admission=name != "regal_noadmit",
            overcommit=overcommit,
            light_cores=light_cores,
            use_d1=name != "regal_nod1",
            gpu_demand=name != "regal_sesscap",
            use_data=name != "regal_nodata",
            gpu_overcommit=gpu_overcommit,
            name=name,
        )
    raise ValueError(f"unknown policy {name!r}; choose from {POLICIES}")
