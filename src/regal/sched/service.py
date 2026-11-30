"""regal-scheduler: cluster-wide session admission and placement (D2 + D3b).

    regal-scheduler --cluster cluster.json --policy regal --port 9300 [--log sched.jsonl]

A harness asks for a session before it starts and gets back a *pair*: the tool node
that will hold its sandbox and the inference worker that will hold its KV cache
(design note §3.2). It releases the session when done, naming its sandbox, and the
scheduler learns the workload's CPU demand from the sandbox's measured CPU use.

    POST   /v1/sessions        {session, workload?, demand_cores?, timeout_s?}
                               -> {node, node_class, tool_node, worker, reason, ...}
                               blocks while the session waits for admission;
                               503 when timeout_s passes first, 409 for a duplicate
    DELETE /v1/sessions/{id}   ?sandbox=ID -> {learned_cores}
    GET    /v1/cluster         nodes, workers, queues, learned demand
    GET    /metrics            Prometheus text
    GET    /healthz

**Admission.** Waiting sessions sit in one FIFO queue per request type: ``heavy`` (its
tools use >= the policy's ``light_cores`` cores while they run) and ``light``. A heavy
session that doesn't fit blocks only heavy sessions behind it, so light, mostly-
inference sessions keep flowing to the GPUs while CPU-heavy ones wait for headroom: CPU
oversubscription neither slows every tool on a node nor stalls the sessions that would
keep the GPUs busy. Queues are re-examined when a session ends and after every poll of
the tool nodes. Only the ``regal`` policy ever makes a session wait for CPU or for a
worker slot; the baselines wait only when every node is at its sandbox cap.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from regal.sched.cluster import Cluster
from regal.sched.policy import (
    POLICIES,
    DemandModel,
    Placement,
    PlacementPolicy,
    SessionRequest,
    build_policy,
)


class Conflict(ValueError):
    pass


@dataclass(slots=True)
class _Waiter:
    req: SessionRequest
    fut: asyncio.Future
    enqueued: float
    queue: str


@dataclass(slots=True)
class _Active:
    req: SessionRequest
    placement: Placement
    admitted: float  # monotonic


class DecisionLog:
    def __init__(self, path: str | Path | None) -> None:
        self._f = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._f = open(path, "a")  # noqa: SIM115 (closed in close())
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        if self._f is None:
            return
        with self._lock:
            self._f.write(json.dumps({"wall_ns": time.time_ns(), **record}) + "\n")
            self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()


class Scheduler:
    def __init__(
        self,
        cluster: Cluster,
        policy: PlacementPolicy,
        demand: DemandModel | None = None,
        log: DecisionLog | None = None,
        session_ttl_s: float = 4 * 3600,
    ) -> None:
        self.cluster = cluster
        self.policy = policy
        self.demand = demand or DemandModel()
        self.log = log or DecisionLog(None)
        self.session_ttl_s = session_ttl_s
        self.queues: dict[str, deque[_Waiter]] = {"heavy": deque(), "light": deque()}
        self.active: dict[str, _Active] = {}
        self.admitted: Counter[str] = Counter()  # by reason
        self.timeouts = 0
        self.released = 0

    def _queue_of(self, req: SessionRequest) -> str:
        return "heavy" if req.heavy(self.policy.light_cores) else "light"

    def _queued(self, session: str) -> bool:
        return any(w.req.session == session for q in self.queues.values() for w in q)

    async def admit(
        self,
        session: str,
        workload: str | None = None,
        hint: float | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        if session in self.active or self._queued(session):
            raise Conflict(f"session {session!r} is already admitted or waiting")
        req = SessionRequest(session, workload, self.demand.predict(workload, hint))
        queue = self._queue_of(req)
        t0 = time.monotonic()
        if not self.queues[queue]:  # FIFO: nobody of this type is waiting
            placement = self.policy.place(req, self.cluster)
            if placement is not None:
                return self._commit(req, placement, queue, t0)
        fut = asyncio.get_running_loop().create_future()
        waiter = _Waiter(req, fut, t0, queue)
        self.queues[queue].append(waiter)
        self.log.write({"event": "queued", "session": session, "workload": workload,
                        "queue": queue, "depth": len(self.queues[queue]),
                        "demand_cores": req.demand.cores})  # fmt: skip
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout_s)
        except TimeoutError:
            if fut.done():  # admitted just as the timeout fired
                return fut.result()
            with contextlib.suppress(ValueError):
                self.queues[waiter.queue].remove(waiter)  # it may have been requeued
            fut.cancel()
            self.timeouts += 1
            self.log.write({"event": "timeout", "session": session, "queue": queue})
            raise

    def _commit(
        self, req: SessionRequest, p: Placement, queue: str, enqueued: float
    ) -> dict[str, Any]:
        now = time.monotonic()
        p.node.sessions[req.session] = req.demand.cores
        if p.worker is not None:
            p.worker.sessions.add(req.session)
        self.active[req.session] = _Active(req, p, now)
        self.admitted[p.reason] += 1
        out = {
            "session": req.session,
            "workload": req.workload,
            "policy": self.policy.name,
            "node": p.node.name,
            "node_class": p.node.node_class,
            "tool_node": p.node.tool_node,
            "worker": p.worker.url if p.worker else None,
            "worker_node": p.worker.node if p.worker else None,
            "reason": p.reason,
            "queue": queue,
            "queued_ms": round((now - enqueued) * 1000, 1),
            "demand_cores": round(req.demand.cores, 3),
            "demand_intensity": req.demand.intensity,
            "demand_source": req.demand.source,
        }
        self.log.write({"event": "admit", **out,
                        "node_predicted_cores": round(p.node.predicted_cores, 3),
                        "node_busy_cores": p.node.busy_cores})  # fmt: skip
        return out

    async def release(self, session: str, sandbox: str | None = None) -> dict[str, Any]:
        act = self.active.pop(session, None)
        if act is None:
            raise KeyError(session)
        p = act.placement
        p.node.sessions.pop(session, None)
        if p.worker is not None:
            p.worker.sessions.discard(session)
        self.released += 1
        learned = None
        usage = await self.cluster.sandbox_usage(p.node, sandbox) if sandbox else None
        if usage is not None:
            learned = self.demand.record(act.req.workload, *usage)
        self.log.write({"event": "release", "session": session, "node": p.node.name,
                        "workload": act.req.workload, "sandbox": sandbox,
                        "held_s": round(time.monotonic() - act.admitted, 3),
                        "cpu_s": usage[0] if usage else None,
                        "active_s": usage[1] if usage else None,
                        "tool_s": usage[2] if usage else None,
                        "learned_cores": learned})  # fmt: skip
        self.drain()
        return {"session": session, "learned_cores": learned}

    def learn_live(self) -> None:
        """Estimate workloads that have no finished session from their running ones."""
        usage: dict[str, list[tuple[float, float, float]]] = {}
        for session, act in self.active.items():
            row = act.placement.node.live.get(session)
            if act.req.workload and row is not None:
                usage.setdefault(act.req.workload, []).append(row)
        self.demand.observe_live(usage)

    def requeue(self) -> None:
        """Waiting sessions whose workload got an estimate while they waited take it, and
        move to the queue for their type, keeping arrival order."""
        waiters = [w for q in self.queues.values() for w in q if not w.fut.done()]
        moved = False
        for w in waiters:
            if self.demand.known(w.req.workload):
                w.req.demand = self.demand.predict(w.req.workload)
            queue = self._queue_of(w.req)
            if queue != w.queue:
                self.log.write({"event": "requeued", "session": w.req.session,
                                "from": w.queue, "to": queue,
                                "demand_cores": w.req.demand.cores,
                                "demand_intensity": w.req.demand.intensity})  # fmt: skip
                w.queue, moved = queue, True
        if moved:
            for name in self.queues:
                self.queues[name] = deque(
                    sorted((w for w in waiters if w.queue == name), key=lambda w: w.enqueued)
                )

    def drain(self) -> None:
        """Admit waiting sessions, in order within each queue, while they fit."""
        self.requeue()
        for name, q in self.queues.items():
            while q:
                w = q[0]
                if w.fut.done():  # timed out
                    q.popleft()
                    continue
                placement = self.policy.place(w.req, self.cluster)
                if placement is None:
                    break
                q.popleft()
                w.fut.set_result(self._commit(w.req, placement, name, w.enqueued))

    def expire(self) -> None:
        now = time.monotonic()
        for session, act in list(self.active.items()):
            if now - act.admitted > self.session_ttl_s:
                self.log.write({"event": "expired", "session": session})
                p = self.active.pop(session).placement
                p.node.sessions.pop(session, None)
                if p.worker is not None:
                    p.worker.sessions.discard(session)

    async def run(self, interval_s: float = 1.0) -> None:
        while True:
            await self.cluster.poll_once()
            self.learn_live()
            self.expire()
            self.drain()
            await asyncio.sleep(interval_s)

    def state(self) -> dict[str, Any]:
        return {
            "policy": self.policy.name,
            **self.cluster.state(),
            "queues": {n: [w.req.session for w in q] for n, q in self.queues.items()},
            "active": len(self.active),
            "admitted": dict(self.admitted),
            "timeouts": self.timeouts,
            "released": self.released,
            "demand": self.demand.state(),
        }

    def metrics(self) -> str:
        lines = [f'regal_sched_queue_depth{{queue="{n}"}} {len(q)}'
                 for n, q in self.queues.items()]  # fmt: skip
        lines.append(f"regal_sched_active_sessions {len(self.active)}")
        lines += [f'regal_sched_admitted_total{{reason="{r}"}} {n}'
                  for r, n in sorted(self.admitted.items())]  # fmt: skip
        lines.append(f"regal_sched_timeouts_total {self.timeouts}")
        for name, n in self.cluster.nodes.items():
            lbl = f'node="{name}",class="{n.node_class}"'
            lines.append(f"regal_sched_node_predicted_cores{{{lbl}}} {n.predicted_cores:.3f}")
            if n.busy_cores is not None:
                lines.append(f"regal_sched_node_busy_cores{{{lbl}}} {n.busy_cores:.3f}")
            lines.append(f"regal_sched_node_sessions{{{lbl}}} {len(n.sessions)}")
        return "\n".join(lines) + "\n"

    # HTTP

    def app(self, poll: bool = True) -> Starlette:
        @contextlib.asynccontextmanager
        async def lifespan(app: Starlette):
            task = asyncio.create_task(self.run()) if poll else None
            if poll:
                await self.cluster.poll_once()
            try:
                yield
            finally:
                if task is not None:
                    task.cancel()
                self.log.close()

        async def admit(request: Request) -> Response:
            try:
                body = json.loads(await request.body())
                session = str(body["session"])
                hint = body.get("demand_cores")
                hint = None if hint is None else float(hint)
                timeout_s = float(body.get("timeout_s", 600))
            except (ValueError, KeyError, TypeError) as e:
                return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
            try:
                out = await self.admit(session, body.get("workload"), hint, timeout_s)
            except Conflict as e:
                return JSONResponse({"error": str(e)}, status_code=409)
            except TimeoutError:
                return JSONResponse({"error": "not admitted before timeout"}, status_code=503)
            return JSONResponse(out)

        async def release(request: Request) -> Response:
            try:
                out = await self.release(
                    request.path_params["session"], request.query_params.get("sandbox")
                )
            except KeyError:
                return JSONResponse({"error": "no such session"}, status_code=404)
            return JSONResponse(out)

        async def cluster(_: Request) -> Response:
            return JSONResponse(self.state())

        async def metrics(_: Request) -> Response:
            return PlainTextResponse(self.metrics(), media_type="text/plain; version=0.0.4")

        async def healthz(_: Request) -> Response:
            return PlainTextResponse("ok")

        return Starlette(
            routes=[
                Route("/v1/sessions", admit, methods=["POST"]),
                Route("/v1/sessions/{session}", release, methods=["DELETE"]),
                Route("/v1/cluster", cluster),
                Route("/metrics", metrics),
                Route("/healthz", healthz),
            ],
            lifespan=lifespan,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cluster", required=True, type=Path, help="cluster file (JSON)")
    ap.add_argument("--policy", choices=POLICIES, default="regal")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9300)
    ap.add_argument("--log", help="decision log (JSONL)")
    ap.add_argument("--overcommit", type=float, default=1.0,
                    help="regal: expected cores allowed per core of capacity")  # fmt: skip
    ap.add_argument("--light-cores", type=float, default=1.0,
                    help="light: tools use fewer cores than this while running")  # fmt: skip
    ap.add_argument("--prior-cores", type=float, default=1.0,
                    help="expected cores of a workload never seen and without a hint")  # fmt: skip
    ap.add_argument("--token", default=os.environ.get("REGAL_TOOL_NODE_TOKEN"),
                    help="bearer token for the tool nodes")  # fmt: skip
    args = ap.parse_args()
    sched = Scheduler(
        Cluster.from_file(args.cluster, args.token),
        build_policy(args.policy, args.overcommit, args.light_cores),
        DemandModel(args.prior_cores),
        DecisionLog(args.log),
    )
    uvicorn.run(sched.app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
