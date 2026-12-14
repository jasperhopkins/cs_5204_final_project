"""regal-scheduler: cluster-wide session admission and placement (D2 + D3b).

    regal-scheduler --cluster cluster.json --policy regal --port 9300 [--log sched.jsonl]

A harness asks for a session before it starts and gets back a *pair*: the tool node
that will hold its sandbox and the inference worker that will hold its KV cache
(design note §3.2). It releases the session when done, naming its sandbox, and the
scheduler learns the workload's CPU demand from the sandbox's classified tool steps (D1)
and its GPU demand from the router's per-session token counts.

    POST   /v1/sessions        {session, workload?, demand_cores?, data?, timeout_s?}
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
the tool nodes. The ``regal`` policies make a session wait for CPU, for decode capacity,
or briefly for a node holding its data; ``central_fifo`` keeps every session in one FIFO
queue and waits for a worker session slot or a node below its cores; the other
baselines wait only when every node is at its sandbox cap.

``data`` lists the datasets the session's tools read (D3b). After placing a session on a
node without them, the scheduler counts them as on their way there, so the next
session that needs them follows.

**Tool calls** (``regal_calls`` only; other policies answer "home" at once). A tool node
started with ``--scheduler`` asks before running a call D1 predicts to be heavy:

    POST   /v1/calls           {session, home, cores, duration_s, offloadable?, data?,
                                sync_bytes?: {tool node URL: bytes}, workdir_bytes?, key?}
                               -> {call, node, tool_node, reason, est_s, home_s, waited_ms}
                               blocks while the call waits for room
    DELETE /v1/calls/{id}      {cpu_s?, wall_s?, sync_s?, sync_bytes?} when it has finished

An admitted call's cores count on its node until it finishes, so the next decision sees
it at once, ahead of any poll. Calls that wait are re-examined whenever a call or session
ends and after every poll; each waits at most its ski-rental budget, then runs at the
best candidate.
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

from regal.sched.cluster import Cluster, Usage
from regal.sched.policy import (
    POLICIES,
    CallPlacement,
    CallPlacer,
    CallRequest,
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
class _CallWaiter:
    req: CallRequest
    fut: asyncio.Future


@dataclass(slots=True)
class _ActiveCall:
    req: CallRequest
    placement: CallPlacement
    admitted: float  # monotonic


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
        names = ("all",) if getattr(policy, "single_queue", False) else ("heavy", "light")
        self.queues: dict[str, deque[_Waiter]] = {n: deque() for n in names}
        self.active: dict[str, _Active] = {}
        self.admitted: Counter[str] = Counter()  # by reason
        self.timeouts = 0
        self.released = 0
        self.call_waiters: list[_CallWaiter] = []
        self.calls: dict[str, _ActiveCall] = {}
        self.calls_admitted: Counter[str] = Counter()  # by reason
        self._call_ids = 0

    def _queue_of(self, req: SessionRequest) -> str:
        if "all" in self.queues:
            return "all"
        return "heavy" if req.heavy(self.policy.light_cores) else "light"

    def _queued(self, session: str) -> bool:
        return any(w.req.session == session for q in self.queues.values() for w in q)

    async def admit(
        self,
        session: str,
        workload: str | None = None,
        hint: float | None = None,
        timeout_s: float = 600.0,
        data: list[str] | None = None,
    ) -> dict[str, Any]:
        if session in self.active or self._queued(session):
            raise Conflict(f"session {session!r} is already admitted or waiting")
        t0 = time.monotonic()
        req = SessionRequest(
            session, workload, self.demand.predict(workload, hint), list(data or []), t0
        )
        queue = self._queue_of(req)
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
        fetch = [d for d in req.data if not p.node.holds(d)]  # held or on its way
        for d in fetch:
            p.node.incoming.setdefault(d, now)
        gpu = req.demand.gpu if req.demand.gpu is not None else 1.0
        if p.worker is not None:
            p.worker.sessions.add(req.session)
            p.worker.gpu[req.session] = gpu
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
            "demand_gpu": req.demand.gpu,
            "data": req.data,
            "data_fetch": fetch,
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
            p.worker.gpu.pop(session, None)
        self.released += 1
        learned = None
        usage = await self.cluster.sandbox_usage(p.node, sandbox) if sandbox else None
        llm = await self.cluster.router_usage(session)
        gpu = self._gpu_demand(usage, llm, p)
        if usage is not None:
            learned = self.demand.record(act.req.workload, usage.cpu_s, usage.active_s,
                                         usage.tool_s, d1=usage.d1, gpu=gpu)  # fmt: skip
        self.log.write({"event": "release", "session": session, "node": p.node.name,
                        "workload": act.req.workload, "sandbox": sandbox,
                        "held_s": round(time.monotonic() - act.admitted, 3),
                        "cpu_s": usage.cpu_s if usage else None,
                        "active_s": usage.active_s if usage else None,
                        "tool_s": usage.tool_s if usage else None,
                        "d1": usage.d1 if usage else None,
                        "llm": llm, "gpu": gpu,
                        "learned_cores": learned})  # fmt: skip
        self.drain()
        self.drain_calls()
        return {"session": session, "learned_cores": learned, "learned_gpu": gpu}

    @staticmethod
    def _gpu_demand(usage: Usage | None, llm: dict | None, p: Placement) -> float | None:
        """Decode slots the session kept busy: its LLM calls' GPU seconds on an idle
        worker over those plus its tool seconds (neither stretches with contention)."""
        if not llm or p.worker is None:
            return None
        gpu_s = p.worker.gpu_seconds(llm)
        tool_s = (usage.tool_s if usage else None) or 0.0
        if usage is not None and usage.d1 and usage.d1.get("tool_s"):
            tool_s = float(usage.d1["tool_s"])
        return gpu_s / (gpu_s + tool_s) if gpu_s + tool_s > 0 else None

    # tool calls

    @property
    def call_placer(self):
        return getattr(self.policy, "calls", None)

    async def admit_call(self, body: dict[str, Any]) -> dict[str, Any]:
        """Where a tool call runs (see the module notes). Raises ValueError on a bad
        request."""
        session = str(body["session"])
        cores = max(0.0, float(body["cores"]))
        duration_s = max(0.0, float(body["duration_s"]))
        self._call_ids += 1
        call = f"c{self._call_ids}"
        home = self.cluster.node_of(body.get("home"))
        placer = self.call_placer
        t0 = time.monotonic()
        if home is None or placer is None:
            # No call-level policy, or a tool node the cluster file doesn't list: run it
            # where it is, untracked.
            return {"call": None, "node": home.name if home else None,
                    "tool_node": body.get("home"), "reason": "call_untracked",
                    "waited_ms": 0.0}  # fmt: skip
        act = self.active.get(session)
        sync = {}
        for url, nbytes in (body.get("sync_bytes") or {}).items():
            n = self.cluster.node_of(url)
            if n is not None:
                sync[n.name] = int(nbytes)
        req = CallRequest(
            call=call,
            session=session,
            home=home,
            cores=cores,
            duration_s=duration_s,
            offloadable=bool(body.get("offloadable", False)),
            data=list(act.req.data if act else body.get("data") or []),
            sync_bytes=sync,
            workdir_bytes=int(body.get("workdir_bytes") or 0),
            arrived=t0,
        )
        key = body.get("key")
        p = placer.place(req, self.cluster)
        if p is None:
            wait, budget, room = placer.worth_waiting(req, self.cluster)
            if not wait:
                p = placer.place(req, self.cluster, force=True)
                assert p is not None
                return self._commit_call(req, p, key, room_s=room)
            fut = asyncio.get_running_loop().create_future()
            waiter = _CallWaiter(req, fut)
            self.call_waiters.append(waiter)
            self.log.write({"event": "call_queued", "call": call, "session": session,
                            "key": key, "home": home.name, "cores": req.cores,
                            "duration_s": req.duration_s, "budget_s": round(budget, 3),
                            "room_s": round(room, 3),
                            "home_load": round(home.call_load(), 3)})  # fmt: skip
            try:
                p = await asyncio.wait_for(asyncio.shield(fut), budget)
            except TimeoutError:
                if fut.done():
                    p = fut.result()
                else:
                    fut.cancel()
                    with contextlib.suppress(ValueError):
                        self.call_waiters.remove(waiter)
                    p = placer.place(req, self.cluster, force=True)
            assert p is not None
        return self._commit_call(req, p, key)

    def _commit_call(
        self, req: CallRequest, p: CallPlacement, key: Any, room_s: float | None = None
    ) -> dict[str, Any]:
        now = time.monotonic()
        p.node.calls[req.call] = req.cores
        p.node.call_ends[req.call] = now + p.est_s
        self.calls[req.call] = _ActiveCall(req, p, now)
        self.calls_admitted[p.reason] += 1
        out = {
            "call": req.call,
            "session": req.session,
            "node": p.node.name,
            "tool_node": p.node.tool_node,
            "reason": p.reason,
            "est_s": round(p.est_s, 3),
            "home_s": round(p.home_s, 3),
            "waited_ms": round((now - req.arrived) * 1000, 1),
        }
        self.log.write({"event": "call_admit", **out, "key": key, "home": req.home.name,
                        "cores": req.cores, "duration_s": req.duration_s,
                        "node_call_load": round(p.node.call_load(), 3),
                        "home_call_load": round(req.home.call_load(), 3),
                        **({} if room_s is None else {"room_s": round(room_s, 3)})})  # fmt: skip
        return out

    def release_call(self, call: str, observed: dict[str, Any] | None = None) -> bool:
        act = self.calls.pop(call, None)
        if act is None:
            return False
        act.placement.node.calls.pop(call, None)
        act.placement.node.call_ends.pop(call, None)
        self.log.write({"event": "call_done", "call": call, "session": act.req.session,
                        "node": act.placement.node.name, "reason": act.placement.reason,
                        "cores": act.req.cores, "duration_s": act.req.duration_s,
                        "est_s": round(act.placement.est_s, 3),
                        "held_s": round(time.monotonic() - act.admitted, 3),
                        **(observed or {})})  # fmt: skip
        self.drain_calls()
        return True

    def drain_calls(self) -> None:
        """Admit waiting calls that fit now, oldest first. Calls differ in where they may
        run, so one that can't run doesn't block the others."""
        placer = self.call_placer
        if placer is None:
            return
        for w in list(self.call_waiters):
            if w.fut.done():
                self.call_waiters.remove(w)
                continue
            p = placer.place(w.req, self.cluster)
            if p is not None:
                self.call_waiters.remove(w)
                w.fut.set_result(p)

    def expire_calls(self, ttl_s: float = 3600.0) -> None:
        """Forget calls whose tool node never reported them finished."""
        now = time.monotonic()
        for call, act in list(self.calls.items()):
            if now - act.admitted > ttl_s:
                self.log.write({"event": "call_expired", "call": call})
                self.release_call(call)

    def learn_live(self) -> None:
        """Estimate workloads that have no finished session from their running ones."""
        usage: dict[str, list[tuple]] = {}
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
                    p.worker.gpu.pop(session, None)

    async def run(self, interval_s: float = 1.0) -> None:
        while True:
            await self.cluster.poll_once()
            self.learn_live()
            self.expire()
            self.expire_calls()
            self.drain()
            self.drain_calls()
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
            "calls": {
                "active": len(self.calls),
                "waiting": len(self.call_waiters),
                "admitted": dict(self.calls_admitted),
            },  # fmt: skip
        }

    def metrics(self) -> str:
        lines = [f'regal_sched_queue_depth{{queue="{n}"}} {len(q)}'
                 for n, q in self.queues.items()]  # fmt: skip
        lines.append(f"regal_sched_active_sessions {len(self.active)}")
        lines += [f'regal_sched_admitted_total{{reason="{r}"}} {n}'
                  for r, n in sorted(self.admitted.items())]  # fmt: skip
        lines.append(f"regal_sched_timeouts_total {self.timeouts}")
        lines += [f'regal_sched_calls_admitted_total{{reason="{r}"}} {n}'
                  for r, n in sorted(self.calls_admitted.items())]  # fmt: skip
        lines.append(f"regal_sched_calls_waiting {len(self.call_waiters)}")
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
                data = body.get("data") or []
                if not (isinstance(data, list) and all(isinstance(d, str) for d in data)):
                    raise ValueError("data must be a list of dataset names")
            except (ValueError, KeyError, TypeError) as e:
                return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
            try:
                out = await self.admit(session, body.get("workload"), hint, timeout_s, data)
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

        async def admit_call(request: Request) -> Response:
            try:
                body = json.loads(await request.body())
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                out = await self.admit_call(body)
            except (ValueError, KeyError, TypeError) as e:
                return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
            return JSONResponse(out)

        async def release_call(request: Request) -> Response:
            try:
                raw = await request.body()
                observed = json.loads(raw) if raw else {}
                if not isinstance(observed, dict):
                    raise ValueError("body must be a JSON object")
            except ValueError as e:
                return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
            if not self.release_call(request.path_params["call"], observed):
                return JSONResponse({"error": "no such call"}, status_code=404)
            return Response(status_code=204)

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
                Route("/v1/calls", admit_call, methods=["POST"]),
                Route("/v1/calls/{call}", release_call, methods=["DELETE"]),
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
    ap.add_argument("--gpu-overcommit", type=float, default=2.0,
                    help="regal: expected decode slots allowed per worker slot")  # fmt: skip
    g = ap.add_argument_group("tool calls (regal_calls)")
    g.add_argument("--offload-margin", type=float, default=0.2,
                   help="another node must beat home by this share of the call")  # fmt: skip
    g.add_argument("--satellite-create-s", type=float, default=2.0,
                   help="expected seconds to create a satellite sandbox on a node")  # fmt: skip
    g.add_argument("--max-call-wait-s", type=float, default=30.0,
                   help="longest a call waits for room before running anyway")  # fmt: skip
    ap.add_argument("--router", help="regal-router URL for per-session LLM usage "
                    "(overrides the cluster file's)")  # fmt: skip
    ap.add_argument("--token", default=os.environ.get("REGAL_TOOL_NODE_TOKEN"),
                    help="bearer token for the tool nodes")  # fmt: skip
    args = ap.parse_args()
    cluster = Cluster.from_file(args.cluster, args.token)
    if args.router:
        cluster.router = args.router.rstrip("/")
    sched = Scheduler(
        cluster,
        build_policy(
            args.policy,
            args.overcommit,
            args.light_cores,
            args.gpu_overcommit,
            CallPlacer(
                args.overcommit,
                args.offload_margin,
                args.satellite_create_s,
                max_wait_s=args.max_call_wait_s,
            ),  # fmt: skip
        ),
        DemandModel(args.prior_cores, use_d1=args.policy != "regal_nod1"),
        DecisionLog(args.log),
    )
    uvicorn.run(sched.app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
