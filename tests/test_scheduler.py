"""regal-scheduler: demand learning, placement policies, admission queues, HTTP API.

Tool nodes are faked with a small Starlette app behind httpx's ASGI transport.
"""

import asyncio
import json

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from regal.sched.cluster import Cluster, NodeState, WorkerState
from regal.sched.policy import (
    Demand,
    DemandModel,
    LeastLoad,
    Regal,
    RoundRobin,
    SessionRequest,
    build_policy,
)
from regal.sched.service import Conflict, DecisionLog, Scheduler

CONFIG = {
    "worker_max_sessions": 2,
    "nodes": [
        {"name": "gpu0", "class": "gpu", "tool_node": "http://gpu0:9200",
         "workers": ["http://gpu0:8000"], "reserve_cores": 1},
        {"name": "cpu0", "class": "cpu", "tool_node": "http://cpu0:9200"},
    ],
}  # fmt: skip


class FakeToolNodes:
    """GET /v1/node and GET /v1/sandboxes/{id} for each host."""

    def __init__(self, cores: dict[str, int]) -> None:
        self.cores = cores
        self.busy: dict[str, float] = dict.fromkeys(cores, 0.0)
        # sandbox -> (cpu_s, active_s) or (cpu_s, active_s, tool_s)
        self.usage: dict[str, tuple[float, ...]] = {}
        self.down: set[str] = set()
        self.boxes: dict[str, list[dict]] = {h: [] for h in cores}  # GET /v1/sandboxes

    def app(self, host: str) -> Starlette:
        async def node(_: Request):
            return JSONResponse({"cores": self.cores[host], "busy_cores": self.busy[host],
                                 "sandboxes": 0, "max_sandboxes": 16})  # fmt: skip

        async def sandbox(request: Request):
            cpu_s, active_s, *tool_s = self.usage[request.path_params["sid"]]
            return JSONResponse({"cpu_s": cpu_s, "active_s": active_s,
                                 "tool_s": tool_s[0] if tool_s else None})  # fmt: skip

        async def boxes(_: Request):
            return JSONResponse({"sandboxes": self.boxes[host]})

        return Starlette(routes=[Route("/v1/node", node), Route("/v1/sandboxes", boxes),
                                 Route("/v1/sandboxes/{sid}", sandbox)])  # fmt: skip

    def client(self) -> httpx.AsyncClient:
        fakes = self
        apps = {f"{h}:9200": httpx.ASGITransport(app=self.app(h)) for h in self.cores}

        class Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                host = request.url.netloc.decode()
                if host.split(":")[0] in fakes.down:
                    raise httpx.ConnectError("down", request=request)
                return await apps[host].handle_async_request(request)

        return httpx.AsyncClient(transport=Transport(), base_url="http://x")


async def make_cluster(fakes: FakeToolNodes, config=CONFIG) -> Cluster:
    cluster = Cluster.from_config(config)
    cluster.client = fakes.client()
    await cluster.poll_once()
    return cluster


def req(session: str, cores: float, workload: str | None = None) -> SessionRequest:
    return SessionRequest(session, workload, Demand(cores, "hint"))


# --- demand -----------------------------------------------------------------------


def test_demand_model_learns_per_workload():
    m = DemandModel(prior_cores=1.0, alpha=0.5)
    assert m.predict("tests").source == "prior"
    assert m.predict("tests", hint=3).cores == 3
    assert m.record("tests", cpu_s=20, active_s=10) == 2.0
    m.record("tests", cpu_s=40, active_s=10)  # 4 cores: EWMA -> 3
    d = m.predict("tests", hint=0.1)
    assert (d.cores, d.source, d.n) == (3.0, "learned", 2)  # learned beats a hint
    assert m.record(None, 1, 1) is None and m.record("x", 1, 0) is None


def test_intensity_not_lifetime_average_decides_the_request_type():
    m = DemandModel(alpha=0.5)
    # A build that waited on a slow LLM: 0.3 cores on average, but 3 cores while its
    # tools ran. Heavy, though its average is well under the threshold.
    m.record("build", cpu_s=30, active_s=100, tool_s=10)
    d = m.predict("build")
    assert (round(d.cores, 3), d.intensity) == (0.3, 3.0)
    assert SessionRequest("b", "build", d).heavy(light_cores=1.0)
    # Chat: tools barely use a core while they run.
    m.record("chat", cpu_s=0.5, active_s=50, tool_s=5)
    assert not SessionRequest("c", "chat", m.predict("chat")).heavy(1.0)
    # Without a tool time (older tool node), the type falls back to the average.
    m.record("old", cpu_s=50, active_s=100)
    assert m.predict("old").intensity is None
    assert not SessionRequest("o", "old", m.predict("old")).heavy(1.0)
    assert m.state()["build"] == {"cores": 0.3, "intensity": 3.0, "n": 1}


# --- policies ---------------------------------------------------------------------


async def test_cluster_reads_tool_nodes_and_marks_failures():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes)
    gpu, cpu = cluster.nodes["gpu0"], cluster.nodes["cpu0"]
    assert (gpu.cores, gpu.capacity, cpu.capacity) == (4, 3, 4)
    assert list(cluster.workers) == ["http://gpu0:8000"]
    fakes.down.add("cpu0")
    await cluster.poll_once()
    assert gpu.healthy and not cpu.healthy and not cpu.can_host_sandbox()


async def test_regal_sends_heavy_to_headroom_and_colocates_light():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    policy = Regal(light_cores=0.5)
    heavy = policy.place(req("h1", 2.0), cluster)
    # Most headroom after the session: cpu0 (4 - 2) beats gpu0 (3 - 2).
    assert (heavy.node.name, heavy.reason) == ("cpu0", "heavy_headroom")
    light = policy.place(req("l1", 0.2), cluster)
    assert (light.node.name, light.reason) == ("gpu0", "light_colocated")
    assert light.worker.url == "http://gpu0:8000"


async def test_regal_waits_when_cpu_or_gpu_slots_run_out_and_noadmit_does_not():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    regal, noadmit = Regal(), Regal(admission=False)
    cluster.nodes["cpu0"].sessions = {"a": 3.8}  # 4 - 3.8 - 1 = -0.8 after c
    cluster.nodes["gpu0"].sessions = {"b": 2.5}  # 3 - 2.5 - 1 = -0.5 after c
    assert regal.place(req("c", 1.0), cluster) is None  # no node has a core left
    p = noadmit.place(req("c", 1.0), cluster)
    assert p.reason == "overcommitted" and p.node.name == "gpu0"  # least over (-0.5)
    # A measured-busy node doesn't fit even if the predictions say it does.
    cluster.nodes["cpu0"].sessions = {}
    cluster.nodes["cpu0"].busy_cores = 4.0
    assert regal.place(req("c", 1.0), cluster) is None
    cluster.nodes["cpu0"].busy_cores = 0.0
    assert regal.place(req("c", 1.0), cluster).node.name == "cpu0"
    # GPU side: the only worker is at its session cap.
    cluster.workers["http://gpu0:8000"].sessions = {"x", "y"}
    assert regal.place(req("c", 0.1), cluster) is None
    assert noadmit.place(req("c", 0.1), cluster) is not None


async def test_a_session_bigger_than_any_node_fits_an_empty_node():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    p = Regal().place(req("big", 12.0), cluster)
    assert p is not None and p.node.name == "cpu0"
    cluster.nodes["cpu0"].sessions = {"big": 12.0}
    assert Regal().place(req("big2", 12.0), cluster).node.name == "gpu0"


async def test_baselines_ignore_cpu_demand():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    cluster.nodes["cpu0"].sessions = {"a": 100.0}
    rr = RoundRobin()
    assert [rr.place(req(f"s{i}", 4), cluster).node.name for i in range(4)] == [
        "cpu0", "gpu0", "cpu0", "gpu0",
    ]  # fmt: skip
    ll = LeastLoad()
    assert ll.place(req("s", 4), cluster).node.name == "gpu0"  # fewer sessions
    cluster.nodes["gpu0"].sessions = {"b": 0.1, "c": 0.1}
    assert ll.place(req("s", 4), cluster).node.name == "cpu0"
    with pytest.raises(ValueError):
        build_policy("nope")


# --- admission queues -------------------------------------------------------------


async def test_heavy_queue_does_not_block_light_sessions(tmp_path):
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes, {**CONFIG, "worker_max_sessions": 10})
    log = tmp_path / "sched.jsonl"
    sched = Scheduler(cluster, Regal(light_cores=0.5), DemandModel(), DecisionLog(log))
    a = await sched.admit("a", "build", hint=3.5)
    b = await sched.admit("b", "build", hint=2.5)
    assert {a["node"], b["node"]} == {"cpu0", "gpu0"}
    waiting = asyncio.create_task(sched.admit("c", "build", hint=2.0, timeout_s=5))
    await asyncio.sleep(0.01)
    assert sched.state()["queues"] == {"heavy": ["c"], "light": []}
    light = await sched.admit("d", "chat", hint=0.1)  # not stuck behind c
    assert light["queue"] == "light" and light["queued_ms"] == 0
    with pytest.raises(Conflict):
        await sched.admit("c", "build")
    # a ends having used 1 core on average: c is admitted on its node, and "build"
    # is learned from a's sandbox.
    fakes.usage["sbx-a"] = (30.0, 30.0)
    out = await sched.release(a["session"], sandbox="sbx-a")
    assert out["learned_cores"] == 1.0
    placed = await asyncio.wait_for(waiting, 1)
    assert placed["node"] == a["node"] and placed["queue"] == "heavy"
    assert placed["queued_ms"] > 0
    # Learned demand replaced c's hint while it waited.
    assert placed["demand_cores"] == 1.0 and placed["demand_source"] == "learned"
    events = [json.loads(x)["event"] for x in log.read_text().splitlines()]
    assert events == ["admit", "admit", "queued", "admit", "release", "admit"]
    sched.log.close()


async def test_admission_times_out_and_leaves_the_queue():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, Regal())
    cluster.nodes["cpu0"].sessions = {"x": 4.0}
    cluster.nodes["gpu0"].sessions = {"y": 3.0}
    with pytest.raises(TimeoutError):
        await sched.admit("late", "w", hint=1.0, timeout_s=0.05)
    assert sched.state()["queues"]["heavy"] == [] and sched.timeouts == 1
    with pytest.raises(KeyError):
        await sched.release("late")


async def test_http_api_end_to_end():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes)
    sched = Scheduler(cluster, build_policy("regal"))
    app = sched.app(poll=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        r = await c.post("/v1/sessions", json={"session": "s1", "workload": "w",
                                               "demand_cores": 0.1})  # fmt: skip
        assert r.status_code == 200, r.text
        p = r.json()
        assert p["tool_node"] == "http://gpu0:9200" and p["worker"] == "http://gpu0:8000"
        assert (await c.post("/v1/sessions", json={"session": "s1"})).status_code == 409
        assert (await c.post("/v1/sessions", json={})).status_code == 400
        state = (await c.get("/v1/cluster")).json()
        assert state["active"] == 1 and state["nodes"]["gpu0"]["sessions"] == 1
        assert (
            'regal_sched_admitted_total{reason="light_colocated"} 1'
            in (await c.get("/metrics")).text
        )
        fakes.usage["sb1"] = (5.0, 10.0, 2.0)
        r = await c.delete("/v1/sessions/s1", params={"sandbox": "sb1"})
        assert r.json()["learned_cores"] == 0.5
        assert (await c.delete("/v1/sessions/s1")).status_code == 404
        demand = (await c.get("/v1/cluster")).json()["demand"]
        assert demand == {"w": {"cores": 0.5, "intensity": 2.5, "n": 1}}


def test_worker_state_unlimited_slots():
    w = WorkerState("http://w", "n", max_sessions=0, sessions={"a", "b", "c"})
    assert w.has_slot()
    n = NodeState("n", "cpu", "http://t", cores=4, healthy=True, max_sandboxes=1)
    n.sessions["a"] = 1.0
    assert not n.can_host_sandbox()  # the placed session's sandbox counts


async def test_live_sessions_teach_a_new_workload_and_waiters_change_queue(tmp_path):
    """The bug the benchmark found: under load, sessions of a workload nobody has finished
    yet carry the prior (1 core = heavy) and queue behind heavy sessions, even when the
    workload is light. Live sandboxes now give an estimate within a poll or two, and
    waiting sessions move to the queue of their real type."""
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes, {**CONFIG, "worker_max_sessions": 10})
    log = tmp_path / "sched.jsonl"
    sched = Scheduler(cluster, Regal(), DemandModel(prior_cores=1.0), DecisionLog(log))
    # Two builds fill both nodes' CPU budget (hints), a first chat is placed on the prior.
    await sched.admit("build-0", "build", hint=3.9)
    await sched.admit("build-1", "build", hint=2.9)
    cluster.nodes["gpu0"].sessions["filler"] = 0.1  # budget left: cpu0 0.1, gpu0 0.0
    blocked = asyncio.create_task(sched.admit("build-2", "build", hint=2.0, timeout_s=5))
    await asyncio.sleep(0.01)
    chat = asyncio.create_task(sched.admit("chat-1", "chat", timeout_s=5))
    await asyncio.sleep(0.01)
    assert sched.state()["queues"] == {"heavy": ["build-2", "chat-1"], "light": []}
    # A chat session is running somewhere (admitted earlier on a hint): its sandbox shows
    # 4 s in tools and 0.2 CPU s, i.e. light.
    await sched.admit("chat-0", "chat", hint=0.05)
    node = sched.active["chat-0"].placement.node.name
    fakes.boxes[node] = [{"session": "chat-0", "cpu_s": 0.2, "active_s": 20, "tool_s": 4.0}]
    await cluster.poll_once()
    sched.learn_live()
    assert sched.demand.predict("chat").source == "live"
    assert sched.demand.state()["chat"]["live"] is True
    # Make room for a light session only (0.01 cores) and drain: chat-1 moves queue.
    cluster.nodes["cpu0"].sessions["build-0"] = 3.89
    sched.drain()
    placed = await asyncio.wait_for(chat, 1)
    assert placed["queue"] == "light" and placed["demand_source"] == "live"
    assert not blocked.done()  # the build still waits
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e for e in events if e["event"] == "requeued"][0]["to"] == "light"
    blocked.cancel()
    sched.log.close()


def test_live_estimates_need_enough_tool_time_and_yield_to_finished_sessions():
    m = DemandModel(min_live_tool_s=1.0)
    m.observe_live({"w": [(0.5, 10, 0.4), (0.1, 5, 0.3)]})  # 0.7 s in tools: too little
    assert m.predict("w").source == "prior"
    m.observe_live({"w": [(3.0, 10, 1.0), (1.0, 10, 1.0)]})
    d = m.predict("w")
    assert (d.source, d.cores, d.intensity, d.n) == ("live", 0.2, 2.0, 2)
    m.record("w", cpu_s=10, active_s=10, tool_s=5)
    m.observe_live({"w": [(3.0, 10, 1.0)]})  # ignored now
    assert m.predict("w").source == "learned" and "w" not in m.live
