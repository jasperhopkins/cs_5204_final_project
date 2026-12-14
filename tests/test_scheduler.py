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
    CallPlacer,
    CallRequest,
    CentralFifo,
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
        self.extra: dict[str, dict] = {h: {} for h in cores}  # more GET /v1/node fields
        self.d1: dict[str, dict] = {}  # sandbox -> D1 summary
        self.llm: dict[str, dict] = {}  # router: session -> usage

    def app(self, host: str) -> Starlette:
        async def node(_: Request):
            body = {"cores": self.cores[host], "busy_cores": self.busy[host],
                    "sandboxes": 0, "max_sandboxes": 16}  # fmt: skip
            return JSONResponse(body | self.extra[host])

        async def sandbox(request: Request):
            sid = request.path_params["sid"]
            cpu_s, active_s, *tool_s = self.usage[sid]
            return JSONResponse({"cpu_s": cpu_s, "active_s": active_s,
                                 "tool_s": tool_s[0] if tool_s else None,
                                 "d1": self.d1.get(sid)})  # fmt: skip

        async def boxes(_: Request):
            return JSONResponse({"sandboxes": self.boxes[host]})

        return Starlette(routes=[Route("/v1/node", node), Route("/v1/sandboxes", boxes),
                                 Route("/v1/sandboxes/{sid}", sandbox)])  # fmt: skip

    def router(self) -> Starlette:
        async def usage(request: Request):
            u = self.llm.get(request.path_params["session"])
            return JSONResponse(u or {"error": "no"}, status_code=200 if u else 404)

        return Starlette(routes=[Route("/v1/sessions/{session}", usage)])

    def client(self) -> httpx.AsyncClient:
        fakes = self
        apps = {f"{h}:9200": httpx.ASGITransport(app=self.app(h)) for h in self.cores}
        apps["router:8080"] = httpx.ASGITransport(app=self.router())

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


# --- D1 signals (step 1) ------------------------------------------------------------


def d1(steps: int, tool_s: float, work_cpu_s: float, disk: int = 0) -> dict:
    return {"steps": steps, "tool_s": tool_s, "work_cpu_s": work_cpu_s, "disk_bytes": disk}


def test_d1_labels_replace_cgroup_counters_unless_ablated():
    # The cgroup saw 12 CPU s over 6 s of tools (2 cores), but 4 s of that CPU was the
    # harness (podman exec); D1's labelled work is 8 CPU s over 8 s of steps: 1 core.
    with_d1, without = DemandModel(), DemandModel(use_d1=False)
    for m in (with_d1, without):
        m.record("w", cpu_s=12, active_s=20, tool_s=6, d1=d1(4, 8.0, 8.0, disk=2_000))
    a, b = with_d1.predict("w"), without.predict("w")
    assert (a.cores, a.intensity, a.disk_bps) == (0.4, 1.0, 100)
    assert (b.cores, b.intensity, b.disk_bps) == (0.6, 2.0, None)
    # A tool node without D1 summaries: cgroup counters either way.
    m = DemandModel()
    m.record("old", cpu_s=12, active_s=20, tool_s=6, d1=None)
    assert m.predict("old").intensity == 2.0


def test_d1_steps_give_a_live_estimate_before_a_second_of_tool_time():
    m = DemandModel(min_live_tool_s=1.0, min_live_steps=2)
    rows = [(0.9, 5, 0.5, d1(2, 0.5, 0.9))]  # two classified steps in 0.5 s
    m.observe_live({"w": rows})
    d = m.predict("w")
    assert (d.source, d.intensity) == ("live", 1.8)
    nod1 = DemandModel(min_live_tool_s=1.0, use_d1=False)
    nod1.observe_live({"w": rows})
    assert nod1.predict("w").source == "prior"  # waits for a second of tool time
    m.observe_live({"w": [(0.9, 5, 0.5, d1(1, 0.5, 0.9))]})  # one step is not enough
    assert m.predict("w").source == "prior"


async def test_predicted_inflight_cores_count_before_the_measurement_sees_them():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    fakes.extra["cpu0"] = {"inflight": {"count": 1, "expected_cores": 4.0}}
    fakes.extra["gpu0"] = {"inflight": {"count": 1, "expected_cores": 4.0}}
    cluster = await make_cluster(fakes)
    assert cluster.nodes["cpu0"].inflight_cores == 4.0
    assert build_policy("regal").place(req("h", 2.0), cluster) is None  # both just got bursts
    assert build_policy("regal_nod1").place(req("h", 2.0), cluster).node.name == "cpu0"
    fakes.extra["cpu0"] = {"inflight": {"count": 1, "expected_cores": 1.0}}
    await cluster.poll_once()
    assert build_policy("regal").place(req("h", 2.0), cluster).node.name == "cpu0"


# --- GPU demand (step 3) ------------------------------------------------------------

GPU_CONFIG = {**CONFIG, "worker_max_sessions": 2, "worker_slots": 2, "worker_tpot_ms": 10,
              "worker_prefill_ms_per_1k": 100, "router": "http://router:8080"}  # fmt: skip


def gpu_req(session: str, gpu: float | None) -> SessionRequest:
    return SessionRequest(session, None, Demand(0.1, "hint", gpu=gpu))


async def test_workers_admit_by_expected_decode_slots_not_session_count():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}), GPU_CONFIG)
    w = cluster.workers["http://gpu0:8000"]
    assert (w.slots, w.tpot_ms, w.max_sessions) == (2, 10.0, 2)
    regal = Regal(gpu_overcommit=1.0)
    sesscap = build_policy("regal_sesscap")
    # Five tool-heavy sessions each keep 0.3 slots busy: 1.5 of 2 slots. The session cap
    # of 2 would have stopped at two.
    w.sessions = {f"b{i}" for i in range(5)}
    w.gpu = dict.fromkeys(w.sessions, 0.3)
    assert sesscap.place(gpu_req("x", 0.3), cluster) is None
    assert regal.place(gpu_req("x", 0.3), cluster) is not None
    assert regal.place(gpu_req("chat", 0.9), cluster) is None  # 1.5 + 0.9 > 2
    assert regal.place(gpu_req("new", None), cluster) is None  # unknown counts as 1 slot
    w.kv_sessions = 5  # KV memory caps sessions regardless of slots
    assert regal.place(gpu_req("x", 0.1), cluster) is None


async def test_release_learns_gpu_demand_from_the_router():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes, GPU_CONFIG)
    sched = Scheduler(cluster, Regal())
    await sched.admit("s1", "chat", hint=0.1)
    assert cluster.workers["http://gpu0:8000"].gpu == {"s1": 1.0}  # prior: a full slot
    fakes.usage["sb1"] = (1.0, 20.0, 2.0)
    fakes.d1["sb1"] = d1(4, 2.0, 1.0)
    # 600 decode tokens x 10 ms + 2000 uncached prompt tokens x 0.1 ms = 6.2 GPU s,
    # against 2 s of tools: 6.2 / 8.2 of a slot.
    fakes.llm["s1"] = {"calls": 4, "prompt_tokens": 9000, "cached_tokens": 7000,
                       "completion_tokens": 600, "llm_s": 30.0}  # fmt: skip
    out = await sched.release("s1", sandbox="sb1")
    assert out["learned_gpu"] == pytest.approx(6.2 / 8.2)
    d = sched.demand.predict("chat")
    assert d.gpu == pytest.approx(6.2 / 8.2) and d.intensity == 0.5
    assert cluster.workers["http://gpu0:8000"].gpu == {}


# --- data locality (step 2) ---------------------------------------------------------

GB = 1_000_000_000


async def data_cluster(fakes: FakeToolNodes) -> Cluster:
    fakes.extra["gpu0"] = {"datasets": {"corpus": 2 * GB}}
    return await make_cluster(fakes, {**CONFIG, "worker_max_sessions": 10,
                                      "link_bps": GB})  # fmt: skip


def data_req(session: str, cores: float, data: list[str], arrived: float | None = None):
    r = SessionRequest(session, None, Demand(cores, "hint"), data)
    if arrived is not None:
        r.arrived = arrived
    return r


async def test_sessions_go_where_their_data_is():
    cluster = await data_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    assert cluster.dataset_bytes("corpus") == 2 * GB
    regal = Regal()
    # Heavy: cpu0 has more headroom, but gpu0 holds the 2 GB corpus (2 s to fetch).
    p = regal.place(data_req("h", 2.0, ["corpus"]), cluster)
    assert (p.node.name, p.reason) == ("gpu0", "heavy_data_local")
    assert (
        build_policy("regal_nodata").place(data_req("h", 2.0, ["corpus"]), cluster).node.name
        == "cpu0"
    )
    # A dataset nobody holds costs nothing to choose between nodes.
    assert regal.place(data_req("h", 2.0, ["other"]), cluster).node.name == "cpu0"


async def test_waits_for_the_data_holder_no_longer_than_fetching_takes():
    import time

    cluster = await data_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    cluster.nodes["gpu0"].sessions = {"x": 3.0}  # the holder is full
    regal = Regal()
    fresh = data_req("h", 1.0, ["corpus"])
    assert regal.place(fresh, cluster) is None  # 2 s to fetch: worth waiting a bit
    waited = data_req("h", 1.0, ["corpus"], arrived=time.monotonic() - 2.5)
    p = regal.place(waited, cluster)
    assert (p.node.name, p.reason) == ("cpu0", "heavy_data_fetch")
    assert Regal(admission=False).place(fresh, cluster).node.name == "cpu0"


async def test_the_next_session_follows_data_on_its_way():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await data_cluster(fakes)
    cluster.nodes["gpu0"].sessions = {"x": 3.0}
    sched = Scheduler(cluster, build_policy("regal_noadmit"))
    a = await sched.admit("a", "scan", hint=1.0, data=["corpus"])
    assert (a["node"], a["data_fetch"]) == ("cpu0", ["corpus"])
    assert cluster.nodes["cpu0"].holds("corpus")
    cluster.nodes["gpu0"].sessions = {}
    b = await sched.admit("b", "scan", hint=1.0, data=["corpus"])
    assert b["node"] == "cpu0" and b["data_fetch"] == []  # more headroom, and warm
    # The node reports it once staged; a node that never got it forgets the promise.
    fakes.extra["cpu0"] = {"datasets": {"corpus": 2 * GB}}
    await cluster.poll_once()
    assert cluster.nodes["cpu0"].incoming == {} and cluster.nodes["cpu0"].holds("corpus")


# --- centralized baseline (step 4) --------------------------------------------------


async def test_central_fifo_has_one_queue_and_global_admission():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes)  # worker cap: 2 sessions
    sched = Scheduler(cluster, CentralFifo())
    fakes.busy["cpu0"] = 1.0
    await cluster.poll_once()
    a = await sched.admit("a", "build", hint=4.0)
    assert (a["node"], a["queue"], a["reason"]) == ("gpu0", "all", "central")  # least busy
    await sched.admit("b", "chat", hint=0.1)
    # Worker full: both a heavy and a light session wait, in one FIFO.
    c = asyncio.create_task(sched.admit("c", "build", hint=4.0, timeout_s=5))
    d = asyncio.create_task(sched.admit("d", "chat", hint=0.1, timeout_s=5))
    await asyncio.sleep(0.01)
    assert sched.state()["queues"] == {"all": ["c", "d"]}
    await sched.release("a")
    assert (await asyncio.wait_for(c, 1))["session"] == "c"
    assert not d.done()  # head-of-line: d waits behind c for the next slot
    # Every node at or above its cores: wait even with a free worker slot.
    await sched.release("b")
    await asyncio.wait_for(d, 1)
    await sched.release("c")
    fakes.busy.update(gpu0=4.0, cpu0=4.0)
    await cluster.poll_once()
    assert CentralFifo().place(req("e", 0.1), cluster) is None


# --- tool-call admission and placement (regal_calls) --------------------------------

GPU0, CPU0 = "http://gpu0:9200", "http://cpu0:9200"


def call_req(cluster, cores, duration_s, offloadable=True, data=(), sync=None, wd=0):
    return CallRequest("c", "s", cluster.nodes["gpu0"], cores, duration_s, offloadable,
                       list(data), sync or {}, wd)  # fmt: skip


async def test_a_call_runs_at_home_while_home_has_room():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    p = CallPlacer().place(call_req(cluster, 2.0, 4.0), cluster)
    assert (p.node.name, p.reason, p.est_s) == ("gpu0", "call_home", 4.0)


async def test_a_call_moves_only_when_the_move_pays_for_itself():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    cluster.nodes["gpu0"].calls = {"x": 3.0}  # home (3 cores for tools) is full
    placer = CallPlacer()
    # 4 s call: 6.7 s shared at home; 6.3 s on cpu0 with a new satellite (2 s to create):
    # not better by the 0.8 s margin, so it waits for home, at most 2.3 s.
    short = call_req(cluster, 2.0, 4.0)
    assert placer.place(short, cluster) is None
    assert round(placer.wait_budget_s(short, cluster), 2) == 2.3
    # With a satellite already there and in step, moving costs only the sync overhead.
    p = placer.place(call_req(cluster, 2.0, 4.0, sync={"cpu0": 0}), cluster)
    assert (p.node.name, p.reason) == ("cpu0", "call_offload")
    # A long call pays for creating the satellite.
    p = placer.place(call_req(cluster, 2.0, 10.0), cluster)
    assert (p.node.name, round(p.est_s, 1), round(p.home_s, 1)) == ("cpu0", 12.3, 16.7)
    # Changed files cost link time: 10 GB at 1 GB/s outweighs the slowdown at home.
    cluster.link_bps = GB
    assert placer.place(call_req(cluster, 2.0, 10.0, wd=10 * GB), cluster) is None
    # Not offloadable: wait for home; forced, run there overcommitted.
    stuck = call_req(cluster, 2.0, 10.0, offloadable=False)
    assert placer.place(stuck, cluster) is None
    assert placer.place(stuck, cluster, force=True).reason == "call_home_overcommit"


async def test_a_call_only_moves_to_nodes_that_hold_its_data():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes)
    cluster.nodes["gpu0"].calls = {"x": 3.0}
    placer = CallPlacer()
    assert placer.place(call_req(cluster, 2.0, 10.0, data=["corpus"]), cluster) is None
    cluster.nodes["cpu0"].incoming = {"corpus": 0.0}  # on its way is not enough
    assert placer.place(call_req(cluster, 2.0, 10.0, data=["corpus"]), cluster) is None
    fakes.extra["cpu0"] = {"datasets": {"corpus": GB}}
    await cluster.poll_once()
    p = placer.place(call_req(cluster, 2.0, 10.0, data=["corpus"]), cluster)
    assert p.node.name == "cpu0"


async def test_call_load_uses_the_ledger_and_d1_predictions_before_the_measurement():
    fakes = FakeToolNodes({"gpu0": 4, "cpu0": 4})
    cluster = await make_cluster(fakes)
    n = cluster.nodes["cpu0"]
    fakes.busy["cpu0"] = 3.5  # a 5 s window still showing a burst that has ended
    await cluster.poll_once()
    assert n.call_load() == 3.5  # no D1: the measurement is all there is
    fakes.extra["cpu0"] = {"inflight": {"expected_cores": 0.5}}
    await cluster.poll_once()
    assert n.call_load() == 0.5
    n.calls = {"a": 2.0}  # admitted, not reported by the node yet
    assert n.call_load() == 2.0


async def test_scheduler_holds_calls_for_room_and_releases_them_in_order():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, build_policy("regal_calls"))
    a = await sched.admit_call({"session": "s1", "home": GPU0, "cores": 3, "duration_s": 3})
    assert a["reason"] == "call_home" and cluster.nodes["gpu0"].calls == {a["call"]: 3.0}
    # b would take 16.7 s shared now (budget 6.7 s); a frees the cores in ~3 s: wait.
    b = asyncio.create_task(sched.admit_call(
        {"session": "s2", "home": GPU0, "cores": 2, "duration_s": 10}))  # fmt: skip
    await asyncio.sleep(0.01)
    assert not b.done() and sched.state()["calls"]["waiting"] == 1
    # An offloadable call with a satellite in step on cpu0 doesn't wait.
    c = await sched.admit_call({"session": "s3", "home": GPU0, "cores": 2, "duration_s": 10,
                                "offloadable": True, "sync_bytes": {CPU0: 0}})  # fmt: skip
    assert (c["node"], c["reason"], c["tool_node"]) == ("cpu0", "call_offload", CPU0)
    assert sched.release_call(a["call"], {"cpu_s": 29.0})
    b = await asyncio.wait_for(b, 1)
    assert b["reason"] == "call_home" and b["waited_ms"] > 0
    assert not sched.release_call(a["call"])  # already released
    assert sched.state()["calls"]["admitted"] == {"call_home": 2, "call_offload": 1}


async def test_a_waiting_call_runs_after_its_ski_rental_budget():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, build_policy("regal_calls"))
    cluster.nodes["gpu0"].calls = {"x": 3.0}
    # 0.3 s call, 0.4 s shared at home: waiting longer than 0.1 s isn't worth it.
    out = await asyncio.wait_for(sched.admit_call(
        {"session": "s", "home": GPU0, "cores": 1, "duration_s": 0.3}), 2)  # fmt: skip
    assert out["reason"] == "call_home_overcommit" and 90 <= out["waited_ms"] < 1000
    assert sched.call_waiters == []


async def test_a_call_does_not_wait_for_room_that_will_not_come_in_time():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, build_policy("regal_calls"))
    a = await sched.admit_call({"session": "s1", "home": GPU0, "cores": 3, "duration_s": 30})
    # b: 1.67 s shared now, budget 0.67 s, but a holds the cores for ~30 s: run now.
    b = await asyncio.wait_for(sched.admit_call(
        {"session": "s2", "home": GPU0, "cores": 2, "duration_s": 1}), 1)  # fmt: skip
    assert b["reason"] == "call_home_overcommit" and b["waited_ms"] < 50
    assert sched.call_waiters == [] and set(cluster.nodes["gpu0"].calls) == {a["call"], b["call"]}
    placer = sched.policy.calls
    req = CallRequest("c", "s3", cluster.nodes["gpu0"], 2, 1, False)
    assert placer.room_in_s(cluster.nodes["gpu0"], req) > 25
    assert sched.release_call(a["call"]) and sched.release_call(b["call"])
    assert cluster.nodes["gpu0"].call_ends == {}
    assert placer.room_in_s(cluster.nodes["gpu0"], req) == 0.0


async def test_policies_without_call_placement_leave_calls_alone():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, build_policy("regal"))
    out = await sched.admit_call({"session": "s", "home": GPU0, "cores": 4, "duration_s": 9})
    assert (out["call"], out["reason"], out["tool_node"]) == (None, "call_untracked", GPU0)
    assert cluster.nodes["gpu0"].calls == {}


async def test_call_http_api():
    cluster = await make_cluster(FakeToolNodes({"gpu0": 4, "cpu0": 4}))
    sched = Scheduler(cluster, build_policy("regal_calls"))
    transport = httpx.ASGITransport(app=sched.app(poll=False))
    async with httpx.AsyncClient(transport=transport, base_url="http://s") as c:
        r = await c.post("/v1/calls", json={"session": "s", "home": CPU0, "cores": 1,
                                            "duration_s": 2})  # fmt: skip
        assert r.status_code == 200 and r.json()["node"] == "cpu0"
        call = r.json()["call"]
        assert (await c.post("/v1/calls", json={"session": "s"})).status_code == 400
        r = await c.request("DELETE", f"/v1/calls/{call}", json={"cpu_s": 1.9, "wall_s": 2})
        assert r.status_code == 204
        assert (await c.delete(f"/v1/calls/{call}")).status_code == 404
        assert "regal_sched_calls_admitted_total" in (await c.get("/metrics")).text
