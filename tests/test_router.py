"""Inference router: prefix tree, policies, worker pool, and the gateway end to end
against mock vLLM workers (in process, over ASGI)."""

import json

import httpx
import pytest

from regal.events import Regime
from regal.harness.mock_llm import LatencyModel
from regal.harness.mock_llm import create_app as mock_app
from regal.proxy.llm_proxy import ProxyConfig
from regal.proxy.llm_proxy import create_app as proxy_app
from regal.router.gateway import DecisionLog, create_app, routing_text
from regal.router.policy import (
    CacheAware,
    CacheAwareConfig,
    LeastLoad,
    RoundRobin,
    RouteRequest,
    SessionAffinity,
)
from regal.router.pool import DnsSource, Worker, WorkerPool
from regal.router.radix import RadixTree
from regal.sinks import MemorySink

# --- Radix tree --------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def test_tree_matches_longest_prefix_and_most_recent_holder():
    t = RadixTree(Clock())
    t.insert("system: be brief|user: fix bug 1", "a")
    t.insert("system: be brief|user: fix bug 2", "b")
    assert t.match("system: be brief|user: fix bug 1|assistant: ok") == (32, "a")
    # Shared prefix: both hold it, b used it last.
    assert t.match("system: be brief|user: write docs") == (len("system: be brief|user: "), "b")
    assert t.match("system: be brief|user: w", allowed={"a"}) == (23, "a")
    assert t.match("unrelated") == (0, None)
    assert t.match("system", allowed={"c"}) == (0, None)
    # Each tenant is charged for the characters it holds, shared or not.
    assert t.sizes == {"a": 32, "b": 32}


def test_tree_split_keeps_holders_and_sizes():
    t = RadixTree(Clock())
    t.insert("abcdef", "a")
    t.insert("abcxyz", "b")  # splits the "abcdef" edge after "abc"
    t.insert("abc", "c")
    assert t.match("abcdef") == (6, "a")
    assert t.match("abcxyz") == (6, "b")
    assert t.match("abc") == (3, "c")
    assert t.sizes == {"a": 6, "b": 6, "c": 3}


def test_tree_evicts_least_recently_used_leaves_first():
    t = RadixTree(Clock())
    t.insert("P" * 10 + "old", "a")
    t.insert("P" * 10 + "new", "a")
    t.insert("P" * 10 + "new", "b")
    assert t.sizes["a"] == 16
    assert t.evict("a", max_chars=13) == 3
    assert t.match("P" * 10 + "old", allowed={"a"})[0] == 10  # only the shared prefix left
    assert t.match("P" * 10 + "new", allowed={"a"})[0] == 13
    # Leaf-first: the prefix goes only after everything below it.
    t.evict("a", max_chars=0)
    assert t.sizes["a"] == 0 and t.match("P" * 10 + "new", allowed={"a"}) == (0, None)
    assert t.match("P" * 10 + "new") == (13, "b")  # other tenants untouched


def test_tree_remove_tenant():
    t = RadixTree(Clock())
    for i in range(5):
        t.insert(f"shared prefix {i}", "a")
        t.insert(f"shared prefix {i}", "b")
    t.remove_tenant("a")
    assert "a" not in t.sizes
    assert t.match("shared prefix 3") == (15, "b")
    assert t.match("shared prefix 3", allowed={"a"}) == (0, None)


def test_long_texts_match_quickly():
    t = RadixTree()
    base = "x" * 200_000
    t.insert(base + "a", "w1")
    t.insert(base + "b", "w2")
    assert t.match(base + "b...") == (200_001, "w2")


# --- Policies ----------------------------------------------------------------------------


def workers(*names: str) -> list[Worker]:
    return [Worker(f"http://{n}", n, healthy=True) for n in names]


def req(text: str, session: str = "s") -> RouteRequest:
    return RouteRequest(session, "m", text)


def test_round_robin_and_least_load():
    ws = workers("w1", "w2", "w3")
    rr = RoundRobin()
    assert [rr.choose(req("x"), ws).worker.name for _ in range(4)] == ["w1", "w2", "w3", "w1"]
    ws[0].inflight, ws[1].inflight, ws[2].inflight = 2, 0, 1
    assert LeastLoad().choose(req("x"), ws).worker.name == "w2"


def test_session_affinity_moves_only_the_lost_workers_sessions():
    ws = workers("w1", "w2", "w3", "w4")
    p = SessionAffinity()
    before = {s: p.choose(req("x", s), ws).worker.name for s in map(str, range(200))}
    assert len(set(before.values())) == 4
    survivors = [w for w in ws if w.name != "w2"]
    after = {s: p.choose(req("x", s), survivors).worker.name for s in before}
    moved = {s for s in before if before[s] != after[s]}
    assert moved == {s for s, w in before.items() if w == "w2"}


def test_cache_aware_follows_the_prefix_until_the_pool_is_imbalanced():
    ws = workers("w1", "w2")
    p = CacheAware(CacheAwareConfig(cache_threshold=0.5, balance_abs=4))
    sys_prompt = "S" * 100
    a1 = p.choose(req(sys_prompt + "task A"), ws)
    assert a1.reason == "cold"
    # A new session shares the system prompt (105 of 106 characters), so SGLang's rule
    # sends it to the same worker: sessions herd until load says otherwise.
    b1 = p.choose(req(sys_prompt + "task B"), ws)
    assert (b1.reason, b1.worker, b1.match_chars) == ("prefix", a1.worker, 105)
    a2 = p.choose(req(sys_prompt + "task A" + "|turn 2"), ws)
    assert (a2.reason, a2.worker) == ("prefix", a1.worker)
    assert a2.match_chars == len(sys_prompt + "task A")
    # Load beats locality once the pool is imbalanced.
    home = a1.worker
    other = next(w for w in ws if w is not home)
    home.inflight = 9
    a3 = p.choose(req(sys_prompt + "task A" + "|turn 2|turn 3"), ws)
    assert (a3.reason, a3.worker) == ("imbalanced", other)
    # Now both hold A's history; the most recent holder wins.
    home.inflight = 0
    a4 = p.choose(req(sys_prompt + "task A" + "|turn 2|turn 3|turn 4"), ws)
    assert (a4.reason, a4.worker) == ("prefix", other)
    # A forgotten worker (restarted, cold cache) no longer attracts its sessions.
    p.forget(other)
    a5 = p.choose(req(sys_prompt + "task A" + "|turn 2|turn 3|turn 4|5"), ws)
    assert (a5.reason, a5.worker) == ("prefix", home)


def test_cache_aware_spreads_unrelated_prompts_by_tree_size():
    ws = workers("w1", "w2", "w3")
    p = CacheAware()
    picks = [p.choose(req(f"{i}" * 50), ws) for i in range(6)]
    assert all(d.reason == "cold" for d in picks)
    assert [d.worker.name for d in picks[:3]] == ["w1", "w2", "w3"]
    assert sorted(p.tree.sizes.values()) == [100, 100, 100]


def test_routing_text_extends_with_the_conversation():
    turn1 = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
    parts = [{"type": "text", "text": "v"}]
    turn2 = {"messages": [*turn1["messages"], {"role": "assistant", "content": "a"},
                          {"role": "user", "content": parts}]}  # fmt: skip
    t1 = routing_text("v1/chat/completions", turn1)
    t2 = routing_text("v1/chat/completions", turn2)
    assert t2.startswith(t1) and t2.endswith("<|user|>v")
    assert routing_text("v1/completions", {"prompt": "abc"}) == "abc"
    tools = routing_text("v1/chat/completions", {**turn1, "tools": [{"name": "bash"}]})
    assert tools.startswith('[{"name":"bash"}]')


def test_dns_source_parse():
    src = DnsSource.parse("dns://vllm.regal.svc.cluster.local:8000")
    assert (src.host, src.port, src.scheme) == ("vllm.regal.svc.cluster.local", 8000, "http")
    assert DnsSource("localhost", 9).resolve()[0] in {"http://127.0.0.1:9", "http://[::1]:9"}
    with pytest.raises(ValueError):
        DnsSource.parse("dns://no-port")


# --- Gateway, end to end over ASGI --------------------------------------------------------

SCRIPT = {"model": "mock/m", "replies": [{"thought": "t", "command": "ls"}]}
FAST = LatencyModel(ttft_ms=0, prefill_ms_per_1k=0, tpot_ms=0)


class HostTransport(httpx.AsyncBaseTransport):
    """Sends each request to the ASGI app registered for its host; hosts in ``down``
    refuse connections, like a crashed worker."""

    def __init__(self, apps: dict[str, object]) -> None:
        self.apps = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}
        self.down: set[str] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.netloc.decode()
        if host in self.down or host not in self.apps:
            raise httpx.ConnectError("connection refused", request=request)
        return await self.apps[host].handle_async_request(request)


@pytest.fixture
async def cluster(tmp_path):
    hosts = ["w1:8000", "w2:8000", "w3:8000"]
    transport = HostTransport({h: mock_app(SCRIPT, FAST) for h in hosts})
    upstream = httpx.AsyncClient(transport=transport)
    built = {}

    async def build(policy):
        pool = WorkerPool(static=[f"http://{h}" for h in hosts], client=upstream,
                          on_forget=policy.forget)  # fmt: skip
        await pool.refresh()
        log = tmp_path / f"{policy.name}.jsonl"
        app = create_app(pool, policy, DecisionLog(log), client=upstream, poll=False)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://r")
        built.update(pool=pool, log=log, transport=transport)
        return client

    yield build, built
    await upstream.aclose()


def conversation(task: str, turns: int) -> list[list[dict]]:
    msgs = [{"role": "system", "content": "You are an agent. " * 50},
            {"role": "user", "content": f"Task {task}: " + "details " * 40}]  # fmt: skip
    out = []
    for i in range(turns):
        out.append(list(msgs))
        msgs += [{"role": "assistant", "content": f"step {i}"},
                 {"role": "user", "content": f"output {i} " * 30}]  # fmt: skip
    return out


async def run_session(client, session: str, turns: int, stream: bool = False) -> list:
    out = []
    for msgs in conversation(session, turns):
        body = {"model": "mock/m", "messages": msgs, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        r = await client.post("/v1/chat/completions", json=body,
                              headers={"x-regal-session": session})  # fmt: skip
        assert r.status_code == 200, r.text
        out.append(r)
    return out


async def test_cache_aware_keeps_sessions_on_warm_workers(cluster):
    build, built = cluster
    client = await build(CacheAware())
    for s in ("A", "B", "C"):
        rs = await run_session(client, s, turns=4)
        assert len({r.headers["x-regal-worker"] for r in rs}) == 1  # one worker per session
        cached = [r.json()["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rs]
        assert all(c > 0 for c in cached[1:])
    log = [json.loads(x) for x in built["log"].read_text().splitlines()]
    assert len(log) == 12
    assert [r["reason"] for r in log if r["session_id"] == "A"] == ["cold"] + ["prefix"] * 3
    # B and C share A's system prompt, so with no load they follow it to A's worker.
    assert len({r["worker"] for r in log}) == 1
    later = [r for r in log if r["reason"] == "prefix" and r["session_id"] == "A"]
    assert all(r["cached_tokens"] > 0.8 * r["prompt_tokens"] for r in later)
    assert all(r["match_chars"] > 0.5 * r["text_chars"] for r in later)


async def test_cache_aware_spreads_when_a_worker_is_busy(cluster):
    build, built = cluster
    client = await build(CacheAware(CacheAwareConfig(balance_abs=1, balance_rel=1.0)))
    (first,) = await run_session(client, "A", turns=1)
    home = built["pool"].workers[first.headers["x-regal-worker"]]
    home.inflight += 2  # two long requests still running there
    (r,) = await run_session(client, "B", turns=1)
    assert r.headers["x-regal-route"] == "cache_aware:imbalanced"
    assert r.headers["x-regal-worker"] != home.name
    home.inflight -= 2


async def test_round_robin_loses_the_cache(cluster):
    build, built = cluster
    client = await build(RoundRobin())
    rs = await run_session(client, "A", turns=6)
    assert len({r.headers["x-regal-worker"] for r in rs}) == 3
    log = [json.loads(x) for x in built["log"].read_text().splitlines()]
    cached = sum(r["cached_tokens"] for r in log) / sum(r["prompt_tokens"] for r in log)
    assert cached < 0.6


async def test_streaming_is_relayed_and_logged(cluster):
    build, built = cluster
    client = await build(CacheAware())
    (r,) = await run_session(client, "S", turns=1, stream=True)
    assert r.headers["x-regal-route"] == "cache_aware:cold"
    assert r.text.rstrip().endswith("data: [DONE]")
    (rec,) = [json.loads(x) for x in built["log"].read_text().splitlines()]
    assert rec["prompt_tokens"] > 0 and rec["completion_tokens"] > 0
    assert built["pool"].workers[rec["worker"]].inflight == 0


async def test_failover_to_another_worker(cluster):
    build, built = cluster
    client = await build(SessionAffinity())
    (first,) = await run_session(client, "A", turns=1)
    home = first.headers["x-regal-worker"]
    built["transport"].down.add(home)
    (second,) = await run_session(client, "A", turns=1)
    assert second.headers["x-regal-worker"] != home
    assert not built["pool"].workers[home].healthy
    rec = [json.loads(x) for x in built["log"].read_text().splitlines()][-1]
    assert rec["retried"] is True
    # Everything down: a clear 503, not a hang.
    built["transport"].down.update(built["pool"].workers)
    await built["pool"].refresh()
    r = await client.post("/v1/chat/completions", json={"model": "mock/m", "messages": []})
    assert r.status_code == 503
    assert (await client.get("/readyz")).status_code == 503


async def test_models_state_and_metrics(cluster):
    build, built = cluster
    client = await build(CacheAware())
    await run_session(client, "A", turns=2)
    models = (await client.get("/v1/models")).json()
    assert [m["id"] for m in models["data"]] == ["mock/m"]
    state = (await client.get("/v1/router")).json()
    assert state["policy"] == "cache_aware" and len(state["workers"]) == 3
    assert sum(state["tree_chars"].values()) > 0
    w = state["workers"]["w1:8000"]
    assert w["healthy"] and w["running"] == 0  # scraped from the mock's /metrics
    text = (await client.get("/metrics")).text
    assert 'regal_router_requests_total{worker="' in text
    assert "regal_router_cached_tokens_total" in text


async def test_proxy_forwards_session_and_records_worker(cluster):
    build, _ = cluster
    router = await build(SessionAffinity())
    sink = MemorySink()
    proxy = proxy_app(ProxyConfig(upstream="http://r", forward_session=True), sink, router)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy), base_url="http://p")
    rs = await run_session(client, "sess-1", turns=3)
    workers_seen = {r.headers["x-regal-worker"] for r in rs}
    assert len(workers_seen) == 1  # the router saw the session id, so affinity held
    assert [e.llm.worker for e in sink.events] == [rs[0].headers["x-regal-worker"]] * 3
    assert all(e.predicted.regime == Regime.GPU_INFER for e in sink.events)


async def test_client_disconnect_before_streaming_releases_the_worker(tmp_path):
    import asyncio

    hosts = ["w1:8000"]
    upstream = httpx.AsyncClient(
        transport=HostTransport({h: mock_app(SCRIPT, FAST) for h in hosts})
    )
    policy = LeastLoad()
    pool = WorkerPool(static=[f"http://{h}" for h in hosts], client=upstream)
    await pool.refresh()
    app = create_app(pool, policy, DecisionLog(tmp_path / "d.jsonl"), client=upstream, poll=False)
    body = json.dumps({"model": "mock/m", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()  # fmt: skip
    sent_request = False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(0.05)
        return {"type": "http.disconnect"}

    async def send(message):
        # A slow client: the response start blocks, so the disconnect arrives before the
        # relay generator has started (and its own cleanup can never run).
        if message["type"] == "http.response.start":
            await asyncio.sleep(1)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
             "headers": [(b"content-type", b"application/json")], "server": ("r", 80)}  # fmt: skip
    await app(scope, receive, send)
    assert pool.workers["w1:8000"].inflight == 0
    assert len((tmp_path / "d.jsonl").read_text().splitlines()) == 1
    await upstream.aclose()


async def test_pin_header_overrides_the_policy_while_the_worker_is_healthy(cluster):
    build, built = cluster
    client = await build(RoundRobin())
    body = {"model": "mock/m", "messages": [{"role": "user", "content": "hi"}]}
    for pin in ("http://w2:8000", "w2:8000/"):  # by URL or by host:port
        for _ in range(3):
            r = await client.post("/v1/chat/completions", json=body,
                                  headers={"x-regal-pin": pin})  # fmt: skip
            assert r.headers["x-regal-worker"] == "w2:8000"
            assert r.headers["x-regal-route"] == "round_robin:pinned"
    # A pinned worker that is down falls back to the policy.
    built["transport"].down.add("w2:8000")
    await built["pool"].refresh()
    r = await client.post("/v1/chat/completions", json=body, headers={"x-regal-pin": "w2:8000"})
    assert r.status_code == 200 and r.headers["x-regal-route"] == "round_robin:rr"


async def test_router_keeps_per_session_llm_usage(cluster):
    build, _ = cluster
    client = await build(RoundRobin())
    rs = await run_session(client, "U", turns=3)
    rs += await run_session(client, "U2", turns=1, stream=True)
    u = (await client.get("/v1/sessions/U")).json()
    usage = [r.json()["usage"] for r in rs[:3]]
    assert u["calls"] == 3 and u["llm_s"] > 0
    assert u["prompt_tokens"] == sum(x["prompt_tokens"] for x in usage)
    assert u["completion_tokens"] == sum(x["completion_tokens"] for x in usage)
    assert u["cached_tokens"] == sum(x["prompt_tokens_details"]["cached_tokens"] for x in usage)
    streamed = (await client.get("/v1/sessions/U2")).json()
    assert streamed["calls"] == 1 and streamed["completion_tokens"] > 0
    assert (await client.get("/v1/sessions/nope")).status_code == 404
