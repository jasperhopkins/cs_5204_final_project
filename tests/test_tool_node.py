"""regal-tool-node: remote sandboxes behind MCP Streamable HTTP.

The spec and client tests need nothing; the integration tests start a real tool node
and need Podman and the task image (skipped otherwise).
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from regal.events import Regime, StepEvent
from regal.harness.mcp_client import McpError, McpHttpClient
from regal.tools.d1 import D1Tracker
from regal.tools.datasets import DatasetError, DatasetStore
from regal.tools.node import (
    DEFAULT_IMAGE,
    BadRequest,
    NodePolicy,
    SandboxSpec,
    parse_cpuset,
    parse_memory,
)
from regal.tools.node_client import ToolNodeClient, ToolNodeError

TASK = Path(__file__).parents[1] / "tasks" / "toy_primes"
TOKEN = "test-token"
CPUSET = "0-1" if (os.cpu_count() or 1) >= 2 else "0"


# --- no Podman needed -------------------------------------------------------------


def test_spec_enforces_node_policy():
    policy = NodePolicy(max_cpus=2, max_memory=parse_memory("1g"))
    spec = SandboxSpec.parse({"session": "s-1", "cpus": 2, "memory": "512m"}, policy)
    assert (spec.image, spec.cwd, spec.network, spec.memory) == (
        DEFAULT_IMAGE, "/work", False, 512 << 20,
    )  # fmt: skip
    for bad in (
        {"session": "../etc"},  # used in paths and labels
        {"session": "s", "image": "docker.io/evil/image"},  # not allow-listed
        {"session": "s", "network": True},  # node doesn't allow network
        {"session": "s", "cpus": 3},
        {"session": "s", "memory": "2g"},
        {"session": "s", "cwd": "work"},
        {"session": "s", "env": {"A B": "x"}},
        {"session": "s", "interpreter": []},
        {"session": "s", "run_args": ["--privileged"]},  # no raw podman arguments
    ):
        with pytest.raises(BadRequest):
            SandboxSpec.parse(bad, policy)
    assert SandboxSpec.parse(
        {"session": "s", "network": True, "image": "x"},
        NodePolicy(allow_network=True, images=[]),
    ).network


def test_http_client_reads_json_and_sse_replies():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        msg = json.loads(request.content)
        seen.append(request.headers.get("mcp-session-id"))
        if "id" not in msg:
            return httpx.Response(202)
        if msg["method"] == "initialize":
            body = {"jsonrpc": "2.0", "id": msg["id"], "result": {"serverInfo": {}}}
            return httpx.Response(200, json=body, headers={"mcp-session-id": "abc"})
        if msg["method"] == "tools/call":
            # SSE: a notification first, then the response.
            sse = (
                'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                f'event: message\ndata: {{"jsonrpc":"2.0","id":{msg["id"]},'
                '"result":{"content":[]}}\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        body = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "no"}}
        return httpx.Response(200, json=body)

    client = McpHttpClient("http://node/mcp")
    client.http = httpx.Client(transport=httpx.MockTransport(handler))
    client.initialize()
    assert client.call_tool("bash", {"command": "true"}) == {"content": []}
    with pytest.raises(McpError, match="-32601"):
        client.list_tools()
    assert seen == [None, "abc", "abc", "abc"]  # session id sent after initialize
    assert [c["request_id"] for c in client.calls] == [2]


def test_d1_tracker_summarizes_classified_steps_and_inflight_predictions():
    t = D1Tracker()
    start = {"op": "tool_start", "session_id": "s", "step_idx": 0, "regime": "CPU_TOOL",
             "est_cpu_ratio": 3.5}  # fmt: skip
    t.handle(1, start)
    t.handle(1, {**start, "step_idx": 1, "regime": "IO_TOOL", "est_cpu_ratio": None})
    t.handle(2, {**start, "session_id": "other"})
    assert t.inflight() == {"count": 3, "expected_cores": 7.1,
                            "by_regime": {"CPU_TOOL": 2, "IO_TOOL": 1}}  # fmt: skip
    assert t.inflight("s")["expected_cores"] == 3.6  # IO_TOOL without a ratio: 0.1
    t.handle(1, {"op": "tool_end", "session_id": "s", "step_idx": 0, "regime": "CPU_TOOL",
                 "cpu_s": 2.0, "io_class": "light", "disk_bytes": 10})  # fmt: skip
    t.handle(1, {"op": "tool_end", "session_id": "s", "step_idx": 1, "regime": "CPU_TOOL",
                 "cpu_s": 0.5, "io_class": "disk", "disk_bytes": 1000})  # fmt: skip
    s = t.session("s")
    assert (s["steps"], s["work_cpu_s"], s["disk_bytes"]) == (2, 2.5, 1010)
    assert s["regimes"]["CPU_TOOL"]["steps"] == 2 and s["io"] == {"light": 1, "disk": 1}
    assert (s["predicted"], s["predicted_right"]) == (2, 1)  # step 1 was predicted IO
    t.drop(2)  # a proxy went away: its calls are no longer in flight
    assert t.inflight()["count"] == 0
    assert t.session("other") is None
    t.handle(1, {"op": "tool_end", "session_id": "s", "step_idx": 9})  # unknown: ignored
    assert t.session("s")["steps"] == 2


async def test_d1_tracker_relays_to_the_node_agent(tmp_path):
    import asyncio

    got: list[dict] = []
    closed = asyncio.Event()

    async def agent(reader, writer):
        while line := await reader.readline():
            got.append(json.loads(line))
        closed.set()

    up = tmp_path / "agent.sock"
    server = await asyncio.start_unix_server(agent, path=str(up))
    t = D1Tracker(upstream=up)
    sock = tmp_path / "d1.sock"
    tracker_server = await t.serve(sock)
    _, w = await asyncio.open_unix_connection(str(sock))
    w.write(b'{"op":"tool_start","session_id":"s","step_idx":0,"regime":"CPU_TOOL"}\n')
    w.write(b"not json\n")
    await w.drain()
    for _ in range(100):
        if got and t.inflight()["count"] == 1:
            break
        await asyncio.sleep(0.01)
    assert got == [{"op": "tool_start", "session_id": "s", "step_idx": 0, "regime": "CPU_TOOL"}]
    w.close()
    await asyncio.wait_for(closed.wait(), 2)  # the upstream connection closes with it
    assert t.inflight()["count"] == 0
    tracker_server.close()
    server.close()


def _tar_of(tmp_path: Path, name: str, files: dict[str, bytes]) -> Path:
    import tarfile

    src = tmp_path / f"src-{name}"
    src.mkdir()
    for f, data in files.items():
        (src / f).write_bytes(data)
    archive = tmp_path / f"{name}.tar"
    with tarfile.open(archive, "w") as tar:
        for f in files:
            tar.add(src / f, arcname=f)
    return archive


async def _chunks(path: Path):
    yield path.read_bytes()


async def test_dataset_store_stages_caches_and_evicts_unmounted_lru(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    (pinned / "a").write_bytes(b"x" * 100)
    # A relative cache dir (the CLI's default): mounts must still get absolute paths.
    store = DatasetStore({"base": pinned}, cache_dir=Path("cache"), cache_bytes=2500)
    assert store.held() == {"base": 100}
    one = _tar_of(tmp_path, "one", {"f": b"1" * 1000})
    two = _tar_of(tmp_path, "two", {"f": b"2" * 1000})
    three = _tar_of(tmp_path, "three", {"f": b"3" * 1000})
    staged, d = await store.stage("one", _chunks(one))
    assert staged and d.bytes == 1000 and d.path.is_absolute()
    assert (d.path / "f").read_bytes() == b"1" * 1000
    staged, _ = await store.stage("one", _chunks(one))
    assert not staged  # already held: kept, body discarded
    await store.stage("two", _chunks(two))
    store.acquire(["one"])  # mounted: not evictable
    await store.stage("three", _chunks(three))  # 3000 > 2500: evict LRU unmounted = two
    assert sorted(store.held()) == ["base", "one", "three"] and store.evicted == 1
    with pytest.raises(DatasetError, match="not on this node"):
        store.acquire(["two"])
    store.release(["one"])
    bad = tmp_path / "bad.tar"
    bad.write_bytes(b"not a tar")
    import tarfile

    with pytest.raises(tarfile.TarError):
        await store.stage("bad", _chunks(bad))
    assert "bad" not in store.held() and not store.staging
    store.clear()
    assert store.held() == {"base": 100} and pinned.exists()
    with pytest.raises(DatasetError):
        await DatasetStore().stage("x", _chunks(one))  # no cache: staging refused


# --- integration: a real tool node -----------------------------------------------


def _have_image() -> bool:
    if shutil.which("podman") is None:
        return False
    return subprocess.run(["podman", "image", "exists", DEFAULT_IMAGE]).returncode == 0


needs_podman = pytest.mark.skipif(not _have_image(), reason=f"needs podman and {DEFAULT_IMAGE}")


def _sandbox_containers() -> set[str]:
    out = subprocess.run(
        ["podman", "ps", "-a", "-q", "--filter", "label=regal.tool-node=test-node"],
        capture_output=True,
        text=True,
    )
    return set(out.stdout.split())


def _start_node(tmp_path, extra: list[str] | None = None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = (tmp_path / "tool_node.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "regal.tools.node", "--port", str(port), "--node-id",
         "test-node", "--out", str(tmp_path / "node"), "--max-sandboxes", "2",
         "--cpuset", CPUSET, *(extra or [])],
        env=os.environ | {"REGAL_TOOL_NODE_TOKEN": TOKEN},
        stdout=log,
        stderr=subprocess.STDOUT,
    )  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 20
    while True:
        try:
            if httpx.get(f"{url}/healthz").status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline or proc.poll() is not None:
            log_text = (tmp_path / "tool_node.log").read_text()
            raise RuntimeError(f"tool node did not start: {log_text}")
        time.sleep(0.1)
    try:
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()
        assert _sandbox_containers() == set(), "tool node left sandboxes behind"
        assert "Traceback" not in (tmp_path / "tool_node.log").read_text()


@pytest.fixture
def node(tmp_path):
    yield from _start_node(tmp_path)


@pytest.fixture
def data_node(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "words.txt").write_text("alpha beta\n" * 1000)
    yield from _start_node(tmp_path, ["--dataset", f"corpus={corpus}",
                                      "--dataset-cache", "1m"])  # fmt: skip


@needs_podman
def test_requires_token_and_rejects_bad_specs(node):
    assert httpx.get(f"{node}/v1/sandboxes").status_code == 401
    wrong = {"authorization": "Bearer no"}
    assert httpx.get(f"{node}/v1/sandboxes", headers=wrong).status_code == 401
    client = ToolNodeClient(node, token=TOKEN)
    with pytest.raises(ToolNodeError, match="not allowed"):
        client.create("s", image="docker.io/library/alpine:latest")
    with pytest.raises(ToolNodeError, match="network"):
        client.create("s", network=True)
    assert client.http.get("/v1/sandboxes").json()["sandboxes"] == []


@needs_podman
def test_mswea_env_runs_remotely_and_brings_the_trace_back(node, tmp_path, monkeypatch):
    from minisweagent.exceptions import Submitted

    from regal.harness.mswea_env import RegalMcpEnvironment

    monkeypatch.setenv("REGAL_TOOL_NODE_TOKEN", TOKEN)
    events_path = tmp_path / "s1" / "tool_events.jsonl"
    env = RegalMcpEnvironment(
        image=DEFAULT_IMAGE,
        cwd="/work",
        session_id="remote-it",
        events_path=str(events_path),
        catalog_path=str(tmp_path / "s1" / "tool_catalog.json"),
        setup_dir=str(TASK),
        tool_node=node,
        cpus=2,
        memory="1g",
    )
    try:
        sid = env.container_id
        assert env.node_id == "test-node"
        listing = env.node.http.get("/v1/sandboxes").json()["sandboxes"]
        assert [s["id"] for s in listing] == [sid] and listing[0]["session"] == "remote-it"
        unit = env.execute({"command": "python -m unittest -q"})
        assert unit["returncode"] == 1 and "FAILED" in unit["output"]
        assert "primes.py" in env.execute({"command": "ls"})["output"]
        net = env.execute({"command": "cat /sys/class/net/*/operstate | sort | tr '\\n' ' '"})
        assert net["output"].split() == ["unknown"]  # only loopback: --network=none
        assert env.run_check("test -f primes.py") == 0
        assert env.run_check("test -f nope") != 0
        with pytest.raises(Submitted):
            env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
    finally:
        env.cleanup()

    # The sandbox is gone, its MCP endpoint with it, but its events stay readable.
    client = ToolNodeClient(node, token=TOKEN)
    assert client.http.post(f"/v1/sandboxes/{sid}/mcp", json={}).status_code == 404
    assert client.events(sid).count("\n") == 4

    events = [StepEvent.from_dict(json.loads(x)) for x in events_path.read_text().splitlines()]
    events.sort(key=lambda e: e.step_idx)
    assert [e.name for e in events] == ["bash"] * 4
    assert {e.node_id for e in events} == {"test-node"}
    assert events[0].observed.regime == Regime.CPU_TOOL, events[0].observed
    assert events[0].observed.harness_cpu_s is not None  # attributed through the cgroup
    assert "bash" in json.loads((tmp_path / "s1" / "tool_catalog.json").read_text())

    client_log = (tmp_path / "s1" / "tool_client.jsonl").read_text()
    calls = [json.loads(x) for x in client_log.splitlines()]
    assert len(calls) == 4
    by_id = {e.tool.request_id: e for e in events}
    for call in calls:
        # The client's round trip contains the node's RECV -> RETURN.
        assert call["client_ms"] >= by_id[call["request_id"]].duration_ms()
        assert call["node_id"] == "test-node"


@needs_podman
async def test_official_sdk_client_over_streamable_http(node):
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    client = ToolNodeClient(node, token=TOKEN)
    sbx = client.create("sdk-http", cpus=1, memory="256m")
    try:
        headers = {"authorization": f"Bearer {TOKEN}"}
        async with (
            httpx2.AsyncClient(headers=headers, timeout=60) as http,
            streamable_http_client(client.mcp_url(sbx["id"]), http_client=http) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            tools = await session.list_tools()
            assert [t.name for t in tools.tools] == ["bash"]
            result = await session.call_tool("bash", {"command": "echo hi from $(hostname)"})
            out = result.structured_content or json.loads(result.content[0].text)
            assert out["returncode"] == 0 and out["output"].startswith("hi from")
    finally:
        client.delete(sbx["id"])
    assert client.events(sbx["id"]).count("\n") == 1


@needs_podman
def test_node_caps_sandboxes_and_cleans_up_on_shutdown(node):
    client = ToolNodeClient(node, token=TOKEN)
    a = client.create("cap-a", cpus=1, memory="256m")
    client.create("cap-b", cpus=1, memory="256m")
    with pytest.raises(ToolNodeError, match="full"):
        client.create("cap-c", cpus=1, memory="256m")
    client.delete(a["id"])
    assert len(client.http.get("/v1/sandboxes").json()["sandboxes"]) == 1
    # The remaining sandbox is removed when the node shuts down (checked by the fixture).


@needs_podman
def test_sandboxes_are_pinned_and_their_cpu_is_accounted(node):
    client = ToolNodeClient(node, token=TOKEN)
    load = client.http.get("/v1/node").json()
    assert load["cpuset"] == CPUSET and load["cores"] == len(parse_cpuset(CPUSET))
    sbx = client.create("cpu-acct", cpus=2, memory="256m")
    try:
        container = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()["container"]
        pinned = subprocess.run(
            ["podman", "inspect", "-f", "{{.HostConfig.CpusetCpus}}", container],
            capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
        assert pinned == CPUSET
        burn = "import time\ne = time.process_time() + 1.0\nwhile time.process_time() < e: pass"
        out = client.exec(sbx["id"], f"python3 -c '{burn}'", timeout=30)
        assert out["returncode"] == 0, out
        time.sleep(1.5)  # a load sample after the burn
        live = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()
        assert 0.9 <= live["cpu_s"] < 3 and live["alive"]
        assert live["tool_s"] == 0  # exec is untraced; only MCP tools/call time counts
        mcp = McpHttpClient(client.mcp_url(sbx["id"]), headers=client.headers)
        mcp.initialize()
        mcp.call_tool("bash", {"command": "sleep 0.3", "cwd": "/"})
        mcp.close()
        tool_s = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()["tool_s"]
        assert 0.3 <= tool_s < 2
        busy = client.http.get("/v1/node").json()["busy_cores"]
        assert busy is not None and busy > 0.1
    finally:
        client.delete(sbx["id"])
    retired = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()
    assert not retired["alive"] and retired["cpu_s"] >= live["cpu_s"]
    assert retired["active_s"] > 1.0


@needs_podman
def test_datasets_are_mounted_staged_and_steps_are_classified(data_node, tmp_path):
    client = ToolNodeClient(data_node, token=TOKEN)
    load = client.http.get("/v1/node").json()
    assert load["datasets"] == {"corpus": 11000}
    assert load["inflight"]["count"] == 0
    assert not client.has_dataset("extra")
    with pytest.raises(ToolNodeError, match="not on this node"):
        client.create("d1", cpus=1, memory="256m", datasets=["extra"])
    archive = _tar_of(tmp_path, "extra", {"n.bin": os.urandom(4096)})
    assert client.ensure_dataset("extra", archive) is True
    assert client.ensure_dataset("extra", archive) is False  # warm now
    sbx = client.create("d1", cpus=1, memory="256m", datasets=["corpus", "extra"])
    try:
        mcp = McpHttpClient(client.mcp_url(sbx["id"]), headers=client.headers)
        mcp.initialize()
        out = mcp.call_tool("bash", {"command": "wc -l /data/corpus/words.txt && "
                                     "wc -c < /data/extra/n.bin && "
                                     "touch /data/corpus/x 2>&1 || echo read-only",
                                     "cwd": "/"})  # fmt: skip
        text = (out.get("structuredContent") or {}).get("output", "")
        assert "1000 /data/corpus/words.txt" in text and "4096" in text and "read-only" in text
        burn = "import time\ne = time.process_time() + 0.8\nwhile time.process_time() < e: pass"
        mcp.call_tool("bash", {"command": f"python3 -c '{burn}'", "cwd": "/"})
        mcp.close()
        # The proxy reports a call's end just after answering it.
        for _ in range(50):
            info = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()
            if (info["d1"] or {}).get("steps") == 2:
                break
            time.sleep(0.1)
        assert info["datasets"] == ["corpus", "extra"]
        d1 = info["d1"]
        assert d1["steps"] == 2 and d1["regimes"]["CPU_TOOL"]["cpu_s"] >= 0.7, d1
        assert info["inflight"]["count"] == 0
        mounts = client.http.get("/v1/datasets").json()["datasets"]
        assert mounts["extra"]["mounts"] == 1 and not mounts["extra"]["pinned"]
    finally:
        client.delete(sbx["id"])
    retired = client.http.get(f"/v1/sandboxes/{sbx['id']}").json()
    assert retired["d1"]["steps"] == 2  # still there after the sandbox is gone
    assert client.http.get("/v1/datasets").json()["datasets"]["extra"]["mounts"] == 0
