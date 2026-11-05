"""Node agent: host readers over a fake /proc and /sys, tool registry, and the proxy hook."""

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
from test_mcp_proxy import Harness

from regal.events import Regime
from regal.node.agent import HostWindow, NodeAgent, ToolRegistry, render_prometheus
from regal.node.host import parse_pressure, read_cpu, read_diskstats, read_net

PSI = (
    "some avg10=12.50 avg60=3.00 avg300=1.00 total=100\n"
    "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
)


def disk_line(name: str, ios: int, sectors: int, ms: int, io_ms: int, weighted: int) -> str:
    # reads merged sectors ms  writes merged sectors ms  in_flight io_ms weighted
    return f"259 0 {name} {ios} 0 {sectors} {ms} {ios} 0 {sectors} {ms} 1 {io_ms} {weighted}\n"


def fake_host(root: Path, *, busy: int, idle: int, disk: tuple, rx: int) -> tuple[Path, Path]:
    proc, sys = root / "proc", root / "sys"
    (proc / "pressure").mkdir(parents=True, exist_ok=True)
    (proc / "net").mkdir(exist_ok=True)
    for res in ("cpu", "io", "memory"):
        (proc / "pressure" / res).write_text(PSI)
    # user nice system idle iowait irq softirq steal; two CPUs
    (proc / "stat").write_text(f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\ncpu0 0\ncpu1 0\n")
    (proc / "meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 400 kB\n")
    (proc / "diskstats").write_text(
        disk_line("nvme0n1", *disk) + disk_line("nvme0n1p1", 1, 1, 1, 1, 1)
        + disk_line("loop0", 5, 5, 5, 5, 5)
    )  # fmt: skip
    (proc / "net" / "dev").write_text(
        "Inter-| Receive\n face |bytes\n"
        f"    lo: 999 0 0 0 0 0 0 0 999 0 0 0 0 0 0 0\n"
        f"  eth0: {rx} 0 0 0 0 0 0 0 {rx // 2} 0 0 0 0 0 0 0\n"
    )
    for dev in ("nvme0n1", "loop0"):
        (sys / "block" / dev).mkdir(parents=True, exist_ok=True)
    (sys / "class" / "net" / "eth0" / "device").mkdir(parents=True, exist_ok=True)
    (sys / "class" / "net" / "eth0" / "speed").write_text("1000\n")
    (sys / "class" / "net" / "lo").mkdir(exist_ok=True)
    return proc, sys


def test_readers(tmp_path):
    proc, sys = fake_host(tmp_path, busy=30, idle=70, disk=(10, 8, 20, 50, 60), rx=1000)
    assert parse_pressure(PSI)["some"]["avg10"] == 12.5
    cpu = read_cpu(proc)
    assert (cpu.cores, cpu.busy, cpu.total) == (2, 30, 100)
    disks = read_diskstats(proc, sys)
    assert list(disks) == ["nvme0n1"]  # partitions and loop devices skipped
    assert disks["nvme0n1"].read_bytes == 8 * 512
    net = read_net(proc, sys)
    assert list(net) == ["eth0"] and net["eth0"].speed_bps == 125_000_000


def test_host_window_rates(tmp_path):
    w = HostWindow(window_s=60)
    w.proc, w.sys = fake_host(tmp_path, busy=0, idle=0, disk=(0, 0, 0, 0, 0), rx=0)
    w.sample()
    assert w.rates() is None
    fake_host(tmp_path, busy=150, idle=50, disk=(100, 2048, 400, 900, 3000), rx=4000)
    w.sample()
    w.samples[0].mono_s = w.samples[1].mono_s - 2.0  # pretend 2 s passed
    r = w.rates()
    assert r["cpu"]["busy_cores"] == 1.5 and r["cpu"]["free_cores"] == 0.5
    d = r["disks"]["nvme0n1"]
    assert d["iops"] == 100  # 200 requests / 2 s
    assert d["await_s"] == 0.004  # 800 ms / 200 requests
    assert d["queue_depth"] == 1.5  # 3000 request-ms / 2000 ms
    assert d["busy"] == 0.45
    assert d["read_bytes_per_s"] == 2048 * 512 / 2
    assert r["net"]["eth0"]["rx_bytes_per_s"] == 2000


def test_registry_inflight_and_disconnect():
    reg = ToolRegistry()
    reg.handle(1, {"op": "tool_start", "session_id": "a", "step_idx": 1, "regime": "IO_TOOL",
                   "est_cpu_ratio": None, "est_duration_ms": 10_000})  # fmt: skip
    reg.handle(1, {"op": "tool_start", "session_id": "a", "step_idx": 3, "regime": "CPU_TOOL",
                   "est_cpu_ratio": 2.5, "est_duration_ms": None})  # fmt: skip
    reg.handle(2, {"op": "tool_start", "session_id": "b", "step_idx": 1, "regime": "UNKNOWN"})
    inf = reg.inflight()
    assert inf["IO_TOOL"]["count"] == 1 and inf["IO_TOOL"]["expected_cores"] == 0.1
    assert 9.0 < inf["IO_TOOL"]["expected_remaining_s"] <= 10.0
    assert inf["CPU_TOOL"]["expected_cores"] == 2.5  # the profile's ratio wins
    assert inf["UNKNOWN"]["expected_cores"] == 1.0  # budgeted like CPU_TOOL

    reg.handle(1, {"op": "tool_end", "session_id": "a", "step_idx": 1, "regime": "IO_TOOL",
                   "cpu_s": 0.01, "harness_cpu_s": 0.05})  # fmt: skip
    reg.handle(1, {"op": "tool_end", "session_id": "a", "step_idx": 99})  # unknown: ignored
    assert reg.completed == {"IO_TOOL": 1} and reg.harness_cpu_s == 0.05
    reg.drop(2)  # proxy b went away mid-call
    assert reg.inflight()["UNKNOWN"]["count"] == 0
    assert reg.inflight()["CPU_TOOL"]["count"] == 1


def test_registry_bandwidth_demand():
    reg = ToolRegistry()
    reg.handle(1, {"op": "tool_start", "session_id": "a", "step_idx": 0, "regime": "CPU_TOOL",
                   "io_class": "net", "est_disk_bps": 5e7, "est_net_bps": 2e7})  # fmt: skip
    reg.handle(1, {"op": "tool_start", "session_id": "b", "step_idx": 0, "regime": "IO_TOOL",
                   "io_class": "light", "est_disk_bps": 0, "est_net_bps": 0})  # fmt: skip
    reg.handle(1, {"op": "tool_start", "session_id": "c", "step_idx": 0})  # no profile yet
    io = reg.inflight_io()
    assert io["net"] == {"count": 1, "expected_disk_bps": 5e7, "expected_net_bps": 2e7}
    assert io["light"]["count"] == 1 and io["unknown"]["count"] == 1 and io["disk"]["count"] == 0
    reg.handle(1, {"op": "tool_end", "session_id": "a", "step_idx": 0, "regime": "CPU_TOOL",
                   "io_class": "net", "disk_bytes": 300, "net_bytes": 700})  # fmt: skip
    assert reg.completed_io == {"net": 1}
    assert (reg.disk_bytes, reg.net_bytes) == (300, 700)
    assert reg.inflight_io()["net"]["count"] == 0


def test_sandbox_pressure_and_throttle(tmp_path):
    cg = tmp_path / "sys" / "fs" / "cgroup" / "pod"
    cg.mkdir(parents=True)
    (cg / "io.pressure").write_text(PSI)
    (cg / "cpu.stat").write_text("usage_usec 10\nnr_throttled 3\nthrottled_usec 1500000\n")
    reg = ToolRegistry(sys=tmp_path / "sys")
    reg.handle(1, {"op": "tool_start", "session_id": "a", "step_idx": 0,
                   "cgroups": ["/sys/fs/cgroup/pod"]})  # fmt: skip
    sb = reg.sandbox_state()["a"]
    assert sb["pressure"]["io"]["some"]["avg10"] == 0.125
    assert sb["cpu_throttled_s"] == 1.5
    reg.drop(1)
    assert reg.sandbox_state() == {}


def test_prometheus_and_http(tmp_path):
    agent = NodeAgent("n0", window_s=60)
    proc, sys = fake_host(tmp_path, busy=0, idle=0, disk=(0, 0, 0, 0, 0), rx=0)
    agent.proc = agent.host.proc = proc
    agent.host.sys = agent.tools.sys = sys
    agent.host.sample()
    fake_host(tmp_path, busy=10, idle=10, disk=(4, 8, 8, 10, 10), rx=10)
    agent.host.sample()
    agent.tools.handle(1, {"op": "tool_start", "session_id": "s", "step_idx": 0,
                           "regime": "CPU_TOOL"})  # fmt: skip
    text = render_prometheus(agent.state())
    assert "# TYPE regal_node_cpu_free_cores gauge" in text
    assert 'regal_node_pressure_ratio{resource="io",kind="some",window="10s"} 0.125' in text
    assert 'regal_node_disk_iops{device="nvme0n1"}' in text
    assert 'regal_tool_inflight{regime="CPU_TOOL"} 1' in text
    assert 'regal_tool_inflight_expected_cores{regime="CPU_TOOL"} 1' in text

    async def get(path: str) -> httpx.Response:
        transport = httpx.ASGITransport(app=agent.app())
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.get(path)

    node = asyncio.run(get("/v1/node")).json()
    assert node["node_id"] == "n0" and node["memory"]["available_bytes"] == 400 * 1024
    assert asyncio.run(get("/metrics")).text == text


def test_socket_drops_calls_on_disconnect(tmp_path):
    agent = NodeAgent("n0")
    path = tmp_path / "node.sock"

    async def run() -> None:
        server = await agent.serve_socket(path)
        r, w = await asyncio.open_unix_connection(str(path))
        w.write(json.dumps({"op": "tool_start", "session_id": "s", "step_idx": 0}).encode() + b"\n")
        w.write(b"not json\n")
        await w.drain()
        await asyncio.sleep(0.05)
        assert agent.tools.inflight()["UNKNOWN"]["count"] == 1
        w.close()
        await asyncio.sleep(0.05)
        assert agent.tools.inflight()["UNKNOWN"]["count"] == 0
        server.close()

    asyncio.run(run())


def test_mcp_proxy_reports_calls(tmp_path):
    """The real proxy sends tool_start before the call runs and tool_end after."""
    path = tmp_path / "node.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(1)
    received: list[tuple[float, dict]] = []

    def accept() -> None:
        conn, _ = srv.accept()
        with conn, conn.makefile("rb") as f:
            for line in f:
                received.append((time.monotonic(), json.loads(line)))

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    h = Harness(tmp_path, "--node-agent", str(path))
    h.send("initialize")
    h.recv()
    h.call("spin", seconds=0.3)
    (ev,) = h.close()
    t.join(timeout=5)
    srv.close()
    (t0, start), (t1, end) = received
    assert start["op"] == "tool_start" and end["op"] == "tool_end"
    assert (start["session_id"], start["step_idx"]) == ("s1", ev.step_idx)
    assert start["regime"] == "UNKNOWN" and start["profile_key"] == "spin:seconds:0"
    assert end["regime"] == Regime.CPU_TOOL == ev.observed.regime
    assert t1 - t0 >= 0.25
