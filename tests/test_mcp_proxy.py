"""Drives the MCP proxy as a real subprocess wrapping tests/fake_mcp_server.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from regal.events import Phase, Regime, StepEvent

FAKE_SERVER = Path(__file__).with_name("fake_mcp_server.py")
ORDER = [Phase.RECV, Phase.FORWARD, Phase.FIRST_BYTE, Phase.LAST_BYTE, Phase.RETURN]


class Harness:
    def __init__(self, tmp: Path, *extra: str) -> None:
        self.events_path = tmp / "events.jsonl"
        self.catalog_path = tmp / "catalog.json"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "regal.proxy.mcp_proxy",
             "--session", "s1", "--events", str(self.events_path),
             "--catalog", str(self.catalog_path), *extra,
             "--", sys.executable, str(FAKE_SERVER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )  # fmt: skip
        self._id = 0

    def send(self, method: str, params: dict | None = None) -> int:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        self.proc.stdin.flush()
        return self._id

    def recv(self) -> dict:
        return json.loads(self.proc.stdout.readline())

    def call(self, name: str, **args) -> dict:
        self.send("tools/call", {"name": name, "arguments": args})
        return self.recv()

    def close(self) -> list[StepEvent]:
        self.proc.stdin.close()
        assert self.proc.wait(timeout=10) == 0
        if not self.events_path.exists():
            return []
        lines = self.events_path.read_text().splitlines()
        events = [StepEvent.from_dict(json.loads(line)) for line in lines]
        return sorted(events, key=lambda e: e.step_idx)


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path)
    h.send("initialize")
    h.recv()
    yield h
    if h.proc.poll() is None:
        h.proc.kill()


def test_calls_are_timestamped_and_classified(harness):
    harness.send("tools/list")
    assert [t["name"] for t in harness.recv()["result"]["tools"]][:2] == ["spin", "wait"]
    assert harness.call("spin", seconds=0.6)["result"]["content"][0]["text"] == "spun"
    assert harness.call("wait", seconds=0.6)["result"]["content"][0]["text"] == "waited"
    spin, wait = harness.close()

    assert (spin.kind, spin.name, spin.session_id, spin.step_idx) == ("tool", "spin", "s1", 0)
    assert spin.tool.args_keys == ["seconds"]
    assert spin.tool.request_id == 3  # after initialize (1) and tools/list (2)
    assert spin.predicted.regime == Regime.UNKNOWN  # no tool table given
    for ev in (spin, wait):
        monos = [ev.stamps[p].mono_ns for p in ORDER]
        assert monos == sorted(monos)
        assert ev.duration_ms() >= 550
        assert not ev.tool.is_error
    assert spin.observed.regime == Regime.CPU_TOOL, spin.observed
    assert wait.observed.regime == Regime.IO_TOOL, wait.observed
    assert wait.prev_return == spin.stamps[Phase.RETURN]

    catalog = json.loads(harness.catalog_path.read_text())
    assert catalog["spin"]["description"] == "Burn CPU"


def test_large_result_is_relayed_intact(harness):
    resp = harness.call("big", size=500_000)  # well past asyncio's 64 KiB line default
    assert len(resp["result"]["content"][0]["text"]) == 500_000
    (ev,) = harness.close()
    assert ev.name == "big"


def test_errors_are_flagged(harness):
    assert harness.call("fail")["result"]["isError"]
    assert "error" in harness.call("nope")
    fail, nope = harness.close()
    assert fail.tool.is_error and nope.tool.is_error


def test_concurrent_calls_are_marked(harness):
    harness.send("tools/call", {"name": "wait", "arguments": {"seconds": 0.3}})
    harness.send("tools/call", {"name": "wait", "arguments": {"seconds": 0.3}})
    harness.recv()
    harness.recv()
    a, b = harness.close()
    assert a.tool.concurrent == b.tool.concurrent == 2


def test_tool_table_prediction(tmp_path):
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"spin": "CPU_TOOL"}))
    h = Harness(tmp_path, "--tool-table", str(table))
    h.call("spin", seconds=0.1)
    (ev,) = h.close()
    assert ev.predicted.regime == Regime.CPU_TOOL


def test_profile_predicts_after_history_and_is_shared(tmp_path):
    profile = tmp_path / "profile.jsonl"
    h = Harness(tmp_path, "--profile", str(profile))
    for _ in range(4):
        h.call("spin", seconds=0.3)
    h.call("wait", seconds=0.3)
    events = h.close()
    assert [e.profile_key for e in events] == ["spin:seconds:0"] * 4 + ["wait:seconds:0"]
    first, wait = events[0], events[-1]
    assert first.predicted.regime == Regime.UNKNOWN and first.predicted.est_duration_ms is None
    # A call's observation is recorded after its closing sample, off the relay path, so
    # a call sent the instant the previous one returns may not see it yet. By the 4th
    # spin, the first two are certainly recorded (MIN_N = 2).
    fourth = events[3]
    assert (fourth.predicted.regime, fourth.predicted.source) == (Regime.CPU_TOOL, "C")
    assert fourth.predicted.est_duration_ms >= 250
    # A different key has no history of its own; the tool-name fallback is per tool name.
    assert wait.predicted.regime == Regime.UNKNOWN

    # A second proxy process (a new agent session) starts warm from the shared log.
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    h2 = Harness(tmp2, "--profile", str(profile))
    h2.call("spin", seconds=0.1)
    (ev,) = h2.close()
    assert ev.predicted.regime == Regime.CPU_TOOL
