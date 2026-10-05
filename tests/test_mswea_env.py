"""Integration test: mini-SWE-agent environment -> MCP proxy -> bash server -> Podman.

Skipped when Podman or the task image is unavailable.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from regal.events import Regime, StepEvent

IMAGE = "docker.io/library/python:3.12-slim"
TASK = Path(__file__).parents[1] / "tasks" / "toy_primes"


def _have_image() -> bool:
    if shutil.which("podman") is None:
        return False
    return subprocess.run(["podman", "image", "exists", IMAGE]).returncode == 0


pytestmark = pytest.mark.skipif(not _have_image(), reason=f"needs podman and {IMAGE}")


def test_actions_run_in_container_and_are_attributed(tmp_path):
    from minisweagent.exceptions import Submitted

    from regal.harness.mswea_env import RegalMcpEnvironment

    events_path = tmp_path / "tool_events.jsonl"
    env = RegalMcpEnvironment(
        image=IMAGE,
        cwd="/work",
        session_id="it",
        events_path=str(events_path),
        catalog_path=str(tmp_path / "catalog.json"),
        setup_dir=str(TASK),
    )
    try:
        tests = env.execute({"command": "python -m unittest -q"})
        assert tests["returncode"] == 1 and "FAILED" in tests["output"]
        ls = env.execute({"command": "ls"})
        assert "primes.py" in ls["output"]
        host = env.execute({"command": "cat /etc/os-release | head -1"})
        assert "Debian" in host["output"]  # ran in the container, not on the host
        with pytest.raises(Submitted):
            env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
    finally:
        env.cleanup()

    events = [StepEvent.from_dict(json.loads(x)) for x in events_path.read_text().splitlines()]
    events.sort(key=lambda e: e.step_idx)
    assert [e.name for e in events] == ["bash"] * 4
    unit, ls = events[0].observed, events[1].observed
    assert unit.regime == Regime.CPU_TOOL, unit
    assert unit.cpu_ratio > 0.5
    # Work (container cgroup) and harness (MCP server + podman client) are split: a
    # trivial command is not CPU-bound even though `podman exec` itself burns CPU.
    assert ls.regime == Regime.IO_TOOL, ls
    assert ls.cpu_ratio < 0.2
    assert unit.harness_cpu_s is not None and unit.harness_cpu_s > 0
    assert unit.cpu_s > 5 * unit.harness_cpu_s
    assert json.loads((tmp_path / "catalog.json").read_text())["bash"]["name"] == "bash"
