"""Runs real subprocesses and samples them through /proc (no root needed)."""

import subprocess
import sys
import time

import pytest

from regal.classify.join import observe
from regal.events import Phase, Regime, StepEvent
from regal.node.sampler import Sampler

BUSY = "import time\nt=time.time()\nwhile time.time()-t<{s}: pass"


def run_step(argv: list[str], sampler: Sampler) -> StepEvent:
    ev = StepEvent(session_id="t", step_idx=0, node_id="n", kind="tool", name=argv[0])
    proc = subprocess.Popen(argv)
    sampler.watch(proc.pid)
    ev.mark(Phase.PROC_START)
    while proc.poll() is None:
        time.sleep(0.01)
    ev.mark(Phase.PROC_EXIT)
    sampler.sample_once(proc.pid)  # final sample; /proc entry may already be gone
    ev.pids = [proc.pid]
    observe(ev, sampler.unwatch(proc.pid))
    return ev


@pytest.fixture
def sampler():
    s = Sampler(interval_s=0.02)
    s.start()
    yield s
    s.stop()


def test_cpu_bound_process(sampler):
    ev = run_step([sys.executable, "-c", BUSY.format(s=0.6)], sampler)
    assert ev.observed.regime == Regime.CPU_TOOL, ev.observed
    assert ev.observed.cpu_ratio > 0.6


def test_waiting_process(sampler):
    ev = run_step(["sleep", "0.6"], sampler)
    assert ev.observed.regime == Regime.IO_TOOL, ev.observed
    assert ev.observed.cpu_ratio < 0.1


def test_cpu_in_child_of_shell(sampler):
    # The root (sh) only waits; the busy work is in a grandchild process.
    cmd = f'{sys.executable} -c "{BUSY.format(s=0.6).replace(chr(10), ";")}"; true'
    ev = run_step(["sh", "-c", cmd], sampler)
    assert ev.observed.regime == Regime.CPU_TOOL, ev.observed


def test_too_few_samples_is_unknown():
    ev = StepEvent(session_id="t", step_idx=0, node_id="n", kind="tool")
    ev.mark(Phase.RECV)
    ev.mark(Phase.RETURN)
    assert observe(ev, []).regime == Regime.UNKNOWN
