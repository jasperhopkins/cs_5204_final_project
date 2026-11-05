"""Bandwidth class (light / disk / net) of tool steps: approach B features, approach C
profiles, and real sandboxes.

The sandbox tests need Podman and the python:3.12-slim image. They write incompressible
data, because compressing filesystems (btrfs zstd here) shrink zeros to almost nothing
on disk.
"""

import json
import shutil
import subprocess
import time
import uuid

import pytest

from regal.classify.join import Features, Thresholds, classify_io, observe
from regal.classify.profile import IoSample, Profiles, ProfileStore, command_key, refine
from regal.classify.rules import predict_tool
from regal.events import IoClass, Phase, Regime, StepEvent
from regal.node.cgroup import container_cgroup, snapshot_cgroup
from regal.node.procfs import TreeSnapshot
from regal.node.sampler import Sample, Sampler

MiB = 1 << 20
IMAGE = "docker.io/library/python:3.12-slim"


def feats(wall_s=1.0, disk=0, net=None) -> Features:
    return Features(
        n_samples=10, wall_s=wall_s, cpu_ratio=0.1, busy_frac=0.1, disk_wait_frac=0.0,
        disk_bytes=disk, other_io_bytes=0, gpu_util=None, net_bytes=net,
    )  # fmt: skip


def test_classify_io_needs_volume_and_rate():
    th = Thresholds()
    assert classify_io(None) is None
    assert classify_io(feats(disk=0)) == IoClass.LIGHT
    assert classify_io(feats(disk=2 * MiB)) == IoClass.LIGHT  # cat of a big source file
    assert classify_io(feats(disk=th.bulk_bytes)) == IoClass.DISK
    # Enough bytes, but trickled over a minute: contends for nothing.
    assert classify_io(feats(wall_s=60, disk=th.bulk_bytes)) == IoClass.LIGHT
    assert classify_io(feats(net=64 * MiB)) == IoClass.NET
    # pip install: downloads and unpacks; the link wins, both counts are kept.
    assert classify_io(feats(disk=200 * MiB, net=40 * MiB)) == IoClass.NET


def _sample(t_ns: int, **tree) -> Sample:
    from regal.events import Stamp

    return Sample(Stamp(t_ns, t_ns), TreeSnapshot(nprocs=1, **tree), {})


def test_features_count_buffered_writes_and_stall():
    from regal.classify.join import features

    # A cgroup sample: io.stat (write_bytes) hasn't seen the writeback yet; the members'
    # /proc/<pid>/io has. The writer exits before the last sample, so its counter drops.
    s0 = _sample(0, write_bytes=0, task_disk_bytes=0, net_bytes=100, io_stall_us=0)
    s1 = _sample(5 * 10**8, write_bytes=5 * MiB, task_disk_bytes=60 * MiB, net_bytes=300)
    s2 = _sample(10**9, write_bytes=5 * MiB, task_disk_bytes=0, net_bytes=600,
                 io_stall_us=250_000)  # fmt: skip
    f = features([s0, s1, s2])
    assert f.disk_bytes == 60 * MiB  # not 65: the 5 flushed are part of the 60
    assert f.net_bytes == 500
    assert f.io_stall_s == pytest.approx(0.25)
    # Later, writeback lands in io.stat; the device view is larger, so it is used.
    s3 = _sample(2 * 10**9, write_bytes=70 * MiB, task_disk_bytes=0, net_bytes=600)
    assert features([s2, s3]).disk_bytes == 65 * MiB
    # Process trees have no namespace or cgroup counters of their own.
    t0, t1 = _sample(0), _sample(10**9, read_bytes=MiB)
    f = features([t0, t1])
    assert f.net_bytes is None and f.io_stall_s is None and f.disk_bytes == MiB


@pytest.mark.parametrize(
    ("command", "key"),
    [
        ("pip install numpy", "pip install"),
        ("pip list", "pip list"),
        ("python -m pip install -r req.txt", "python -m pip install"),
        ("git -C repo status", "git status"),
        ("kubectl -n regal get pods", "kubectl get"),
        ("npm install && npm test", "npm install+npm test"),
        ("pip", "pip"),
    ],
)
def test_subcommand_keys(command, key):
    assert command_key(command) == key


def test_profiles_learn_bandwidth_class():
    p = Profiles(min_n=2)
    bulk = IoSample(IoClass.NET, disk_bps=50 * MiB, net_bps=20 * MiB)
    p.update("bash:pip install", "bash", Regime.CPU_TOOL, 9000, 0.7, bulk)
    assert p.predict("bash:pip install").io_class is None  # one observation isn't enough
    p.update("bash:pip install", "bash", Regime.CPU_TOOL, 11000, 0.7, bulk)
    pred = p.predict("bash:pip install")
    assert pred.io_class == IoClass.NET
    assert pred.est_net_bps == pytest.approx(20 * MiB)
    # A rule-based regime keeps the profile's bandwidth estimate.
    rule = predict_tool("bash", {"bash": Regime.CPU_TOOL})
    assert refine(rule, pred).io_class == IoClass.NET
    # Old log lines (no bandwidth) still train the regime, not the class.
    for _ in range(3):
        p.update("bash:ls", "bash", Regime.IO_TOOL, 100, 0.05)
    ls = p.predict("bash:ls")
    assert ls.regime == Regime.IO_TOOL and ls.io_class is None


def test_store_round_trips_bandwidth(tmp_path):
    log = tmp_path / "profile.jsonl"
    w = ProfileStore(log)
    for _ in range(2):
        w.record("bash:tar", "bash", Regime.CPU_TOOL, 500, 0.5, IoSample(IoClass.DISK, 3e8, 0))
    w.record("bash:ls", "bash", Regime.IO_TOOL, 80, 0.05)  # old-style line
    line = json.loads(log.read_text().splitlines()[0])
    assert line["io"] == "disk" and line["dbps"] == 300_000_000
    r = ProfileStore(log)
    assert r.predict("bash:tar").io_class == IoClass.DISK
    assert r.predict("bash:tar").est_disk_bps == pytest.approx(3e8)


def test_event_round_trip_keeps_io_class():
    ev = StepEvent(session_id="s", step_idx=0, node_id="n", kind="tool")
    ev.mark(Phase.RECV)
    ev.mark(Phase.RETURN)
    s0 = _sample(ev.stamps[Phase.RECV].mono_ns - 1, task_disk_bytes=0, net_bytes=0, io_stall_us=0)
    s1 = _sample(ev.stamps[Phase.RETURN].mono_ns, task_disk_bytes=0, net_bytes=0, io_stall_us=0)
    observe(ev, [s0, s1])
    back = StepEvent.from_dict(json.loads(json.dumps(ev.to_dict())))
    assert back.observed.io_class == IoClass.LIGHT
    assert isinstance(back.observed.io_class, IoClass)


# --- Real sandboxes ---------------------------------------------------------------------


def _have_image() -> bool:
    if shutil.which("podman") is None:
        return False
    return subprocess.run(["podman", "image", "exists", IMAGE]).returncode == 0


needs_podman = pytest.mark.skipif(not _have_image(), reason=f"needs podman and {IMAGE}")


def _podman(*args: str, check: bool = True) -> str:
    return subprocess.run(
        ["podman", *args], capture_output=True, text=True, check=check
    ).stdout.strip()


class Sandbox:
    def __init__(self, network: str = "none") -> None:
        self.name = f"regal-iotest-{uuid.uuid4().hex[:8]}"
        _podman("run", "-d", "--rm", "--name", self.name, f"--network={network}",
                "--cpus=4", "--memory=2g", IMAGE, "sleep", "300")  # fmt: skip
        self.cgroup = container_cgroup(self.name)

    def step(self, sampler: Sampler, *cmd: str) -> StepEvent:
        """Run a command with `podman exec` and classify its work in the sandbox cgroup."""
        key = ("cg", self.name)
        sampler.watch(key, lambda: snapshot_cgroup(self.cgroup))
        ev = StepEvent(session_id="t", step_idx=0, node_id="n", kind="tool", name="bash")
        ev.mark(Phase.RECV)
        subprocess.run(["podman", "exec", self.name, *cmd], check=True, capture_output=True)
        ev.mark(Phase.RETURN)
        sampler.sample_once(key)
        observe(ev, sampler.unwatch(key))
        return ev

    def stop(self) -> None:
        _podman("stop", "-t", "0", self.name, check=False)


@pytest.fixture
def sampler():
    s = Sampler(interval_s=0.02)
    s.start()
    yield s
    s.stop()


@needs_podman
def test_sandbox_light_vs_bulk_disk(sampler):
    box = Sandbox()
    try:
        box.step(sampler, "sh", "-c", "head -c 48M /dev/urandom > /src.bin && sync")
        time.sleep(0.2)
        ls = box.step(sampler, "ls", "-la", "/")
        assert ls.observed.io_class == IoClass.LIGHT, ls.observed
        direct = box.step(sampler, "dd", "if=/src.bin", "of=/d.bin", "bs=1M", "oflag=direct")
        assert direct.observed.io_class == IoClass.DISK, direct.observed
        assert direct.observed.disk_bytes >= 40 * MiB
        # Buffered writes reach io.stat only on writeback, seconds after the step; the
        # writer's /proc/<pid>/io counts them as they are written. (A writer that exits
        # between two samples takes its counters with it: short bursts are undercounted.)
        writer = (
            "import time\nblob = open('/src.bin', 'rb').read()\n"
            "with open('/b.bin', 'wb') as f:\n"
            "    for i in range(0, len(blob), 1 << 20):\n"
            "        f.write(blob[i : i + (1 << 20)]); time.sleep(0.005)\n"
        )
        buffered = box.step(sampler, "python", "-c", writer)
        assert buffered.observed.io_class == IoClass.DISK, buffered.observed
        assert buffered.observed.disk_bytes >= 40 * MiB
        # coreutils cp reflinks on btrfs/XFS: no data moves, and none is counted.
        clone = box.step(sampler, "cp", "/src.bin", "/c.bin")
        assert clone.observed.disk_bytes < 4 * MiB, clone.observed
        assert box.step(sampler, "sleep", "0.3").observed.io_class == IoClass.LIGHT
        assert ls.observed.net_bytes == 0  # --network=none: only lo, which isn't counted
    finally:
        box.stop()


@needs_podman
def test_sandbox_bulk_network(sampler):
    """Two sandboxes on an internal-only Podman network (no route out of the host)."""
    net = f"regal-iotest-{uuid.uuid4().hex[:8]}"
    if subprocess.run(["podman", "network", "create", "--internal", net],
                      capture_output=True).returncode != 0:  # fmt: skip
        pytest.skip("cannot create a podman network")
    server = client = None
    try:
        server = Sandbox(network=net)
        _podman("exec", server.name, "sh", "-c", "head -c 48M /dev/urandom > /srv.bin")
        _podman("exec", "-d", server.name, "python", "-m", "http.server", "-d", "/", "8000")
        client = Sandbox(network=net)
        fetch = (
            "import time, urllib.request\n"
            "for _ in range(50):\n"
            "    try:\n"
            f"        urllib.request.urlopen('http://{server.name}:8000/srv.bin').read(); break\n"
            "    except OSError: time.sleep(0.1)\n"
        )
        ev = client.step(sampler, "python", "-c", fetch)
        assert ev.observed.io_class == IoClass.NET, ev.observed
        assert ev.observed.net_bytes >= 40 * MiB
    finally:
        for box in (client, server):
            if box is not None:
                box.stop()
        subprocess.run(["podman", "network", "rm", "-f", net], capture_output=True)
