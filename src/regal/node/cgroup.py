"""Unprivileged cgroup v2 readers, for work that runs outside a watched process tree.

The main case is ``podman exec``: the command runs in the container's cgroup, not as
a descendant of the process that ran ``podman exec``. Rootless Podman on systemd
delegates the cpu, io, memory, and pids controllers, so this needs no root.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from regal.node.host import parse_net_dev, parse_pressure
from regal.node.procfs import GONE, PROC, TreeSnapshot

CGROUP_ROOT = Path("/sys/fs/cgroup")


def resolve(path: str | Path) -> Path:
    """Accept either an absolute /sys/fs/cgroup path or a cgroup-relative one."""
    p = Path(path)
    if p.is_relative_to(CGROUP_ROOT):
        return p
    return CGROUP_ROOT / str(p).lstrip("/")


def container_cgroup(container: str, runtime: str = "podman") -> Path:
    out = subprocess.run(
        [runtime, "inspect", "-f", "{{.State.CgroupPath}}", container],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not out:
        raise RuntimeError(f"{runtime} reported no cgroup for container {container!r}")
    return resolve(out)


def _cpu_usage_s(cg: Path) -> float:
    for line in (cg / "cpu.stat").read_text().splitlines():
        key, _, value = line.partition(" ")
        if key == "usage_usec":
            return int(value) / 1e6
    return 0.0


def read_pressure(cg: Path, resource: str) -> dict[str, dict[str, float]]:
    """The cgroup's own PSI (``cpu.pressure``, ``io.pressure``, ``memory.pressure``):
    stalls of its member tasks only, same format as /proc/pressure."""
    try:
        return parse_pressure((cg / f"{resource}.pressure").read_text())
    except OSError:
        return {}


def read_throttle(cg: Path) -> tuple[int, float] | None:
    """(periods throttled, seconds throttled) by the cgroup's ``cpu.max`` quota."""
    try:
        stat = dict(line.split() for line in (cg / "cpu.stat").read_text().splitlines())
    except (OSError, ValueError):
        return None
    if "nr_throttled" not in stat:  # cpu controller not enabled for this cgroup
        return None
    return int(stat["nr_throttled"]), int(stat.get("throttled_usec", 0)) / 1e6


def _io_bytes(cg: Path) -> tuple[int, int]:
    rbytes = wbytes = 0
    try:
        lines = (cg / "io.stat").read_text().splitlines()
    except OSError:  # cgroup removed (ENOENT, or ENODEV mid-read)
        return 0, 0
    for line in lines:
        for part in line.split()[1:]:
            key, _, value = part.partition("=")
            if key == "rbytes":
                rbytes += int(value)
            elif key == "wbytes":
                wbytes += int(value)
    return rbytes, wbytes


def _io_stall_us(cg: Path) -> int | None:
    some = read_pressure(cg, "io").get("some")
    return int(some["total"]) if some and "total" in some else None


def netns_bytes(pids: list[int]) -> int | None:
    """rx+tx bytes on every interface but lo, in the network namespace of the first
    member that can be read. Container members share one namespace."""
    for pid in pids:
        try:
            text = (PROC / str(pid) / "net" / "dev").read_text()
        except GONE:
            continue
        return sum(rx + tx for name, (rx, tx) in parse_net_dev(text).items() if name != "lo")
    return None


def cgroup_pids(cg: Path) -> list[int]:
    pids: list[int] = []
    for procs in [cg / "cgroup.procs", *cg.rglob("*/cgroup.procs")]:
        try:
            pids.extend(int(x) for x in procs.read_text().split())
        except OSError:
            continue
    return pids


def snapshot_cgroup(path: str | Path) -> TreeSnapshot:
    """CPU and disk come from the cgroup's own counters, which keep counting work by
    processes that have exited. Thread states, rchar/wchar, and ``task_disk_bytes`` come
    from the live member processes, so they drop when a process exits (features add up
    only the increases between samples).
    """
    cg = resolve(path)
    snap = TreeSnapshot()
    try:
        snap.cpu_s = _cpu_usage_s(cg)
    except OSError:
        return snap  # cgroup is gone (container stopped)
    pids = cgroup_pids(cg)
    for pid in pids:
        snap.add_process(pid, with_cpu=False)
    # io.stat counts device traffic, including members that have exited; summing it with
    # the members' own counters would double count, so those are kept apart.
    snap.task_disk_bytes = snap.read_bytes + snap.write_bytes
    snap.read_bytes, snap.write_bytes = _io_bytes(cg)
    snap.io_stall_us = _io_stall_us(cg)
    snap.net_bytes = netns_bytes(pids)
    return snap
