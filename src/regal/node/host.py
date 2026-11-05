"""Unprivileged node-wide readers: CPU, memory, PSI, disks, and network.

These are raw kernel counters; :mod:`regal.node.agent` turns them into rates. Every
reader takes the proc or sys root, so a containerized agent can read the host's
files from a mount such as ``/host/proc``. ``/proc/stat``, ``/proc/pressure``,
``/proc/meminfo`` and ``/proc/diskstats`` are node-wide even inside a container;
``/proc/net/dev`` and ``/sys/class/net`` belong to the reader's network namespace, so
the agent needs the host network to see the node's interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROC = Path("/proc")
SYS = Path("/sys")
SECTOR = 512  # /proc/diskstats always counts 512-byte sectors
_VIRTUAL_DISKS = ("loop", "ram", "zram")


def parse_pressure(text: str) -> dict[str, dict[str, float]]:
    """``{"some": {"avg10": %, "avg60": %, "avg300": %, "total": µs}, "full": {...}}``."""
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        kind, *parts = line.split()
        out[kind] = {k: float(v) for k, _, v in (p.partition("=") for p in parts)}
    return out


def read_pressure(resource: str, proc: Path = PROC) -> dict[str, dict[str, float]]:
    """Node PSI for ``cpu``, ``io`` or ``memory``; empty if the kernel lacks PSI."""
    try:
        return parse_pressure((proc / "pressure" / resource).read_text())
    except OSError:
        return {}


@dataclass(slots=True)
class CpuTimes:
    cores: int
    busy: int  # jiffies, all CPUs: everything but idle and iowait
    total: int


def read_cpu(proc: Path = PROC) -> CpuTimes:
    busy = total = cores = 0
    for line in (proc / "stat").read_text().splitlines():
        if line.startswith("cpu "):
            # user nice system idle iowait irq softirq steal (guest is already in user)
            vals = [int(x) for x in line.split()[1:9]]
            total = sum(vals)
            busy = total - vals[3] - vals[4]
        elif line.startswith("cpu"):
            cores += 1
    return CpuTimes(cores, busy, total)


def read_meminfo(proc: Path = PROC) -> dict[str, int]:
    """``/proc/meminfo`` in bytes."""
    out = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            out[key] = int(parts[0]) * (1024 if parts[1:] == ["kB"] else 1)
    return out


@dataclass(slots=True)
class DiskStats:
    reads: int
    read_bytes: int
    read_ms: int
    writes: int
    write_bytes: int
    write_ms: int
    in_flight: int
    io_ms: int  # time with at least one request in flight
    weighted_ms: int  # request-milliseconds; its rate is the average queue depth


def parse_diskstats(text: str, keep=lambda name: True) -> dict[str, DiskStats]:
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) < 14 or not keep(f[2]):
            continue
        v = [int(x) for x in f[3:14]]
        out[f[2]] = DiskStats(
            reads=v[0], read_bytes=v[2] * SECTOR, read_ms=v[3],
            writes=v[4], write_bytes=v[6] * SECTOR, write_ms=v[7],
            in_flight=v[8], io_ms=v[9], weighted_ms=v[10],
        )  # fmt: skip
    return out


def read_diskstats(proc: Path = PROC, sys: Path = SYS) -> dict[str, DiskStats]:
    """Whole block devices only (partitions would double count), minus virtual ones."""
    block = sys / "block"

    def keep(name: str) -> bool:
        return (block / name).exists() and not name.startswith(_VIRTUAL_DISKS)

    return parse_diskstats((proc / "diskstats").read_text(), keep)


def parse_net_dev(text: str) -> dict[str, tuple[int, int]]:
    """``/proc/net/dev``: {interface: (rx_bytes, tx_bytes)}."""
    out = {}
    for line in text.splitlines()[2:]:
        name, _, rest = line.partition(":")
        f = rest.split()
        if len(f) >= 9:
            out[name.strip()] = (int(f[0]), int(f[8]))
    return out


@dataclass(slots=True)
class NetStats:
    rx_bytes: int
    tx_bytes: int
    speed_bps: float | None  # link speed in bytes/s; None if the driver doesn't say


def read_net(proc: Path = PROC, sys: Path = SYS) -> dict[str, NetStats]:
    """Physical interfaces (those backed by a device). Falls back to every interface but
    ``lo`` when there are none, e.g. inside a pod without the host network."""
    raw = parse_net_dev((proc / "net" / "dev").read_text())
    net = sys / "class" / "net"
    names = [n for n in raw if (net / n / "device").exists()]
    if not names:
        names = [n for n in raw if n != "lo"]
    out = {}
    for name in names:
        speed = None
        try:
            mbit = int((net / name / "speed").read_text())
            speed = mbit * 125_000.0 if mbit > 0 else None  # -1 when the link is down
        except (OSError, ValueError):
            pass
        out[name] = NetStats(*raw[name], speed)
    return out
