"""Unprivileged readers for /proc. Works for any process owned by the same user.

Raw per-process CPU times are clock ticks (``os.sysconf("SC_CLK_TCK")``); snapshots
convert to seconds.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

PROC = Path("/proc")
CLK_TCK = os.sysconf("SC_CLK_TCK")

# Reading /proc/<pid>/* races with process exit: a vanished pid gives ENOENT, but one
# that exits between open() and read() gives ESRCH (ProcessLookupError).
GONE = (FileNotFoundError, ProcessLookupError, PermissionError)


@dataclass(slots=True)
class ProcStat:
    pid: int
    state: str
    ppid: int
    # utime + stime + cutime + cstime. Including the reaped-children terms keeps the
    # tree total monotonic when short-lived subprocesses (compilers, tests) exit.
    cpu_ticks: int


def read_stat(pid: int, tid: int | None = None) -> ProcStat | None:
    path = PROC / str(pid) / "stat" if tid is None else PROC / str(pid) / "task" / str(tid) / "stat"
    try:
        raw = path.read_text()
    except GONE:
        return None
    # comm may contain spaces and parens; fields resume after the last ')'.
    fields = raw[raw.rindex(")") + 2 :].split()
    utime, stime, cutime, cstime = (int(x) for x in fields[11:15])
    return ProcStat(
        pid=pid, state=fields[0], ppid=int(fields[1]), cpu_ticks=utime + stime + cutime + cstime
    )


def thread_states(pid: int) -> Counter[str]:
    states: Counter[str] = Counter()
    try:
        tids = os.listdir(PROC / str(pid) / "task")
    except GONE:
        return states
    for tid in tids:
        st = read_stat(pid, int(tid))
        if st is not None:
            states[st.state] += 1
    return states


def read_io(pid: int) -> dict[str, int]:
    """rchar/wchar (all I/O incl. sockets and pipes) and read_bytes/write_bytes (disk)."""
    try:
        lines = (PROC / str(pid) / "io").read_text().splitlines()
    except GONE:
        return {}
    out = {}
    for line in lines:
        key, _, value = line.partition(":")
        out[key] = int(value)
    return out


def read_ctx_switches(pid: int) -> tuple[int, int]:
    vol = invol = 0
    try:
        for line in (PROC / str(pid) / "status").read_text().splitlines():
            if line.startswith("voluntary_ctxt_switches:"):
                vol = int(line.split()[1])
            elif line.startswith("nonvoluntary_ctxt_switches:"):
                invol = int(line.split()[1])
    except GONE:
        pass
    return vol, invol


def children(pid: int) -> list[int]:
    """Direct children, via /proc/<pid>/task/*/children (CONFIG_PROC_CHILDREN)."""
    kids: list[int] = []
    try:
        tids = os.listdir(PROC / str(pid) / "task")
    except GONE:
        return kids
    for tid in tids:
        try:
            kids.extend(
                int(c) for c in (PROC / str(pid) / "task" / tid / "children").read_text().split()
            )
        except GONE:
            continue
    return kids


def process_tree(root: int) -> list[int]:
    seen, stack = [], [root]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.append(pid)
        stack.extend(children(pid))
    return seen


def read_psi() -> dict[str, int]:
    """Cumulative stall time (µs) from /proc/pressure: {"cpu_some": ..., "io_full": ...}."""
    out: dict[str, int] = {}
    for resource in ("cpu", "io", "memory"):
        try:
            lines = (PROC / "pressure" / resource).read_text().splitlines()
        except (FileNotFoundError, PermissionError, OSError):
            continue
        for line in lines:
            kind, *parts = line.split()
            for part in parts:
                key, _, value = part.partition("=")
                if key == "total":
                    out[f"{resource}_{kind}"] = int(value)
    return out


@dataclass(slots=True)
class TreeSnapshot:
    """Aggregate counters for a set of processes (a tree or a cgroup) at one instant."""

    nprocs: int = 0
    cpu_s: float = 0.0
    states: Counter[str] = field(default_factory=Counter)
    rchar: int = 0
    wchar: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    vol_cs: int = 0
    invol_cs: int = 0
    # Cgroup targets only (None for process trees, which share the host's namespaces):
    # Disk bytes of the live members by /proc/<pid>/io, which counts writes when pages
    # are dirtied. io.stat (read_bytes/write_bytes for cgroups) counts them on writeback,
    # seconds later; this counter drops when a member exits.
    task_disk_bytes: int | None = None
    net_bytes: int | None = None  # rx+tx of the sandbox's network namespace, minus lo
    io_stall_us: int | None = None  # io.pressure "some" total

    def add_process(self, pid: int, *, with_cpu: bool = True) -> bool:
        st = read_stat(pid)
        if st is None:
            return False
        self.nprocs += 1
        if with_cpu:
            self.cpu_s += st.cpu_ticks / CLK_TCK
        self.states.update(thread_states(pid))
        io = read_io(pid)
        self.rchar += io.get("rchar", 0)
        self.wchar += io.get("wchar", 0)
        self.read_bytes += io.get("read_bytes", 0)
        self.write_bytes += io.get("write_bytes", 0)
        vol, invol = read_ctx_switches(pid)
        self.vol_cs += vol
        self.invol_cs += invol
        return True

    def merge(self, other: TreeSnapshot) -> TreeSnapshot:
        self.nprocs += other.nprocs
        self.cpu_s += other.cpu_s
        self.states.update(other.states)
        self.rchar += other.rchar
        self.wchar += other.wchar
        self.read_bytes += other.read_bytes
        self.write_bytes += other.write_bytes
        self.vol_cs += other.vol_cs
        self.invol_cs += other.invol_cs
        self.task_disk_bytes = _add(self.task_disk_bytes, other.task_disk_bytes)
        self.net_bytes = _add(self.net_bytes, other.net_bytes)
        self.io_stall_us = _add(self.io_stall_us, other.io_stall_us)
        return self


def _add(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else a + b


def snapshot_tree(root: int) -> TreeSnapshot:
    snap = TreeSnapshot()
    for pid in process_tree(root):
        snap.add_process(pid)
    return snap
