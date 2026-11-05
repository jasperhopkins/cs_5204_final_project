"""Join node-agent samples to steps by timestamp, and approach B threshold heuristics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from regal.events import IoClass, Observation, Phase, Regime, StepEvent
from regal.node.procfs import TreeSnapshot
from regal.node.sampler import Sample


@dataclass(frozen=True, slots=True)
class Thresholds:
    cpu_hi: float = 0.5  # on-CPU seconds per wall second; >= this is CPU-bound
    cpu_lo: float = 0.2  # <= this is waiting (I/O-bound)
    busy_frac: float = 0.5  # tie-breaker in between: fraction of samples with a runnable thread
    # Bandwidth class: a step is bulk DISK or NET when it moves at least bulk_bytes on
    # that resource at an average of at least bulk_bps. Both are needed: a long step
    # that trickles a few MB, or a short one that reads a 2 MB file, contends for nothing.
    bulk_bytes: int = 16 << 20
    bulk_bps: float = 4 << 20


DEFAULT_THRESHOLDS = Thresholds()


@dataclass(slots=True)
class Features:
    n_samples: int
    wall_s: float
    cpu_ratio: float
    busy_frac: float  # samples with at least one thread in R
    disk_wait_frac: float  # samples with at least one thread in D
    disk_bytes: int
    other_io_bytes: int
    gpu_util: float | None
    net_bytes: int | None = None  # None when the target has no network namespace of its own
    io_stall_s: float | None = None


def window(samples: Sequence[Sample], t0_ns: int, t1_ns: int) -> list[Sample]:
    """Samples inside [t0, t1], plus the latest earlier sample as a delta baseline."""
    before = [s for s in samples if s.stamp.mono_ns < t0_ns]
    inside = [s for s in samples if t0_ns <= s.stamp.mono_ns <= t1_ns]
    return before[-1:] + inside


def features(win: Sequence[Sample]) -> Features | None:
    if len(win) < 2:
        return None
    first, last = win[0], win[-1]
    wall_s = (last.stamp.mono_ns - first.stamp.mono_ns) / 1e9
    if wall_s <= 0:
        return None
    cpu_s = last.tree.cpu_s - first.tree.cpu_s
    disk = _rise(win, lambda t: t.read_bytes + t.write_bytes)
    # Buffered writes reach the cgroup's io.stat only on writeback, seconds after the
    # step (and then in some later step's delta). The members' own counters see them
    # when the pages are dirtied, so take whichever saw more.
    if first.tree.task_disk_bytes is not None:
        disk = max(disk, _rise(win, lambda t: t.task_disk_bytes))
    allio = _rise(win, lambda t: t.rchar + t.wchar)
    net = _delta(first.tree.net_bytes, last.tree.net_bytes)
    stall = _delta(first.tree.io_stall_us, last.tree.io_stall_us)
    # State fractions use only the in-window samples, not the baseline.
    states = [s.tree.states for s in win[1:]]
    gpu = [s.gpu_util for s in win[1:] if s.gpu_util is not None]
    return Features(
        n_samples=len(win),
        wall_s=wall_s,
        cpu_ratio=max(0.0, cpu_s / wall_s),
        busy_frac=sum(1 for st in states if st["R"] > 0) / len(states),
        disk_wait_frac=sum(1 for st in states if st["D"] > 0) / len(states),
        disk_bytes=disk,
        other_io_bytes=max(0, allio - disk),
        gpu_util=sum(gpu) / len(gpu) if gpu else None,
        net_bytes=None if net is None else max(0, net),
        io_stall_s=None if stall is None else max(0, stall) / 1e6,
    )


def _rise(win: Sequence[Sample], value: Callable[[TreeSnapshot], int | None]) -> int:
    """Sum of the increases of a counter between consecutive samples. Per-process
    counters drop when a process exits; only growth is work done."""
    total, prev = 0, None
    for s in win:
        v = value(s.tree)
        if v is None:
            continue
        if prev is not None and v > prev:
            total += v - prev
        prev = v
    return total


def _delta(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else b - a


def classify_io(f: Features | None, th: Thresholds = DEFAULT_THRESHOLDS) -> IoClass | None:
    """Bandwidth class of a tool step's window. NET wins over DISK when both are bulk
    (``pip install`` downloads and unpacks): the link is the scarcer, cluster-shared
    resource, and both byte counts stay in the observation."""
    if f is None:
        return None

    def bulk(n: int | None) -> bool:
        return n is not None and n >= th.bulk_bytes and n / f.wall_s >= th.bulk_bps

    if bulk(f.net_bytes):
        return IoClass.NET
    if bulk(f.disk_bytes):
        return IoClass.DISK
    return IoClass.LIGHT


def classify(f: Features | None, th: Thresholds = DEFAULT_THRESHOLDS) -> tuple[Regime, float]:
    """Approach B. Labels a tool step's window as CPU- or I/O-bound."""
    if f is None:
        return Regime.UNKNOWN, 0.0
    if f.cpu_ratio >= th.cpu_hi:
        return Regime.CPU_TOOL, min(1.0, 0.6 + (f.cpu_ratio - th.cpu_hi))
    if f.cpu_ratio <= th.cpu_lo:
        return Regime.IO_TOOL, min(1.0, 0.6 + (th.cpu_lo - f.cpu_ratio))
    if f.busy_frac >= th.busy_frac and f.disk_wait_frac < th.busy_frac:
        return Regime.CPU_TOOL, 0.5
    return Regime.IO_TOOL, 0.5


def step_interval(event: StepEvent) -> tuple[int, int] | None:
    """Prefer process lifetime when known, otherwise the shim's RECV..RETURN."""
    for start, end in ((Phase.PROC_START, Phase.PROC_EXIT), (Phase.RECV, Phase.RETURN)):
        a, b = event.stamps.get(start), event.stamps.get(end)
        if a is not None and b is not None:
            return a.mono_ns, b.mono_ns
    return None


def observe(
    event: StepEvent,
    samples: Sequence[Sample],
    th: Thresholds = DEFAULT_THRESHOLDS,
    harness_samples: Sequence[Sample] | None = None,
) -> Observation:
    """Classify the step from ``samples`` (the work). ``harness_samples``, if given, is
    measured only for its CPU cost and does not affect the label."""
    interval = step_interval(event)
    f = features(window(samples, *interval)) if interval else None
    regime, conf = classify(f, th)
    obs = Observation(regime=regime, confidence=conf, n_samples=f.n_samples if f else 0)
    if interval and harness_samples is not None:
        h = features(window(harness_samples, *interval))
        obs.harness_cpu_s = h.cpu_ratio * h.wall_s if h else None
    if f is not None:
        obs.cpu_s = f.cpu_ratio * f.wall_s
        obs.cpu_ratio = f.cpu_ratio
        obs.blocked_frac = 1.0 - f.busy_frac
        obs.disk_bytes = f.disk_bytes
        obs.other_io_bytes = f.other_io_bytes
        obs.net_bytes = f.net_bytes
        obs.io_stall_s = f.io_stall_s
        obs.io_class = classify_io(f, th)
        obs.gpu_util = f.gpu_util
    event.observed = obs
    return obs


def classify_windows(
    samples: Sequence[Sample], window_ns: int = 100_000_000, th: Thresholds = DEFAULT_THRESHOLDS
) -> list[tuple[int, Regime, float]]:
    """Sliding-window detection for relabeling mid-step: [(window_end_mono_ns, regime, conf)]."""
    if not samples:
        return []
    out = []
    start = samples[0].stamp.mono_ns
    end = samples[-1].stamp.mono_ns
    t = start + window_ns
    while t <= end:
        regime, conf = classify(features(window(samples, t - window_ns, t)), th)
        out.append((t, regime, conf))
        t += window_ns
    return out
