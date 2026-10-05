"""Node agent sampler: periodically snapshots watched process trees, PSI, and GPU.

Samples carry the same monotonic clock as StepEvent stamps, so a step's samples are
found by time range (see :mod:`regal.classify.join`).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from regal.events import Stamp
from regal.node.gpu import GpuSampler
from regal.node.procfs import TreeSnapshot, read_psi, snapshot_tree


@dataclass(slots=True)
class Sample:
    stamp: Stamp
    tree: TreeSnapshot
    psi: dict[str, int]
    gpu_util: float | None = None  # device SM utilization, percent


# Returns None once the target is gone (process tree exited, cgroup removed).
SnapshotFn = Callable[[], TreeSnapshot | None]


def tree_target(pid: int) -> SnapshotFn:
    def snap() -> TreeSnapshot | None:
        s = snapshot_tree(pid)
        return s if s.nprocs else None

    return snap


class Sampler:
    def __init__(
        self,
        interval_s: float = 0.02,
        history: int = 10_000,
        gpu: GpuSampler | None = None,
    ) -> None:
        self.interval_s = interval_s
        self.gpu = gpu
        self._history = history
        self._targets: dict[Hashable, tuple[SnapshotFn, deque[Sample]]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.errors = 0  # snapshots that raised; that target skips one tick

    def watch(self, key: Hashable, snapshot: SnapshotFn | None = None) -> None:
        """Start sampling a target. With no ``snapshot``, ``key`` is a pid whose
        process tree is sampled."""
        fn = snapshot or tree_target(key)
        with self._lock:
            self._targets.setdefault(key, (fn, deque(maxlen=self._history)))
        self.sample_once(key)  # baseline at registration time

    def unwatch(self, key: Hashable) -> list[Sample]:
        with self._lock:
            target = self._targets.pop(key, None)
        return list(target[1]) if target else []

    def samples(self, key: Hashable) -> list[Sample]:
        with self._lock:
            target = self._targets.get(key)
            return list(target[1]) if target else []

    def sample_once(self, key: Hashable | None = None) -> None:
        stamp = Stamp.now()
        psi = read_psi()
        gpu_util = self.gpu.device_util() if self.gpu else None
        with self._lock:
            keys = [key] if key is not None else list(self._targets)
            fns = {k: self._targets[k][0] for k in keys if k in self._targets}
        for k, fn in fns.items():
            try:
                snap = fn()
            except Exception:  # never let one bad read kill the sampling thread
                self.errors += 1
                continue
            if snap is None:
                continue
            with self._lock:
                target = self._targets.get(k)
                if target is not None:
                    target[1].append(Sample(stamp, snap, psi, gpu_util))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="regal-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.sample_once()
            next_t += self.interval_s
            self._stop.wait(max(0.0, next_t - time.monotonic()))
