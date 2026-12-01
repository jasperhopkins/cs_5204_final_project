"""Datasets a tool node holds, for data-aware placement (D3b).

A tool node mounts the datasets a sandbox asks for read-only at ``/data/<name>``. It
holds two kinds:

* **pinned** datasets (``--dataset NAME=PATH``): data that lives on this node, such as a
  local corpus or a repository mirror. Never evicted.
* **staged** datasets: uploaded by a harness (``PUT /v1/datasets/{name}``, a tar
  archive) because its session was placed on a node without them. They stay as a cache
  bounded by ``cache_bytes``, evicting the least recently used dataset that no live
  sandbox has mounted, so later sessions placed here find them warm.

``GET /v1/node`` reports what the node holds; the scheduler weighs the bytes a node
would have to fetch against waiting for a node that already holds them.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import tarfile
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class DatasetError(ValueError):
    pass


def tree_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, f)).st_size
    return total


@dataclass(slots=True)
class Dataset:
    name: str
    path: Path
    bytes: int
    pinned: bool
    used: float  # monotonic time of last mount or stage
    mounts: int = 0
    staged_s: float | None = None  # how long staging took

    def info(self) -> dict[str, Any]:
        out: dict[str, Any] = {"bytes": self.bytes, "pinned": self.pinned, "mounts": self.mounts}
        if self.staged_s is not None:
            out["staged_s"] = round(self.staged_s, 3)
        return out


class DatasetStore:
    def __init__(
        self,
        pinned: dict[str, Path] | None = None,
        cache_dir: Path | None = None,
        cache_bytes: int = 0,
        max_upload_bytes: int = 4 << 30,
    ) -> None:
        # Absolute: podman takes a relative -v source for a named volume.
        self.cache_dir = cache_dir.resolve() if cache_dir is not None else None
        self.cache_bytes = cache_bytes
        self.max_upload_bytes = max_upload_bytes
        self.sets: dict[str, Dataset] = {}
        self.evicted = 0
        self.staging: set[str] = set()  # uploads in progress
        self._locks: dict[str, asyncio.Lock] = {}
        for name, path in (pinned or {}).items():
            if not NAME.match(name):
                raise DatasetError(f"bad dataset name {name!r}")
            path = Path(path).resolve()
            if not path.is_dir():
                raise DatasetError(f"dataset {name}: {path} is not a directory")
            self.sets[name] = Dataset(name, path, tree_bytes(path), True, time.monotonic())

    def held(self) -> dict[str, int]:
        return {n: d.bytes for n, d in self.sets.items()}

    def state(self) -> dict[str, dict[str, Any]]:
        return {n: d.info() for n, d in sorted(self.sets.items())}

    def staged_bytes(self) -> int:
        return sum(d.bytes for d in self.sets.values() if not d.pinned)

    # mounts

    def acquire(self, names: list[str]) -> list[Dataset]:
        missing = [n for n in names if n not in self.sets]
        if missing:
            raise DatasetError(f"datasets not on this node: {missing}; stage them first")
        out = []
        for n in names:
            d = self.sets[n]
            d.mounts += 1
            d.used = time.monotonic()
            out.append(d)
        return out

    def release(self, names: list[str]) -> None:
        for n in names:
            d = self.sets.get(n)
            if d is not None and d.mounts > 0:
                d.mounts -= 1
                d.used = time.monotonic()
        self._evict()

    # staging

    async def stage(self, name: str, body: AsyncIterator[bytes]) -> tuple[bool, Dataset]:
        """Store a tar archive as dataset ``name``. Returns (staged now, dataset); a
        dataset already held is kept and the body discarded."""
        if not NAME.match(name):
            raise DatasetError("dataset name must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
        if self.cache_dir is None or self.cache_bytes <= 0:
            raise DatasetError("this node does not accept staged datasets")
        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            if name in self.sets:
                async for _ in body:  # drain: the client sent it anyway
                    pass
                d = self.sets[name]
                d.used = time.monotonic()
                return False, d
            self.staging.add(name)
            try:
                return True, await self._stage(name, body)
            finally:
                self.staging.discard(name)

    async def _stage(self, name: str, body: AsyncIterator[bytes]) -> Dataset:
        assert self.cache_dir is not None
        t0 = time.monotonic()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_tar = tempfile.mkstemp(dir=self.cache_dir, prefix=f".{name}-", suffix=".tar")
        size = 0
        try:
            with os.fdopen(fd, "wb") as f:
                async for chunk in body:
                    size += len(chunk)
                    if size > self.max_upload_bytes:
                        raise DatasetError("dataset archive too large")
                    f.write(chunk)
            dest = self.cache_dir / name
            await asyncio.to_thread(_extract, Path(tmp_tar), dest)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_tar)
        nbytes = await asyncio.to_thread(tree_bytes, dest)
        d = Dataset(name, dest, nbytes, False, time.monotonic(), staged_s=time.monotonic() - t0)
        self.sets[name] = d
        self._evict(keep=name)
        return d

    def _evict(self, keep: str | None = None) -> None:
        """Drop least recently used staged datasets nobody has mounted while over budget."""
        while self.staged_bytes() > self.cache_bytes:
            victims = [d for d in self.sets.values()
                       if not d.pinned and d.mounts == 0 and d.name != keep]  # fmt: skip
            if not victims:
                return
            v = min(victims, key=lambda d: d.used)
            del self.sets[v.name]
            shutil.rmtree(v.path, ignore_errors=True)
            self.evicted += 1

    def clear(self) -> None:
        for d in list(self.sets.values()):
            if not d.pinned:
                shutil.rmtree(d.path, ignore_errors=True)
                del self.sets[d.name]


def _extract(archive: Path, dest: Path) -> None:
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}-"))
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")  # no absolute paths, links out, devices
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
