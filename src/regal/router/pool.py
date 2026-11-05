"""Inference workers behind the router: membership, health, and load.

Workers come from static URLs (``http://10.0.0.5:8000``) or from DNS: ``dns://NAME:PORT``
re-resolves ``NAME`` every poll and serves each address as a worker. In Kubernetes,
``NAME`` is a headless Service (``vllm.regal.svc.cluster.local``), whose A records are
the ready pods. That needs no API access or RBAC and works the same for any server
behind the Service.

Each poll checks ``/health``, refreshes ``/v1/models`` now and then, and scrapes
``/metrics`` (vLLM's names, via :mod:`regal.node.vllm_metrics`). A worker that fails a
health check or a proxied connection is taken out until a later check succeeds. A
worker whose address leaves DNS, or that comes back after a failure, is *forgotten* by
the policy: its cache may be gone, so the router's guess about it is reset.
"""

from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from regal.node.vllm_metrics import VllmSnapshot, parse_prometheus, snapshot_from

MODELS_EVERY = 10  # polls between /v1/models refreshes


@dataclass(eq=False, slots=True)
class Worker:
    url: str  # base URL, no trailing slash
    name: str  # host:port, the worker's id in decisions and metrics
    healthy: bool = False
    inflight: int = 0  # requests this router has in flight on the worker
    served: int = 0
    failures: int = 0
    models: set[str] = field(default_factory=set)
    vllm: VllmSnapshot | None = None
    checked_s: float = 0.0  # monotonic time of the last health check

    def state(self) -> dict:
        v = self.vllm
        return {
            "url": self.url,
            "healthy": self.healthy,
            "inflight": self.inflight,
            "served": self.served,
            "failures": self.failures,
            "models": sorted(self.models),
            "running": v.running if v else None,
            "waiting": v.waiting if v else None,
            "kv_cache_usage": v.kv_cache_usage if v else None,
        }


def worker_name(url: str) -> str:
    return urlsplit(url).netloc


@dataclass(slots=True)
class DnsSource:
    host: str
    port: int
    scheme: str = "http"

    @classmethod
    def parse(cls, spec: str) -> DnsSource:
        """``dns://host:port`` (or ``dns+https://host:port``)."""
        u = urlsplit(spec)
        scheme = u.scheme.partition("+")[2] or "http"
        if not u.hostname or not u.port:
            raise ValueError(f"expected dns://HOST:PORT, got {spec!r}")
        return cls(u.hostname, u.port, scheme)

    def resolve(self) -> list[str]:
        try:
            infos = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return []  # no ready pods yet, or DNS hiccup: keep polling
        addrs = sorted({info[4][0] for info in infos})
        return [
            f"{self.scheme}://[{a}]:{self.port}" if ":" in a else f"{self.scheme}://{a}:{self.port}"
            for a in addrs
        ]


class WorkerPool:
    def __init__(
        self,
        static: list[str] | None = None,
        dns: list[DnsSource] | None = None,
        client: httpx.AsyncClient | None = None,
        poll_interval_s: float = 1.0,
        on_forget: Callable[[Worker], None] | None = None,
    ) -> None:
        self.static = [u.rstrip("/") for u in static or []]
        self.dns = dns or []
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(2.0))
        self.poll_interval_s = poll_interval_s
        self.on_forget = on_forget or (lambda w: None)
        self.workers: dict[str, Worker] = {}
        self._polls = 0

    def candidates(self, model: str | None) -> list[Worker]:
        """Healthy workers serving ``model``. A model no worker lists falls back to all
        healthy workers, so the server itself answers (e.g. with its own 404)."""
        healthy = [w for w in self.workers.values() if w.healthy]
        if model:
            serving = [w for w in healthy if model in w.models]
            if serving:
                return serving
        return healthy

    def mark_failed(self, worker: Worker) -> None:
        worker.healthy = False
        worker.failures += 1

    async def refresh(self) -> None:
        """Update membership from the sources, then check every worker."""
        urls = list(self.static)
        for src in self.dns:
            urls.extend(await asyncio.to_thread(src.resolve))
        current = {worker_name(u): u for u in urls}
        for name in [n for n in self.workers if n not in current]:
            self.on_forget(self.workers.pop(name))
        for name, url in current.items():
            self.workers.setdefault(name, Worker(url, name))
        models = self._polls % MODELS_EVERY == 0
        self._polls += 1
        await asyncio.gather(*(self._check(w, models) for w in list(self.workers.values())))

    async def _check(self, w: Worker, models: bool) -> None:
        was = w.healthy
        try:
            r = await self.client.get(w.url + "/health")
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        w.checked_s = time.monotonic()
        if ok and not was:
            self.on_forget(w)  # new, or back after a failure: assume a cold cache
            models = True
        w.healthy = ok
        if not ok:
            return
        if models:
            try:
                data = (await self.client.get(w.url + "/v1/models")).json()
                w.models = {m["id"] for m in data.get("data", []) if "id" in m}
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                pass
        try:
            r = await self.client.get(w.url + "/metrics")
            if r.status_code == 200:
                w.vllm = snapshot_from(parse_prometheus(r.text))
        except httpx.HTTPError:
            pass

    async def run(self, maintain: Callable[[], None] = lambda: None) -> None:
        while True:
            await self.refresh()
            maintain()
            await asyncio.sleep(self.poll_interval_s)
