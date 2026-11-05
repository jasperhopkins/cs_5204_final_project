"""Routing policies: which inference worker serves a request.

A policy sees the request and the *candidates*, the healthy workers that serve the
requested model. Later stages narrow the candidates before the policy runs: the
governance filter (feasible nodes) and D2's admission control. The policy only scores
and picks, as in the Gateway API Inference Extension's filter → score → pick pipeline
that llm-d builds on.

* ``round_robin`` and ``least_load``: the locality-blind baselines of the evaluation.
* ``session``: rendezvous hashing on the session id. Every call of a session goes to
  the same worker while it stays healthy, the session-affinity routing of vLLM's
  production stack. Locality without load awareness.
* ``cache_aware``: SGLang's cache-aware policy. Routes to the worker whose (approximate)
  KV cache holds the longest prefix of the prompt, unless the pool is imbalanced, in
  which case the least loaded worker wins. With too short a match, routes to the worker
  with the most free cache.
"""

from __future__ import annotations

import hashlib
import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from regal.router.pool import Worker
from regal.router.radix import RadixTree


@dataclass(slots=True)
class RouteRequest:
    session_id: str
    model: str | None
    text: str  # the prompt as routing text; see gateway.routing_text


@dataclass(slots=True)
class Decision:
    worker: Worker
    reason: str  # why this worker: "rr", "least_load", "session", "prefix", "imbalanced", ...
    match_chars: int = 0  # prefix the chosen worker is believed to hold (cache_aware)


class Policy(Protocol):
    name: str

    def choose(self, req: RouteRequest, candidates: Sequence[Worker]) -> Decision: ...

    def forget(self, worker: Worker) -> None:
        """The worker left the pool or restarted; drop any state about it."""

    def maintain(self) -> None:
        """Periodic upkeep (eviction); called from the pool's poll loop."""


def _least_loaded(candidates: Sequence[Worker]) -> Worker:
    # Ties go to the worker that has served least, so an idle pool still spreads out.
    return min(candidates, key=lambda w: (w.inflight, w.served))


class RoundRobin:
    name = "round_robin"

    def __init__(self) -> None:
        self._n = itertools.count()

    def choose(self, req: RouteRequest, candidates: Sequence[Worker]) -> Decision:
        ordered = sorted(candidates, key=lambda w: w.name)
        return Decision(ordered[next(self._n) % len(ordered)], "rr")

    def forget(self, worker: Worker) -> None:
        pass

    def maintain(self) -> None:
        pass


class LeastLoad:
    """Fewest requests in flight through this router (updated instantly, unlike scraped
    server metrics, which lag a poll interval)."""

    name = "least_load"

    def choose(self, req: RouteRequest, candidates: Sequence[Worker]) -> Decision:
        return Decision(_least_loaded(candidates), "least_load")

    def forget(self, worker: Worker) -> None:
        pass

    def maintain(self) -> None:
        pass


class SessionAffinity:
    """Highest-random-weight hashing: a session's worker changes only if that worker
    leaves the candidates, and then only that worker's sessions move."""

    name = "session"

    def choose(self, req: RouteRequest, candidates: Sequence[Worker]) -> Decision:
        def weight(w: Worker) -> bytes:
            return hashlib.blake2b(f"{req.session_id}\0{w.name}".encode(), digest_size=8).digest()

        return Decision(max(candidates, key=weight), "session")

    def forget(self, worker: Worker) -> None:
        pass

    def maintain(self) -> None:
        pass


@dataclass(slots=True)
class CacheAwareConfig:
    # Route by prefix when the best match covers more than this share of the prompt.
    cache_threshold: float = 0.5
    # The pool is imbalanced when max - min in-flight load exceeds balance_abs AND
    # max > balance_rel * min; then load wins over locality. SGLang's defaults are sized
    # for servers that batch hundreds of requests; these fit the ~2-8 concurrent requests
    # a small GPU serves at agent context lengths.
    balance_abs: int = 4
    balance_rel: float = 1.5
    # Characters of prompt text the tree keeps per worker: about 4 per KV-cache token
    # (Qwen2.5-Coder-7B on a 12 GB GPU holds ~33k tokens). Older prefixes are evicted.
    max_chars: int = 4 * 33_000
    eviction_interval_s: float = 5.0


class CacheAware:
    name = "cache_aware"

    def __init__(self, config: CacheAwareConfig | None = None, tree: RadixTree | None = None):
        self.config = config or CacheAwareConfig()
        self.tree = tree or RadixTree()
        self._last_evict = time.monotonic()

    def choose(self, req: RouteRequest, candidates: Sequence[Worker]) -> Decision:
        c = self.config
        loads = [w.inflight for w in candidates]
        hi, lo = max(loads), min(loads)
        by_name = {w.name: w for w in candidates}
        matched, holder = self.tree.match(req.text, allowed=by_name)
        if hi - lo > c.balance_abs and hi > c.balance_rel * lo:
            decision = Decision(_least_loaded(candidates), "imbalanced")
        elif holder is not None and matched > c.cache_threshold * len(req.text):
            decision = Decision(by_name[holder], "prefix")
        else:
            # Nobody holds enough of it: the worker with the most free cache, i.e. the
            # smallest share of the tree, so cold prompts spread over the pool.
            sizes = self.tree.sizes
            worker = min(candidates, key=lambda w: (sizes.get(w.name, 0), w.inflight, w.served))
            decision = Decision(worker, "cold")
        if decision.worker.name == holder:
            decision.match_chars = matched
        else:
            decision.match_chars, _ = self.tree.match(req.text, allowed={decision.worker.name})
        self.tree.insert(req.text, decision.worker.name)
        return decision

    def forget(self, worker: Worker) -> None:
        self.tree.remove_tenant(worker.name)

    def maintain(self) -> None:
        now = time.monotonic()
        if now - self._last_evict < self.config.eviction_interval_s:
            return
        self._last_evict = now
        for tenant in list(self.tree.sizes):
            self.tree.evict(tenant, self.config.max_chars)


POLICIES = {
    "round_robin": RoundRobin,
    "least_load": LeastLoad,
    "session": SessionAffinity,
    "cache_aware": CacheAware,
}
