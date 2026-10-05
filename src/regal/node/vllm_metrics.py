"""Scrape vLLM's Prometheus ``/metrics`` for inference-side load and KV-cache state."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from regal.events import Stamp

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")

# Metric names differ across vLLM versions; the first name present wins.
_ALIASES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "prefix_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
    "prefix_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
    "prompt_tokens": ("vllm:prompt_tokens_total",),
    "generation_tokens": ("vllm:generation_tokens_total",),
}


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum each metric over its label sets (e.g. across engines or model names)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if m is None:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + value
    return out


@dataclass(slots=True)
class VllmSnapshot:
    stamp: Stamp
    running: float | None = None
    waiting: float | None = None
    kv_cache_usage: float | None = None  # fraction of KV-cache blocks in use, 0..1
    prefix_queries: float | None = None  # cumulative tokens queried against the prefix cache
    prefix_hits: float | None = None  # cumulative tokens served from the prefix cache
    prompt_tokens: float | None = None
    generation_tokens: float | None = None


def snapshot_from(metrics: dict[str, float]) -> VllmSnapshot:
    snap = VllmSnapshot(stamp=Stamp.now())
    for field, names in _ALIASES.items():
        for name in names:
            if name in metrics:
                setattr(snap, field, metrics[name])
                break
    return snap


def scrape(base_url: str, client: httpx.Client | None = None) -> VllmSnapshot:
    own = client is None
    client = client or httpx.Client(timeout=2.0)
    try:
        resp = client.get(base_url.rstrip("/") + "/metrics")
        resp.raise_for_status()
        return snapshot_from(parse_prometheus(resp.text))
    finally:
        if own:
            client.close()
