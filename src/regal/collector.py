"""Event-bus collector: merges StepEvents from every proxy on a node and runs the
session-level predictor (approach E).

    regal-collector --socket traces/regal.sock --out traces/merged.jsonl

Proxies publish with ``--bus traces/regal.sock`` (:class:`regal.sinks.SocketSink`).
The bus is newline-delimited JSON over a Unix stream socket:

* a StepEvent dict is ingested; one record per event is appended to ``--out``:
  ``{"event": ..., "collected": Stamp, "next": Next | null, "next_tool": Next | null}``
  where ``Next = {token, hops, regime, confidence, est_duration_ms}`` is the prediction
  for the session's next step and its next tool step, made when the event arrived;
* ``{"op": "predict", "session_id": S}`` is answered on the same connection with the
  session's latest ``{"next": ..., "next_tool": ...}`` (the pull API for the scheduler).

Each proxy only sees its own calls; the collector is the one place where a session's
LLM and tool steps meet, so the sequence model lives here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from dataclasses import asdict
from pathlib import Path
from typing import Any

from regal.analysis.timeline import regime_of
from regal.classify.profile import Profiles, context_key
from regal.classify.sequence import NextStepModel
from regal.events import Regime, Stamp, StepEvent


def step_token(ev: StepEvent) -> str:
    return ev.profile_key or f"{ev.kind}:{ev.name}"


def is_tool_token(token: str) -> bool:
    return not token.startswith("llm:")


class Collector:
    def __init__(self, out_path: str | Path | None = None, order: int = 4) -> None:
        self.out_path = Path(out_path) if out_path else None
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = NextStepModel(order=order)
        self.profiles = Profiles(min_n=1)  # token -> majority regime and duration
        self.history: dict[str, list[str]] = {}
        self.latest: dict[str, dict[str, Any]] = {}
        self.n_events = 0

    def ingest(self, ev: StepEvent) -> dict[str, Any]:
        collected = Stamp.now()
        token = step_token(ev)
        hist = self.history.setdefault(ev.session_id, [])
        self.model.update(hist, token)
        cpu = ev.observed.cpu_ratio if ev.observed else None
        regime, dur = regime_of(ev), ev.duration_ms() or 0.0
        self.profiles.update(token, ev.name, regime, dur, cpu)
        ctx = context_key(token, hist[-1] if hist else None)
        self.profiles.update(ctx, None, regime, dur, cpu)
        hist.append(token)
        pred = {
            "next": self._predict(hist, lambda _: True),
            "next_tool": self._predict(hist, is_tool_token),
        }
        self.latest[ev.session_id] = pred
        record = {"event": ev.to_dict(), "collected": asdict(collected), **pred}
        if self.out_path is not None:
            with self.out_path.open("a") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.n_events += 1
        return record

    def _predict(self, hist: list[str], match) -> dict[str, Any] | None:
        found = self.model.predict_next_matching(hist, match)
        if found is None:
            return None
        token, prob, hops = found
        prof = self.profiles.predict(token)
        regime = prof.regime if prof is not None else Regime.UNKNOWN
        if hops == 1 and prof is not None:
            # Duration of the very next step given the step that just finished.
            ctx = self.profiles.predict(context_key(token, hist[-1]))
            if ctx is not None:
                prof = ctx if ctx.regime != Regime.UNKNOWN else prof
        return {
            "token": token,
            "hops": hops,
            "regime": str(regime),
            "confidence": round(prob * (prof.confidence if prof else 0.0), 4),
            "est_duration_ms": None if prof is None else round(prof.est_duration_ms, 1),
        }

    def handle_line(self, line: bytes) -> dict[str, Any] | None:
        """Ingest one bus message; returns a reply for queries, else None."""
        try:
            msg = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(msg, dict):
            return None
        if msg.get("op") == "predict":
            return self.latest.get(msg.get("session_id"), {"next": None, "next_tool": None})
        try:
            self.ingest(StepEvent.from_dict(msg))
        except (TypeError, ValueError, KeyError):
            pass
        return None

    async def serve(self, socket_path: str | Path, stop: asyncio.Event) -> None:
        path = Path(socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()  # stale socket from a previous run

        async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                while line := await reader.readline():
                    reply = self.handle_line(line)
                    if reply is not None:
                        writer.write(json.dumps(reply).encode() + b"\n")
                        await writer.drain()
            except (ConnectionError, asyncio.LimitOverrunError, ValueError):
                pass
            finally:
                writer.close()

        server = await asyncio.start_unix_server(client, path=str(path), limit=64 * 1024 * 1024)
        os.chmod(path, 0o600)
        async with server:
            await stop.wait()
        path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", default="traces/regal.sock")
    ap.add_argument("--out", default="traces/merged.jsonl")
    ap.add_argument(
        "--order",
        type=int,
        default=4,
        help="n-gram context in steps (approach E); 4 = two tool steps",
    )
    args = ap.parse_args()
    collector = Collector(args.out, order=args.order)

    async def amain() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await collector.serve(args.socket, stop)

    asyncio.run(amain())


if __name__ == "__main__":
    main()
