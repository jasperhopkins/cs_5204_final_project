"""What the regime classifier (D1) says about the tool calls in a tool node's sandboxes.

Each sandbox's MCP proxy reports its calls over the node-agent socket protocol
(``tool_start`` with approach A/C's prediction at dispatch, ``tool_end`` with approach
B's label after the call; see :mod:`regal.node.agent`). The tool node points its proxies
at its own socket, keeps what the scheduler needs, and relays every message to the
node's real node agent when one is configured, over one upstream connection per proxy
so the agent still drops a crashed proxy's calls.

Kept per session:

* tool steps, seconds and work CPU seconds by observed regime (``CPU_TOOL``,
  ``IO_TOOL``), so the scheduler can learn a workload's demand from D1 labels instead of
  re-deriving it from raw cgroup counters;
* disk and network bytes and bandwidth classes, for data- and bandwidth-aware placement.

Kept per node: the cores the calls in flight right now are *predicted* to use (approach
C's ``est_cpu_ratio``, or the regime default). A burst that has just started has not
shown up in the measured busy cores yet; the prediction has.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from regal.events import Regime
from regal.node.agent import ToolRegistry
from regal.sinks import SocketSink

TOOL_REGIMES = (Regime.CPU_TOOL, Regime.IO_TOOL, Regime.UNKNOWN)


@dataclass(slots=True)
class SessionD1:
    steps: int = 0
    # regime -> [steps, wall seconds, work CPU seconds]
    regimes: dict[str, list[float]] = field(default_factory=dict)
    io: Counter[str] = field(default_factory=Counter)  # bandwidth class -> steps
    disk_bytes: int = 0
    net_bytes: int = 0
    predicted: int = 0  # steps whose regime was predicted at dispatch
    predicted_right: int = 0  # ... and matched the observed one

    def add(self, regime: str, duration_s: float, cpu_s: float | None, msg: dict) -> None:
        self.steps += 1
        r = self.regimes.setdefault(regime, [0, 0.0, 0.0])
        r[0] += 1
        r[1] += duration_s
        r[2] += cpu_s or 0.0
        self.io[msg.get("io_class") or "unknown"] += 1
        self.disk_bytes += msg.get("disk_bytes") or 0
        self.net_bytes += msg.get("net_bytes") or 0

    def summary(self) -> dict[str, Any]:
        tool_s = sum(r[1] for r in self.regimes.values())
        cpu_s = sum(r[2] for r in self.regimes.values())
        return {
            "steps": self.steps,
            "tool_s": round(tool_s, 3),
            "work_cpu_s": round(cpu_s, 3),
            "regimes": {
                k: {"steps": int(n), "s": round(s, 3), "cpu_s": round(c, 3)}
                for k, (n, s, c) in sorted(self.regimes.items())
            },
            "io": dict(self.io),
            "disk_bytes": self.disk_bytes,
            "net_bytes": self.net_bytes,
            "predicted": self.predicted,
            "predicted_right": self.predicted_right,
        }


class D1Tracker:
    def __init__(self, upstream: str | Path | None = None) -> None:
        self.calls = ToolRegistry()
        self.sessions: dict[str, SessionD1] = {}
        self.upstream = upstream
        self._conns = 0

    def handle(self, conn: int, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        session = str(msg.get("session_id"))
        if op == "tool_end":
            key = (conn, session, int(msg.get("step_idx", -1)))
            call = self.calls.calls.get(key)
            if call is not None:
                s = self.sessions.setdefault(session, SessionD1())
                regime = str(msg.get("regime") or Regime.UNKNOWN)
                s.add(regime, time.monotonic() - call.started_s, msg.get("cpu_s"), msg)
                if call.regime != Regime.UNKNOWN and regime != Regime.UNKNOWN:
                    s.predicted += 1
                    s.predicted_right += call.regime == regime
        self.calls.handle(conn, msg)

    def drop(self, conn: int) -> None:
        self.calls.drop(conn)

    def forget(self, session: str) -> SessionD1 | None:
        return self.sessions.pop(session, None)

    def session(self, session: str) -> dict[str, Any] | None:
        s = self.sessions.get(session)
        return None if s is None else s.summary()

    def inflight(self, session: str | None = None) -> dict[str, Any]:
        """Calls in flight (on the node, or of one session) and the cores they are
        predicted to use."""
        calls = [c for c in self.calls.calls.values() if session in (None, c.session_id)]
        return {
            "count": len(calls),
            "expected_cores": round(sum(c.est_cores for c in calls), 3),
            "by_regime": dict(Counter(str(c.regime) for c in calls)),
        }

    async def serve(self, path: Path) -> asyncio.Server:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)

        async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            self._conns += 1
            conn = self._conns
            relay = SocketSink(self.upstream) if self.upstream else None
            try:
                while line := await reader.readline():
                    try:
                        msg = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not isinstance(msg, dict):
                        continue
                    self.handle(conn, msg)
                    if relay is not None:
                        relay.send(msg)
            except (ConnectionError, ValueError):
                pass
            finally:
                self.drop(conn)
                if relay is not None:
                    relay.close()
                with contextlib.suppress(Exception):
                    writer.close()

        server = await asyncio.start_unix_server(client, path=str(path))
        os.chmod(path, 0o600)
        return server
