"""Destinations for finished StepEvents."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

from regal.events import StepEvent


class EventSink(Protocol):
    def emit(self, event: StepEvent) -> None: ...


class MemorySink:
    def __init__(self) -> None:
        self.events: list[StepEvent] = []

    def emit(self, event: StepEvent) -> None:
        self.events.append(event)


class JsonlSink:
    """Appends one JSON object per line; safe to share across threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: StepEvent) -> None:
        line = json.dumps(event.to_dict(), separators=(",", ":"))
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")


class TeeSink:
    def __init__(self, *sinks: EventSink) -> None:
        self.sinks = sinks

    def emit(self, event: StepEvent) -> None:
        for sink in self.sinks:
            sink.emit(event)


class SocketSink:
    """Publishes events as JSON lines to the collector's Unix socket (the event bus).

    Fire and forget: a missing or slow collector never blocks or breaks a proxy.
    Events are dropped while it is unreachable, and a reconnect is tried at most
    once per ``retry_s``. The JSONL sink stays the durable record.
    """

    def __init__(self, path: str | Path, timeout_s: float = 0.2, retry_s: float = 1.0) -> None:
        self.path = str(path)
        self.timeout_s = timeout_s
        self.retry_s = retry_s
        self.dropped = 0
        self._sock: socket.socket | None = None
        self._next_try = 0.0
        self._lock = threading.Lock()

    def _connect(self) -> socket.socket | None:
        now = time.monotonic()
        if now < self._next_try:
            return None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout_s)
            sock.connect(self.path)
            return sock
        except OSError:
            self._next_try = now + self.retry_s
            return None

    def emit(self, event: StepEvent) -> None:
        self.send(event.to_dict())

    def send(self, msg: dict) -> None:
        """Publish any JSON object (the node agent's tool_start/tool_end messages)."""
        data = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        with self._lock:
            if self._sock is None:
                self._sock = self._connect()
            if self._sock is not None:
                try:
                    self._sock.sendall(data)
                    return
                except OSError:
                    self._sock.close()
                    self._sock = None
                    self._next_try = time.monotonic() + self.retry_s
            self.dropped += 1
            if self.dropped == 1:
                print(f"regal: socket {self.path} unreachable; dropping", file=sys.stderr)

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                self._sock.close()
                self._sock = None
