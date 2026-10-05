"""Destinations for finished StepEvents."""

from __future__ import annotations

import json
import threading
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
