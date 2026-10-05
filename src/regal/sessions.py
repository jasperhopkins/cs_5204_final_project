"""Per-session step numbering, shared by the LLM proxy and the tool proxy."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from regal.events import Stamp

SESSION_HEADERS = ("x-regal-session", "x-session-id")
DEFAULT_SESSION = "anon"


@dataclass(slots=True)
class _SessionState:
    next_step: int = 0
    last_return: Stamp | None = None


class SessionTracker:
    def __init__(self) -> None:
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()

    def begin_step(self, session_id: str) -> tuple[int, Stamp | None]:
        """Allocate the next step index and return the previous step's RETURN stamp."""
        with self._lock:
            state = self._sessions.setdefault(session_id, _SessionState())
            idx = state.next_step
            state.next_step += 1
            return idx, state.last_return

    def end_step(self, session_id: str, returned: Stamp) -> None:
        with self._lock:
            state = self._sessions.setdefault(session_id, _SessionState())
            if state.last_return is None or returned.mono_ns > state.last_return.mono_ns:
                state.last_return = returned


def session_id_from(headers) -> str:
    for name in SESSION_HEADERS:
        value = headers.get(name)
        if value:
            return value
    return DEFAULT_SESSION
