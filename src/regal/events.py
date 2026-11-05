"""StepEvent schema shared by the shims, the node agent, and the scheduler.

Every timestamp is a :class:`Stamp` holding two clocks:

* ``mono_ns`` -- ``CLOCK_MONOTONIC``. Use it for durations and for joining with
  node-agent samples and eBPF events on the same node (``bpf_ktime_get_ns`` uses
  the same clock).
* ``wall_ns`` -- ``CLOCK_REALTIME``. Use it only for cross-node correlation
  (nodes are expected to be chrony-synced).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal


class Regime(StrEnum):
    GPU_INFER = "GPU_INFER"
    CPU_TOOL = "CPU_TOOL"
    IO_TOOL = "IO_TOOL"
    UNKNOWN = "UNKNOWN"


class IoClass(StrEnum):
    """How much shared I/O bandwidth a tool step uses, orthogonal to its regime.

    A ``CPU_TOOL`` or ``IO_TOOL`` step is ``LIGHT`` when it moves little data (``ls``,
    ``cat`` of a source file, ``sleep``): it contends for nothing a neighbor needs.
    ``DISK`` and ``NET`` steps move bulk data (``pip install``, ``git clone``, a dataset
    copy) and slow down other bulk steps placed on the same disk or link. Bulk copies
    on fast SSDs often run CPU-bound, so this can't be read off the regime.
    """

    LIGHT = "light"
    DISK = "disk"
    NET = "net"


StepKind = Literal["llm", "tool"]
LlmTarget = Literal["local", "remote"]


class Phase(StrEnum):
    """Named points in a step's lifetime, as seen by a shim."""

    RECV = "recv"  # request arrived at the shim from the agent
    FORWARD = "forward"  # shim forwarded to upstream (vLLM) or dispatched the tool
    FIRST_BYTE = "first_byte"  # first response bytes from upstream (~TTFT when streaming)
    LAST_BYTE = "last_byte"  # upstream response complete
    PROC_START = "proc_start"  # tool process started (node agent)
    PROC_EXIT = "proc_exit"  # tool process exited (node agent)
    RETURN = "return"  # response fully handed back to the agent


@dataclass(frozen=True, slots=True)
class Stamp:
    mono_ns: int
    wall_ns: int

    @classmethod
    def now(cls) -> Stamp:
        return cls(time.monotonic_ns(), time.time_ns())


@dataclass(slots=True)
class Prediction:
    regime: Regime
    confidence: float
    est_duration_ms: float | None = None
    # Which approach produced the regime: "A" (call-type rules) or "C" (per-tool profile);
    # None when nothing could be predicted. (Approach E's next-step predictions are in
    # the collector's records, not here.)
    source: str | None = None
    # Expected CPU cores the call uses while it runs (EWMA of observed on-CPU ratio), when
    # the profile has one. The node agent sums it over in-flight calls.
    est_cpu_ratio: float | None = None
    # Expected bandwidth class and disk/network throughput (bytes/s) while the call runs.
    io_class: IoClass | None = None
    est_disk_bps: float | None = None
    est_net_bps: float | None = None


@dataclass(slots=True)
class Observation:
    regime: Regime
    confidence: float
    cpu_ratio: float | None = None
    blocked_frac: float | None = None
    # Bytes to or from block devices, buffered writes included as soon as they are
    # written (they reach the device seconds later, often after the step).
    disk_bytes: int | None = None
    other_io_bytes: int | None = None  # rchar+wchar minus disk: sockets, pipes, page cache
    net_bytes: int | None = None  # rx+tx on the sandbox's own interfaces (not lo)
    # Seconds in which some task of the sandbox stalled on I/O (cgroup io.pressure). High
    # values mean the step waited on a device, its own traffic or a neighbor's.
    io_stall_s: float | None = None
    io_class: IoClass | None = None
    gpu_util: float | None = None
    n_samples: int = 0
    cpu_s: float | None = None  # CPU seconds of the classified work during the step
    # CPU seconds spent by the harness side (MCP server, `podman exec` client) when it is
    # measured separately from the work; None when they are not split.
    harness_cpu_s: float | None = None


@dataclass(slots=True)
class LlmInfo:
    model: str | None = None
    stream: bool = False
    status_code: int | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    requested_tools: list[str] = field(default_factory=list)
    worker: str | None = None  # inference worker that served the call (x-regal-worker)


@dataclass(slots=True)
class ToolInfo:
    server: str | None = None  # MCP server command, as launched
    request_id: str | int | None = None  # JSON-RPC id
    args_bytes: int = 0
    args_keys: list[str] = field(default_factory=list)  # argument shape, for per-tool history
    is_error: bool = False  # JSON-RPC error, or a result with isError
    cancelled: bool = False
    # Peak number of in-flight calls on the same server during this call. Above 1, the
    # server's process-tree samples are shared by those calls, so attribution is ambiguous.
    concurrent: int = 1


@dataclass(slots=True)
class StepEvent:
    session_id: str
    step_idx: int
    node_id: str
    kind: StepKind
    name: str | None = None  # tool name, or the endpoint path for LLM calls
    # History key for approaches C and E, e.g. "bash:pytest" or "llm:<model>".
    profile_key: str | None = None
    llm_target: LlmTarget | None = None
    pids: list[int] = field(default_factory=list)
    stamps: dict[Phase, Stamp] = field(default_factory=dict)
    # RETURN stamp of the session's previous step; the gap up to this step's RECV is
    # agent-side orchestration time (prompt building, parsing, framework overhead).
    prev_return: Stamp | None = None
    predicted: Prediction | None = None
    observed: Observation | None = None
    llm: LlmInfo | None = None
    tool: ToolInfo | None = None

    def mark(self, phase: Phase) -> Stamp:
        stamp = Stamp.now()
        self.stamps[phase] = stamp
        return stamp

    def duration_ms(self, start: Phase = Phase.RECV, end: Phase = Phase.RETURN) -> float | None:
        a, b = self.stamps.get(start), self.stamps.get(end)
        if a is None or b is None:
            return None
        return (b.mono_ns - a.mono_ns) / 1e6

    def gap_ms(self) -> float | None:
        recv = self.stamps.get(Phase.RECV)
        if self.prev_return is None or recv is None:
            return None
        return (recv.mono_ns - self.prev_return.mono_ns) / 1e6

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stamps"] = {str(k): asdict(v) for k, v in self.stamps.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StepEvent:
        d = dict(d)
        d["stamps"] = {Phase(k): Stamp(**v) for k, v in d.get("stamps", {}).items()}
        if d.get("prev_return") is not None:
            d["prev_return"] = Stamp(**d["prev_return"])
        if d.get("predicted") is not None:
            p = d["predicted"]
            d["predicted"] = Prediction(**{**p, "regime": Regime(p["regime"]), **_io(p)})
        if d.get("observed") is not None:
            o = d["observed"]
            d["observed"] = Observation(**{**o, "regime": Regime(o["regime"]), **_io(o)})
        if d.get("llm") is not None:
            d["llm"] = LlmInfo(**d["llm"])
        if d.get("tool") is not None:
            d["tool"] = ToolInfo(**d["tool"])
        return cls(**d)


def _io(d: dict[str, Any]) -> dict[str, IoClass]:
    return {"io_class": IoClass(d["io_class"])} if d.get("io_class") else {}
