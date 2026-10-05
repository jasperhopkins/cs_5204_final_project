"""Read-only NVML sampling. Optional: install with ``uv sync --extra gpu``."""

from __future__ import annotations

try:
    import pynvml
except ImportError:  # pragma: no cover - exercised only without the gpu extra
    pynvml = None


class GpuSampler:
    def __init__(self, index: int = 0) -> None:
        if pynvml is None:
            raise RuntimeError("nvidia-ml-py not installed; run `uv sync --extra gpu`")
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    @classmethod
    def try_create(cls, index: int = 0) -> GpuSampler | None:
        try:
            return cls(index)
        except Exception:
            return None

    def device_util(self) -> float:
        return float(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)

    def memory_used_bytes(self) -> int:
        return int(pynvml.nvmlDeviceGetMemoryInfo(self._handle).used)

    def compute_pids(self) -> list[int]:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        return [p.pid for p in procs]

    def close(self) -> None:
        pynvml.nvmlShutdown()
