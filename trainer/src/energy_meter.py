"""GPU power, energy (Joules), latency, and VRAM telemetry for RTX 3050 benchmarks."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

try:
    import pynvml
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False


@dataclass
class EnergyReport:
    elapsed_s: float
    mean_power_w: float
    peak_power_w: float
    energy_j: float
    peak_vram_mb: float
    n_samples: int
    backend: str


class GPUEnergyMeter:
    """Samples GPU instantaneous power via NVML during a workload to integrate Joules."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.02):
        self.device_index = device_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list[tuple[float, float]] = []
        self._t0 = 0.0
        self._t1 = 0.0
        self._handle = None
        self._backend = "none"

    def _init_nvml(self) -> bool:
        if not _HAS_NVML:
            return False
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            # Test power query
            _ = pynvml.nvmlDeviceGetPowerUsage(self._handle)
            self._backend = "nvml"
            return True
        except Exception:
            self._handle = None
            return False

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self._samples.append((time.perf_counter(), mw / 1000.0))
            except Exception:
                pass
            time.sleep(self.interval_s)

    def __enter__(self) -> "GPUEnergyMeter":
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
            torch.cuda.reset_peak_memory_stats(self.device_index)
        self._samples.clear()
        self._stop.clear()
        ok = self._init_nvml()
        self._t0 = time.perf_counter()
        if ok:
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self._samples.append((self._t0, mw / 1000.0))
            except Exception:
                pass
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
        self._t1 = time.perf_counter()
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self._samples.append((self._t1, mw / 1000.0))
            except Exception:
                pass
        if self._backend == "nvml":
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def report(self) -> EnergyReport:
        import torch
        elapsed = max(self._t1 - self._t0, 1e-9)
        peak_vram = (
            torch.cuda.max_memory_allocated(self.device_index) / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        if len(self._samples) >= 2:
            # Trapezoidal integration of power over time -> Joules
            energy_j = 0.0
            for (t0, p0), (t1, p1) in zip(self._samples[:-1], self._samples[1:]):
                energy_j += 0.5 * (p0 + p1) * max(t1 - t0, 0.0)
            powers = [p for _, p in self._samples]
            mean_w = energy_j / elapsed
            peak_w = max(powers)
        elif len(self._samples) == 1:
            mean_w = self._samples[0][1]
            peak_w = mean_w
            energy_j = mean_w * elapsed
        else:
            mean_w = 0.0
            peak_w = 0.0
            energy_j = 0.0
        return EnergyReport(
            elapsed_s=elapsed,
            mean_power_w=mean_w,
            peak_power_w=peak_w,
            energy_j=energy_j,
            peak_vram_mb=peak_vram,
            n_samples=len(self._samples),
            backend=self._backend,
        )
