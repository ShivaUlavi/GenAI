"""
Time, Token, and Energy Telemetry for DataScienceAgentV2.

Strict measurement separation (DEIS-grade reporting):
  1. Measured local CPU/RAM energy via CodeCarbon (Windows EMI/RAPL + RAM model).
  2. Hardware-sensor check for NVIDIA GPU power; when unsupported (e.g., GTX 1050 Ti Mobile),
     explicitly flags `gpu_power_sensor_supported=False` and logs NVML GPU utilization %
     alongside a transparently labeled TDP-scaled estimate.
  3. Model-based cloud API energy bounds (EcoLogits-style low/mid/high Wh) accounting for
     both visible output tokens and hidden reasoning tokens.
  4. Per-stage wall-clock latency (excluding CodeCarbon init/teardown overhead) and
     local vs. cloud token accounting.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from codecarbon import OfflineEmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    OfflineEmissionsTracker = None  # type: ignore
    HAS_CODECARBON = False

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    pynvml = None  # type: ignore
    HAS_PYNVML = False


CLOUD_WH_PER_1K_OUTPUT_TOKENS: Dict[str, Tuple[float, float, float]] = {
    "flash": (0.15, 0.35, 0.75),
    "mini": (0.15, 0.35, 0.75),
    "pro": (0.60, 1.40, 3.00),
    "default": (0.30, 0.80, 1.80),
}

_ACTIVE_TELEMETRY: Optional["RunTelemetry"] = None


def set_active_telemetry(telemetry: Optional["RunTelemetry"]) -> None:
    global _ACTIVE_TELEMETRY
    _ACTIVE_TELEMETRY = telemetry


def get_active_telemetry() -> Optional["RunTelemetry"]:
    return _ACTIVE_TELEMETRY


@contextmanager
def active_telemetry(telemetry: "RunTelemetry"):
    prev = _ACTIVE_TELEMETRY
    set_active_telemetry(telemetry)
    try:
        yield telemetry
    finally:
        set_active_telemetry(prev)


def extract_token_usage(ai_message: Any) -> Dict[str, int]:
    """Extracts input, visible output, hidden reasoning, and total tokens across Ollama & cloud proxies."""
    usage = getattr(ai_message, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    tot_tok = int(usage.get("total_tokens", 0) or (in_tok + out_tok))
    explicit_reasoning = int((usage.get("output_token_details") or {}).get("reasoning", 0) or 0)

    meta = getattr(ai_message, "response_metadata", None) or {}
    tok_usage = meta.get("token_usage") or {}
    if tok_usage:
        if tot_tok == 0:
            in_tok = int(tok_usage.get("prompt_tokens", 0) or 0)
            out_tok = int(tok_usage.get("completion_tokens", 0) or 0)
            tot_tok = int(tok_usage.get("total_tokens", 0) or (in_tok + out_tok))
        if explicit_reasoning == 0:
            explicit_reasoning = int(
                (tok_usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            )
    elif tot_tok == 0 and ("prompt_eval_count" in meta or "eval_count" in meta):
        in_tok = int(meta.get("prompt_eval_count", 0) or 0)
        out_tok = int(meta.get("eval_count", 0) or 0)
        tot_tok = in_tok + out_tok

    inferred_reasoning = max(0, tot_tok - in_tok - out_tok)
    reasoning_tok = max(explicit_reasoning, inferred_reasoning)
    effective_out = out_tok + reasoning_tok

    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning_tok,
        "effective_output_tokens": effective_out,
        "total_tokens": tot_tok,
    }


def estimate_cloud_energy_wh(model_name: str, generated_tokens: int) -> Dict[str, float]:
    """Returns transparent low/mid/high Wh estimates for a cloud API call."""
    if generated_tokens <= 0:
        return {"low_wh": 0.0, "mid_wh": 0.0, "high_wh": 0.0}

    lower = model_name.lower()
    bounds = CLOUD_WH_PER_1K_OUTPUT_TOKENS["default"]
    for key, val in CLOUD_WH_PER_1K_OUTPUT_TOKENS.items():
        if key != "default" and key in lower:
            bounds = val
            break

    scale = generated_tokens / 1000.0
    return {
        "low_wh": round(bounds[0] * scale, 6),
        "mid_wh": round(bounds[1] * scale, 6),
        "high_wh": round(bounds[2] * scale, 6),
    }


class _NVMLGpuMonitor:
    """Probes NVML power-sensor support and polls GPU utilization % in a daemon thread."""

    def __init__(self, poll_interval_sec: float = 0.5, tdp_watts: float = 75.0, idle_watts: float = 5.0):
        self.poll_interval_sec = poll_interval_sec
        self.tdp_watts = tdp_watts
        self.idle_watts = idle_watts

        self.gpu_available: bool = False
        self.gpu_name: str = "None"
        self.power_sensor_supported: bool = False
        self.util_samples: List[float] = []
        self.mem_util_samples: List[float] = []

        self._handle: Any = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not HAS_PYNVML:
            return
        try:
            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount() < 1:
                pynvml.nvmlShutdown()
                return

            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            self.gpu_available = True

            try:
                pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self.power_sensor_supported = True
            except Exception:
                self.power_sensor_supported = False

            self._sample_once()
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        except Exception:
            self.gpu_available = False

    def _sample_once(self) -> None:
        if not self._handle:
            return
        try:
            rates = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            self.util_samples.append(float(rates.gpu))
            self.mem_util_samples.append(float(rates.memory))
        except Exception:
            pass

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            self._sample_once()

    def stop(self, workload_seconds: float) -> Dict[str, Any]:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=2.0)
            self._thread = None

        if self.gpu_available:
            self._sample_once()
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

        if not self.gpu_available:
            return {
                "gpu_detected": False,
                "gpu_power_sensor_supported": False,
            }

        avg_util = sum(self.util_samples) / len(self.util_samples) if self.util_samples else 0.0
        peak_util = max(self.util_samples) if self.util_samples else 0.0
        avg_mem = sum(self.mem_util_samples) / len(self.mem_util_samples) if self.mem_util_samples else 0.0

        result: Dict[str, Any] = {
            "gpu_detected": True,
            "gpu_name": self.gpu_name,
            "gpu_power_sensor_supported": self.power_sensor_supported,
            "gpu_avg_util_pct": round(avg_util, 2),
            "gpu_peak_util_pct": round(peak_util, 2),
            "gpu_avg_mem_util_pct": round(avg_mem, 2),
            "util_samples": len(self.util_samples),
        }

        if not self.power_sensor_supported:
            est_watts = self.idle_watts + (avg_util / 100.0) * (self.tdp_watts - self.idle_watts)
            est_joules = est_watts * max(workload_seconds, 0.0)
            result.update(
                {
                    "gpu_estimated_avg_watts_tdp_model": round(est_watts, 2),
                    "gpu_estimated_joules_tdp_model": round(est_joules, 2),
                    "gpu_estimated_wh_tdp_model": round(est_joules / 3600.0, 5),
                    "gpu_tdp_model_note": (
                        f"Estimated (NVML wattage unsupported on {self.gpu_name}): "
                        f"idle={self.idle_watts}W + util% * ({self.tdp_watts}W - {self.idle_watts}W)"
                    ),
                }
            )
        return result


@dataclass
class RunTelemetry:
    country_iso_code: str = "IND"
    measure_power_secs: int = 1
    gpu_tdp_watts: float = 75.0
    gpu_idle_watts: float = 5.0

    _workload_start_ts: float = 0.0
    _tracker_overhead_sec: float = 0.0
    total_wall_seconds: float = 0.0
    stage_seconds: Dict[str, float] = field(default_factory=dict)
    llm_calls: List[Dict[str, Any]] = field(default_factory=list)
    local_energy: Dict[str, Any] = field(default_factory=dict)
    gpu_telemetry: Dict[str, Any] = field(default_factory=dict)

    _tracker: Any = None
    _gpu_monitor: Optional[_NVMLGpuMonitor] = None

    def start(self) -> None:
        t_init = time.perf_counter()

        if HAS_CODECARBON:
            kwargs: Dict[str, Any] = {
                "project_name": "DataScienceAgentV2",
                "country_iso_code": self.country_iso_code,
                "measure_power_secs": self.measure_power_secs,
                "output_methods": [],
                "log_level": "error",
                "allow_multiple_runs": True,
            }
            try:
                self._tracker = OfflineEmissionsTracker(**kwargs)
            except TypeError:
                kwargs.pop("output_methods", None)
                kwargs["save_to_file"] = False
                self._tracker = OfflineEmissionsTracker(**kwargs)
            self._tracker.start()

        self._gpu_monitor = _NVMLGpuMonitor(
            tdp_watts=self.gpu_tdp_watts,
            idle_watts=self.gpu_idle_watts,
        )
        self._gpu_monitor.start()

        self._tracker_overhead_sec = time.perf_counter() - t_init
        self._workload_start_ts = time.perf_counter()

    def stop(self) -> Dict[str, Any]:
        self.total_wall_seconds = round(time.perf_counter() - self._workload_start_ts, 3)

        t_stop = time.perf_counter()
        if self._gpu_monitor is not None:
            self.gpu_telemetry = self._gpu_monitor.stop(self.total_wall_seconds)
            self._gpu_monitor = None

        if self._tracker is not None:
            emissions_kg = self._tracker.stop()
            data = getattr(self._tracker, "final_emissions_data", None)
            if data is not None:
                total_kwh = float(getattr(data, "energy_consumed", 0.0) or 0.0)
                cpu_kwh = float(getattr(data, "cpu_energy", 0.0) or 0.0)
                gpu_kwh = float(getattr(data, "gpu_energy", 0.0) or 0.0)
                ram_kwh = float(getattr(data, "ram_energy", 0.0) or 0.0)
                sensor_ok = bool(self.gpu_telemetry.get("gpu_power_sensor_supported", False))

                self.local_energy = {
                    "tracker": "codecarbon_offline",
                    "cpu_ram_measured_wh": round((cpu_kwh + ram_kwh) * 1000.0, 5),
                    "cpu_joules_emi": round(cpu_kwh * 3_600_000.0, 2),
                    "ram_joules_model": round(ram_kwh * 3_600_000.0, 2),
                    "gpu_joules_nvml": round(gpu_kwh * 3_600_000.0, 2) if sensor_ok else None,
                    "codecarbon_reported_total_joules": round(total_kwh * 3_600_000.0, 2),
                    "cpu_avg_watts": round(float(getattr(data, "cpu_power", 0.0) or 0.0), 2),
                    "gpu_avg_watts_nvml": (
                        round(float(getattr(data, "gpu_power", 0.0) or 0.0), 2)
                        if sensor_ok
                        else None
                    ),
                    "emissions_g_co2eq_cpu_ram": round(float(emissions_kg or 0.0) * 1000.0, 5),
                }
            self._tracker = None
        else:
            self.local_energy = {"tracker": "unavailable (install codecarbon)"}

        self._tracker_overhead_sec = round(
            self._tracker_overhead_sec + (time.perf_counter() - t_stop), 3
        )
        return self.summary()

    @contextmanager
    def track_stage(self, stage_name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.stage_seconds[stage_name] = round(
                self.stage_seconds.get(stage_name, 0.0) + elapsed, 3
            )

    def record_llm_call(
        self,
        role: str,
        provider: str,
        model_name: str,
        ai_message: Any,
        latency_sec: float,
    ) -> Dict[str, Any]:
        tokens = extract_token_usage(ai_message)
        if provider == "cloud":
            cloud_est = estimate_cloud_energy_wh(model_name, tokens["effective_output_tokens"])
            cloud_est_visible = estimate_cloud_energy_wh(model_name, tokens["output_tokens"])
        else:
            cloud_est = {"low_wh": 0.0, "mid_wh": 0.0, "high_wh": 0.0}
            cloud_est_visible = {"low_wh": 0.0, "mid_wh": 0.0, "high_wh": 0.0}

        entry = {
            "role": role,
            "provider": provider,
            "model": model_name,
            "latency_sec": round(latency_sec, 3),
            **tokens,
            "cloud_est_wh": cloud_est,
            "cloud_est_visible_only_wh": cloud_est_visible,
        }
        self.llm_calls.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        local_in = sum(c["input_tokens"] for c in self.llm_calls if c["provider"] == "local")
        local_out = sum(c["output_tokens"] for c in self.llm_calls if c["provider"] == "local")
        cloud_in = sum(c["input_tokens"] for c in self.llm_calls if c["provider"] == "cloud")
        cloud_out = sum(c["output_tokens"] for c in self.llm_calls if c["provider"] == "cloud")
        cloud_reasoning = sum(c.get("reasoning_tokens", 0) for c in self.llm_calls if c["provider"] == "cloud")
        cloud_eff_out = cloud_out + cloud_reasoning

        cloud_wh_mid = round(sum(c["cloud_est_wh"]["mid_wh"] for c in self.llm_calls), 6)
        cloud_wh_low = round(sum(c["cloud_est_wh"]["low_wh"] for c in self.llm_calls), 6)
        cloud_wh_high = round(sum(c["cloud_est_wh"]["high_wh"] for c in self.llm_calls), 6)
        cloud_vis_mid = round(
            sum(c.get("cloud_est_visible_only_wh", c["cloud_est_wh"])["mid_wh"] for c in self.llm_calls), 6
        )

        return {
            "workload_wall_seconds": self.total_wall_seconds,
            "tracker_overhead_seconds": self._tracker_overhead_sec,
            "stage_seconds": dict(self.stage_seconds),
            "tokens": {
                "local_input": local_in,
                "local_output": local_out,
                "local_total": local_in + local_out,
                "cloud_input": cloud_in,
                "cloud_output": cloud_out,
                "cloud_reasoning": cloud_reasoning,
                "cloud_effective_output": cloud_eff_out,
                "cloud_total": cloud_in + cloud_out,
                "grand_total": local_in + local_out + cloud_in + cloud_out,
                "grand_total_including_reasoning": local_in + local_out + cloud_in + cloud_eff_out,
            },
            "local_hardware_energy": self.local_energy,
            "gpu_telemetry": self.gpu_telemetry,
            "cloud_api_estimated_energy": {
                "low_wh": cloud_wh_low,
                "mid_wh": cloud_wh_mid,
                "high_wh": cloud_wh_high,
                "mid_joules": round(cloud_wh_mid * 3600.0, 2),
                "visible_only_mid_joules": round(cloud_vis_mid * 3600.0, 2),
            },
            "llm_call_count": len(self.llm_calls),
            "llm_calls": list(self.llm_calls),
        }


if __name__ == "__main__":
    tel = RunTelemetry()
    tel.start()
    with tel.track_stage("cpu_warmup"):
        _ = sum(i * i for i in range(4_000_000))
    report = tel.stop()
    print("=== Telemetry Self-Test Report ===")
    for k, v in report.items():
        if k != "llm_calls":
            print(f"  {k}: {v}")