"""Tests for where TensorRTAdapter.run_benchmark's power comes from.

The INA3221 sampler (protocol/calbredge_protocol/ina3221_sampler.py) is replaced by a fake that
returns a chosen reading, and TensorRT and pycuda by the mocks in test_tensorrt_adapter.py. Each
branch is checked for its recorded fields (power_source, the telemetry boundary, null never 0)
and its one stderr line: the INA3221's window; a window with no valid power sample; a sampler
that fails at stop; no INA3221 on a Jetson, which falls back to the post-loop snapshot; and no
INA3221 off a Jetson, which records no telemetry and prints nothing.
"""

import pytest
from calbredge_protocol import tensorrt_adapter
from calbredge_protocol.ina3221_sampler import WindowReading
from calbredge_protocol.models import BenchmarkProtocol, HardwareMetrics
from calbredge_protocol.tensorrt_adapter import TensorRTAdapter

from tests.open.test_tensorrt_adapter import (
    _make_builder_mock,
    _make_cuda_mock,
    _make_engine_mock,
    _make_trt_mock,
    _patch_modules,
    _write_onnx,
)

pytestmark = pytest.mark.unit

_PROTOCOL = BenchmarkProtocol(
    protocol_version="1.0",
    warmup_iterations=1,
    measurement_iterations=3,
    input_shape=[1, 3, 640, 640],
)
_NO_RAIL = "no INA3221 hwmon device under /sys/bus/i2c/drivers/ina3221"
_SNAPSHOT = HardwareMetrics(
    watts_average=9.0,
    watts_peak=9.5,
    power_source="tegrastats",
    power_domain="module_rail",
)


class _FakeSampler:
    """Stands in for Ina3221WindowSampler: ``started`` says whether a child came up."""

    def __init__(self, started: bool, reading: WindowReading | None, reason: str | None = None):
        self.started = started
        self.reading = reading
        self.reason = reason
        self.calls: list[str] = []

    def __call__(self, rail: str) -> "_FakeSampler":
        self.calls.append(f"init {rail}")
        return self

    @property
    def available(self) -> bool:
        return self.started

    def start(self) -> "_FakeSampler":
        self.calls.append("start")
        return self

    def mark_start(self) -> None:
        self.calls.append("mark_start")

    def mark_end(self) -> None:
        self.calls.append("mark_end")

    def stop(self) -> WindowReading | None:
        self.calls.append("stop")
        return self.reading


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """A loaded TensorRTAdapter on mocks, with the power mode fixed at "MAXN"."""
    trt = _make_trt_mock()
    cuda = _make_cuda_mock()
    engine, _ = _make_engine_mock(trt)
    _make_builder_mock(trt, engine)
    monkeypatch.setattr(tensorrt_adapter, "_get_nvpmodel_mode", lambda: "MAXN")
    with _patch_modules(trt, cuda):
        loaded = TensorRTAdapter()
        loaded.load_model(_write_onnx(tmp_path / "model.onnx"))
        yield loaded


def _run(adapter, monkeypatch, sampler: _FakeSampler, *, jetson: bool) -> list[str]:
    """Run the benchmark; return the calls to collect_hardware_metrics."""
    collected: list[str] = []

    def collect():
        collected.append("collect")
        adapter._last_telemetry_boundary = "post_loop_snapshot" if jetson else None
        return _SNAPSHOT if jetson else None

    monkeypatch.setattr(tensorrt_adapter, "Ina3221WindowSampler", sampler)
    monkeypatch.setattr(adapter, "_is_jetson", lambda: jetson)
    monkeypatch.setattr(adapter, "collect_hardware_metrics", collect)
    adapter.run_benchmark({}, _PROTOCOL)
    return collected


def _assert_power_null(metrics: HardwareMetrics) -> None:
    assert metrics.watts_average is None
    assert metrics.watts_peak is None
    assert metrics.energy_joules_window is None
    assert metrics.joules_per_inference is None


def test_the_ina3221_window_is_recorded(adapter, monkeypatch, capsys):
    reading = WindowReading(
        watts_average=7.0,
        watts_peak=8.0,
        energy_joules_window=2.1,
        sample_count=50,
        temperature_start_celsius=40.0,
        temperature_end_celsius=41.0,
        temperature_peak_celsius=86.0,
    )
    sampler = _FakeSampler(started=True, reading=reading)

    collected = _run(adapter, monkeypatch, sampler, jetson=True)

    metrics = adapter._last_hardware_metrics
    assert sampler.calls == ["init VDD_IN", "start", "mark_start", "mark_end", "stop"]
    assert collected == []
    assert metrics.power_source == "ina3221_sysfs"
    assert metrics.power_domain == "module_rail"
    assert adapter._last_telemetry_boundary == "windowed_bracket"
    assert metrics.watts_average == 7.0
    assert metrics.watts_peak == 8.0
    assert metrics.energy_joules_window == 2.1
    assert metrics.temperature_start_celsius == 40.0
    assert metrics.temperature_end_celsius == 41.0
    assert metrics.temperature_peak_celsius == 86.0
    assert metrics.thermal_throttle_detected is True
    assert metrics.power_mode == "MAXN"
    # watts_average x p50: the mocked loop's latencies are tiny but never 0
    assert metrics.joules_per_inference is not None
    assert metrics.joules_per_inference > 0
    assert capsys.readouterr().err == ""


def test_a_window_with_no_valid_sample_records_null_power(adapter, monkeypatch, capsys):
    reading = WindowReading(
        watts_average=None,
        watts_peak=None,
        energy_joules_window=None,
        sample_count=0,
        temperature_start_celsius=40.0,
        temperature_end_celsius=41.0,
        temperature_peak_celsius=41.0,
    )
    sampler = _FakeSampler(started=True, reading=reading)

    collected = _run(adapter, monkeypatch, sampler, jetson=True)

    metrics = adapter._last_hardware_metrics
    assert collected == []  # never the snapshot in its place
    _assert_power_null(metrics)
    assert metrics.power_source == "ina3221_sysfs"
    assert adapter._last_telemetry_boundary == "windowed_bracket"
    assert metrics.temperature_peak_celsius == 41.0
    assert metrics.thermal_throttle_detected is False
    assert capsys.readouterr().err == (
        "power: no valid INA3221 sample in the window "
        "(every reading in the window was invalid); power recorded as null\n"
    )


def test_a_sampler_that_fails_at_stop_records_null_power(adapter, monkeypatch, capsys):
    reason = "the sampler process exited with status 1"
    sampler = _FakeSampler(started=True, reading=None, reason=reason)

    collected = _run(adapter, monkeypatch, sampler, jetson=True)

    metrics = adapter._last_hardware_metrics
    assert collected == []
    _assert_power_null(metrics)
    assert metrics.temperature_start_celsius is None
    assert metrics.temperature_end_celsius is None
    assert metrics.temperature_peak_celsius is None
    assert metrics.thermal_throttle_detected is None
    assert metrics.power_source == "ina3221_sysfs"
    assert metrics.power_mode == "MAXN"
    assert adapter._last_telemetry_boundary == "windowed_bracket"
    assert capsys.readouterr().err == (
        f"power: no valid INA3221 sample in the window ({reason}); power recorded as null\n"
    )


def test_no_ina3221_on_a_jetson_falls_back_to_the_snapshot(adapter, monkeypatch, capsys):
    sampler = _FakeSampler(started=False, reading=None, reason=_NO_RAIL)

    collected = _run(adapter, monkeypatch, sampler, jetson=True)

    metrics = adapter._last_hardware_metrics
    assert collected == ["collect"]
    assert metrics.power_source == "tegrastats"
    assert adapter._last_telemetry_boundary == "post_loop_snapshot"
    assert metrics.watts_average == 9.0
    assert metrics.energy_joules_window is None
    assert capsys.readouterr().err == (
        f"power: INA3221 not readable ({_NO_RAIL}); using the post-loop snapshot (provisional)\n"
    )


def test_no_ina3221_off_a_jetson_records_nothing_and_prints_nothing(adapter, monkeypatch, capsys):
    sampler = _FakeSampler(started=False, reading=None, reason=_NO_RAIL)

    collected = _run(adapter, monkeypatch, sampler, jetson=False)

    assert collected == ["collect"]
    assert adapter._last_hardware_metrics is None
    assert adapter._last_telemetry_boundary is None
    assert capsys.readouterr().err == ""
