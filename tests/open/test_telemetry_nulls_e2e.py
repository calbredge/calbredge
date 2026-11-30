"""Partial and garbage Jetson telemetry, end to end: null, never 0.

`calbredge run --runtime tensorrt-fp16` through the real CLI, the real TensorRTAdapter, the
real result builder and the real run bundle, on a fake Jetson Orin host with TensorRT and pycuda
mocked (tests/open/test_tensorrt_adapter.py). Only the power readings are chosen, for each of the
two Jetson power paths:

- the INA3221 window: the sampler's child process is replaced by the raw lines it would write,
  which go through the real ``_parse_output`` and ``summarize_window``;
- the tegrastats post-loop snapshot: tegrastats' output is chosen, and the real
  ``collect_hardware_metrics`` parses it.

Each case checks result.json (v2) and the v1 HardwareMetrics the run built: every reading that
was not measured is null, none is 0, and power_source and the boundary say which path ran.
"""

import json
import subprocess
import time
import types

import pytest
from calbredge import cli, host_v2
from calbredge_protocol import adapters, tensorrt_adapter
from calbredge_protocol.ina3221_sampler import _parse_output, summarize_window
from calbredge_protocol.models import HardwareMetrics
from calbredge_protocol.result_v2 import ResultV2
from click.testing import CliRunner

from tests.open.fake_hosts import build_jetson_orin
from tests.open.test_tensorrt_adapter import (
    _make_builder_mock,
    _make_cuda_mock,
    _make_engine_mock,
    _make_trt_mock,
    _patch_modules,
    _write_onnx,
)

pytestmark = pytest.mark.unit

# The telemetry readings a result records, in v2 metrics and in the v1 HardwareMetrics.
_READINGS = (
    "watts_average",
    "watts_peak",
    "energy_joules_window",
    "joules_per_inference",
    "temperature_start_celsius",
    "temperature_end_celsius",
    "temperature_peak_celsius",
    "thermal_throttle_detected",
)
_NO_RAIL = "no INA3221 hwmon device under /sys/bus/i2c/drivers/ina3221"


# --- the two power paths' inputs --------------------------------------------------------------


def _ina3221(power=(), thermal=(), extra=()):
    """A stand-in for Ina3221WindowSampler whose child wrote these raw lines.

    ``power`` is (fraction of the window, mV, mA) and ``thermal`` (fraction, m°C): each line's
    time is placed at that fraction of the marked window (below 0 before it, above 1 after it).
    ``extra`` lines are written as they are. stop() parses and summarizes them as the real
    sampler does.
    """

    class RawWindowSampler:
        available = True
        reason = None

        def __init__(self, rail: str):
            self._start = self._end = 0.0

        def start(self):
            return self

        def mark_start(self):
            self._start = time.monotonic()

        def mark_end(self):
            self._end = time.monotonic()

        def stop(self):
            span = self._end - self._start

            def at(fraction: float) -> float:
                return self._start + fraction * span

            lines = [json.dumps(["P", at(f), mv, ma]) for f, mv, ma in power]
            lines += [json.dumps(["T", at(f), raw]) for f, raw in thermal]
            lines += list(extra)
            parsed_power, parsed_thermal = _parse_output("\n".join(lines).encode())
            return summarize_window(parsed_power, parsed_thermal, self._start, self._end)

    return RawWindowSampler


class _NoIna3221:
    """No INA3221 is readable: the sampler never starts."""

    available = False
    reason = _NO_RAIL

    def __init__(self, rail: str):
        pass

    def start(self):
        return self

    def mark_start(self):
        pass

    def mark_end(self):
        pass

    def stop(self):
        return None


class _Tegrastats:
    """tegrastats' process, having printed ``output``."""

    def __init__(self, output: str):
        self.output = output

    def terminate(self):
        pass

    def kill(self):
        pass

    def communicate(self, timeout=None):
        return self.output, None


# --- the run --------------------------------------------------------------------------------


def _run(tmp_path, monkeypatch, sampler, tegrastats: str = "") -> tuple[dict, HardwareMetrics]:
    """One real `calbredge run`: its result.json and the v1 HardwareMetrics it was built from."""
    root = build_jetson_orin(tmp_path / "root", pinned=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    built: dict = {}
    build = cli.build_result_v2

    def build_on_the_fake_host(**kwargs):
        built["v1"] = kwargs["v1"]
        return build(**kwargs, root=root)

    monkeypatch.setattr(cli, "build_result_v2", build_on_the_fake_host)
    for module in (tensorrt_adapter, adapters, host_v2):
        monkeypatch.setattr(module, "_get_nvpmodel_mode", lambda: "maxn_super")
    monkeypatch.setattr(tensorrt_adapter, "Ina3221WindowSampler", sampler)
    monkeypatch.setattr(adapters.RuntimeAdapter, "_is_jetson", staticmethod(lambda: True))
    # tegrastats: only the adapters module's Popen and sleep are replaced
    fake_subprocess = {**vars(subprocess), "Popen": lambda *a, **k: _Tegrastats(tegrastats)}
    monkeypatch.setattr(adapters, "subprocess", types.SimpleNamespace(**fake_subprocess))
    monkeypatch.setattr(
        adapters, "time", types.SimpleNamespace(**{**vars(time), "sleep": lambda s: None})
    )

    model = _write_onnx(tmp_path / "m.onnx")
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(
        'protocol_version: "1.0"\nwarmup_iterations: 2\nmeasurement_iterations: 20\n'
        "batch_size: 1\ninput_shape: [1, 3, 640, 640]\n"
    )
    trt = _make_trt_mock()
    vars(trt)["__version__"] = "10.3.0"  # the collector reads the runtime version from it
    cuda = _make_cuda_mock()
    engine, _ = _make_engine_mock(trt)
    engine.get_tensor_shape.side_effect = lambda name: [1, 3, 640, 640]  # the identity model's
    _make_builder_mock(trt, engine)
    with _patch_modules(trt, cuda):
        result = CliRunner().invoke(
            cli.main,
            [
                "run", "--model", str(model), "--runtime", "tensorrt-fp16", "--protocol",
                str(protocol), "--cpu-affinity", "none", "--dry-run",
                "--bundle-dir", str(tmp_path / "runs"),
            ],
        )  # fmt: skip
    assert result.exit_code == 0, result.output
    (bundle,) = [p for p in (tmp_path / "runs").iterdir() if not p.name.startswith(".")]
    invalid = bundle / "result.invalid.json"
    assert not invalid.exists(), invalid.read_text()
    raw = json.loads((bundle / "result.json").read_text())
    ResultV2.model_validate(raw)
    v1 = built["v1"].hardware_metrics
    return raw, v1 if v1 is not None else HardwareMetrics()


def _check(raw: dict, v1: HardwareMetrics, *, measured: set[str]) -> dict:
    """Exactly ``measured`` readings are set, the same in v2 and v1, and none is 0."""
    v2 = {name: raw["metrics"][name] for name in _READINGS}
    assert v2 == {name: getattr(v1, name) for name in _READINGS}
    assert {name for name, value in v2.items() if value is not None} == measured
    for name, value in v2.items():
        if value is not None and not isinstance(value, bool):
            assert value != 0, f"{name} recorded as 0"
    return v2


def _source(raw: dict) -> tuple[str | None, str | None]:
    target = raw["target"]
    return target["power_source"], target["telemetry_measurement_boundary"]


# --- the INA3221 window ---------------------------------------------------------------------

_VALID = ("5000", "1000")  # 5 V x 1 A = 5 W
_GARBAGE_POWER = [
    (0.1, "abc", "1000"),
    (0.3, "5000", "-3"),
    (0.5, "0", "1000"),  # VDD_IN is never 0 on a running module
    (0.7, None, None),  # a read that failed
    (0.9, "4.2", "1000"),
]


def test_ina3221_with_no_samples(tmp_path, monkeypatch):
    raw, v1 = _run(tmp_path, monkeypatch, _ina3221())

    _check(raw, v1, measured=set())
    assert _source(raw) == ("ina3221_sysfs", "windowed_bracket")
    assert raw["capabilities"]["telemetry"] == []


def test_ina3221_power_but_no_temperatures(tmp_path, monkeypatch):
    power = [(0.0, *_VALID), (0.5, *_VALID), (0.99, *_VALID)]

    raw, v1 = _run(tmp_path, monkeypatch, _ina3221(power=power))

    v2 = _check(
        raw,
        v1,
        measured={"watts_average", "watts_peak", "energy_joules_window", "joules_per_inference"},
    )
    assert v2["watts_average"] == pytest.approx(5.0)
    assert v2["watts_peak"] == pytest.approx(5.0)
    assert _source(raw) == ("ina3221_sysfs", "windowed_bracket")
    assert raw["capabilities"]["telemetry"] == ["power"]


def test_ina3221_temperatures_but_no_power(tmp_path, monkeypatch):
    thermal = [(-0.1, "41000"), (0.5, "43500"), (1.1, "42000")]

    raw, v1 = _run(tmp_path, monkeypatch, _ina3221(power=_GARBAGE_POWER, thermal=thermal))

    v2 = _check(
        raw,
        v1,
        measured={
            "temperature_start_celsius",
            "temperature_end_celsius",
            "temperature_peak_celsius",
            "thermal_throttle_detected",
        },
    )
    assert (v2["temperature_start_celsius"], v2["temperature_end_celsius"]) == (41.0, 42.0)
    assert v2["temperature_peak_celsius"] == 43.5
    assert v2["thermal_throttle_detected"] is False
    assert _source(raw) == ("ina3221_sysfs", "windowed_bracket")
    assert raw["capabilities"]["telemetry"] == ["thermal"]


def test_ina3221_garbage_readings(tmp_path, monkeypatch):
    thermal = [(-0.1, "warm"), (0.5, "-256000"), (0.6, ""), (1.1, None)]
    extra = ["not json", '["P", "soon", "5000", "1000"]', '["T", 1.0]', "[]", '{"P": 1}']

    raw, v1 = _run(
        tmp_path, monkeypatch, _ina3221(power=_GARBAGE_POWER, thermal=thermal, extra=extra)
    )

    _check(raw, v1, measured=set())
    assert _source(raw) == ("ina3221_sysfs", "windowed_bracket")
    assert raw["capabilities"]["telemetry"] == []


def test_ina3221_one_sample_has_average_and_peak_but_no_energy(tmp_path, monkeypatch):
    raw, v1 = _run(tmp_path, monkeypatch, _ina3221(power=[(0.5, *_VALID)]))

    v2 = _check(raw, v1, measured={"watts_average", "watts_peak", "joules_per_inference"})
    assert v2["watts_average"] == v2["watts_peak"] == pytest.approx(5.0)
    assert v2["energy_joules_window"] is None
    assert _source(raw) == ("ina3221_sysfs", "windowed_bracket")


# --- the tegrastats post-loop snapshot ------------------------------------------------------


def test_tegrastats_watts_only(tmp_path, monkeypatch):
    output = "RAM 2000/7600MB VDD_IN 7520mW/7520mW\nRAM 2000/7600MB VDD_IN 7600mW/7560mW\n"

    raw, v1 = _run(tmp_path, monkeypatch, _NoIna3221, tegrastats=output)

    v2 = _check(raw, v1, measured={"watts_average", "watts_peak", "joules_per_inference"})
    assert v2["watts_average"] == pytest.approx(7.56)
    assert v2["watts_peak"] == pytest.approx(7.6)
    assert _source(raw) == ("tegrastats", "post_loop_snapshot")
    assert raw["capabilities"]["telemetry"] == ["power"]


def test_tegrastats_temperatures_only(tmp_path, monkeypatch):
    output = "RAM 2000/7600MB cpu@44C gpu@45.5C\nRAM 2000/7600MB cpu@44.2C gpu@46C\n"

    raw, v1 = _run(tmp_path, monkeypatch, _NoIna3221, tegrastats=output)

    v2 = _check(raw, v1, measured={"temperature_peak_celsius", "thermal_throttle_detected"})
    assert v2["temperature_peak_celsius"] == 46.0  # the GPU's, as the snapshot prefers it
    assert _source(raw) == ("tegrastats", "post_loop_snapshot")
    assert raw["capabilities"]["telemetry"] == ["thermal"]


@pytest.mark.parametrize("output", ["", "RAM 2000/7600MB SWAP 0/3800MB CPU [1%@729]\n"])
def test_tegrastats_neither(tmp_path, monkeypatch, output):
    raw, v1 = _run(tmp_path, monkeypatch, _NoIna3221, tegrastats=output)

    _check(raw, v1, measured=set())
    assert _source(raw) == (None, None)
    assert raw["capabilities"]["telemetry"] == []


def test_tegrastats_garbage_lines(tmp_path, monkeypatch):
    output = "VDD_IN abcmW/1mW\nVDD_IN mW/mW gpu@C cpu@.C\n\x00\xff garbage\nVDD_IN -5mW/3mW\n"

    raw, v1 = _run(tmp_path, monkeypatch, _NoIna3221, tegrastats=output)

    _check(raw, v1, measured=set())
    assert _source(raw) == (None, None)
    assert raw["capabilities"]["telemetry"] == []


def test_tegrastats_a_zero_vdd_in_reading(tmp_path, monkeypatch):
    output = "RAM 2000/7600MB VDD_IN 0mW/0mW gpu@45.5C\n"

    raw, v1 = _run(tmp_path, monkeypatch, _NoIna3221, tegrastats=output)

    _check(raw, v1, measured={"temperature_peak_celsius", "thermal_throttle_detected"})
    assert _source(raw) == ("tegrastats", "post_loop_snapshot")
