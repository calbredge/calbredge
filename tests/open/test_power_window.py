"""Tests for TegrastatsWindowSampler (protocol/calbredge_protocol/power_window.py).

The tegrastats process is faked: the power_window module's `subprocess` name is replaced, so
these tests run without a Jetson. They cover the command the sampler launches, the order of
terminate and read in stop(), the VDD rail and RAM parsing, and that missing, partial or garbage
output gives null (None), never 0. That the window brackets only the measured loop is a property
of the caller, and is tested in tests/open/test_iterative_policy.py.
"""

import subprocess
import types

import pytest
from calbredge_protocol import power_window
from calbredge_protocol.power_window import TegrastatsWindowSampler

# The JetPack 6 tegrastats line format: each rail is "<instantaneous>mW/<average>mW".
_LINE_A = (
    "RAM 1930/7620MB CPU [0%@729] EMC_FREQ 0% GR3D_FREQ 0% "
    "cpu@41.8C gpu@43.1C VDD_IN 3059mW/2000mW "
    "VDD_CPU_GPU_CV 482mW/482mW VDD_SOC 1006mW/1006mW"
)
_LINE_B = (
    "RAM 1932/7620MB CPU [2%@729] EMC_FREQ 0% GR3D_FREQ 0% "
    "cpu@42.0C gpu@43.5C VDD_IN 5000mW/2500mW "
    "VDD_CPU_GPU_CV 1490mW/700mW VDD_SOC 1010mW/1010mW"
)
_LINE_C = (
    "RAM 1931/7620MB CPU [1%@729] EMC_FREQ 0% GR3D_FREQ 0% "
    "cpu@42.1C gpu@43.6C VDD_IN 4000mW/2800mW "
    "VDD_CPU_GPU_CV 900mW/750mW VDD_SOC 1008mW/1008mW"
)


class _FakeProc:
    """Stand-in for the tegrastats Popen: returns fixed output, records the calls made on it."""

    def __init__(self, out, log):
        self._out = out
        self._log = log

    def terminate(self):
        self._log.append("terminate")

    def communicate(self, timeout=None):
        self._log.append(("communicate", timeout))
        return self._out, None


@pytest.fixture
def fake_tegrastats(monkeypatch):
    """Replace Popen on power_window; set .out before start(). .calls and .log record use."""

    state = types.SimpleNamespace(out="", calls=[], log=[])

    def fake_popen(args, **kwargs):
        state.calls.append((args, kwargs))
        return _FakeProc(state.out, state.log)

    # Replace only power_window's own `subprocess` name, not the real module's Popen.
    fake_subprocess = types.SimpleNamespace(Popen=fake_popen, PIPE=subprocess.PIPE)
    monkeypatch.setattr(power_window, "subprocess", fake_subprocess)
    return state


def _assert_all_null(sampler):
    assert sampler.watts == []
    assert sampler.ram_mb == []
    assert sampler.watts_avg is None
    assert sampler.watts_peak is None
    assert sampler.ram_peak_mb is None
    assert sampler.energy_joules_window is None


# --- process start and stop -------------------------------------------------------------------


@pytest.mark.unit
def test_start_launches_tegrastats_at_the_interval(fake_tegrastats):
    sampler = TegrastatsWindowSampler(interval_ms=50)

    assert sampler.start() is sampler

    assert fake_tegrastats.calls == [
        (
            ["tegrastats", "--interval", "50"],
            {"stdout": subprocess.PIPE, "text": True},
        )
    ]


@pytest.mark.unit
def test_stop_terminates_before_reading_and_passes_the_timeout(fake_tegrastats):
    sampler = TegrastatsWindowSampler().start()
    assert fake_tegrastats.log == []  # nothing is read while the window is open

    assert sampler.stop(timeout=2.5) is sampler

    assert fake_tegrastats.log == ["terminate", ("communicate", 2.5)]


@pytest.mark.unit
def test_missing_tegrastats_degrades_to_null(monkeypatch):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("tegrastats")

    fake_subprocess = types.SimpleNamespace(Popen=missing, PIPE=subprocess.PIPE)
    monkeypatch.setattr(power_window, "subprocess", fake_subprocess)
    sampler = TegrastatsWindowSampler()

    assert sampler.start() is sampler
    assert sampler.stop() is sampler
    _assert_all_null(sampler)


@pytest.mark.unit
def test_stop_without_start_is_null(fake_tegrastats):
    sampler = TegrastatsWindowSampler()

    assert sampler.stop() is sampler

    assert fake_tegrastats.calls == []
    _assert_all_null(sampler)


# --- parsing -----------------------------------------------------------------------------------


@pytest.mark.unit
def test_watts_are_the_instantaneous_reading_not_the_average(fake_tegrastats):
    fake_tegrastats.out = _LINE_A + "\n"

    sampler = TegrastatsWindowSampler().start().stop()

    assert sampler.watts == [3.059]  # 3059mW, not the 2000mW running average after the slash
    assert sampler.ram_mb == [1930]  # used, not total


@pytest.mark.unit
def test_rail_selects_which_rail_is_read(fake_tegrastats):
    fake_tegrastats.out = "\n".join([_LINE_A, _LINE_B]) + "\n"

    sampler = TegrastatsWindowSampler(rail="VDD_CPU_GPU_CV").start().stop()

    assert sampler.watts == [0.482, 1.49]


@pytest.mark.unit
def test_window_statistics(fake_tegrastats):
    fake_tegrastats.out = "\n".join([_LINE_A, _LINE_B, _LINE_C]) + "\n"

    sampler = TegrastatsWindowSampler(interval_ms=50).start().stop()

    assert sampler.watts == [3.059, 5.0, 4.0]
    assert sampler.watts_avg == pytest.approx((3.059 + 5.0 + 4.0) / 3)
    assert sampler.watts_peak == 5.0
    assert sampler.ram_peak_mb == 1932
    # the sum of the readings times the sampling interval, at the sampler's own interval
    assert sampler.energy_joules_window == pytest.approx((3.059 + 5.0 + 4.0) * 0.05)


@pytest.mark.unit
def test_rail_and_ram_are_parsed_independently(fake_tegrastats):
    fake_tegrastats.out = "RAM 2000/7620MB CPU [0%@729]\ncpu@41.8C VDD_IN 3000mW/3000mW\n"

    sampler = TegrastatsWindowSampler().start().stop()

    assert sampler.watts == [3.0]
    assert sampler.ram_mb == [2000]


# --- partial or garbage output gives null, never 0 ---------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "out",
    [
        pytest.param("", id="empty output"),
        pytest.param("cpu@41.8C VDD_IN 30", id="rail truncated mid-number"),
        pytest.param("RAM 1930/76", id="RAM truncated mid-number"),
        pytest.param("VDD_IN abcmW/abcmW RAM abc/defMB", id="non-numeric"),
        pytest.param("VDD_IN 3.1W/3.1W", id="unexpected unit"),
        pytest.param("tegrastats: permission denied\n\x00\x7f garbage", id="noise"),
    ],
)
def test_unparseable_output_is_null_never_zero(fake_tegrastats, out):
    fake_tegrastats.out = out

    sampler = TegrastatsWindowSampler().start().stop()

    _assert_all_null(sampler)


@pytest.mark.unit
def test_a_truncated_last_line_is_dropped_not_counted(fake_tegrastats):
    # terminate() can cut tegrastats off mid-line; the partial line must not count as a sample.
    fake_tegrastats.out = "\n".join([_LINE_A, _LINE_B, "RAM 19"]) + "\n"
    truncated_rail = _LINE_C.split("VDD_IN")[0] + "VDD_IN 40"
    fake_tegrastats.out += truncated_rail

    sampler = TegrastatsWindowSampler().start().stop()

    assert sampler.watts == [3.059, 5.0]
    assert sampler.watts_avg == pytest.approx((3.059 + 5.0) / 2)
    assert sampler.ram_mb == [1930, 1932, 1931]
