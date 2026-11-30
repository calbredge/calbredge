"""Tests for the INA3221 window sampler (protocol/calbredge_protocol/ina3221_sampler.py).

Every test runs against a fake sysfs tree under tmp_path: an INA3221 hwmon device and thermal
zones, laid out as on a Jetson. They cover rail and zone discovery, the window's statistics,
that missing, partial or garbage readings give null (None), never 0, the child's sampling loop
in-process, and a real child process started and stopped against the fake tree.
"""

import io
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest
from calbredge_protocol import ina3221_sampler
from calbredge_protocol.ina3221_sampler import (
    Ina3221WindowSampler,
    discover_rail,
    discover_thermal_zone,
    summarize_window,
)

pytestmark = pytest.mark.unit

_JETSON_LABELS = {1: "VDD_IN", 2: "VDD_CPU_GPU_CV", 3: "VDD_SOC"}


def _ina3221(root: Path, labels=None, mv="5000", ma="1000", device="1-0040") -> Path:
    """A fake INA3221 hwmon directory; every channel reads ``mv`` and ``ma``."""
    hwmon = root / "sys/bus/i2c/drivers/ina3221" / device / "hwmon" / "hwmon1"
    hwmon.mkdir(parents=True)
    for channel, label in (labels or _JETSON_LABELS).items():
        (hwmon / f"in{channel}_label").write_text(label + "\n")
        (hwmon / f"in{channel}_input").write_text(mv + "\n")
        (hwmon / f"curr{channel}_input").write_text(ma + "\n")
    return hwmon


def _zone(root: Path, index: int, kind: str, millicelsius: str) -> Path:
    zone = root / "sys/class/thermal" / f"thermal_zone{index}"
    zone.mkdir(parents=True)
    (zone / "type").write_text(kind + "\n")
    (zone / "temp").write_text(millicelsius + "\n")
    return zone / "temp"


def _assert_power_null(reading):
    assert reading.watts_average is None
    assert reading.watts_peak is None
    assert reading.energy_joules_window is None
    assert reading.sample_count == 0


# --- rail discovery ---------------------------------------------------------------------------


def test_discovers_vdd_in_by_its_label(tmp_path):
    hwmon = _ina3221(tmp_path)

    found = discover_rail("VDD_IN", tmp_path)

    assert found.reason is None
    assert found.paths is not None
    assert found.paths.channel == 1
    assert found.paths.voltage_mv == hwmon / "in1_input"
    assert found.paths.current_ma == hwmon / "curr1_input"


def test_the_channel_comes_from_the_label_not_its_position(tmp_path):
    hwmon = _ina3221(tmp_path, labels={1: "VDD_SOC", 2: "VDD_CPU_GPU_CV", 3: "VDD_IN"})

    paths = discover_rail("VDD_IN", tmp_path).paths

    assert paths is not None
    assert paths.channel == 3
    assert paths.voltage_mv == hwmon / "in3_input"
    assert paths.current_ma == hwmon / "curr3_input"


def test_another_rail_can_be_chosen(tmp_path):
    _ina3221(tmp_path)

    paths = discover_rail("VDD_CPU_GPU_CV", tmp_path).paths

    assert paths is not None
    assert paths.channel == 2


def test_no_ina3221_device(tmp_path):
    found = discover_rail("VDD_IN", tmp_path)

    assert found.paths is None
    assert found.reason == "no INA3221 hwmon device under /sys/bus/i2c/drivers/ina3221"


def test_no_channel_with_the_label(tmp_path):
    _ina3221(tmp_path, labels={1: "VDD_SOC"})

    found = discover_rail("VDD_IN", tmp_path)

    assert found.paths is None
    assert found.reason == "no INA3221 channel is labelled VDD_IN"


def test_an_unreadable_label_is_skipped(tmp_path):
    hwmon = _ina3221(tmp_path, labels={2: "VDD_IN"})
    (hwmon / "in1_label").mkdir()  # reading it raises IsADirectoryError

    paths = discover_rail("VDD_IN", tmp_path).paths

    assert paths is not None
    assert paths.channel == 2


def test_a_missing_current_reading_is_reported(tmp_path):
    hwmon = _ina3221(tmp_path)
    (hwmon / "curr1_input").unlink()

    found = discover_rail("VDD_IN", tmp_path)

    assert found.paths is None
    assert found.reason is not None
    assert found.reason.startswith(
        "VDD_IN's /sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon1/curr1_input cannot be read"
    )


@pytest.mark.parametrize(("mv", "ma"), [("abc", "1000"), ("5000", "-3"), ("5000", "")])
def test_a_non_integer_reading_is_reported(tmp_path, mv, ma):
    _ina3221(tmp_path, mv=mv, ma=ma)

    found = discover_rail("VDD_IN", tmp_path)

    assert found.paths is None
    assert found.reason is not None
    assert "is not an integer" in found.reason


# --- thermal-zone discovery -------------------------------------------------------------------


def test_the_gpu_zone_is_preferred(tmp_path):
    _zone(tmp_path, 0, "cpu-thermal", "41000")
    gpu = _zone(tmp_path, 1, "gpu-thermal", "43000")

    assert discover_thermal_zone(root=tmp_path) == gpu


def test_the_cpu_zone_when_there_is_no_gpu_zone(tmp_path):
    cpu = _zone(tmp_path, 0, "cpu-thermal", "41000")
    _zone(tmp_path, 1, "soc0-thermal", "40000")

    assert discover_thermal_zone(root=tmp_path) == cpu


def test_a_zone_with_an_implausible_reading_is_passed_over(tmp_path):
    _zone(tmp_path, 0, "gpu-thermal", "-256000")
    cpu = _zone(tmp_path, 1, "cpu-thermal", "41000")

    assert discover_thermal_zone(root=tmp_path) == cpu


def test_an_unreadable_zone_is_passed_over(tmp_path):
    gpu = _zone(tmp_path, 0, "gpu-thermal", "43000")
    gpu.unlink()
    cpu = _zone(tmp_path, 1, "cpu-thermal", "41000")

    assert discover_thermal_zone(root=tmp_path) == cpu


def test_no_thermal_zone(tmp_path):
    assert discover_thermal_zone(root=tmp_path) is None


# --- the window's statistics ------------------------------------------------------------------


def test_energy_is_the_trapezoid_integral_and_the_average_is_time_weighted():
    # 5 V x 1 A = 5 W, 5 V x 2 A = 10 W, 5 V x 1 A = 5 W at t = 1, 2, 4 s.
    power = [(1.0, "5000", "1000"), (2.0, "5000", "2000"), (4.0, "5000", "1000")]

    reading = summarize_window(power, [], start=0.0, end=5.0)

    energy = (5 + 10) / 2 * 1.0 + (10 + 5) / 2 * 2.0
    assert reading.energy_joules_window == pytest.approx(energy)
    assert reading.watts_average == pytest.approx(energy / 3.0)
    assert reading.watts_peak == pytest.approx(10.0)
    assert reading.sample_count == 3


def test_only_samples_inside_the_window_count():
    power = [
        (0.5, "5000", "9000"),  # warm-up, before the window
        (1.0, "5000", "1000"),
        (2.0, "5000", "1000"),
        (3.5, "5000", "9000"),  # after the window
    ]

    reading = summarize_window(power, [], start=1.0, end=3.0)

    assert reading.sample_count == 2
    assert reading.watts_peak == pytest.approx(5.0)
    assert reading.energy_joules_window == pytest.approx(5.0)


def test_one_sample_gives_its_reading_and_no_energy():
    reading = summarize_window([(1.0, "5000", "1000")], [], start=0.0, end=2.0)

    assert reading.watts_average == pytest.approx(5.0)
    assert reading.watts_peak == pytest.approx(5.0)
    assert reading.energy_joules_window is None  # null, never 0
    assert reading.sample_count == 1


def test_samples_at_one_instant_give_no_energy():
    power = [(1.0, "5000", "1000"), (1.0, "5000", "3000")]

    reading = summarize_window(power, [], start=0.0, end=2.0)

    assert reading.watts_average == pytest.approx(10.0)
    assert reading.energy_joules_window is None


def test_an_empty_window_is_null_never_zero():
    reading = summarize_window([(5.0, "5000", "1000")], [], start=0.0, end=1.0)

    _assert_power_null(reading)
    assert reading.temperature_start_celsius is None
    assert reading.temperature_end_celsius is None
    assert reading.temperature_peak_celsius is None


@pytest.mark.parametrize(
    ("mv", "ma"),
    [
        pytest.param(None, "1000", id="voltage unreadable"),
        pytest.param("5000", None, id="current unreadable"),
        pytest.param("", "1000", id="empty"),
        pytest.param("50", "1000\x00", id="garbage"),
        pytest.param("5.0", "1000", id="not an integer"),
        pytest.param("-5000", "1000", id="negative"),
        pytest.param("0", "1000", id="zero voltage"),
        pytest.param("5000", "0", id="zero current"),
    ],
)
def test_an_invalid_reading_is_skipped_not_counted_as_zero(mv, ma):
    power = [(1.0, "5000", "1000"), (2.0, mv, ma), (3.0, "5000", "1000")]

    reading = summarize_window(power, [], start=0.0, end=4.0)

    assert reading.sample_count == 2
    assert reading.watts_average == pytest.approx(5.0)
    assert reading.watts_peak == pytest.approx(5.0)
    assert reading.energy_joules_window == pytest.approx(10.0)


def test_only_invalid_readings_are_null():
    power = [(1.0, None, None), (2.0, "0", "0"), (3.0, "x", "y")]

    _assert_power_null(summarize_window(power, [], start=0.0, end=4.0))


def test_temperatures_at_the_window_edges_and_the_peak():
    thermal = [
        (0.0, "40000"),
        (0.9, "41000"),  # the last reading before the window opens: the start
        (1.5, "47500"),
        (2.5, "46000"),
        (3.2, "44000"),  # the first after it closes: the end
        (9.0, "60000"),  # later readings are outside the window
    ]

    reading = summarize_window([], thermal, start=1.0, end=3.0)

    assert reading.temperature_start_celsius == pytest.approx(41.0)
    assert reading.temperature_end_celsius == pytest.approx(44.0)
    assert reading.temperature_peak_celsius == pytest.approx(47.5)


def test_without_edge_readings_the_window_s_own_readings_are_used():
    thermal = [(1.5, "42000"), (2.5, "45000")]

    reading = summarize_window([], thermal, start=1.0, end=3.0)

    assert reading.temperature_start_celsius == pytest.approx(42.0)
    assert reading.temperature_end_celsius == pytest.approx(45.0)
    assert reading.temperature_peak_celsius == pytest.approx(45.0)


@pytest.mark.parametrize("raw", [None, "", "warm", "-256000", "151000", "4.2"])
def test_an_invalid_temperature_is_null(raw):
    reading = summarize_window([], [(0.5, raw), (2.0, raw), (4.0, raw)], start=1.0, end=3.0)

    assert reading.temperature_start_celsius is None
    assert reading.temperature_end_celsius is None
    assert reading.temperature_peak_celsius is None


# --- the child's output -----------------------------------------------------------------------


def test_malformed_output_lines_are_skipped():
    out = b"\n".join(
        [
            json.dumps(["P", 1.0, "5000", "1000"]).encode(),
            b"not json",
            json.dumps({"P": 1}).encode(),
            json.dumps(["P", "1.0", "5000", "1000"]).encode(),  # timestamp not a number
            json.dumps(["P", 1.0, 5000, "1000"]).encode(),  # reading not a string
            json.dumps(["P", 1.0, "5000"]).encode(),  # too short for a power sample
            json.dumps(["X", 1.0, "5000", "1000"]).encode(),
            json.dumps(["T", 1.0, None]).encode(),
            b"\xff\xfe",
        ]
    )

    power, thermal = ina3221_sampler._parse_output(out)

    assert power == [(1.0, "5000", "1000")]
    assert thermal == [(1.0, None)]


# --- the child's sampling loop, in-process ----------------------------------------------------


def _child_args(hwmon: Path, thermal: Path | None = None, interval_ms="1", every="2"):
    args = [
        "--voltage",
        str(hwmon / "in1_input"),
        "--current",
        str(hwmon / "curr1_input"),
        "--interval-ms",
        interval_ms,
        "--thermal-every",
        every,
    ]
    return [*args, "--thermal", str(thermal)] if thermal is not None else args


def _run_child(argv, run_for: float) -> list:
    """Run the child loop in this process; end its stdin after ``run_for`` seconds."""
    read_end, write_end = os.pipe()
    out = io.BytesIO()
    timer = threading.Timer(run_for, os.close, args=(write_end,))
    timer.start()
    try:
        assert ina3221_sampler._child_main(argv, stdin_fd=read_end, out=out) == 0
    finally:
        timer.join()
        os.close(read_end)
    lines = out.getvalue().splitlines()
    assert lines[0] == b"ready"
    return [json.loads(line) for line in lines[1:]]


def test_the_child_samples_until_its_stdin_ends(tmp_path):
    hwmon = _ina3221(tmp_path, mv="5000", ma="1200")
    zone = _zone(tmp_path, 0, "gpu-thermal", "43000")

    rows = _run_child(_child_args(hwmon, zone), run_for=0.1)

    power = [row for row in rows if row[0] == "P"]
    thermal = [row for row in rows if row[0] == "T"]
    assert len(power) > 10  # every ~1 ms for 0.1 s, less scheduler slack
    assert {(row[2], row[3]) for row in power} == {("5000", "1200")}
    times = [row[1] for row in power]
    assert times == sorted(times)
    # one at the start, one every second tick, one at the end
    assert len(thermal) == 2 + (len(power) - 1) // 2
    assert {row[2] for row in thermal} == {"43000"}


def test_the_child_without_a_thermal_zone_writes_power_only(tmp_path):
    hwmon = _ina3221(tmp_path)

    rows = _run_child(_child_args(hwmon), run_for=0.02)

    assert rows
    assert {row[0] for row in rows} == {"P"}


def test_the_child_ignores_input_that_is_not_end_of_file(tmp_path, monkeypatch):
    """A byte on stdin that is not end of file doesn't stop the child: it samples on.

    The poker waits for the child's first reading, writes one byte, then waits (up to a
    timeout) for three more power samples before closing stdin. No wall-clock span is assumed,
    so a slow start or a busy machine cannot fail it; a child that stopped at the byte would
    never take the samples, and the wait would time out.
    """
    hwmon = _ina3221(tmp_path)
    read_end, write_end = os.pipe()
    out = io.BytesIO()
    real_read = ina3221_sampler._read
    reads: list[float] = []  # one per file read: a power sample reads voltage and current
    changed = threading.Condition()
    result: dict[str, bool] = {}

    def counting_read(fd: int) -> str | None:
        value = real_read(fd)
        with changed:
            reads.append(time.monotonic())
            changed.notify_all()
        return value

    def wait_for_reads(n: int) -> bool:
        with changed:
            return changed.wait_for(lambda: len(reads) >= n, timeout=5.0)

    def poke_then_close():
        try:
            result["started"] = wait_for_reads(2)
            before_poke = len(reads)
            os.write(write_end, b"x")
            result["sampled_on"] = wait_for_reads(before_poke + 2 * 3)
        finally:
            os.close(write_end)

    monkeypatch.setattr(ina3221_sampler, "_read", counting_read)
    poker = threading.Thread(target=poke_then_close)
    poker.start()
    try:
        assert ina3221_sampler._child_main(_child_args(hwmon), stdin_fd=read_end, out=out) == 0
    finally:
        poker.join()
        os.close(read_end)

    assert result == {"started": True, "sampled_on": True}
    lines = out.getvalue().splitlines()
    assert lines[0] == b"ready"
    assert len(lines) - 1 >= 1 + 3  # the first sample and at least three after the poke


def test_a_child_behind_schedule_samples_at_once_not_in_a_burst(tmp_path, monkeypatch):
    hwmon = _ina3221(tmp_path)
    timeouts = []
    real_select = ina3221_sampler.select.select

    def recording_select(r, w, x, timeout):
        timeouts.append(timeout)
        return real_select(r, w, x, timeout)

    monkeypatch.setattr(ina3221_sampler.select, "select", recording_select)
    # an interval far shorter than one loop pass: every deadline is already in the past
    _run_child(_child_args(hwmon, interval_ms="0.000001"), run_for=0.02)

    assert timeouts
    assert all(timeout == 0 for timeout in timeouts)


def test_a_reading_that_fails_is_recorded_as_missing(tmp_path, monkeypatch):
    hwmon = _ina3221(tmp_path)

    def failing_pread(fd, n, offset):
        raise OSError("i2c read failed")

    monkeypatch.setattr(ina3221_sampler.os, "pread", failing_pread)
    rows = _run_child(_child_args(hwmon), run_for=0.02)

    assert rows
    assert all(row[2] is None and row[3] is None for row in rows)


def test_a_thermal_zone_the_child_cannot_open_gives_power_only(tmp_path):
    hwmon = _ina3221(tmp_path)

    rows = _run_child(_child_args(hwmon, tmp_path / "no-such-zone" / "temp"), run_for=0.02)

    assert rows
    assert {row[0] for row in rows} == {"P"}
    assert all((row[2], row[3]) == ("5000", "1000") for row in rows)


# --- the real child process -------------------------------------------------------------------


def test_a_real_child_brackets_the_marked_window(tmp_path):
    _ina3221(tmp_path, mv="5100", ma="1500")
    _zone(tmp_path, 0, "gpu-thermal", "45500")
    sampler = Ina3221WindowSampler(root=tmp_path, interval_ms=2, thermal_every=5)

    assert sampler.start() is sampler
    assert sampler.available
    assert sampler.reason is None
    proc = sampler._proc
    time.sleep(0.05)  # warm-up: sampled, but outside the window
    sampler.mark_start()
    time.sleep(0.1)  # the timed loop
    sampler.mark_end()
    reading = sampler.stop()

    assert proc is not None
    assert proc.returncode == 0
    assert not sampler.available
    assert reading is not None
    assert 10 < reading.sample_count < 60  # ~50 at 2 ms in 0.1 s, never the warm-up's too
    assert reading.watts_average == pytest.approx(5.1 * 1.5)
    assert reading.watts_peak == pytest.approx(5.1 * 1.5)
    assert reading.energy_joules_window == pytest.approx(7.65 * 0.1, rel=0.3)
    assert reading.temperature_start_celsius == pytest.approx(45.5)
    assert reading.temperature_end_celsius == pytest.approx(45.5)
    assert reading.temperature_peak_celsius == pytest.approx(45.5)


def test_a_real_child_that_cannot_open_its_zone_records_power_and_null_temperatures(
    tmp_path, monkeypatch
):
    """Discovery found the zone, but the child's open fails: power is kept, temperatures null."""
    _ina3221(tmp_path, mv="5000", ma="1000")
    monkeypatch.setattr(
        ina3221_sampler,
        "discover_thermal_zone",
        lambda preferred, root: tmp_path / "gone" / "temp",
    )
    sampler = Ina3221WindowSampler(root=tmp_path, interval_ms=2).start()
    assert sampler.available
    sampler.mark_start()
    time.sleep(0.05)
    sampler.mark_end()
    reading = sampler.stop()

    assert reading is not None
    assert reading.sample_count > 0
    assert reading.watts_average == pytest.approx(5.0)
    assert reading.temperature_start_celsius is None
    assert reading.temperature_end_celsius is None
    assert reading.temperature_peak_celsius is None


def test_start_twice_keeps_one_child(tmp_path):
    _ina3221(tmp_path)
    sampler = Ina3221WindowSampler(root=tmp_path).start()
    proc = sampler._proc

    assert sampler.start()._proc is proc

    sampler.mark_start()
    sampler.mark_end()
    assert sampler.stop() is not None


def test_no_sensor_means_no_child_and_null(tmp_path):
    sampler = Ina3221WindowSampler(root=tmp_path).start()

    assert not sampler.available
    assert sampler.reason == "no INA3221 hwmon device under /sys/bus/i2c/drivers/ina3221"
    sampler.mark_start()
    sampler.mark_end()
    assert sampler.stop() is None


def test_stop_without_start_is_null(tmp_path):
    assert Ina3221WindowSampler(root=tmp_path).stop() is None


def test_an_unmarked_window_is_null(tmp_path):
    _ina3221(tmp_path)
    sampler = Ina3221WindowSampler(root=tmp_path).start()
    sampler.mark_start()  # never closed

    assert sampler.stop() is None
    assert sampler.reason == "the measured window was not marked"


def _script(tmp_path: Path, body: str) -> str:
    """A stand-in for the interpreter: a shell script that ignores its arguments."""
    path = tmp_path / "fake-python"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("exit 0", id="exits before ready"),
        pytest.param("echo nonsense; exec sleep 10", id="says something else"),
        pytest.param("exec sleep 10", id="never answers"),
    ],
)
def test_a_child_that_does_not_become_ready_is_killed(tmp_path, body):
    _ina3221(tmp_path)
    sampler = Ina3221WindowSampler(
        root=tmp_path, python=_script(tmp_path, body), ready_timeout=0.3
    ).start()

    assert not sampler.available
    assert sampler.reason == "the sampler process did not become ready"
    assert sampler.stop() is None


def test_a_child_that_cannot_be_launched(tmp_path):
    _ina3221(tmp_path)
    sampler = Ina3221WindowSampler(root=tmp_path, python=str(tmp_path / "missing")).start()

    assert not sampler.available
    assert sampler.reason is not None
    assert sampler.reason.startswith("the sampler process could not start")


def test_a_child_that_does_not_stop_is_killed_and_null(tmp_path):
    _ina3221(tmp_path)
    # ready, then ignores the end of its stdin
    sampler = Ina3221WindowSampler(
        root=tmp_path, python=_script(tmp_path, "echo ready; exec sleep 10")
    ).start()
    proc = sampler._proc
    sampler.mark_start()
    sampler.mark_end()

    assert sampler.stop(timeout=0.3) is None
    assert sampler.reason == "the sampler process did not stop in time"
    assert proc is not None
    assert proc.returncode is not None  # reaped, not left running


def test_a_child_that_fails_is_null(tmp_path):
    _ina3221(tmp_path)
    sampler = Ina3221WindowSampler(
        root=tmp_path, python=_script(tmp_path, "echo ready; read line; exit 3")
    ).start()
    sampler.mark_start()
    sampler.mark_end()

    assert sampler.stop() is None
    assert sampler.reason == "the sampler process exited with status 3"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"interval_ms": 0}, "interval_ms must be positive"),
        ({"thermal_every": 0}, "thermal_every must be at least 1"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Ina3221WindowSampler(**kwargs)
