"""Jetson module power from the INA3221's sysfs readings, sampled in a separate process.

The INA3221 is the Jetson's on-module power monitor. Its hwmon device, under
``/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*``, names each channel in ``in<n>_label``; the
``VDD_IN`` channel's ``in<n>_input`` is its bus voltage in mV and ``curr<n>_input`` its current
in mA. The sampler reads that pair every few milliseconds, and a thermal zone's ``temp`` (m°C)
every few dozen, in a child process: the timed loop is Python, so a sampling thread would compete
with it for the interpreter.

The child is this file, run as a script under ``python -I``: it imports only the standard
library, nothing from the package and nothing from the process that runs the model. The parent
starts it before warm-up and stops it after the timed loop. The measured window is marked by
timestamps in the parent (``mark_start`` after warm-up's sync, ``mark_end`` after the last timed
iteration), on CLOCK_MONOTONIC, which the child's timestamps share; nothing passes between the
two processes while the loop runs. ``stop`` keeps the samples between the marks.

A missing device, an unreadable or non-numeric reading, or a window with no valid sample gives
null (None), never 0.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import select
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

INA3221_DRIVER_RELPATH = Path("sys/bus/i2c/drivers/ina3221")
THERMAL_RELPATH = Path("sys/class/thermal")
# Preferred first: the GPU's zone, else the CPU's, as the post-loop tegrastats snapshot does.
DEFAULT_THERMAL_ZONES = ("gpu-thermal", "cpu-thermal")
# A zone reading outside this range is not a temperature (an unpowered sensor reads, for
# example, -256 °C), so it is null.
_CELSIUS_RANGE = (-40.0, 150.0)
_UNSIGNED = re.compile(r"\d+")
_SIGNED = re.compile(r"-?\d+")


@dataclass(frozen=True)
class RailPaths:
    """The sysfs files of one INA3221 channel."""

    rail: str
    channel: int
    voltage_mv: Path
    current_ma: Path


@dataclass(frozen=True)
class RailDiscovery:
    """The rail's files, or why there are none (``reason``, for doctor and the run log)."""

    paths: RailPaths | None
    reason: str | None


@dataclass(frozen=True)
class WindowReading:
    """Power and temperature over the marked window. Every field is None when not measured."""

    watts_average: float | None
    watts_peak: float | None
    energy_joules_window: float | None
    sample_count: int
    temperature_start_celsius: float | None
    temperature_end_celsius: float | None
    temperature_peak_celsius: float | None


def _display(root: Path, path: Path) -> str:
    """The path as it reads on the device, for messages: tests pass a fake root."""
    return "/" + str(path.relative_to(root))


def discover_rail(rail: str = "VDD_IN", root: Path = Path("/")) -> RailDiscovery:
    """Find the INA3221 channel labelled ``rail``, and check both its readings are integers."""
    driver = root / INA3221_DRIVER_RELPATH
    labels = sorted(driver.glob("*/hwmon/hwmon*/in*_label"))
    if not labels:
        return RailDiscovery(None, f"no INA3221 hwmon device under {_display(root, driver)}")
    for label in labels:
        match = re.fullmatch(r"in(\d+)_label", label.name)
        try:
            text = label.read_text(encoding="ascii", errors="replace").strip()
        except OSError:
            continue
        if match is None or text != rail:
            continue
        channel = int(match.group(1))
        paths = RailPaths(
            rail=rail,
            channel=channel,
            voltage_mv=label.parent / f"in{channel}_input",
            current_ma=label.parent / f"curr{channel}_input",
        )
        for reading in (paths.voltage_mv, paths.current_ma):
            try:
                value = reading.read_text(encoding="ascii", errors="replace").strip()
            except OSError as exc:
                return RailDiscovery(
                    None, f"{rail}'s {_display(root, reading)} cannot be read: {exc.strerror}"
                )
            if _UNSIGNED.fullmatch(value) is None:
                return RailDiscovery(
                    None, f"{rail}'s {_display(root, reading)} is not an integer: {value!r}"
                )
        return RailDiscovery(paths, None)
    return RailDiscovery(None, f"no INA3221 channel is labelled {rail}")


def discover_thermal_zone(
    preferred: Sequence[str] = DEFAULT_THERMAL_ZONES, root: Path = Path("/")
) -> Path | None:
    """The ``temp`` file of the first preferred zone that reads a valid temperature, or None."""
    zones = sorted((root / THERMAL_RELPATH).glob("thermal_zone*"))
    for name in preferred:
        for zone in zones:
            try:
                kind = (zone / "type").read_text(encoding="ascii", errors="replace").strip()
                raw = (zone / "temp").read_text(encoding="ascii", errors="replace")
            except OSError:
                continue
            if kind == name and _celsius(raw) is not None:
                return zone / "temp"
    return None


def _watts(voltage_raw: str | None, current_raw: str | None) -> float | None:
    """Watts from the raw mV and mA readings; None unless both are positive integers."""
    if voltage_raw is None or current_raw is None:
        return None
    if _UNSIGNED.fullmatch(voltage_raw) is None or _UNSIGNED.fullmatch(current_raw) is None:
        return None
    millivolts, milliamps = int(voltage_raw), int(current_raw)
    if millivolts <= 0 or milliamps <= 0:  # VDD_IN is never 0 on a running module
        return None
    return millivolts * milliamps / 1e6


def _celsius(raw: str | None) -> float | None:
    """°C from a zone's raw m°C reading; None if it is not an integer or not plausible."""
    if raw is None or _SIGNED.fullmatch(raw.strip()) is None:
        return None
    celsius = int(raw.strip()) / 1000.0
    low, high = _CELSIUS_RANGE
    return celsius if low <= celsius <= high else None


def summarize_window(
    power: Sequence[tuple[float, str | None, str | None]],
    thermal: Sequence[tuple[float, str | None]],
    start: float,
    end: float,
) -> WindowReading:
    """Power and temperatures over [start, end] from the child's raw, timestamped readings.

    Energy is the trapezoid integral of the valid power samples in the window; the average is
    that energy over the time the samples span; the peak is the highest sample. One valid
    sample gives its value as average and peak and no energy (there is no interval to
    integrate over). The start temperature is the last valid reading at or before ``start``
    (else the first in the window), the end temperature the first at or after ``end`` (else the
    last in the window), and the peak the highest of those and every reading between.
    """
    samples = [
        (t, w)
        for t, voltage, current in power
        if start <= t <= end and (w := _watts(voltage, current)) is not None
    ]
    watts_average = watts_peak = energy = None
    if samples:
        watts_peak = max(w for _, w in samples)
        span = samples[-1][0] - samples[0][0]
        if len(samples) >= 2 and span > 0:
            energy = sum(
                (w0 + w1) / 2 * (t1 - t0) for (t0, w0), (t1, w1) in itertools.pairwise(samples)
            )
            watts_average = energy / span
        else:
            watts_average = sum(w for _, w in samples) / len(samples)

    temps = [(t, c) for t, raw in thermal if (c := _celsius(raw)) is not None]
    before = [c for t, c in temps if t <= start]
    inside = [c for t, c in temps if start < t < end]
    after = [c for t, c in temps if t >= end]
    temp_start = before[-1] if before else (inside[0] if inside else None)
    temp_end = after[0] if after else (inside[-1] if inside else None)
    bounded = [c for c in (temp_start, *inside, temp_end) if c is not None]
    return WindowReading(
        watts_average=watts_average,
        watts_peak=watts_peak,
        energy_joules_window=energy,
        sample_count=len(samples),
        temperature_start_celsius=temp_start,
        temperature_end_celsius=temp_end,
        temperature_peak_celsius=max(bounded) if bounded else None,
    )


def _parse_output(out: bytes) -> tuple[list, list]:
    """The child's sample lines; a line that is not a well-formed sample is skipped."""
    power: list[tuple[float, str | None, str | None]] = []
    thermal: list[tuple[float, str | None]] = []
    for line in out.decode("utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (
            not isinstance(row, list)
            or len(row) not in (3, 4)
            or not isinstance(row[1], (int, float))
            or not all(isinstance(raw, (str, type(None))) for raw in row[2:])
        ):
            continue
        if len(row) == 4 and row[0] == "P":
            power.append((float(row[1]), row[2], row[3]))
        elif len(row) == 3 and row[0] == "T":
            thermal.append((float(row[1]), row[2]))
    return power, thermal


class Ina3221WindowSampler:
    """Brackets the measured loop with INA3221 power and thermal-zone samples.

    Usage: ``start()`` before warm-up, ``mark_start()`` after warm-up's sync, ``mark_end()``
    after the last timed iteration, then ``stop()``. ``start`` never raises for a missing or
    unreadable sensor: ``available`` stays False, ``reason`` says why, and ``stop`` returns None.
    """

    def __init__(
        self,
        rail: str = "VDD_IN",
        interval_ms: float = 5.0,
        *,
        thermal_every: int = 20,
        thermal_zones: Sequence[str] = DEFAULT_THERMAL_ZONES,
        root: Path = Path("/"),
        ready_timeout: float = 5.0,
        python: str = sys.executable,
    ):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        if thermal_every < 1:
            raise ValueError("thermal_every must be at least 1")
        self.rail = rail
        self.interval_ms = interval_ms
        self.thermal_every = thermal_every
        self.thermal_zones = tuple(thermal_zones)
        self.root = root
        self.ready_timeout = ready_timeout
        self.python = python
        self.reason: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._start: float | None = None
        self._end: float | None = None

    @property
    def available(self) -> bool:
        """True while a child is running and sampling."""
        return self._proc is not None

    def start(self) -> Ina3221WindowSampler:
        if self._proc is not None:
            return self
        found = discover_rail(self.rail, self.root)
        if found.paths is None:
            self.reason = found.reason
            return self
        args = [
            self.python,
            "-I",
            str(Path(__file__).resolve()),
            "--voltage",
            str(found.paths.voltage_mv),
            "--current",
            str(found.paths.current_ma),
            "--interval-ms",
            str(self.interval_ms),
            "--thermal-every",
            str(self.thermal_every),
        ]
        zone = discover_thermal_zone(self.thermal_zones, self.root)
        if zone is not None:
            args += ["--thermal", str(zone)]
        try:
            proc = subprocess.Popen(  # noqa: S603 — this interpreter and this file; paths found above, no shell
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            self.reason = f"the sampler process could not start: {exc}"
            return self
        if not self._wait_ready(proc):
            proc.kill()
            proc.communicate()
            self.reason = "the sampler process did not become ready"
            return self
        self._proc = proc
        self.reason = None
        return self

    def _wait_ready(self, proc: subprocess.Popen[bytes]) -> bool:
        if proc.stdout is None:  # never: start() opens a pipe
            return False
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + self.ready_timeout
        buf = b""
        while b"\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                return False
            chunk = os.read(fd, 64)
            if not chunk:
                return False
            buf += chunk
        return buf.split(b"\n", 1)[0] == b"ready"

    def mark_start(self) -> None:
        """Open the window: call after warm-up's sync, before the first timed iteration."""
        self._start = time.monotonic()

    def mark_end(self) -> None:
        """Close the window: call after the last timed iteration."""
        self._end = time.monotonic()

    def stop(self, timeout: float = 5.0) -> WindowReading | None:
        """Stop the child and summarize the window; None if nothing could be measured."""
        proc, self._proc = self._proc, None
        if proc is None:
            return None
        try:
            out, _ = proc.communicate(timeout=timeout)  # closes the child's stdin: it stops
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            self.reason = "the sampler process did not stop in time"
            return None
        if proc.returncode != 0:
            self.reason = f"the sampler process exited with status {proc.returncode}"
            return None
        if self._start is None or self._end is None:
            self.reason = "the measured window was not marked"
            return None
        power, thermal = _parse_output(out)
        return summarize_window(power, thermal, self._start, self._end)


# --- the child process ---------------------------------------------------------------------


def _read(fd: int) -> str | None:
    try:
        return os.pread(fd, 64, 0).decode("ascii", errors="replace").strip()
    except OSError:
        return None


def _child_main(argv: Sequence[str], stdin_fd: int = 0, out: BinaryIO | None = None) -> int:
    """Sample until stdin reaches end of file, then write every sample as a JSON line."""
    parser = argparse.ArgumentParser(prog="ina3221_sampler")
    parser.add_argument("--voltage", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--interval-ms", type=float, required=True)
    parser.add_argument("--thermal")
    parser.add_argument("--thermal-every", type=int, default=20)
    args = parser.parse_args(argv)
    stream = out if out is not None else sys.stdout.buffer
    voltage_fd = os.open(args.voltage, os.O_RDONLY)
    current_fd = os.open(args.current, os.O_RDONLY)
    thermal_fd = None
    if args.thermal:
        try:
            thermal_fd = os.open(args.thermal, os.O_RDONLY)
        except OSError:  # no temperatures this run (null), but power is still sampled
            thermal_fd = None
    interval = args.interval_ms / 1000.0
    power: list[tuple[float, str | None, str | None]] = []
    thermal: list[tuple[float, str | None]] = []

    def sample_thermal() -> None:
        if thermal_fd is not None:
            thermal.append((time.monotonic(), _read(thermal_fd)))

    power.append((time.monotonic(), _read(voltage_fd), _read(current_fd)))
    sample_thermal()
    stream.write(b"ready\n")
    stream.flush()
    tick = 0
    deadline = time.monotonic()
    while True:
        deadline += interval
        now = time.monotonic()
        deadline = max(deadline, now)  # behind schedule: sample now, never in a burst
        if select.select([stdin_fd], [], [], deadline - now)[0] and not os.read(stdin_fd, 4096):
            break
        power.append((time.monotonic(), _read(voltage_fd), _read(current_fd)))
        tick += 1
        if tick % args.thermal_every == 0:
            sample_thermal()
    sample_thermal()
    for t, voltage, current in power:
        stream.write((json.dumps(["P", t, voltage, current]) + "\n").encode())
    for t, raw in thermal:
        stream.write((json.dumps(["T", t, raw]) + "\n").encode())
    stream.flush()
    for fd in (voltage_fd, current_fd, thermal_fd):
        if fd is not None:
            os.close(fd)
    return 0


if __name__ == "__main__":
    sys.exit(_child_main(sys.argv[1:]))
