"""Tests for agent/calbredge/cli.py's runtime-label resolution.

Root cause: cli.py used to relabel `onnxruntime` only (provider-based); both
TensorRTAdapter and RKNNAdapter expose a `runtime_label` property that was
never read, so e.g. bare `--runtime rknn` and `--runtime rknn-fp16` recorded
different runtime strings for the same fp16 precision. `_resolve_recorded_runtime`
is the fix; these tests exercise it directly (no hardware/SDK needed — neither
TensorRTAdapter nor RKNNAdapter imports its real backend at construction time,
only inside lazy `_import_*` helpers called from `load_model`/engine-build code
paths) plus one CLI-level regression test proving the fix is actually wired in.
"""

import json
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest
from calbredge.cli import _BARE_RUNTIME_DEFAULTS, _resolve_recorded_runtime, main
from calbredge_protocol.mock_adapter import MockRuntimeAdapter
from calbredge_protocol.rknn_adapter import RKNNAdapter
from calbredge_protocol.tensorrt_adapter import TensorRTAdapter
from click.testing import CliRunner

from tests.open.test_rknn_adapter import _make_rknnlite_mock, _patch_rknnlite

FAST_PROTOCOL = str(Path(__file__).parent / "fixtures" / "protocol_fast.yaml")


class _StubAdapter:
    """Minimal stand-in for ONNXRuntimeAdapter/TFLiteAdapter/MockRuntimeAdapter:
    no `runtime_label` property, optionally an `_active_provider` attribute."""

    def __init__(self, active_provider=None):
        if active_provider is not None:
            self._active_provider = active_provider


# ---------------------------------------------------------------------------
# Pinned strings — TensorRT/RKNN adapters relabel via their own runtime_label.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveRecordedRuntimePinnedStrings:
    def test_bare_rknn_becomes_rknn_fp16(self):
        """RKNNAdapter's bare-form default precision is fp16 (autodetect.py's
        dispatch table: partial(RKNNAdapter, precision="fp16"))."""
        adapter = RKNNAdapter(precision="fp16")
        assert _resolve_recorded_runtime("rknn", "rknn", adapter) == "rknn-fp16"

    def test_explicit_rknn_fp16_stays_rknn_fp16(self):
        adapter = RKNNAdapter(precision="fp16")
        assert _resolve_recorded_runtime("rknn-fp16", "rknn-fp16", adapter) == "rknn-fp16"

    def test_explicit_rknn_int8_stays_rknn_int8(self):
        adapter = RKNNAdapter(precision="int8")
        assert _resolve_recorded_runtime("rknn-int8", "rknn-int8", adapter) == "rknn-int8"

    def test_bare_tensorrt_becomes_tensorrt_fp32_not_fp16(self):
        """TensorRTAdapter's bare-form default precision is fp32
        (TensorRTAdapter.__init__(self, precision: str = "fp32")), asymmetric
        with RKNN's fp16 default — confirmed via source read, not assumed."""
        adapter = TensorRTAdapter()
        assert _resolve_recorded_runtime("tensorrt", "tensorrt", adapter) == "tensorrt-fp32"

    def test_explicit_tensorrt_fp16_stays_tensorrt_fp16(self):
        adapter = TensorRTAdapter(precision="fp16")
        assert (
            _resolve_recorded_runtime("tensorrt-fp16", "tensorrt-fp16", adapter) == "tensorrt-fp16"
        )

    def test_explicit_tensorrt_int8_stays_tensorrt_int8(self):
        adapter = TensorRTAdapter(precision="int8")
        assert (
            _resolve_recorded_runtime("tensorrt-int8", "tensorrt-int8", adapter) == "tensorrt-int8"
        )

    def test_autodetected_requested_is_none(self):
        """When --runtime was omitted and detect_runtime() picked the adapter,
        `requested` is None — must still relabel via runtime_label, and must
        never trip the conflict check (None is exempt, not just the bare
        defaults)."""
        adapter = RKNNAdapter(precision="int8")
        assert _resolve_recorded_runtime(None, "rknn", adapter) == "rknn-int8"


# ---------------------------------------------------------------------------
# onnxruntime special case — must be byte-identical to the pre-fix behaviour.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveRecordedRuntimeOnnxruntimeUnchanged:
    def test_cuda_provider(self):
        adapter = _StubAdapter(active_provider="CUDAExecutionProvider")
        assert (
            _resolve_recorded_runtime("onnxruntime", "onnxruntime", adapter) == "onnxruntime-cuda"
        )

    def test_cpu_provider(self):
        adapter = _StubAdapter(active_provider="CPUExecutionProvider")
        assert _resolve_recorded_runtime("onnxruntime", "onnxruntime", adapter) == "onnxruntime-cpu"

    def test_no_active_provider_attribute(self):
        """No _active_provider at all (e.g. load failed before it was set) —
        falls through unchanged, exactly as the pre-fix `if ... and
        active_provider:` guard did."""
        adapter = _StubAdapter()
        assert _resolve_recorded_runtime("onnxruntime", "onnxruntime", adapter) == "onnxruntime"

    def test_unrecognized_provider_value(self):
        adapter = _StubAdapter(active_provider="SomeOtherProvider")
        assert _resolve_recorded_runtime("onnxruntime", "onnxruntime", adapter) == "onnxruntime"


@pytest.mark.unit
class TestResolveRecordedRuntimeOtherNoLabelAdapters:
    def test_tflite_passes_through_unchanged(self):
        adapter = _StubAdapter()
        assert _resolve_recorded_runtime("tflite", "tflite", adapter) == "tflite"

    def test_mock_passes_through_unchanged(self):
        adapter = _StubAdapter()
        assert _resolve_recorded_runtime("mock", "mock", adapter) == "mock"


# ---------------------------------------------------------------------------
# Conflict rule: a precision-qualified --runtime disagreeing with the
# adapter's own runtime_label is a configuration error, never silently
# resolved. NOTE: under the current _RUNTIME_TO_ADAPTER dispatch table this
# can never actually be triggered through get_adapter() — every registered
# qualified key is constructed with exactly the precision its name says, so
# requested always equals label for real dispatch. This test constructs the
# mismatch directly as a forward-guard against the dispatch table drifting
# out of sync with itself later.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveRecordedRuntimeConflict:
    def test_mismatched_precision_raises(self):
        import click

        adapter = TensorRTAdapter(precision="fp16")  # runtime_label == "tensorrt-fp16"
        with pytest.raises(click.ClickException, match="tensorrt-int8"):
            _resolve_recorded_runtime("tensorrt-int8", "tensorrt-int8", adapter)

    def test_bare_defaults_are_exempt_from_the_conflict_check(self):
        """Bare 'rknn'/'tensorrt' are meant to be silently filled in — that is
        the whole point of the fix, not a conflict."""
        for bare in _BARE_RUNTIME_DEFAULTS:
            assert bare in ("rknn", "tensorrt")
        adapter = RKNNAdapter(precision="int8")
        # requested="rknn" (bare) vs runtime_label="rknn-int8": no raise.
        assert _resolve_recorded_runtime("rknn", "rknn", adapter) == "rknn-int8"


# ---------------------------------------------------------------------------
# CLI-level regression: the runtime stored in the printed result equals the
# adapter's own runtime_label. This is the invariant the walking skeleton's
# compatibility check will depend on. RKNN only — TensorRT requires mocking
# the tensorrt/pycuda modules deep enough to complete a full engine build
# (see test_tensorrt_adapter.py), and this environment's own existing test
# (test_agent_e2e.py::test_unsupported_runtime) already documents that a bare
# `--runtime tensorrt` CLI invocation fails before reaching this code path
# here (no tensorrt package installed) — that failure path never calls
# _resolve_recorded_runtime, so a CLI-level TensorRT case would test nothing
# beyond what TestResolveRecordedRuntimePinnedStrings already covers directly.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRknnCliRuntimeLabelMatchesStoredResult:
    def _run(self, tmp_path, cli_runtime_flag):
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"fake onnx bytes")
        precision = "int8" if "int8" in cli_runtime_flag else "fp16"
        (tmp_path / f"model.onnx.rknn.{precision}.default").write_bytes(b"fake rknn cache")

        healthy_output = [np.ones((1, 1000), dtype=np.float32)]
        rknnlite_api = _make_rknnlite_mock(healthy_output)

        runner = CliRunner()
        with _patch_rknnlite(rknnlite_api):
            result = runner.invoke(
                main,
                [
                    "run",
                    "--model",
                    str(onnx_path),
                    "--runtime",
                    cli_runtime_flag,
                    "--protocol",
                    FAST_PROTOCOL,
                    "--dry-run",
                    "--json",
                ],
            )
        assert result.exit_code == 0, (
            f"CLI exited with code {result.exit_code}.\nOutput:\n{result.output}"
        )
        return json.loads(result.output[result.output.index("{") : result.output.rindex("}") + 1])

    def test_bare_rknn_records_rknn_fp16(self, tmp_path):
        output = self._run(tmp_path, "rknn")
        adapter = RKNNAdapter(precision="fp16")
        assert output["runtime"] == adapter.runtime_label == "rknn-fp16"

    def test_explicit_rknn_int8_records_rknn_int8(self, tmp_path):
        output = self._run(tmp_path, "rknn-int8")
        adapter = RKNNAdapter(precision="int8")
        assert output["runtime"] == adapter.runtime_label == "rknn-int8"


# ---------------------------------------------------------------------------
# _execute_benchmark extraction: adapter.unload()
# must still be called on a mid-run failure, exactly as the pre-extraction
# inline code did via its `adapter` closure variable. No existing test
# covered this before the refactor — this is that test.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAdapterUnloadCalledOnMidRunException:
    def test_unload_called_when_measurement_loop_raises(self, tmp_path):
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"fake onnx bytes")

        unload_calls: list = []
        original_unload = MockRuntimeAdapter.unload

        def spy_unload(self):
            unload_calls.append(self)
            original_unload(self)

        def raising_run_inference(self, inputs):
            raise RuntimeError("synthetic mid-run failure")

        runner = CliRunner()
        with (
            patch.object(MockRuntimeAdapter, "unload", spy_unload),
            patch.object(MockRuntimeAdapter, "run_inference", raising_run_inference),
        ):
            result = runner.invoke(
                main,
                ["run", "--model", str(onnx_path), "--runtime", "mock", "--dry-run"],
            )

        assert result.exit_code == 1
        assert "Benchmark failed" in result.output
        assert len(unload_calls) == 1, (
            "adapter.unload() must be called from run_benchmark's finally block "
            "even when the measurement loop raises mid-run"
        )


# ---------------------------------------------------------------------------
# The protocol's input_shape against the model's, before anything is measured
# ---------------------------------------------------------------------------


class _RecordingTensorRT:
    """Stands in for TensorRTAdapter at the CLI: records whether it was ever loaded."""

    loaded = False
    input_names: ClassVar[list[str]] = ["images"]
    input_dtype = np.float32

    def load_model(self, model_path, input_shape=None, model_hash=None, input_signature=None):
        type(self).loaded = True
        raise AssertionError("a refused protocol must not reach the adapter")

    def unload(self):
        pass


@pytest.mark.unit
class TestTheProtocolShapeIsTheModels:
    """The guard. On the RK3588 with 0.3.0, yolov8n's project protocol
    ([1, 3, 640, 640]) ran MobileNetV2 ([1, 3, 224, 224]) on RKNN without error and recorded
    640; TensorRT silently built the model's shape under such a protocol. Every runtime now
    refuses before anything is measured, naming both shapes and the protocol file."""

    def _model(self, tmp_path, shape):
        from tests.open.test_onnx_adapter import _identity

        return _identity(tmp_path / "m.onnx", {"images": shape})

    def test_tensorrt_with_the_default_protocol_on_a_640_model_is_refused_before_load(
        self, tmp_path
    ):
        """The documented `calbredge run --model yolov8n.onnx --runtime tensorrt-fp16` shape:
        no --protocol, so the default v1.0.yaml (224) on a static 640 model."""
        model = self._model(tmp_path, [1, 3, 640, 640])
        _RecordingTensorRT.loaded = False
        with patch("calbredge.cli.get_adapter", return_value=_RecordingTensorRT()):
            result = CliRunner().invoke(
                main, ["run", "--model", str(model), "--runtime", "tensorrt-fp16", "--offline"]
            )
        assert result.exit_code == 1
        assert not _RecordingTensorRT.loaded
        assert (
            "The protocol v1.0.yaml has input_shape [1, 3, 224, 224], which differs from "
            "m.onnx's input 'images', [1, 3, 640, 640], at dimensions 2, 3" in result.output
        )
        assert "yolo640.yaml, the bundled protocol with the model's shape" in result.output
        assert not list((Path.home() / ".calbredge").glob("results/*.json"))

    def _rknn(self, tmp_path, protocol, runtime_dims, runtime="rknn-int8", extra=()):
        from tests.open.test_rknn_adapter import _with_runtime_input

        model = self._model(tmp_path, [1, 3, 224, 224])
        Path(f"{model}.rknn.{runtime.split('-')[1]}.default").write_bytes(b"fake rknn")
        api = _make_rknnlite_mock([np.ones((1, 1000), dtype=np.float32)])
        _with_runtime_input(api, dims=runtime_dims)
        with _patch_rknnlite(api):
            return CliRunner().invoke(
                main,
                [
                    "run",
                    "--model",
                    str(model),
                    "--runtime",
                    runtime,
                    "--protocol",
                    str(protocol),
                    "--offline",
                    *extra,
                ],
            )

    def test_the_rk3588_bad_run_is_refused(self, tmp_path):
        from calbredge_protocol.bundled import bundled_protocol_path

        yolo640 = bundled_protocol_path("yolo640.yaml")
        result = self._rknn(tmp_path, yolo640, [1, 224, 224, 3])
        assert result.exit_code == 1
        assert "the protocol's input_shape [1, 3, 640, 640] is not the loaded model's input" in (
            result.output
        )
        assert f"The protocol is {yolo640}." in result.output
        assert "Benchmarking" not in result.output
        assert not list((Path.home() / ".calbredge").glob("results/*.json"))

    def test_rknn_records_the_shape_and_what_checked_it(self, tmp_path):
        from calbredge_protocol.bundled import bundled_protocol_path

        bundles = tmp_path / "runs"
        result = self._rknn(
            tmp_path,
            bundled_protocol_path("v1.0.yaml"),
            [1, 224, 224, 3],
            runtime="rknn-fp16",
            extra=("--bundle-dir", str(bundles)),
        )
        assert result.exit_code == 0, result.output
        (written,) = bundles.glob("*/result*.json")  # an identity graph has no precision
        recorded = json.loads(written.read_text())
        protocol = recorded.get("result", recorded)["protocol"]
        assert protocol["input_shape"] == [1, 3, 224, 224]
        assert protocol["input_shape_authority"] == "rknn_runtime"

    def test_onnxruntime_records_the_graph_as_what_checked_it(self, tmp_path):
        model = self._model(tmp_path, [1, 3, 8, 8])
        protocol = tmp_path / "p.yaml"
        protocol.write_text(
            'protocol_version: "1.0"\nwarmup_iterations: 1\nmeasurement_iterations: 3\n'
            "batch_size: 1\ninput_shape: [1, 3, 8, 8]\n"
        )
        bundles = tmp_path / "runs"
        result = CliRunner().invoke(
            main,
            [
                "run",
                "--model",
                str(model),
                "--runtime",
                "onnxruntime",
                "--protocol",
                str(protocol),
                "--offline",
                "--bundle-dir",
                str(bundles),
            ],
        )
        assert result.exit_code == 0, result.output
        (written,) = bundles.glob("*/result*.json")  # an identity graph has no precision
        recorded = json.loads(written.read_text())
        assert recorded.get("result", recorded)["protocol"]["input_shape_authority"] == "onnx_graph"


# ---------------------------------------------------------------------------
# run's output: the result JSON only with --json
# ---------------------------------------------------------------------------


def _conv_run(tmp_path, *extra):
    from tests.open.fake_hosts import conv_model, conv_protocol

    model = conv_model(tmp_path / "m.onnx")
    protocol = conv_protocol(tmp_path / "p.yaml")
    return [
        "run",
        "--model",
        str(model),
        "--runtime",
        "mock",
        "--protocol",
        str(protocol),
        "--offline",
        "--no-bundle",
        *extra,
    ]


@pytest.mark.unit
class TestRunPrintsJsonOnlyWhenAsked:
    def test_without_json_the_summary_is_printed_and_the_result_saved(self, tmp_path):
        result = CliRunner().invoke(main, _conv_run(tmp_path))
        assert result.exit_code == 0, result.output
        assert '"run_id"' not in result.stdout
        assert "Calbredge Result Summary" in result.stdout
        (saved,) = (Path.home() / ".calbredge" / "results").glob("*.json")
        assert json.loads(saved.read_text())["runtime"] == "mock"

    def test_with_json_stdout_is_exactly_the_result_in_a_real_process(self, tmp_path):
        """A real process, so an adapter's print() and fd-level writes count too."""
        import subprocess
        import sys

        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from calbredge.cli import main; main()",
                *_conv_run(tmp_path, "--json"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        document = json.loads(done.stdout)  # one document and nothing else
        assert document["runtime"] == "mock"
        assert "Calbredge Result Summary" in done.stderr
        saved = Path.home() / ".calbredge" / "results" / f"{document['run_id']}.json"
        assert json.loads(saved.read_text())["run_id"] == document["run_id"]


@pytest.mark.unit
class TestTheSummarySaysWhyPowerIsMissing:
    def test_a_run_without_power_says_so_and_why(self, tmp_path):
        result = CliRunner().invoke(main, _conv_run(tmp_path))
        assert result.exit_code == 0, result.output
        assert (
            "  Power       not measured: this host has no power telemetry Calbredge reads; "
            "see `calbredge doctor`" in result.stdout
        )

    def test_rknn_names_the_external_meter(self):
        from calbredge.cli import _missing_power_line

        assert "no external meter was read" in _missing_power_line(None, "rknn-fp16")

    def test_a_run_with_power_has_no_such_line(self):
        from calbredge.cli import _missing_power_line
        from calbredge_protocol.models import HardwareMetrics

        measured = HardwareMetrics(watts_average=3.1, watts_peak=3.2)
        assert _missing_power_line(measured, "tensorrt-fp16") is None
        assert _missing_power_line(HardwareMetrics(), "tensorrt-fp16") is not None


@pytest.mark.unit
def test_the_command_list_gives_each_description_whole():
    """Click cut most descriptions off mid-sentence at the terminal's width."""
    result = CliRunner().invoke(main, ["--help"], terminal_width=80)
    assert result.exit_code == 0, result.output
    commands = result.output.split("Commands:")[1]
    assert "..." not in commands
    assert "Show what a run of this model would record" in commands
    assert "with power and" in result.output.split("Options:")[0]


@pytest.mark.unit
def test_the_help_and_a_runs_output_have_no_em_dash(tmp_path):
    for args in (["--help"], ["run", "--help"], _conv_run(tmp_path)):
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "—" not in result.output, args
