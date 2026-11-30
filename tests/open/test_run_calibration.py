"""`calbredge run`'s INT8 calibration inputs, and the timed loop's random buffers.

The calibration folder and preprocessing reach only a TensorRT INT8 adapter (get_adapter refuses
them for any other runtime), from the flags or, for tensorrt-int8 only, the nearest project.
Whatever is given, `run` times the adapter's loop on random inputs and never calls infer().
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from calbredge import cli
from calbredge.project import Project, Target, write_project
from calbredge_protocol.autodetect import get_adapter
from calbredge_protocol.mock_adapter import MockRuntimeAdapter
from calbredge_protocol.tensorrt_adapter import TensorRTAdapter
from click.testing import CliRunner

from tests.open.calibration_images import PREPROCESSING, write_images

pytestmark = pytest.mark.unit

FAST_PROTOCOL = Path(__file__).parent / "fixtures" / "protocol_fast.yaml"


# --- get_adapter ------------------------------------------------------------------------------


def test_get_adapter_gives_tensorrt_int8_its_calibration(tmp_path):
    folder = write_images(tmp_path / "calibration", 50)
    adapter = get_adapter(
        "tensorrt-int8", calibration_images=folder, calibration_preprocessing=PREPROCESSING
    )
    assert isinstance(adapter, TensorRTAdapter)
    assert adapter._calibration_images == folder
    assert adapter._calibration_preprocessing == PREPROCESSING


def test_get_adapter_without_calibration_is_unchanged():
    assert type(get_adapter("tensorrt-int8")) is TensorRTAdapter
    assert type(get_adapter("mock")) is MockRuntimeAdapter


@pytest.mark.parametrize("runtime", ["mock", "rknn-fp16", "onnxruntime"])
def test_calibration_for_another_runtime_is_refused(tmp_path, runtime):
    with pytest.raises(ValueError, match="calibration images are for TensorRT INT8"):
        get_adapter(runtime, calibration_images=tmp_path)


def test_calibration_for_tensorrt_fp16_is_refused_by_the_adapter(tmp_path):
    with pytest.raises(ValueError, match="for INT8 only"):
        get_adapter("tensorrt-fp16", calibration_images=tmp_path)


# --- where run's calibration comes from ---------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch) -> Project:
    root = tmp_path / "proj"
    write_images(root / "images" / "calib", 50)
    written = Project(
        root=root,
        model="models/m.onnx",
        protocol=".calbredge/protocol.yaml",
        policy=None,
        targets=(Target("tensorrt-int8"),),
        preprocessing=PREPROCESSING,
        calibration_images="images/calib",
    )
    write_project(written)
    monkeypatch.chdir(root)
    return written


def _preprocessing_file(tmp_path: Path, **changes) -> Path:
    path = tmp_path / "preprocessing.yaml"
    path.write_text(yaml.safe_dump({**PREPROCESSING, **changes}))
    return path


def test_int8_takes_the_projects_folder_and_preprocessing(project):
    lines: list[str] = []
    calibration = cli._run_calibration("tensorrt-int8", None, None, echo=lines.append)
    assert calibration == {
        "calibration_images": project.root / "images" / "calib",
        "calibration_preprocessing": PREPROCESSING,
    }
    assert lines == [
        f"Calibration: {project.root / 'images' / 'calib'} (project), preprocessing project"
    ]


def test_flags_win_over_the_project(project, tmp_path):
    folder = write_images(tmp_path / "other", 50)
    bgr = _preprocessing_file(tmp_path, channel_order="bgr")
    calibration = cli._run_calibration("tensorrt-int8", folder, bgr, echo=lambda _: None)
    assert calibration["calibration_images"] == folder
    assert calibration["calibration_preprocessing"]["channel_order"] == "bgr"


@pytest.mark.parametrize("runtime", ["tensorrt-fp16", "rknn-fp16", None])
def test_another_runtime_never_reads_the_project(project, runtime):
    assert cli._run_calibration(runtime, None, None, echo=lambda _: None) == {}


def test_outside_a_project_int8_has_only_its_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli._run_calibration("tensorrt-int8", None, None, echo=lambda _: None) == {}


def test_a_preprocessing_file_must_be_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- rgb\n")
    with pytest.raises(Exception, match="must be a YAML mapping"):
        cli._run_calibration("tensorrt-int8", None, path, echo=lambda _: None)


# --- run --------------------------------------------------------------------------------------


def _run(model: Path, *args: str):
    return CliRunner().invoke(
        cli.main,
        [
            "run",
            "--model",
            str(model),
            "--runtime",
            "mock",
            "--protocol",
            str(FAST_PROTOCOL),
            "--offline",
            "--no-bundle",
            *args,
        ],
    )


def test_run_refuses_calibration_for_a_runtime_that_isnt_tensorrt_int8(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not used")
    result = _run(model, "--calibration-images", str(write_images(tmp_path / "c", 50)))
    assert result.exit_code == 1
    assert "calibration images are for TensorRT INT8" in result.output


def test_run_times_random_buffers_and_never_calls_infer(tmp_path, monkeypatch):
    """The timed loop's inputs are the random buffers, even with images declared."""
    seen: list[dict] = []
    original = MockRuntimeAdapter.run_benchmark

    def spy(self, inputs, protocol):
        seen.append(inputs)
        return original(self, inputs, protocol)

    def never(self, inputs):
        raise AssertionError("run must never call infer()")

    monkeypatch.setattr(MockRuntimeAdapter, "run_benchmark", spy)
    monkeypatch.setattr(MockRuntimeAdapter, "infer", never, raising=False)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"mock")
    result = _run(model)
    assert result.exit_code == 0, result.output
    [inputs] = seen
    [tensor] = inputs.values()
    protocol = yaml.safe_load(FAST_PROTOCOL.read_text())
    assert list(tensor.shape) == protocol["input_shape"]
    assert tensor.dtype == np.float32
    assert np.std(tensor) > 0.5  # standard-normal noise, not an image in 0 to 1
