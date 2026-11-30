"""`calbredge fidelity` (agent/calbredge/fidelity.py): a candidate against the FP32 reference.

The reference is real: ONNX Runtime on the CPU over a small graph. The candidate is a fake
TensorRT adapter that runs the same graph through ONNX Runtime in ``infer`` (optionally
changing its outputs), so the metrics are known; its timed loop raises, so a test fails if
fidelity ever reaches it.
"""

import json
import shutil
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import yaml
from calbredge import cli
from calbredge import fidelity as fidelity_module
from calbredge.fidelity import FidelityError, FidelityRequest, measure_fidelity
from calbredge.project import Project, Target, read_project, write_project
from calbredge_protocol.fidelity_evidence import FidelityEvidence, load_fidelity_evidence
from calbredge_protocol.models import BenchmarkProtocol
from click.testing import CliRunner
from PIL import Image

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

pytestmark = pytest.mark.unit

SIZE = 8
CLASSES = 10
N = 200  # the fewest fidelity accepts
CLASSIFIER_SPEC = {
    "channel_order": "rgb",
    "layout": "nchw",
    "resize": "stretch",
    "mean": [0, 0, 0],
    "std": [255, 255, 255],
}
DETECTOR = {"score_threshold": 0.25, "nms_iou": 0.45, "presence_min_images": 5}
BUILD = {"build_key": "c" * 64, "calibration_digest": None}


def _classifier(path: Path) -> Path:
    """Logits over CLASSES classes: a fixed random matrix times the flattened image."""
    weights = np.random.default_rng(0).standard_normal((3 * SIZE * SIZE, CLASSES))
    nodes = [
        helper.make_node("Flatten", ["images"], ["flat"]),
        helper.make_node("MatMul", ["flat", "w"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "classifier",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, CLASSES])],
        initializer=[
            helper.make_tensor(
                "w", TensorProto.FLOAT, weights.shape, weights.astype(np.float32).ravel()
            )
        ],
    )
    return _save(graph, path)


def _detector(path: Path) -> Path:
    """A YOLOv8-shaped output, (1, 4 + 2 classes, 32 anchors): the image, reshaped."""
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["images", "shape"], ["output0"])],
        "detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 32])],
        initializer=[helper.make_tensor("shape", TensorProto.INT64, [3], [1, 6, 32])],
    )
    return _save(graph, path)


def _save(graph, path: Path) -> Path:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _images(folder: Path, n: int = N, start: int = 0) -> Path:
    """``n`` small PNGs, each different, so the classes and boxes vary from image to image."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(start)
    for i in range(start, start + n):
        # Never 0: a zero pixel would be a zero-width box in _detector's output.
        pixels = rng.integers(1, 256, (SIZE, SIZE, 3), dtype=np.uint8)
        Image.fromarray(pixels, "RGB").save(folder / f"{i:04d}.png")
    return folder


class FakeTensorRT:
    """A loaded TensorRT candidate: infer() runs the graph; the timed loop must never run."""

    instances: ClassVar[list["FakeTensorRT"]] = []

    def __init__(self, runtime: str, change=None, cast_to: str | None = None, **calibration):
        self.runtime_label = runtime
        self.calibration = calibration
        self.change = change or (lambda name, value: value)
        self.cast_to = cast_to
        self.loaded_with: dict | None = None
        self.unloaded = False
        self.resolved_input_shape = [1, 3, SIZE, SIZE]
        build = dict(BUILD)
        if runtime == "tensorrt-int8":
            build["calibration_digest"] = "e" * 64
        self._engine_build = build
        self.last_infer_casts: dict = {}
        FakeTensorRT.instances.append(self)

    def load_model(self, model, *, input_shape, model_hash, input_signature):
        self.loaded_with = {"model": model, "input_shape": input_shape, "model_hash": model_hash}
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    @property
    def input_names(self):
        return [i.name for i in self.session.get_inputs()]

    def infer(self, inputs):
        (name, array), *_ = inputs.items()
        assert array.dtype == np.float32
        assert array.shape == (1, 3, SIZE, SIZE)
        self.last_infer_casts = {
            name: None if self.cast_to is None else {"from": "float32", "to": self.cast_to}
        }
        names = [o.name for o in self.session.get_outputs()]
        values = self.session.run(None, {name: array})
        return {n: self.change(n, v) for n, v in zip(names, values, strict=True)}

    def run_benchmark(self, *_):
        raise AssertionError("fidelity must never run the timed loop")

    def unload(self):
        self.unloaded = True


@pytest.fixture(autouse=True)
def _fake_tensorrt(monkeypatch):
    FakeTensorRT.instances = []
    monkeypatch.setattr(fidelity_module, "get_adapter", FakeTensorRT)


def _request(tmp_path: Path, model: Path, **changes) -> FidelityRequest:
    fields = {
        "model": model,
        "runtime": "tensorrt-fp16",
        "protocol": BenchmarkProtocol(protocol_version="1.0", input_shape=[1, 3, SIZE, SIZE]),
        "preprocessing": CLASSIFIER_SPEC,
        "fidelity_images": _images(tmp_path / "fidelity"),
        "task": "classifier",
        "reference_cache": tmp_path / "reference",
        **changes,
    }
    return FidelityRequest(**fields)


# --- measuring -------------------------------------------------------------------------------


def test_an_identical_candidate_agrees_fully(tmp_path):
    result = measure_fidelity(_request(tmp_path, _classifier(tmp_path / "m.onnx")))
    evidence = result.evidence
    assert evidence.metrics.top1_agreement == 1.0  # type: ignore[union-attr]
    assert evidence.metrics.top5_containment == 1.0  # type: ignore[union-attr]
    assert evidence.n == N
    assert evidence.runtime == "tensorrt-fp16"
    assert evidence.build_key == BUILD["build_key"]
    assert evidence.calibration_digest is None
    assert evidence.reference.image_set_digest == result.image_set_digest
    assert evidence.reference.model_hash == evidence.model_hash
    assert evidence.input_casts["images"].model_dump() == {
        "given": "float32",
        "taken": "float32",
        "cast": False,
    }
    assert evidence.method.model_dump() == {"top_k": 5, "tie_rule": "ties_never_favour_candidate"}
    assert FakeTensorRT.instances[0].unloaded
    assert not result.reference_from_cache


def test_the_reference_is_cached_and_reused(tmp_path):
    request = _request(tmp_path, _classifier(tmp_path / "m.onnx"))
    first = measure_fidelity(request)
    second = measure_fidelity(request)
    assert not first.reference_from_cache
    assert second.reference_from_cache
    assert first.evidence.reference == second.evidence.reference


def test_a_changed_candidate_scores_lower(tmp_path):
    def negate(_name, value):
        return -value

    request = _request(tmp_path, _classifier(tmp_path / "m.onnx"))
    measure_fidelity(request)  # warm the cache with an identical candidate
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            fidelity_module, "get_adapter", lambda runtime, **kw: FakeTensorRT(runtime, negate)
        )
        result = measure_fidelity(request)
    assert result.evidence.metrics.top1_agreement < 0.5  # type: ignore[union-attr]


def test_an_fp16_input_is_recorded_as_cast(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fidelity_module,
        "get_adapter",
        lambda runtime, **kw: FakeTensorRT(runtime, cast_to="float16"),
    )
    evidence = measure_fidelity(_request(tmp_path, _classifier(tmp_path / "m.onnx"))).evidence
    assert evidence.input_casts["images"].model_dump() == {
        "given": "float32",
        "taken": "float16",
        "cast": True,
    }


def test_a_detector_is_measured_with_its_declared_parameters(tmp_path):
    request = _request(
        tmp_path,
        _detector(tmp_path / "d.onnx"),
        task="yolov8_detector",
        detection=DETECTOR,
    )
    evidence = measure_fidelity(request).evidence
    assert evidence.metrics.model_dump() == {
        "map50": 1.0,
        "missing_classes": [],
        "reference_degenerate": 0,
        "candidate_degenerate": 0,
    }
    method = evidence.method.model_dump()
    assert {k: method[k] for k in DETECTOR} == DETECTOR
    assert method["decoder"] == "yolov8"
    assert method["degenerate_boxes"] == "excluded"


def _zero_width_images(folder: Path, n: int = N) -> Path:
    """_images, but each image's first anchor has width 0 (its green pixel at (0, 0)) and a
    full score (its blue pixel), so the reference and the candidate each decode one degenerate
    box per image."""
    _images(folder, n)
    for path in sorted(folder.iterdir()):
        pixels = np.asarray(Image.open(path)).copy()
        pixels[0, 0, 1] = 0
        pixels[0, 0, 2] = 255
        Image.fromarray(pixels, "RGB").save(path)
    return folder


def test_a_detector_records_each_sides_degenerate_boxes(tmp_path):
    request = _request(
        tmp_path,
        _detector(tmp_path / "d.onnx"),
        task="yolov8_detector",
        detection=DETECTOR,
        fidelity_images=_zero_width_images(tmp_path / "zero"),
    )
    metrics = measure_fidelity(request).evidence.metrics.model_dump()
    # An identical candidate still agrees fully: the zero-width boxes are excluded on both
    # sides and counted, one per image.
    assert metrics["map50"] == 1.0
    assert metrics["reference_degenerate"] == N
    assert metrics["candidate_degenerate"] == N


def test_a_candidate_whose_boxes_collapse_counts_them_on_its_side(tmp_path, monkeypatch):
    def collapse(name, value):
        value = value.copy()
        value[:, 2, :] = 0.0  # every box's width
        return value

    monkeypatch.setattr(
        fidelity_module, "get_adapter", lambda runtime, **kw: FakeTensorRT(runtime, collapse)
    )
    request = _request(
        tmp_path,
        _detector(tmp_path / "d.onnx"),
        task="yolov8_detector",
        detection=DETECTOR,
    )
    metrics = measure_fidelity(request).evidence.metrics.model_dump()
    assert metrics["reference_degenerate"] == 0
    assert metrics["candidate_degenerate"] > 0
    assert metrics["map50"] == 0.0


def test_an_int8_candidate_gets_its_calibration_and_is_checked_for_overlap(tmp_path):
    model = _classifier(tmp_path / "m.onnx")
    calibration = _images(tmp_path / "calibration", n=60, start=10_000)
    evidence = measure_fidelity(
        _request(tmp_path, model, runtime="tensorrt-int8", calibration_images=calibration)
    ).evidence
    adapter = FakeTensorRT.instances[0]
    assert adapter.calibration["calibration_images"] == calibration
    assert adapter.calibration["calibration_preprocessing"].layout == "nchw"
    assert evidence.calibration_digest == "e" * 64

    shutil.copy(tmp_path / "fidelity" / "0003.png", calibration / "shared.png")
    with pytest.raises(ValueError, match="share 1 image"):
        measure_fidelity(
            _request(tmp_path, model, runtime="tensorrt-int8", calibration_images=calibration)
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"runtime": "tensorrt-int8"}, "needs its calibration folder"),
        ({"runtime": "rknn-fp16"}, "TensorRT candidates"),
        ({"runtime": "onnxruntime"}, "TensorRT candidates"),
        ({"task": "multi_label_classifier"}, "results-only"),
        ({"task": "yolov8_detector"}, "needs score_threshold"),
        ({"detection": DETECTOR}, "a classifier takes none"),
        (
            {"task": "yolov8_detector", "detection": {"score_threshold": 0.25, "nms_iou": 0.45}},
            "presence_min_images",
        ),
    ],
)
def test_requests_that_cant_be_measured_are_refused_before_any_image(tmp_path, changes, message):
    request = _request(tmp_path, _classifier(tmp_path / "m.onnx"), **changes)
    with pytest.raises(FidelityError, match=message):
        measure_fidelity(request)
    assert not FakeTensorRT.instances
    assert not (tmp_path / "reference").exists()


def test_too_few_fidelity_images_are_refused(tmp_path):
    small = _images(tmp_path / "small", n=N - 1)
    with pytest.raises(ValueError, match="at least 200"):
        measure_fidelity(
            _request(tmp_path, _classifier(tmp_path / "m.onnx"), fidelity_images=small)
        )


def test_no_preprocessing_is_assumed(tmp_path):
    with pytest.raises(ValueError, match="none is assumed"):
        measure_fidelity(_request(tmp_path, _classifier(tmp_path / "m.onnx"), preprocessing=None))


# --- the command, in a project ---------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch) -> Project:
    root = tmp_path / "proj"
    _classifier(root / "models" / "m.onnx")
    _images(root / "images" / "fidelity")
    protocol = root / ".calbredge" / "protocol.yaml"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(
        yaml.safe_dump(
            {
                "protocol_version": "1.0",
                "warmup_iterations": 1,
                "measurement_iterations": 2,
                "batch_size": 1,
                "input_shape": [1, 3, SIZE, SIZE],
            }
        )
    )
    written = Project(
        root=root,
        model="models/m.onnx",
        protocol=".calbredge/protocol.yaml",
        policy=None,
        targets=(Target("tensorrt-fp16"),),
        preprocessing=CLASSIFIER_SPEC,
        fidelity_images="images/fidelity",
        fidelity={"task": "classifier"},
    )
    write_project(written, comment="# kept\n")
    monkeypatch.chdir(root)
    return written


def _fidelity(*args: str):
    return CliRunner().invoke(cli.main, ["fidelity", *args])


def test_the_command_measures_the_project_and_points_it_at_the_evidence(project, tmp_path):
    result = _fidelity("--reference-cache", str(tmp_path / "reference"))
    assert result.exit_code == 0, result.output
    path = project.root / ".calbredge" / "fidelity" / "tensorrt-fp16.json"
    evidence = load_fidelity_evidence(path)
    assert isinstance(evidence, FidelityEvidence)
    assert json.loads(path.read_text())["input_casts"] == {
        "images": {"given": "float32", "taken": "float32", "cast": False}
    }
    assert f"Image set       {evidence.reference.image_set_digest}" in result.output
    updated = read_project(project.file)
    assert updated.fidelity_evidence == ".calbredge/fidelity/tensorrt-fp16.json"
    assert project.file.read_text().endswith("# kept\n")
    loaded = FakeTensorRT.instances[0].loaded_with
    assert loaded is not None
    loaded_shape = loaded["input_shape"]
    assert list(loaded_shape) == [1, 3, SIZE, SIZE]


def test_flags_override_the_project(project, tmp_path):
    output = tmp_path / "elsewhere.json"
    result = _fidelity("--reference-cache", str(tmp_path / "reference"), "--output", str(output))
    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert read_project(project.file).fidelity_evidence is None  # outside the project


def test_detector_flags_need_the_detector_task(project):
    result = _fidelity("--nms-iou", "0.45")
    assert result.exit_code == 2
    assert "for yolov8_detector only" in result.output


def test_a_detector_needs_every_parameter(project):
    result = _fidelity("--task", "yolov8_detector", "--nms-iou", "0.45")
    assert result.exit_code == 2
    assert "--score-threshold" in result.output
    assert "--presence-min-images" in result.output


def test_outside_a_project_everything_is_a_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _fidelity("--model", str(_classifier(tmp_path / "m.onnx")))
    assert result.exit_code == 2
    assert "--runtime" in result.output


def test_a_refusal_is_an_error_not_a_traceback(project, tmp_path):
    result = _fidelity("--runtime", "rknn-fp16", "--reference-cache", str(tmp_path / "r"))
    assert result.exit_code == 1
    assert "TensorRT candidates" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
