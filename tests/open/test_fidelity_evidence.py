"""Tests for the fidelity evidence schema (protocol/calbredge_protocol/fidelity_evidence.py).

The schema checks types, ranges and that the method and metrics fit the task; whether the
values are the reference's and the metrics', and the policy's, is checked by whoever reads the
evidence, not by the schema. ``classifier_evidence`` and ``detector_evidence`` build valid
evidence for other tests to use.
"""

import copy
import json

import pytest
from calbredge_protocol.fidelity_evidence import (
    ClassifierMethod,
    DetectorMethod,
    FidelityEvidence,
    FidelityEvidenceError,
    ReferenceFields,
    load_fidelity_evidence,
)
from pydantic import ValidationError

pytestmark = pytest.mark.unit

MODEL = "1" * 64
BUILD = "c" * 64
IMAGE_SET = "d" * 64


def _reference() -> dict:
    return {
        "model_hash": MODEL,
        "image_set_digest": IMAGE_SET,
        "onnxruntime_distribution": "onnxruntime",
        "onnxruntime_version": "1.23.2",
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "ORT_DISABLE_ALL",
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "decoder": {"pillow": "12.3.0", "libjpeg": "6.2", "libjpeg_turbo": "3.0.1"},
    }


def classifier_evidence(**changes) -> dict:
    evidence = {
        "fidelity_evidence_schema_version": "1.0",
        "task": "classifier",
        "model_hash": MODEL,
        "runtime": "tensorrt-fp16",
        "build_key": BUILD,
        "calibration_digest": None,
        "n": 500,
        "input_casts": {"images": {"given": "float32", "taken": "float32", "cast": False}},
        "reference": _reference(),
        "method": {"top_k": 5, "tie_rule": "ties_never_favour_candidate"},
        "metrics": {"top1_agreement": 0.99, "top5_containment": 0.999},
    }
    return {**evidence, **changes}


def detector_evidence(**changes) -> dict:
    evidence = classifier_evidence(
        task="yolov8_detector",
        method={
            "decoder": "yolov8",
            "box_format": "cxcywh",
            "score_threshold": 0.25,
            "score_comparison": "above",
            "nms": "per_class",
            "nms_iou": 0.45,
            "nms_suppresses": "above",
            "detection_cap": "none",
            "match_iou": 0.5,
            "match_comparison": "at_least",
            "ap_method": "all_point",
            "degenerate_boxes": "excluded",
            "presence_min_images": 5,
        },
        metrics={
            "map50": 0.95,
            "missing_classes": [],
            "reference_degenerate": 0,
            "candidate_degenerate": 0,
        },
    )
    return {**evidence, **changes}


def test_classifier_and_detector_evidence_validate():
    classifier = FidelityEvidence.model_validate(classifier_evidence())
    detector = FidelityEvidence.model_validate(detector_evidence())
    assert isinstance(classifier.method, ClassifierMethod)
    assert isinstance(detector.method, DetectorMethod)
    assert isinstance(classifier.reference, ReferenceFields)


def test_null_metrics_are_allowed():
    top5 = classifier_evidence(metrics={"top1_agreement": 0.99, "top5_containment": None})
    background = detector_evidence(metrics={**detector_evidence()["metrics"], "map50": None})
    assert FidelityEvidence.model_validate(top5).metrics.top5_containment is None  # type: ignore[union-attr]
    assert FidelityEvidence.model_validate(background).metrics.map50 is None  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "evidence",
    [
        # A classifier's method and metrics under the detector task, and the reverse.
        classifier_evidence(task="yolov8_detector"),
        detector_evidence(task="classifier"),
        detector_evidence(method=classifier_evidence()["method"]),
        detector_evidence(metrics=classifier_evidence()["metrics"]),
    ],
)
def test_method_and_metrics_must_fit_the_task(evidence):
    with pytest.raises(ValidationError):
        FidelityEvidence.model_validate(evidence)


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "segmentation"},
        {"task": "multi_label_classifier"},
        {"fidelity_evidence_schema_version": "2.0"},
        {"model_hash": "not-a-digest"},
        {"build_key": None},
        {"runtime": "TensorRT FP16"},
        {"n": 0},
        {"metrics": {"top1_agreement": 1.01, "top5_containment": 0.9}},
        {"metrics": {"top1_agreement": -0.01, "top5_containment": 0.9}},
        {"metrics": {"top1_agreement": float("nan"), "top5_containment": 0.9}},
        {"evaluated_at": "2026-11-25T12:00:00"},
        {"unexpected": 1},
    ],
)
def test_out_of_range_or_unknown_fields_are_refused(changes):
    with pytest.raises(ValidationError):
        FidelityEvidence.model_validate(classifier_evidence(**changes))


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        ("reference", {"intra_op_num_threads": 0}),
        ("reference", {"execution_provider": ""}),
        ("reference", {"decoder": {"pillow": "12.3.0", "libjpeg": "6.2"}}),
        ("method", {"score_threshold": 1.0}),
        ("method", {"nms_iou": 0.0}),
        ("method", {"presence_min_images": 0}),
        ("metrics", {"missing_classes": [3, 1]}),
        ("metrics", {"missing_classes": [1, 1]}),
        ("metrics", {"missing_classes": [-1]}),
        ("metrics", {"candidate_degenerate": -1}),
        ("metrics", {"reference_degenerate": None}),
        ("method", {"degenerate_boxes": ""}),
    ],
)
def test_nested_fields_are_checked(section, changes):
    evidence = detector_evidence()
    evidence[section] = {**evidence[section], **changes}
    with pytest.raises(ValidationError):
        FidelityEvidence.model_validate(evidence)


@pytest.mark.parametrize(
    "path",
    [
        ("reference", "onnxruntime_version"),
        ("reference", "onnxruntime_distribution"),
        ("reference", "image_set_digest"),
        ("method", "score_threshold"),
        ("method", "degenerate_boxes"),
        ("metrics", "map50"),
        ("build_key",),
    ],
)
def test_the_digest_changes_with_any_field(path):
    base = detector_evidence()
    changed = copy.deepcopy(base)
    target = changed
    for key in path[:-1]:
        target = target[key]
    value = target[path[-1]]
    target[path[-1]] = (
        value + 0.01 if isinstance(value, float) else "e" * 64 if len(value) == 64 else value + "x"
    )
    assert (
        FidelityEvidence.model_validate(base).digest
        != FidelityEvidence.model_validate(changed).digest
    )


def test_an_fp16_input_records_its_cast():
    casts = {"images": {"given": "float32", "taken": "float16", "cast": True}}
    evidence = FidelityEvidence.model_validate(detector_evidence(input_casts=casts))
    assert evidence.input_casts["images"].cast is True
    assert evidence.model_dump(mode="json")["input_casts"] == casts
    assert evidence.digest != FidelityEvidence.model_validate(detector_evidence()).digest


@pytest.mark.parametrize(
    "casts",
    [
        {},  # every input is recorded
        {"images": {"given": "float32", "taken": "float16", "cast": False}},
        {"images": {"given": "float32", "taken": "float32", "cast": True}},
        {"images": {"given": "float32", "taken": "float32"}},
        {"": {"given": "float32", "taken": "float32", "cast": False}},
    ],
)
def test_input_casts_must_say_what_was_cast(casts):
    with pytest.raises(ValidationError):
        FidelityEvidence.model_validate(classifier_evidence(input_casts=casts))


def test_the_digest_ignores_formatting(tmp_path):
    as_json = tmp_path / "a.json"
    as_json.write_text(json.dumps(classifier_evidence(), indent=4, sort_keys=True))
    reordered = dict(reversed(list(classifier_evidence().items())))
    as_yaml = tmp_path / "b.yaml"
    as_yaml.write_text(json.dumps(reordered))
    assert load_fidelity_evidence(as_json).digest == load_fidelity_evidence(as_yaml).digest


def test_an_unreadable_or_invalid_file_is_refused(tmp_path):
    with pytest.raises(FidelityEvidenceError, match="could not read"):
        load_fidelity_evidence(tmp_path / "absent.yaml")
    listed = tmp_path / "list.yaml"
    listed.write_text("- 1\n")
    with pytest.raises(FidelityEvidenceError, match="must be a mapping"):
        load_fidelity_evidence(listed)
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(classifier_evidence(n=0)))
    with pytest.raises(FidelityEvidenceError, match="invalid fidelity evidence"):
        load_fidelity_evidence(invalid)
