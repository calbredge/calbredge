"""Tests for the fidelity metrics (protocol/calbredge_protocol/fidelity_metrics.py).

Every output here is constructed, so each figure can be worked out by hand: the classifier's
top-1 agreement and top-5 containment, ties included; and the YOLOv8 decode, its NMS, the
matching at IoU 0.5, mAP@0.5 and the class-presence floor. The collapsed-class-score case (the
candidate's boxes intact and its class scores zero) and an all-background set are among them.
"""

import json

import numpy as np
import pytest
from calbredge_protocol.fidelity_metrics import (
    CLASSIFIER,
    YOLOV8_DETECTOR,
    ClassifierFidelity,
    DetectionFidelity,
    DetectionParameters,
    FidelityMetricsError,
    classifier_fidelity,
    decode_yolov8,
    detection_fidelity,
    exclude_degenerate,
    measure,
    refuse_task,
)

pytestmark = pytest.mark.unit

CLASSES = 10
ANCHORS = 32
PARAMS = DetectionParameters(score_threshold=0.25, nms_iou=0.45, presence_min_images=1)


# --- helpers ----------------------------------------------------------------------------------


def _scores(top: list[int], classes: int = CLASSES) -> np.ndarray:
    """Logits of shape (1, classes) ranking ``top`` first, in order, the rest below."""
    scores = np.zeros(classes, dtype=np.float32)
    for rank, class_id in enumerate(top):
        scores[class_id] = float(len(top) - rank)
    return scores[np.newaxis]


def _set(*images: np.ndarray) -> list[tuple[np.ndarray, ...]]:
    return [(image,) for image in images]


def _head(*detections: tuple[float, float, float, float, int, float], classes: int = 3):
    """A YOLOv8 head (1, 4 + classes, ANCHORS): one anchor per (cx, cy, w, h, class, score),
    every other anchor's scores zero."""
    raw = np.zeros((4 + classes, ANCHORS), dtype=np.float32)
    raw[:4] = 1.0
    for anchor, (cx, cy, w, h, class_id, score) in enumerate(detections):
        raw[:4, anchor] = (cx, cy, w, h)
        raw[4 + class_id, anchor] = score
    return raw[np.newaxis]


# --- the task ---------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["multi_label_classifier", "segmentation", "other", "detector"])
def test_a_task_other_than_the_two_is_refused_as_results_only(task):
    with pytest.raises(FidelityMetricsError, match="results-only"):
        refuse_task(task)
    with pytest.raises(FidelityMetricsError, match="results-only"):
        measure(task, _set(_scores([0])), _set(_scores([0])))


def test_the_task_is_never_inferred_from_the_shape():
    # A (1, 84, 8400)-like output declared a classifier is measured as one and refused for its
    # shape, not decoded as a detector.
    head = _head((5, 5, 2, 2, 0, 0.9))
    with pytest.raises(FidelityMetricsError, match=r"not \(1, classes\)"):
        measure(CLASSIFIER, _set(head), _set(head))


def test_a_detector_needs_its_declared_parameters():
    head = _head((5, 5, 2, 2, 0, 0.9))
    with pytest.raises(FidelityMetricsError, match="none has a default"):
        measure(YOLOV8_DETECTOR, _set(head), _set(head))


def test_a_classifier_takes_no_detection_parameters():
    with pytest.raises(FidelityMetricsError, match="no detection parameters"):
        measure(CLASSIFIER, _set(_scores([0])), _set(_scores([0])), PARAMS)


def test_measure_dispatches_on_the_declared_task():
    classified = measure(CLASSIFIER, _set(_scores([1])), _set(_scores([1])))
    assert isinstance(classified, ClassifierFidelity)
    assert classified.top1_agreement == 1.0
    head = _head((5, 5, 2, 2, 0, 0.9))
    detected = measure(YOLOV8_DETECTOR, _set(head), _set(head), PARAMS)
    assert isinstance(detected, DetectionFidelity)
    assert detected.map50 == 1.0


# --- classifiers ------------------------------------------------------------------------------


def test_identical_scores_agree_and_contain():
    images = _set(_scores([3]), _scores([7]))
    result = classifier_fidelity(images, images)
    assert (result.n, result.classes) == (2, CLASSES)
    assert result.top1_agreement == 1.0
    assert result.top5_containment == 1.0


def test_logits_and_softmax_give_the_same_figures():
    rng = np.random.default_rng(0)
    logits = [rng.normal(size=(1, CLASSES)).astype(np.float32) for _ in range(20)]
    softmax = [np.exp(x) / np.exp(x).sum() for x in logits]
    candidate = _set(*(x + rng.normal(scale=0.5, size=x.shape) for x in logits))
    as_logits = classifier_fidelity(candidate, _set(*logits))
    as_softmax = classifier_fidelity(candidate, _set(*softmax))
    assert as_logits.top1_agreement == as_softmax.top1_agreement
    assert as_logits.top5_containment == as_softmax.top5_containment


def test_top1_and_top5_over_the_set():
    reference = _set(_scores([0]), _scores([1]), _scores([2]), _scores([3]))
    candidate = _set(
        _scores([0]),  # agrees
        _scores([9, 8, 7, 6, 1]),  # the reference's class fifth: contained, not agreeing
        _scores([9, 8, 7, 6, 5, 2]),  # sixth: neither
        _scores([3, 0]),  # agrees
    )
    result = classifier_fidelity(candidate, reference)
    assert [i.top1_agrees for i in result.images] == [True, False, False, True]
    assert [i.top5_contains for i in result.images] == [True, True, False, True]
    assert result.top1_agreement == 0.5
    assert result.top5_containment == 0.75
    assert result.images[1].candidate_top1 == 9
    assert result.images[1].reference_top1 == 1


def test_collapsed_class_scores_neither_agree_nor_contain():
    # Every class at one value: argmax would say class 0, which is the reference's here.
    reference = _set(_scores([0]), _scores([0]))
    collapsed = np.zeros((1, CLASSES), dtype=np.float32)
    result = classifier_fidelity(_set(collapsed, collapsed), reference)
    assert result.top1_agreement == 0.0
    assert result.top5_containment == 0.0
    assert result.candidate_top1_ties == 2
    assert all(i.candidate_top1 is None for i in result.images)


def test_a_tie_at_the_candidates_top_is_not_agreement():
    candidate = np.zeros((1, CLASSES), dtype=np.float32)
    candidate[0, [2, 5]] = 1.0
    result = classifier_fidelity(_set(candidate), _set(_scores([2])))
    assert not result.images[0].top1_agrees
    assert result.images[0].top5_contains
    assert result.candidate_top1_ties == 1


def test_a_tie_across_the_fifth_place_is_not_containment():
    # The reference's class 0 ties with class 5 for fifth: six classes score at least as high.
    candidate = np.zeros((1, CLASSES), dtype=np.float32)
    candidate[0, [9, 8, 7, 6]] = [9, 8, 7, 6]
    candidate[0, [0, 5]] = 1.0
    result = classifier_fidelity(_set(candidate), _set(_scores([0])))
    assert result.images[0].top5_contains is False


def test_a_tie_at_the_references_top_is_counted_and_never_agrees():
    tied = np.zeros((1, CLASSES), dtype=np.float32)
    tied[0, [1, 4]] = 1.0
    result = classifier_fidelity(_set(_scores([1])), _set(tied))
    assert result.reference_top1_ties == 1
    assert result.images[0].reference_top1 is None
    assert not result.images[0].top1_agrees
    assert not result.images[0].top5_contains


def test_top5_is_null_for_five_classes_or_fewer():
    images = _set(_scores([2], classes=5))
    result = classifier_fidelity(images, images)
    assert result.top5_containment is None
    assert result.images[0].top5_contains is None
    assert result.top1_agreement == 1.0
    six = _set(_scores([2], classes=6))
    assert classifier_fidelity(six, six).top5_containment == 1.0


def test_a_non_finite_candidate_is_measured_and_counted():
    nan = _scores([0])
    nan[0, 3] = np.nan
    result = classifier_fidelity(_set(nan, _scores([1])), _set(_scores([0]), _scores([1])))
    assert result.candidate_nonfinite_images == 1
    assert not result.images[0].candidate_finite
    assert not result.images[0].top1_agrees
    assert not result.images[0].top5_contains
    assert result.top1_agreement == 0.5


def test_a_non_finite_reference_is_refused():
    nan = _scores([0])
    nan[0, 3] = np.inf
    with pytest.raises(FidelityMetricsError, match="non-finite"):
        classifier_fidelity(_set(_scores([0])), _set(nan))


def test_an_fp16_candidate_is_measured():
    reference = _set(_scores([4]))
    result = classifier_fidelity(_set(_scores([4]).astype(np.float16)), reference)
    assert result.top1_agreement == 1.0


@pytest.mark.parametrize(
    ("candidate", "reference", "match"),
    [
        (_set(_scores([0])), [], "no images"),
        (_set(_scores([0])), _set(_scores([0]), _scores([0])), "1 images, the reference 2"),
        (_set(_scores([0], classes=11)), _set(_scores([0])), "shapes"),
        ([(_scores([0]), _scores([0]))], [(_scores([0]), _scores([0]))], "has 2 outputs"),
        (_set(_scores([0])[0]), _set(_scores([0])[0]), r"not \(1, classes\)"),
        (_set(np.zeros((1, 1))), _set(np.zeros((1, 1))), "at least two"),
        (
            _set(_scores([0]), _scores([0], classes=12)),
            _set(_scores([0]), _scores([0], classes=12)),
            "12 classes, image 0's 10",
        ),
    ],
)
def test_outputs_that_dont_fit_a_classifier_are_refused(candidate, reference, match):
    with pytest.raises(FidelityMetricsError, match=match):
        classifier_fidelity(candidate, reference)


def test_the_classifier_record_is_json():
    images = _set(_scores([3]), _scores([7]))
    record = classifier_fidelity(images, images).record()
    record = json.loads(json.dumps(record))
    assert record["task"] == CLASSIFIER
    assert record["top_k"] == 5
    assert record["tie_rule"] == "ties_never_favour_candidate"
    assert len(record["images"]) == 2


# --- the YOLOv8 decode ------------------------------------------------------------------------


def test_the_decode_reads_centre_width_height_and_the_top_class():
    raw = _head((10, 20, 4, 6, 2, 0.8))[0]
    raw[4 + 1, 0] = 0.5  # a lower score for another class on the same anchor
    found = decode_yolov8(raw, PARAMS)
    assert len(found) == 1
    assert found.boxes[0].tolist() == [8.0, 17.0, 12.0, 23.0]
    assert found.classes.tolist() == [2]
    assert found.scores[0] == pytest.approx(0.8)


def test_a_score_at_the_threshold_is_not_kept():
    params = DetectionParameters(score_threshold=0.5, nms_iou=0.45, presence_min_images=1)
    raw = _head((5, 5, 2, 2, 0, 0.5), (20, 20, 2, 2, 0, 0.5))[0].astype(np.float64)
    raw[4, 1] = 0.5000001
    assert decode_yolov8(raw, params).scores.tolist() == [0.5000001]


def test_nms_suppresses_above_the_iou_and_keeps_at_it():
    # [0, 0, 10, 10] and [5, 0, 15, 10] overlap at IoU exactly 1/3.
    raw = _head((5, 5, 10, 10, 0, 0.9), (10, 5, 10, 10, 0, 0.8))[0].astype(np.float64)
    raw[4, 0], raw[4, 1] = 0.9, 0.8
    below = DetectionParameters(score_threshold=0.25, nms_iou=0.3, presence_min_images=1)
    at = DetectionParameters(score_threshold=0.25, nms_iou=50 / 150, presence_min_images=1)
    assert decode_yolov8(raw, below).scores.tolist() == [0.9]
    assert decode_yolov8(raw, at).scores.tolist() == [0.9, 0.8]


def test_nms_runs_per_class():
    same_box = ((5, 5, 10, 10, 0, 0.9), (5, 5, 10, 10, 1, 0.8), (5, 5, 10, 10, 0, 0.7))
    found = decode_yolov8(_head(*same_box)[0], PARAMS)
    assert sorted(found.classes.tolist()) == [0, 1]


def test_the_decode_is_highest_score_first_and_stable_on_ties():
    raw = _head((5, 5, 2, 2, 0, 0.6), (50, 50, 2, 2, 1, 0.9), (90, 90, 2, 2, 2, 0.6))[0]
    found = decode_yolov8(raw, PARAMS)
    assert found.classes.tolist() == [1, 0, 2]


def test_nan_scores_are_never_detections():
    raw = _head((5, 5, 2, 2, 0, 0.9))[0]
    raw[4:, 1:] = np.nan
    assert len(decode_yolov8(raw, PARAMS)) == 1


# --- detector fidelity ------------------------------------------------------------------------


def test_identical_detections_score_one():
    images = _set(
        _head((10, 10, 4, 4, 0, 0.9), (40, 40, 6, 6, 1, 0.7)),
        _head((20, 20, 4, 4, 2, 0.8)),
    )
    result = detection_fidelity(images, images, PARAMS)
    assert result.map50 == 1.0
    assert result.missing_classes == ()
    assert (result.reference_detections, result.candidate_detections) == (3, 3)
    assert [i.matched for i in result.images] == [2, 1]
    assert [c.ap for c in result.per_class] == [1.0, 1.0, 1.0]


def test_an_identical_copy_with_zero_area_boxes_scores_one():
    """A zero-width or zero-height box can't match itself (its IoU is 0), so it is excluded on
    both sides and counted, and an identical copy still scores mAP 1.0."""
    images = _set(
        _head((10, 10, 4, 4, 0, 0.9), (30, 30, 0, 5, 0, 0.8), (60, 60, 5, 0, 1, 0.7)),
        _head((20, 20, 4, 4, 2, 0.8), (50, 50, 0, 0, 2, 0.6)),
    )
    result = detection_fidelity(images, images, PARAMS)
    assert result.map50 == 1.0
    assert result.missing_classes == ()
    assert (result.reference_detections, result.candidate_detections) == (2, 2)
    assert (result.reference_degenerate, result.candidate_degenerate) == (3, 3)
    assert [(i.reference_degenerate, i.candidate_degenerate) for i in result.images] == [
        (2, 2),
        (1, 1),
    ]
    assert [i.matched for i in result.images] == [1, 1]


def test_degenerate_boxes_are_excluded_per_side():
    """Only boxes with a positive width and height are scored: a candidate whose boxes collapse
    to zero area matches nothing, and a class only it sees as degenerate is still missing."""
    reference = _head((10, 10, 4, 4, 0, 0.9), (40, 40, 6, 6, 1, 0.7))
    candidate = _head((10, 10, 0, 4, 0, 0.9), (40, 40, 6, 6, 1, 0.7))
    result = detection_fidelity(_set(candidate), _set(reference), PARAMS)
    assert (result.reference_degenerate, result.candidate_degenerate) == (0, 1)
    assert (result.reference_detections, result.candidate_detections) == (2, 1)
    assert [c.ap for c in result.per_class] == [0.0, 1.0]
    assert result.map50 == 0.5
    assert result.missing_classes == (0,)


@pytest.mark.parametrize(
    ("w", "h"), [(0.0, 4.0), (4.0, 0.0), (-2.0, 4.0), (np.nan, 4.0), (4.0, np.inf)]
)
def test_a_box_without_a_positive_finite_width_and_height_is_degenerate(w, h):
    found = decode_yolov8(_head((10, 10, 4, 4, 0, 0.9), (50, 50, w, h, 1, 0.8))[0], PARAMS)
    kept, excluded = exclude_degenerate(found)
    assert excluded == 1
    assert kept.classes.tolist() == [0]


def test_collapsed_class_scores_score_zero_and_miss_every_class():
    # The candidate's boxes are intact and its class scores are zero: the fused-head INT8
    # collapse that whole-tensor comparisons missed.
    reference = _head((10, 10, 4, 4, 0, 0.9), (40, 40, 6, 6, 1, 0.7))
    collapsed = reference.copy()
    collapsed[0, 4:] = 0.0
    result = detection_fidelity(_set(collapsed, collapsed), _set(reference, reference), PARAMS)
    assert result.candidate_detections == 0
    assert result.map50 == 0.0
    assert result.missing_classes == (0, 1)
    assert [(c.reference_images, c.candidate_images) for c in result.per_class] == [
        (2, 0),
        (2, 0),
    ]


def test_an_all_background_set_has_no_map():
    background = _head()
    result = detection_fidelity(_set(background, background), _set(background, background), PARAMS)
    assert result.map50 is None
    assert result.reference_detections == 0
    assert result.candidate_detections == 0
    assert result.missing_classes == ()
    assert result.per_class == ()


def test_detections_on_an_all_background_reference_are_counted_without_an_ap():
    spurious = _head((10, 10, 4, 4, 2, 0.9))
    result = detection_fidelity(_set(spurious), _set(_head()), PARAMS)
    assert result.map50 is None
    assert result.candidate_detections == 1
    assert [
        (c.class_id, c.reference_images, c.candidate_images, c.ap) for c in result.per_class
    ] == [(2, 0, 1, None)]


def test_a_match_needs_iou_half_or_more_and_the_same_class():
    reference = _set(_head((5, 5, 10, 10, 0, 0.9)))
    half = _set(_head((5, 10, 10, 20, 0, 0.9)))  # IoU exactly 0.5
    under = _set(_head((5, 10.5, 10, 21, 0, 0.9)))  # IoU 100 / 210
    other_class = _set(_head((5, 5, 10, 10, 1, 0.9)))
    assert detection_fidelity(half, reference, PARAMS).map50 == 1.0
    assert detection_fidelity(under, reference, PARAMS).map50 == 0.0
    wrong = detection_fidelity(other_class, reference, PARAMS)
    assert wrong.map50 == 0.0
    assert wrong.images[0].matched == 0


def test_each_reference_detection_matches_one_candidate_detection():
    reference = _set(_head((5, 5, 10, 10, 0, 0.9)))
    # Two near-duplicate candidate boxes (IoU 100 / 105), both kept by an NMS IoU of 0.99.
    params = DetectionParameters(score_threshold=0.25, nms_iou=0.99, presence_min_images=1)
    duplicates = _set(_head((5, 5, 10, 10, 0, 0.9), (5, 5, 10, 10.5, 0, 0.8)))
    result = detection_fidelity(duplicates, reference, params)
    assert result.images[0].matched == 1
    # Precision 1 at recall 1, then a false positive: AP stays 1.
    assert result.map50 == 1.0


def test_map50_by_hand():
    # Class 0: two reference detections. The candidate's highest-scoring class-0 detection is a
    # false positive (0.9), then one true positive (0.8): recall 0.5 at precision 0.5, AP 0.25.
    # Class 1: found exactly, AP 1. mAP = 0.625.
    reference = _set(
        _head((10, 10, 4, 4, 0, 0.9), (60, 60, 4, 4, 1, 0.9)),
        _head((30, 30, 4, 4, 0, 0.9)),
    )
    candidate = _set(
        _head((90, 90, 4, 4, 0, 0.9), (60, 60, 4, 4, 1, 0.9)),
        _head((30, 30, 4, 4, 0, 0.8)),
    )
    result = detection_fidelity(candidate, reference, PARAMS)
    assert [c.ap for c in result.per_class] == [pytest.approx(0.25), 1.0]
    assert result.map50 == pytest.approx(0.625)
    assert [i.matched for i in result.images] == [1, 1]


def test_the_presence_floor_counts_images_against_the_declared_floor():
    reference = _set(
        _head((10, 10, 4, 4, 0, 0.9), (50, 50, 4, 4, 1, 0.9)),
        _head((10, 10, 4, 4, 0, 0.9)),
        _head((10, 10, 4, 4, 0, 0.9)),
    )
    # The candidate finds class 1 but never class 0.
    candidate = _set(_head((50, 50, 4, 4, 1, 0.9)), _head(), _head())

    def missing(k):
        params = DetectionParameters(score_threshold=0.25, nms_iou=0.45, presence_min_images=k)
        return detection_fidelity(candidate, reference, params).missing_classes

    assert missing(1) == (0,)
    assert missing(3) == (0,)
    assert missing(4) == ()


def test_an_fp16_candidate_is_decoded():
    images = _set(_head((10, 10, 4, 4, 0, 0.9)))
    result = detection_fidelity(_set(images[0][0].astype(np.float16)), images, PARAMS)
    assert result.map50 == 1.0


@pytest.mark.parametrize(
    ("candidate", "reference", "match"),
    [
        # A segmentation head: detections plus mask prototypes.
        (
            [(_head(), np.zeros((1, 32, 8, 8)))],
            [(_head(), np.zeros((1, 32, 8, 8)))],
            "results-only",
        ),
        (_set(np.swapaxes(_head(), 1, 2)), _set(np.swapaxes(_head(), 1, 2)), "more anchors"),
        (_set(_head()[0]), _set(_head()[0]), "more anchors"),
        (_set(_head(classes=3)), _set(_head(classes=4)), "shapes"),
        (
            _set(_head(), _head(classes=4)),
            _set(_head(), _head(classes=4)),
            "4 classes, image 0's 3",
        ),
    ],
)
def test_outputs_that_dont_fit_a_yolov8_detector_are_refused(candidate, reference, match):
    with pytest.raises(FidelityMetricsError, match=match):
        detection_fidelity(candidate, reference, PARAMS)


def test_a_non_finite_reference_head_is_refused():
    reference = _head((10, 10, 4, 4, 0, 0.9))
    reference[0, 0, 5] = np.nan
    with pytest.raises(FidelityMetricsError, match="non-finite"):
        detection_fidelity(_set(_head()), _set(reference), PARAMS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"score_threshold": 0.0, "nms_iou": 0.45, "presence_min_images": 1},
        {"score_threshold": 1.0, "nms_iou": 0.45, "presence_min_images": 1},
        {"score_threshold": 0.25, "nms_iou": 0.0, "presence_min_images": 1},
        {"score_threshold": 0.25, "nms_iou": 1.0, "presence_min_images": 1},
        {"score_threshold": "0.25", "nms_iou": 0.45, "presence_min_images": 1},
        {"score_threshold": True, "nms_iou": 0.45, "presence_min_images": 1},
        {"score_threshold": 0.25, "nms_iou": 0.45, "presence_min_images": 0},
        {"score_threshold": 0.25, "nms_iou": 0.45, "presence_min_images": 1.5},
        {"score_threshold": 0.25, "nms_iou": 0.45, "presence_min_images": True},
    ],
)
def test_parameters_out_of_range_are_refused(kwargs):
    with pytest.raises(FidelityMetricsError):
        DetectionParameters(**kwargs)


def test_the_detector_record_is_json_and_carries_the_parameters():
    images = _set(_head((10, 10, 4, 4, 0, 0.9)))
    record = detection_fidelity(images, images, PARAMS).record()
    record = json.loads(json.dumps(record))
    assert record["task"] == YOLOV8_DETECTOR
    assert record["parameters"] == {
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
        "presence_min_images": 1,
    }
    assert record["images"][0]["reference_classes"] == [0]
