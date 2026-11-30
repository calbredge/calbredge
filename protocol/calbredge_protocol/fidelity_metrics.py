"""Fidelity metrics: how closely a candidate's outputs follow the FP32 reference's.

A candidate (a TensorRT or RKNN build) and the FP32 reference (fidelity_reference.py) are run
over the same fidelity image set, and this module compares their outputs, per image and over
the set. It only measures and records: it holds no thresholds and reaches no verdict, which the
gate does. `calbredge fidelity` (agent/calbredge/fidelity.py) calls it.

The task is declared by the user, never inferred from the outputs' shape. Two are measured:

- **``classifier``**, a single-label classifier: one output of one score per class, logits or
  softmax (the metrics depend only on the order of the scores, so either gives the same
  figures). Measured by top-1 agreement (the candidate's top class is the reference's) and
  top-5 containment (the reference's top class is among the candidate's five highest). A tie
  never counts in the candidate's favour: top-1 agrees only when each side has one top class,
  and the reference's top class is in the candidate's top five only when at most five classes
  score at least as high as it. So a candidate whose scores have collapsed to one value
  neither agrees nor contains. Top-5 containment is null for a model of five classes or fewer,
  where it can't fail.
- **``yolov8_detector``**, a YOLOv8-style detector: one output of shape (1, 4 + classes,
  anchors), each anchor a box as centre x, centre y, width and height, then one score per
  class. Both sides are decoded the same way: each anchor takes its highest-scoring class,
  anchors scoring above the declared score threshold are kept, and non-maximum suppression runs
  per class at the declared IoU, suppressing a box whose IoU with a higher-scoring one is above
  it. Every detection that survives is kept; there is no cap. A detection whose box has zero
  (or negative, or non-finite) width or height is then excluded on each side, and counted: its
  IoU with any box, itself included, is 0, so it could never match and would count as a false
  positive or a missed reference detection. The remaining candidate detections are scored
  against the remaining reference detections as if those were the ground truth: mAP@0.5
  (each class's average precision, all-point interpolation, averaged over the classes the
  reference detects; null when it detects none), and the class-presence floor (the classes the
  reference detects on at least the declared number of images that the candidate never
  detects). Boxes only.

Every other task (multi-label classifiers, segmentation masks, other output formats) is refused
as results-only. Each image's outputs are given as fidelity_reference.py holds them: in the
graph's output order, batch dimension included. A non-finite value in a reference output is
refused; one in a candidate output is measured (a classifier image with one neither agrees nor
contains, and is counted; a detector's NaN scores never clear the threshold).
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

CLASSIFIER = "classifier"
YOLOV8_DETECTOR = "yolov8_detector"
TASKS = (CLASSIFIER, YOLOV8_DETECTOR)
# Named so the refusal can say why; any other task is refused too.
RESULTS_ONLY_TASKS = ("multi_label_classifier", "segmentation", "other")
TOP_K = 5
MATCH_IOU = 0.5
AP_METHOD = "all_point"
NMS_METHOD = "per_class"
BOX_FORMAT = "cxcywh"
# The fixed comparisons, recorded with each result so a reader needn't know the code.
SCORE_COMPARISON = "above"  # an anchor is kept when its score is above the threshold
NMS_SUPPRESSES = "above"  # a box is suppressed when its IoU is above the NMS IoU
MATCH_COMPARISON = "at_least"  # a match needs IoU of MATCH_IOU or more
DETECTION_CAP = "none"  # every detection that survives NMS is kept
DEGENERATE_BOXES = "excluded"  # a zero-width or zero-height box is excluded on both sides
# A tie never counts in the candidate's favour (see classifier_fidelity).
TIE_RULE = "ties_never_favour_candidate"

Outputs = Sequence[Sequence[np.ndarray]]


class FidelityMetricsError(ValueError):
    """The outputs can't be measured: a results-only task, or outputs that don't fit the task."""


def refuse_task(task: str) -> None:
    """Refuse any task the metrics don't measure, as results-only."""
    if task in TASKS:
        return
    raise FidelityMetricsError(
        f"fidelity is measured for the tasks {', '.join(TASKS)}, not {task!r}: multi-label "
        "classifiers, segmentation masks and other output formats are results-only"
    )


def measure(
    task: str,
    candidate: Outputs,
    reference: Outputs,
    detection: "DetectionParameters | None" = None,
) -> "ClassifierFidelity | DetectionFidelity":
    """The metrics for the declared task. A detector needs its declared parameters."""
    refuse_task(task)
    if task == CLASSIFIER:
        if detection is not None:
            raise FidelityMetricsError("a classifier takes no detection parameters")
        return classifier_fidelity(candidate, reference)
    if detection is None:
        raise FidelityMetricsError(
            "a YOLOv8 detector's fidelity needs its declared score threshold, NMS IoU and "
            "presence floor; none has a default"
        )
    return detection_fidelity(candidate, reference, detection)


# --- Classifiers ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassifierImage:
    """One image: each side's top class (None on a tie, or a non-finite candidate) and the two
    metrics (top5_contains None when the model has five classes or fewer)."""

    reference_top1: int | None
    candidate_top1: int | None
    top1_agrees: bool
    top5_contains: bool | None
    candidate_finite: bool


@dataclass(frozen=True)
class ClassifierFidelity:
    """Top-1 agreement and top-5 containment over the set, with each image's."""

    n: int
    classes: int
    top1_agreement: float
    top5_containment: float | None
    reference_top1_ties: int
    candidate_top1_ties: int
    candidate_nonfinite_images: int
    images: tuple[ClassifierImage, ...]

    def record(self) -> dict[str, Any]:
        return {
            "task": CLASSIFIER,
            "top_k": TOP_K,
            "tie_rule": TIE_RULE,
            **asdict(self),
            "images": [asdict(i) for i in self.images],
        }


def classifier_fidelity(candidate: Outputs, reference: Outputs) -> ClassifierFidelity:
    """Top-1 agreement and top-5 containment of the candidate's scores with the reference's."""
    pairs = _pairs(candidate, reference)
    images: list[ClassifierImage] = []
    classes = None
    reference_ties = candidate_ties = nonfinite = 0
    for index, (cand_outputs, ref_outputs) in enumerate(pairs):
        cand = _class_scores(cand_outputs, index, "candidate")
        ref = _class_scores(ref_outputs, index, "reference")
        if classes is None:
            classes = ref.size
            if classes < 2:
                raise FidelityMetricsError(
                    f"a classifier's output has {classes} class; it needs at least two"
                )
        elif ref.size != classes:
            raise FidelityMetricsError(
                f"image {index}: the output has {ref.size} classes, image 0's {classes}"
            )
        _refuse_nonfinite(ref, index)
        ref_top1 = _unique_top1(ref)
        reference_ties += ref_top1 is None
        finite = bool(np.isfinite(cand).all())
        if not finite:
            nonfinite += 1
            cand_top1 = None
        else:
            cand_top1 = _unique_top1(cand)
            candidate_ties += cand_top1 is None
        agrees = ref_top1 is not None and cand_top1 == ref_top1
        contains: bool | None = None
        if classes > TOP_K:
            # The reference's class is in the candidate's top five when at most five classes,
            # itself included, score at least as high: a tie never helps the candidate.
            contains = (
                ref_top1 is not None
                and finite
                and int(np.count_nonzero(cand >= cand[ref_top1])) <= TOP_K
            )
        images.append(ClassifierImage(ref_top1, cand_top1, agrees, contains, finite))
    if classes is None:  # _pairs refuses an empty set; this narrows the type
        raise FidelityMetricsError("the reference holds no images")
    n = len(images)
    top5 = None if classes <= TOP_K else sum(bool(i.top5_contains) for i in images) / n
    return ClassifierFidelity(
        n=n,
        classes=classes,
        top1_agreement=sum(i.top1_agrees for i in images) / n,
        top5_containment=top5,
        reference_top1_ties=reference_ties,
        candidate_top1_ties=candidate_ties,
        candidate_nonfinite_images=nonfinite,
        images=tuple(images),
    )


def _class_scores(outputs: Sequence[np.ndarray], index: int, side: str) -> np.ndarray:
    if len(outputs) != 1:
        raise FidelityMetricsError(
            f"image {index}: the {side} has {len(outputs)} outputs; a single-label classifier "
            "has one"
        )
    scores = np.asarray(outputs[0], dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != 1:
        raise FidelityMetricsError(
            f"image {index}: the {side}'s output has shape {scores.shape}, not (1, classes); "
            "a single-label classifier gives one score per class"
        )
    return scores[0]


def _unique_top1(scores: np.ndarray) -> int | None:
    top = np.flatnonzero(scores == scores.max())
    return int(top[0]) if top.size == 1 else None


# --- YOLOv8 detectors -------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionParameters:
    """The declared decoding and presence parameters; none has a default.

    score_threshold: an anchor is kept when its top class score is above it.
    nms_iou: NMS suppresses a box whose IoU with a higher-scoring box of its class is above it.
    presence_min_images: a class the reference detects on at least this many images must be
    detected by the candidate on at least one.
    """

    score_threshold: float
    nms_iou: float
    presence_min_images: int

    def __post_init__(self) -> None:
        for name in ("score_threshold", "nms_iou"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise FidelityMetricsError(f"{name} must be a number, not {value!r}")
            if not 0.0 < float(value) < 1.0:
                raise FidelityMetricsError(f"{name} must be above 0 and below 1, not {value}")
        k = self.presence_min_images
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise FidelityMetricsError(
                f"presence_min_images must be an integer of 1 or more, not {k!r}"
            )

    def record(self) -> dict[str, Any]:
        return {
            "decoder": "yolov8",
            "box_format": BOX_FORMAT,
            "score_threshold": float(self.score_threshold),
            "score_comparison": SCORE_COMPARISON,
            "nms": NMS_METHOD,
            "nms_iou": float(self.nms_iou),
            "nms_suppresses": NMS_SUPPRESSES,
            "detection_cap": DETECTION_CAP,
            "match_iou": MATCH_IOU,
            "match_comparison": MATCH_COMPARISON,
            "ap_method": AP_METHOD,
            "degenerate_boxes": DEGENERATE_BOXES,
            "presence_min_images": self.presence_min_images,
        }


@dataclass(frozen=True)
class Detections:
    """One image's decoded detections, highest score first: boxes as (x1, y1, x2, y2)."""

    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray

    def __len__(self) -> int:
        return int(self.scores.size)


@dataclass(frozen=True)
class DetectionImage:
    """One image: each side's detection count and classes, and the candidate's detections that
    match a reference detection of the same class at IoU 0.5 or more, after each side's
    degenerate boxes are excluded; and how many each side's were."""

    reference_detections: int
    candidate_detections: int
    matched: int
    reference_classes: tuple[int, ...]
    candidate_classes: tuple[int, ...]
    reference_degenerate: int
    candidate_degenerate: int


@dataclass(frozen=True)
class ClassPresence:
    """On how many images each side detects one class, and the class's AP (None when the
    reference never detects it)."""

    class_id: int
    reference_images: int
    candidate_images: int
    ap: float | None


@dataclass(frozen=True)
class DetectionFidelity:
    """mAP@0.5 against the reference's detections and the class-presence floor, with each
    image's counts and each class's. The detection counts are after the degenerate boxes are
    excluded; the degenerate counts are how many were, per side."""

    n: int
    classes: int
    parameters: DetectionParameters
    map50: float | None
    reference_detections: int
    candidate_detections: int
    reference_degenerate: int
    candidate_degenerate: int
    missing_classes: tuple[int, ...]
    per_class: tuple[ClassPresence, ...]
    images: tuple[DetectionImage, ...]

    def record(self) -> dict[str, Any]:
        return {
            "task": YOLOV8_DETECTOR,
            "n": self.n,
            "classes": self.classes,
            "parameters": self.parameters.record(),
            "map50": self.map50,
            "reference_detections": self.reference_detections,
            "candidate_detections": self.candidate_detections,
            "reference_degenerate": self.reference_degenerate,
            "candidate_degenerate": self.candidate_degenerate,
            "missing_classes": list(self.missing_classes),
            "per_class": [asdict(c) for c in self.per_class],
            "images": [
                {
                    **asdict(i),
                    "reference_classes": list(i.reference_classes),
                    "candidate_classes": list(i.candidate_classes),
                }
                for i in self.images
            ],
        }


def detection_fidelity(
    candidate: Outputs, reference: Outputs, parameters: DetectionParameters
) -> DetectionFidelity:
    """mAP@0.5 of the candidate's detections against the reference's, and the presence floor."""
    pairs = _pairs(candidate, reference)
    classes = None
    images: list[DetectionImage] = []
    # Per class: each candidate detection's (score, matched), and the reference's count.
    scored: dict[int, list[tuple[float, bool]]] = {}
    reference_count: dict[int, int] = {}
    reference_images: dict[int, int] = {}
    candidate_images: dict[int, int] = {}
    for index, (cand_outputs, ref_outputs) in enumerate(pairs):
        ref_raw = _yolov8_output(ref_outputs, index, "reference")
        cand_raw = _yolov8_output(cand_outputs, index, "candidate")
        if classes is None:
            classes = ref_raw.shape[0] - 4
        elif ref_raw.shape[0] - 4 != classes:
            raise FidelityMetricsError(
                f"image {index}: the output has {ref_raw.shape[0] - 4} classes, image 0's {classes}"
            )
        _refuse_nonfinite(ref_raw, index)
        ref, ref_degenerate = exclude_degenerate(decode_yolov8(ref_raw, parameters))
        cand, cand_degenerate = exclude_degenerate(decode_yolov8(cand_raw, parameters))
        matched = _match(cand, ref)
        for class_id, score, hit in zip(
            cand.classes.tolist(), cand.scores.tolist(), matched, strict=True
        ):
            scored.setdefault(class_id, []).append((score, hit))
        for class_id in ref.classes.tolist():
            reference_count[class_id] = reference_count.get(class_id, 0) + 1
        ref_classes = tuple(sorted(set(ref.classes.tolist())))
        cand_classes = tuple(sorted(set(cand.classes.tolist())))
        for class_id in ref_classes:
            reference_images[class_id] = reference_images.get(class_id, 0) + 1
        for class_id in cand_classes:
            candidate_images[class_id] = candidate_images.get(class_id, 0) + 1
        images.append(
            DetectionImage(
                len(ref),
                len(cand),
                sum(matched),
                ref_classes,
                cand_classes,
                ref_degenerate,
                cand_degenerate,
            )
        )
    if classes is None:  # _pairs refuses an empty set; this narrows the type
        raise FidelityMetricsError("the reference holds no images")
    per_class = tuple(
        ClassPresence(
            class_id=class_id,
            reference_images=reference_images.get(class_id, 0),
            candidate_images=candidate_images.get(class_id, 0),
            ap=(
                _average_precision(scored.get(class_id, []), reference_count[class_id])
                if class_id in reference_count
                else None
            ),
        )
        for class_id in sorted(set(reference_images) | set(candidate_images))
    )
    aps = [c.ap for c in per_class if c.ap is not None]
    missing = tuple(
        c.class_id
        for c in per_class
        if c.reference_images >= parameters.presence_min_images and c.candidate_images == 0
    )
    return DetectionFidelity(
        n=len(images),
        classes=classes,
        parameters=parameters,
        map50=sum(aps) / len(aps) if aps else None,
        reference_detections=sum(i.reference_detections for i in images),
        candidate_detections=sum(i.candidate_detections for i in images),
        reference_degenerate=sum(i.reference_degenerate for i in images),
        candidate_degenerate=sum(i.candidate_degenerate for i in images),
        missing_classes=missing,
        per_class=per_class,
        images=tuple(images),
    )


def decode_yolov8(raw: np.ndarray, parameters: DetectionParameters) -> Detections:
    """One image's YOLOv8 head, (4 + classes, anchors), as detections after per-class NMS."""
    raw = np.asarray(raw, dtype=np.float64)
    class_scores = raw[4:]
    best = class_scores.argmax(axis=0)
    score = class_scores[best, np.arange(raw.shape[1])]
    # A NaN score is never above the threshold, so it is never a detection.
    keep = np.flatnonzero(score > parameters.score_threshold)
    cx, cy, w, h = raw[:4, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    score, best = score[keep], best[keep]
    # Highest score first; equal scores in anchor order, so the decode is deterministic.
    order = np.argsort(-score, kind="stable")
    boxes, score, best = boxes[order], score[order], best[order]
    survivors = np.zeros(score.size, dtype=bool)
    for class_id in np.unique(best):
        members = np.flatnonzero(best == class_id)
        suppressed = np.zeros(members.size, dtype=bool)
        for i in range(members.size):
            if suppressed[i]:
                continue
            survivors[members[i]] = True
            rest = members[i + 1 :]
            suppressed[i + 1 :] |= _iou(boxes[members[i]], boxes[rest]) > parameters.nms_iou
    return Detections(boxes[survivors], score[survivors], best[survivors].astype(np.int64))


def exclude_degenerate(found: Detections) -> tuple[Detections, int]:
    """The detections whose box has a positive, finite width and height, and how many did not.

    A box of zero width or height (or a negative or non-finite one) has IoU 0 with every box,
    itself included, so it can never match. It is excluded from matching, AP and the presence
    floor on each side alike, and counted. NMS is unaffected: such a box never suppresses
    another, nor is suppressed by one.
    """
    boxes = found.boxes
    keep = (
        np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    )
    excluded = int(keep.size - np.count_nonzero(keep))
    if excluded == 0:
        return found, 0
    return Detections(boxes[keep], found.scores[keep], found.classes[keep]), excluded


def _yolov8_output(outputs: Sequence[np.ndarray], index: int, side: str) -> np.ndarray:
    if len(outputs) != 1:
        raise FidelityMetricsError(
            f"image {index}: the {side} has {len(outputs)} outputs; a YOLOv8 detector has one "
            "(a segmentation head, with its mask prototypes, is results-only)"
        )
    raw = np.asarray(outputs[0])
    if raw.ndim != 3 or raw.shape[0] != 1 or not 5 <= raw.shape[1] < raw.shape[2]:
        raise FidelityMetricsError(
            f"image {index}: the {side}'s output has shape {raw.shape}, not YOLOv8's "
            "(1, 4 + classes, anchors) with more anchors than channels"
        )
    return raw[0]


def _match(cand: Detections, ref: Detections) -> list[bool]:
    """Which candidate detections, highest score first, match a reference detection of their
    class at IoU 0.5 or more: each takes the unmatched one it overlaps most."""
    taken = np.zeros(len(ref), dtype=bool)
    matched: list[bool] = []
    for box, class_id in zip(cand.boxes, cand.classes.tolist(), strict=True):
        eligible = np.flatnonzero((ref.classes == class_id) & ~taken)
        if eligible.size == 0:
            matched.append(False)
            continue
        ious = _iou(box, ref.boxes[eligible])
        best = int(np.argmax(ious))
        if ious[best] >= MATCH_IOU:
            taken[eligible[best]] = True
            matched.append(True)
        else:
            matched.append(False)
    return matched


def _average_precision(scored: list[tuple[float, bool]], positives: int) -> float:
    """All-point interpolated AP: the area under the precision envelope over recall."""
    if not scored:
        return 0.0
    order = sorted(range(len(scored)), key=lambda i: -scored[i][0])
    hits = np.array([scored[i][1] for i in order], dtype=np.float64)
    tp = np.cumsum(hits)
    fp = np.cumsum(1.0 - hits)
    recall = np.concatenate([[0.0], tp / positives, [1.0]])
    precision = np.concatenate([[1.0], tp / (tp + fp), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.flatnonzero(recall[1:] != recall[:-1])
    return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


# --- Shared -----------------------------------------------------------------------------------


def _pairs(
    candidate: Outputs, reference: Outputs
) -> list[tuple[Sequence[np.ndarray], Sequence[np.ndarray]]]:
    if len(reference) == 0:
        raise FidelityMetricsError("the reference holds no images")
    if len(candidate) != len(reference):
        raise FidelityMetricsError(
            f"the candidate has outputs for {len(candidate)} images, the reference "
            f"{len(reference)}; both must cover the same set"
        )
    for index, (cand, ref) in enumerate(zip(candidate, reference, strict=True)):
        cand_shapes = [np.shape(o) for o in cand]
        ref_shapes = [np.shape(o) for o in ref]
        if cand_shapes != ref_shapes:
            raise FidelityMetricsError(
                f"image {index}: the candidate's outputs have shapes {cand_shapes}, the "
                f"reference's {ref_shapes}"
            )
    return list(zip(candidate, reference, strict=True))


def _refuse_nonfinite(reference: np.ndarray, index: int) -> None:
    if not np.isfinite(np.asarray(reference, dtype=np.float64)).all():
        raise FidelityMetricsError(
            f"image {index}: the reference's output holds a non-finite value; an FP32 "
            "reference that does can't be measured against"
        )
