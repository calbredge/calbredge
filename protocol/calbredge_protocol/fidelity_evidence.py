"""The fidelity evidence file: what a candidate's measured output fidelity was, and against what.

The open agent writes it after measuring a candidate against the FP32 reference
(fidelity_reference.py, fidelity_metrics.py), and the gate reads it. Both validate it with
this model, as both use result_v2.py for results. It is a schema only: it checks each field's
type and range, and that the method and metrics fit the task, but not whether the values are
the ones the reference and the metrics use, or the ones a policy asks for. The gate checks
that when it binds the evidence to a candidate.

The file holds:

- **The task:** ``classifier`` or ``yolov8_detector``, as the user declared it.
- **The candidate it measured:** ``model_hash``, ``runtime``, ``build_key`` (the engine's) and
  ``calibration_digest`` (null except for INT8).
- **The reference:** every field of the reference's cache key, ``model_hash`` through
  ``decoder``.
- **n:** the number of images in the fidelity set.
- **The input casts:** each candidate input's name, the type the images were given as
  (``float32``), the type the candidate takes, and whether they were cast (yolov8n's FP16
  input, for example).
- **The method:** every field fidelity_metrics.py records with its result: a classifier's
  ``top_k`` and ``tie_rule``; a detector's decoder, box format, declared score threshold,
  NMS IoU and presence floor, and its fixed comparisons.
- **The metrics:** a classifier's ``top1_agreement`` and ``top5_containment`` (null at five
  classes or fewer); a detector's ``map50`` (null when the reference detects nothing),
  ``missing_classes``, and the degenerate boxes (zero width or height) excluded on each side,
  ``reference_degenerate`` and ``candidate_degenerate``.
"""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from calbredge_protocol.canonical import canonical_json, sha256_hex
from calbredge_protocol.result_v2 import STRICT_CONFIG, Digest, RuntimeLabel, UTCTimestamp

FIDELITY_EVIDENCE_SCHEMA_VERSION = "1.0"
FidelityTask = Literal["classifier", "yolov8_detector"]
Fraction = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
OpenUnit = Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)]
NonEmpty = Annotated[str, Field(min_length=1)]


class FidelityEvidenceError(ValueError):
    """The fidelity evidence file can't be loaded."""


class DecoderVersions(BaseModel):
    model_config = STRICT_CONFIG

    pillow: NonEmpty
    libjpeg: NonEmpty | None
    libjpeg_turbo: NonEmpty | None


class ReferenceFields(BaseModel):
    """The reference's cache key, as fidelity_reference.ReferenceKey.fields() gives it."""

    model_config = STRICT_CONFIG

    model_hash: Digest
    image_set_digest: Digest
    onnxruntime_distribution: NonEmpty
    onnxruntime_version: NonEmpty
    execution_provider: NonEmpty
    graph_optimization_level: NonEmpty
    intra_op_num_threads: Annotated[int, Field(ge=1)]
    inter_op_num_threads: Annotated[int, Field(ge=1)]
    decoder: DecoderVersions


class InputCast(BaseModel):
    """One candidate input: the type its tensors were given as, the type it takes, and whether
    they were cast; ``cast`` is true exactly when the two differ."""

    model_config = STRICT_CONFIG

    given: NonEmpty
    taken: NonEmpty
    cast: bool

    @model_validator(mode="after")
    def _cast_when_they_differ(self) -> "InputCast":
        if self.cast != (self.given != self.taken):
            raise ValueError("cast must be true exactly when given and taken differ")
        return self


class ClassifierMethod(BaseModel):
    model_config = STRICT_CONFIG

    top_k: Annotated[int, Field(ge=1)]
    tie_rule: NonEmpty


class DetectorMethod(BaseModel):
    """fidelity_metrics.DetectionParameters.record()'s fields."""

    model_config = STRICT_CONFIG

    decoder: NonEmpty
    box_format: NonEmpty
    score_threshold: OpenUnit
    score_comparison: NonEmpty
    nms: NonEmpty
    nms_iou: OpenUnit
    nms_suppresses: NonEmpty
    detection_cap: NonEmpty
    match_iou: OpenUnit
    match_comparison: NonEmpty
    ap_method: NonEmpty
    degenerate_boxes: NonEmpty
    presence_min_images: Annotated[int, Field(ge=1)]


class ClassifierMetrics(BaseModel):
    model_config = STRICT_CONFIG

    top1_agreement: Fraction
    top5_containment: Fraction | None


class DetectorMetrics(BaseModel):
    model_config = STRICT_CONFIG

    map50: Fraction | None
    missing_classes: list[Annotated[int, Field(ge=0)]]
    reference_degenerate: Annotated[int, Field(ge=0)]
    candidate_degenerate: Annotated[int, Field(ge=0)]


class FidelityEvidence(BaseModel):
    model_config = STRICT_CONFIG

    fidelity_evidence_schema_version: Literal["1.0"]
    task: FidelityTask
    model_hash: Digest
    runtime: RuntimeLabel
    build_key: Digest
    calibration_digest: Digest | None
    n: Annotated[int, Field(ge=1)]
    input_casts: Annotated[dict[NonEmpty, InputCast], Field(min_length=1)]
    reference: ReferenceFields
    method: ClassifierMethod | DetectorMethod
    metrics: ClassifierMetrics | DetectorMetrics
    evaluated_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def _fits_the_task(self) -> "FidelityEvidence":
        classifier = self.task == "classifier"
        method = ClassifierMethod if classifier else DetectorMethod
        metrics = ClassifierMetrics if classifier else DetectorMetrics
        if not isinstance(self.method, method) or not isinstance(self.metrics, metrics):
            raise ValueError(
                f"a {self.task}'s method and metrics are {method.__name__} and {metrics.__name__}"
            )
        if isinstance(self.metrics, DetectorMetrics):
            missing = self.metrics.missing_classes
            if sorted(set(missing)) != missing:
                raise ValueError("missing_classes must be sorted, each class once")
        return self

    @property
    def digest(self) -> str:
        """SHA-256 over the RFC 8785 JSON of every field: the evidence's identity."""
        return sha256_hex(canonical_json(self.model_dump(mode="json")))


def load_fidelity_evidence(path: Path) -> FidelityEvidence:
    """Read and validate a fidelity evidence file (YAML, or JSON, which YAML reads)."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FidelityEvidenceError(f"{path}: could not read fidelity evidence: {exc}") from exc
    if not isinstance(raw, dict):
        raise FidelityEvidenceError(f"{path}: fidelity evidence must be a mapping")
    try:
        return FidelityEvidence.model_validate(raw)
    except ValidationError as exc:
        raise FidelityEvidenceError(f"{path}: invalid fidelity evidence:\n{exc}") from exc
