"""`calbredge fidelity`: a TensorRT candidate's output fidelity against the FP32 reference.

Open code: it measures and records; the gate holds the thresholds and decides. One call:

1. **The images.** The fidelity folder is read with the declared preprocessing (image_inputs.py)
   and checked (fidelity_reference.check_fidelity_set): refused below 200 images, warned below
   500. An INT8 candidate's calibration folder is read with the same preprocessing, and a
   fidelity image that is also a calibration image (by file digest) is refused.
2. **The reference.** The original ONNX graph's FP32 outputs over the fidelity set, from the
   cache when its key matches, else computed and cached (fidelity_reference.reference_outputs).
3. **The candidate.** The engine is loaded as ``calbredge run`` loads it (an INT8 engine with
   its calibration folder), then each image is run through the adapter's untimed ``infer``,
   which has its own context, stream and buffers: the timed loop and its random input buffers
   are never used here, and nothing is timed.
4. **The metrics** for the declared task (fidelity_metrics.measure), and the evidence: every
   field of calbredge_protocol.fidelity_evidence, validated by that model before it is written.

Only TensorRT is measured: the other adapters have no untimed ``infer`` yet.
"""

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from calbredge_protocol.autodetect import get_adapter
from calbredge_protocol.fidelity_evidence import FIDELITY_EVIDENCE_SCHEMA_VERSION, FidelityEvidence
from calbredge_protocol.fidelity_metrics import (
    YOLOV8_DETECTOR,
    ClassifierFidelity,
    DetectionParameters,
    measure,
    refuse_task,
)
from calbredge_protocol.fidelity_reference import (
    ReferenceOutputs,
    check_fidelity_set,
    reference_outputs,
)
from calbredge_protocol.image_inputs import ImageSet, load_image_set, parse_preprocessing
from calbredge_protocol.models import BenchmarkProtocol

from calbredge.hasher import compute_model_hash


def default_reference_cache() -> Path:
    """The reference cache, per machine (its key holds the installed ONNX Runtime build)."""
    return Path.home() / ".calbredge" / "fidelity-reference"


INT8_RUNTIME = "tensorrt-int8"


class FidelityError(ValueError):
    """Fidelity can't be measured for this candidate as asked."""


@dataclass(frozen=True)
class FidelityRequest:
    """What to measure: the candidate, its images, and the declared task."""

    model: Path
    runtime: str
    protocol: BenchmarkProtocol
    preprocessing: Mapping[str, Any]
    fidelity_images: Path
    task: str
    calibration_images: Path | None = None
    # A yolov8_detector's score_threshold, nms_iou and presence_min_images; None otherwise.
    detection: Mapping[str, Any] | None = None
    reference_cache: Path | None = None  # default_reference_cache() when None


@dataclass(frozen=True)
class FidelityResult:
    evidence: FidelityEvidence
    image_set_digest: str
    reference_from_cache: bool
    warnings: tuple[str, ...]


def _refuse_request(request: FidelityRequest) -> DetectionParameters | None:
    """Everything that can be refused before an image is read; a detector's parameters."""
    try:
        refuse_task(request.task)
    except ValueError as exc:
        raise FidelityError(str(exc)) from exc
    if not request.runtime.startswith("tensorrt-"):
        raise FidelityError(
            f"fidelity is measured for TensorRT candidates (tensorrt-fp32, tensorrt-fp16, "
            f"tensorrt-int8), not {request.runtime!r}"
        )
    if request.runtime == INT8_RUNTIME and request.calibration_images is None:
        raise FidelityError(
            "a TensorRT INT8 candidate needs its calibration folder: the engine is calibrated "
            "on it, and fidelity is refused on any image it shares with that folder"
        )
    detector = request.task == YOLOV8_DETECTOR
    if detector != (request.detection is not None):
        raise FidelityError(
            "a yolov8_detector needs score_threshold, nms_iou and presence_min_images, each "
            "declared (none has a default); a classifier takes none"
        )
    if request.detection is None:
        return None
    missing = [
        k
        for k in ("score_threshold", "nms_iou", "presence_min_images")
        if k not in request.detection
    ]
    if missing:
        raise FidelityError(f"a yolov8_detector needs {', '.join(missing)}; none has a default")
    try:
        return DetectionParameters(
            score_threshold=request.detection["score_threshold"],
            nms_iou=request.detection["nms_iou"],
            presence_min_images=request.detection["presence_min_images"],
        )
    except ValueError as exc:
        raise FidelityError(str(exc)) from exc


def _image_size(shape: list[int], layout: str) -> tuple[int, int]:
    """The (height, width) of a batch-1, 3-channel input in the declared layout."""
    channels_at = 1 if layout == "nchw" else 3
    if len(shape) != 4 or shape[0] != 1 or shape[channels_at] != 3:
        raise FidelityError(
            f"the candidate's input shape {shape} is not a batch-1, 3-channel image in the "
            f"declared layout ({layout})"
        )
    return (shape[2], shape[3]) if layout == "nchw" else (shape[1], shape[2])


def _candidate_outputs(
    adapter: Any, image_set: ImageSet, reference: ReferenceOutputs, height: int, width: int
) -> tuple[list[tuple[np.ndarray, ...]], dict[str, dict[str, Any]]]:
    """Each image through the adapter's untimed infer(), in the reference's output order."""
    names = adapter.input_names
    if len(names) != 1:
        raise FidelityError(f"fidelity feeds one image input; the candidate has {len(names)}")
    outputs: list[tuple[np.ndarray, ...]] = []
    casts: dict[str, dict[str, str] | None] | None = None
    for tensor in image_set.tensors(height, width):
        produced = adapter.infer({names[0]: tensor[np.newaxis]})
        if sorted(produced) != sorted(reference.output_names):
            raise FidelityError(
                f"the candidate's outputs {sorted(produced)} are not the reference's "
                f"{sorted(reference.output_names)}"
            )
        outputs.append(tuple(produced[name] for name in reference.output_names))
        if casts is None:
            casts = dict(adapter.last_infer_casts)
        elif adapter.last_infer_casts != casts:  # the engine's input type never changes
            raise FidelityError("the candidate's input casts changed between images")
    recorded = {
        name: {
            "given": "float32" if cast is None else cast["from"],
            "taken": "float32" if cast is None else cast["to"],
            "cast": cast is not None,
        }
        for name, cast in (casts or {}).items()
    }
    return outputs, recorded


def _load_candidate(adapter: Any, request: FidelityRequest, model_hash: str) -> None:
    """Load the engine as `calbredge run` does (the engine cache is keyed the same way)."""
    from calbredge import result_builder
    from calbredge.onnx_contract import load_graph_contract

    contract, _ = load_graph_contract(
        request.model, model_hash, result_builder.DEFAULT_CONTRACT_CACHE_DIR
    )
    adapter.load_model(
        request.model,
        input_shape=request.protocol.input_shape,
        model_hash=model_hash,
        input_signature=contract.io_signature["inputs"],
    )


def measure_fidelity(
    request: FidelityRequest,
    *,
    echo: Callable[[str], None] = print,
    adapter_factory: Callable[..., Any] | None = None,
) -> FidelityResult:
    """Measure the candidate against the FP32 reference; return validated fidelity evidence."""
    detection = _refuse_request(request)
    preprocessing = parse_preprocessing(request.preprocessing)
    int8 = request.runtime == INT8_RUNTIME
    fidelity_set = load_image_set(request.fidelity_images, preprocessing)
    calibration_set = (
        load_image_set(request.calibration_images, preprocessing)
        if int8 and request.calibration_images is not None
        else None
    )
    checked = check_fidelity_set(fidelity_set, calibration_set)
    echo(f"Fidelity set: {fidelity_set.n} images, digest {checked.image_set_digest}")

    echo("Reference: ONNX Runtime CPU, FP32, the original graph …")
    reference = reference_outputs(
        request.model, fidelity_set, request.reference_cache or default_reference_cache()
    )
    echo(
        f"Reference: {'from the cache' if reference.from_cache else 'computed and cached'} "
        f"({reference.key.digest[:16]})"
    )

    model_hash = compute_model_hash(request.model)
    if model_hash != reference.key.model_hash:
        raise FidelityError("the model file changed while fidelity was measured")
    calibration = (
        {
            "calibration_images": request.calibration_images,
            "calibration_preprocessing": preprocessing,
        }
        if int8
        else {}
    )
    adapter: Any = (adapter_factory or get_adapter)(request.runtime, **calibration)
    echo(f"Candidate: {request.runtime}, loading …")
    try:
        _load_candidate(adapter, request, model_hash)
        shape = getattr(adapter, "resolved_input_shape", None) or list(request.protocol.input_shape)
        height, width = _image_size(list(shape), preprocessing.layout)
        echo(f"Candidate: {fidelity_set.n} untimed inferences …")
        candidate, casts = _candidate_outputs(adapter, fidelity_set, reference, height, width)
        build = getattr(adapter, "_engine_build", None) or {}
        runtime_label = adapter.runtime_label
    finally:
        adapter.unload()

    try:
        result = measure(request.task, candidate, reference.outputs, detection)
    except ValueError as exc:
        raise FidelityError(str(exc)) from exc
    if isinstance(result, ClassifierFidelity):
        record = result.record()
        method = {"top_k": record["top_k"], "tie_rule": record["tie_rule"]}
        metrics = {
            "top1_agreement": result.top1_agreement,
            "top5_containment": result.top5_containment,
        }
    else:
        method = result.parameters.record()
        metrics = {
            "map50": result.map50,
            "missing_classes": list(result.missing_classes),
            "reference_degenerate": result.reference_degenerate,
            "candidate_degenerate": result.candidate_degenerate,
        }
    raw = {
        "fidelity_evidence_schema_version": FIDELITY_EVIDENCE_SCHEMA_VERSION,
        "task": request.task,
        "model_hash": model_hash,
        "runtime": runtime_label,
        "build_key": build.get("build_key"),
        "calibration_digest": build.get("calibration_digest"),
        "n": fidelity_set.n,
        "input_casts": casts,
        "reference": reference.key.fields(),
        "method": method,
        "metrics": metrics,
        "evaluated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    try:
        evidence = FidelityEvidence.model_validate(raw)
    except ValueError as exc:
        raise FidelityError(f"the measured evidence does not validate: {exc}") from exc
    return FidelityResult(
        evidence, checked.image_set_digest, reference.from_cache, checked.warnings
    )


def write_evidence(evidence: FidelityEvidence, path: Path) -> Path:
    """Write the evidence as JSON, atomically (a temporary file and a rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(evidence.model_dump(mode="json"), indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
