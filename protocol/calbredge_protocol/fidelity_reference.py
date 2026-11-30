"""The FP32 reference for output fidelity, and the checks on a fidelity image set.

A candidate's outputs are compared with a reference: the original ONNX graph, run in FP32 by
ONNX Runtime on the CPU, over the same images the candidate sees (image_inputs.py). This module
computes those reference outputs, caches them, and checks the fidelity set. `calbredge
fidelity` (agent/calbredge/fidelity.py) calls it.

- **The reference.** One ``InferenceSession`` on ``CPUExecutionProvider`` only, with graph
  optimisation ``ORT_DISABLE_ALL``, so the graph runs as exported, and one intra-op and one
  inter-op thread, run sequentially, so the same build gives the same outputs bit for bit (the
  thread count changes how reductions are split, and so the last bits). The graph must be FP32: one
  with a float16 input or float16 initializers is refused, since running it is not an FP32
  reference, and it is never cast. It must have one float32 input of rank 4, laid out as the
  image set's preprocessing declares, with a fixed height and width and three channels; the
  batch dimension is 1 or symbolic, and each image is run alone, as a batch of 1. Each image's
  outputs are kept as ONNX Runtime returns them, batch dimension included, in the graph's
  output order.
- **The cache.** Reference outputs are cached under the digest of the key's fields: the model's
  SHA-256, the image-set digest (which covers the preprocessing), the installed ONNX Runtime
  distribution (``onnxruntime``, ``onnxruntime-gpu``, ...) and its version, the execution
  provider, the graph optimisation level, the intra-op and inter-op thread counts and the image
  decoder's versions (Pillow, libjpeg and libjpeg-turbo). The fidelity file records the same
  fields. A change of any one is a different entry, so two builds of one ONNX Runtime version
  never share one. An entry is two files in the cache folder, ``<digest>.npz`` (the outputs)
  and ``<digest>.json`` (the key's fields, the output names, n and the outputs file's SHA-256); an
  outputs file without its record is treated as absent and computed again, and a record that
  doesn't match its key or its outputs file is refused, never used or overwritten.
- **The fidelity set.** Refused below 200 images and warned below 500, with n recorded; refused
  when it shares an image, by file digest, with the calibration set.
"""

import functools
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .canonical import canonical_json, sha256_hex
from .image_inputs import ImageInputError, ImageSet, decoder_versions, refuse_overlap

REFERENCE_PROVIDER = "CPUExecutionProvider"
REFERENCE_OPTIMIZATION = "ORT_DISABLE_ALL"
REFERENCE_INTRA_OP_THREADS = 1
REFERENCE_INTER_OP_THREADS = 1
FIDELITY_REFUSE_BELOW = 200
FIDELITY_WARN_BELOW = 500
OUTPUTS_SUFFIX = ".npz"
RECORD_SUFFIX = ".json"
_CHUNK = 1 << 20


class FidelityReferenceError(ValueError):
    """The reference can't be computed, or a cached one can't be used."""


class FidelitySetError(FidelityReferenceError):
    """The fidelity image set can't be used."""


def onnxruntime_version() -> str:
    """The installed ONNX Runtime's version; refused when it isn't installed."""
    return _onnxruntime().__version__


def onnxruntime_distribution() -> str:
    """The name of the installed distribution that provides ``onnxruntime``, normalised.

    ``onnxruntime``, ``onnxruntime-gpu``, a vendor build: one version number can be several
    builds. Refused when no distribution's metadata provides the module, or more than one does.
    """
    _onnxruntime()
    names = sorted({re.sub(r"[-_.]+", "-", name).lower() for name in _providing_onnxruntime()})
    if len(names) == 1:
        return names[0]
    if not names:
        raise FidelityReferenceError(
            "no installed distribution's metadata provides the onnxruntime module, so which "
            "ONNX Runtime build would run the reference can't be recorded"
        )
    raise FidelityReferenceError(
        f"{' and '.join(names)} are all installed and provide the onnxruntime module, so which "
        "build would run the reference can't be told; uninstall all but one"
    )


@functools.cache
def _providing_onnxruntime() -> tuple[str, ...]:
    """The distributions whose metadata provides the onnxruntime module, read once a process."""
    return tuple(metadata.packages_distributions().get("onnxruntime", []))


def model_hash(model_path: Path | str) -> str:
    """The SHA-256 of the model file's bytes, as the agent's model_hash is computed."""
    path = Path(model_path)
    if not path.is_file():
        raise FidelityReferenceError(f"model file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReferenceKey:
    """The fields the reference outputs are cached under, and the fidelity file records."""

    model_hash: str
    image_set_digest: str
    onnxruntime_distribution: str
    onnxruntime_version: str
    execution_provider: str
    graph_optimization_level: str
    intra_op_num_threads: int
    inter_op_num_threads: int
    decoder: dict[str, str | None]

    def fields(self) -> dict[str, Any]:
        return {
            "model_hash": self.model_hash,
            "image_set_digest": self.image_set_digest,
            "onnxruntime_distribution": self.onnxruntime_distribution,
            "onnxruntime_version": self.onnxruntime_version,
            "execution_provider": self.execution_provider,
            "graph_optimization_level": self.graph_optimization_level,
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "decoder": dict(self.decoder),
        }

    @property
    def digest(self) -> str:
        """The SHA-256 of the canonical JSON of the key's fields: the cache entry's name."""
        return sha256_hex(canonical_json(self.fields()))


def reference_key(model_path: Path | str, image_set: ImageSet) -> ReferenceKey:
    """The key for this model and image set with the installed ONNX Runtime and decoder."""
    return ReferenceKey(
        model_hash=model_hash(model_path),
        image_set_digest=image_set.digest,
        onnxruntime_distribution=onnxruntime_distribution(),
        onnxruntime_version=onnxruntime_version(),
        execution_provider=REFERENCE_PROVIDER,
        graph_optimization_level=REFERENCE_OPTIMIZATION,
        intra_op_num_threads=REFERENCE_INTRA_OP_THREADS,
        inter_op_num_threads=REFERENCE_INTER_OP_THREADS,
        decoder=decoder_versions(),
    )


@dataclass(frozen=True)
class ReferenceOutputs:
    """Each image's reference outputs, in image order, each in the graph's output order."""

    key: ReferenceKey
    output_names: tuple[str, ...]
    outputs: tuple[tuple[np.ndarray, ...], ...]
    from_cache: bool

    @property
    def n(self) -> int:
        return len(self.outputs)


def reference_outputs(
    model_path: Path | str, image_set: ImageSet, cache_dir: Path | str
) -> ReferenceOutputs:
    """The reference outputs for this model and image set: from the cache, else computed."""
    key = reference_key(model_path, image_set)
    cached = load_cached(cache_dir, key)
    if cached is not None:
        if cached.n != image_set.n:
            raise FidelityReferenceError(
                f"the cached reference {key.digest[:16]} holds {cached.n} images, the image set "
                f"{image_set.n}; refusing to use it"
            )
        return cached
    names, outputs = run_reference(model_path, image_set)
    write_cached(cache_dir, key, names, outputs)
    return ReferenceOutputs(key, names, outputs, from_cache=False)


def run_reference(
    model_path: Path | str, image_set: ImageSet
) -> tuple[tuple[str, ...], tuple[tuple[np.ndarray, ...], ...]]:
    """Run the original graph over every image of the set, uncached: (output names, outputs)."""
    model_path = Path(model_path)
    refuse_fp16_graph(model_path)
    ort = _onnxruntime()
    options = ort.SessionOptions()
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, REFERENCE_OPTIMIZATION)
    options.intra_op_num_threads = REFERENCE_INTRA_OP_THREADS
    options.inter_op_num_threads = REFERENCE_INTER_OP_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=[REFERENCE_PROVIDER]
    )
    active = session.get_providers()
    if active[:1] != [REFERENCE_PROVIDER]:
        raise FidelityReferenceError(
            f"ONNX Runtime ran the reference on {active}, not {REFERENCE_PROVIDER} alone"
        )
    input_name, height, width = _image_input(session, image_set.preprocessing.layout)
    names = tuple(output.name for output in session.get_outputs())
    outputs = tuple(
        tuple(np.asarray(value) for value in session.run(None, {input_name: tensor[np.newaxis]}))
        for tensor in image_set.tensors(height, width)
    )
    return names, outputs


def refuse_fp16_graph(model_path: Path | str) -> None:
    """Refuse a graph exported in FP16: running it is not an FP32 reference."""
    from .graph_variant import fp16_typing

    found = fp16_typing(model_path)
    if found:
        raise FidelityReferenceError(
            f"{Path(model_path).name} is exported in FP16 ({'; '.join(found)}); the fidelity "
            "reference runs the original graph in FP32 and never casts it, so it needs the "
            "model's FP32 export"
        )


def _image_input(session: Any, layout: str) -> tuple[str, int, int]:
    """The graph's one image input: (name, height, width), or a refusal saying why not."""
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise FidelityReferenceError(
            f"the graph has {len(inputs)} inputs ({', '.join(i.name for i in inputs)}); the "
            "fidelity reference feeds one image input"
        )
    graph_input = inputs[0]
    if graph_input.type != "tensor(float)":
        raise FidelityReferenceError(
            f"input {graph_input.name!r} is {graph_input.type}, not tensor(float); the image "
            "set gives float32 tensors, never cast"
        )
    shape = list(graph_input.shape)
    if len(shape) != 4:
        raise FidelityReferenceError(
            f"input {graph_input.name!r} has rank {len(shape)} ({shape}); an image input is rank 4"
        )
    batch, *rest = shape
    channels, height, width = rest if layout == "nchw" else (rest[2], rest[0], rest[1])
    if isinstance(batch, int) and batch != 1:
        raise FidelityReferenceError(
            f"input {graph_input.name!r} has a fixed batch of {batch}; the reference runs one "
            "image at a time, so the batch must be 1 or symbolic"
        )
    if not (isinstance(height, int) and isinstance(width, int)):
        raise FidelityReferenceError(
            f"input {graph_input.name!r} ({shape}, {layout}) has no fixed height and width; "
            "the images are resized to the graph's own size"
        )
    if channels != 3:
        raise FidelityReferenceError(
            f"input {graph_input.name!r} ({shape}) has {channels} channels where {layout} puts "
            "them; the image set gives 3"
        )
    return graph_input.name, height, width


def load_cached(cache_dir: Path | str, key: ReferenceKey) -> ReferenceOutputs | None:
    """The cached reference outputs for this key, None when there are none."""
    outputs_path, record_path = _entry(cache_dir, key)
    if not (outputs_path.is_file() and record_path.is_file()):
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FidelityReferenceError(f"unreadable reference record {record_path}: {exc}") from exc
    recorded = record.get("key") if isinstance(record, dict) else None
    if not isinstance(recorded, dict) or recorded != key.fields():
        raise FidelityReferenceError(
            f"reference record {record_path} does not hold this key's fields (edited or "
            "corrupted); refusing to use it. Delete it and its outputs file to compute it again"
        )
    data = outputs_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get("outputs_sha256"):
        raise FidelityReferenceError(
            f"reference outputs {outputs_path} do not match their record's SHA-256 (edited or "
            "corrupted); refusing to use them. Delete both files to compute them again"
        )
    names, n = record.get("output_names"), record.get("n")
    try:
        if not (isinstance(names, list) and all(isinstance(x, str) for x in names)):
            raise ValueError("output_names is not a list of names")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n is not a count")
        with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
            if len(arrays.files) != n * len(names):
                raise ValueError(f"{len(arrays.files)} arrays, not {n} x {len(names)}")
            outputs = tuple(
                tuple(arrays[_array_name(i, j)] for j in range(len(names))) for i in range(n)
            )
    except (KeyError, ValueError, OSError) as exc:
        raise FidelityReferenceError(
            f"reference entry {record_path} is inconsistent ({exc}); refusing to use it. Delete "
            "it and its outputs file to compute it again"
        ) from exc
    return ReferenceOutputs(key, tuple(names), outputs, from_cache=True)


def write_cached(
    cache_dir: Path | str,
    key: ReferenceKey,
    output_names: Sequence[str],
    outputs: Sequence[Sequence[np.ndarray]],
) -> None:
    """Write the outputs, then their record, each atomically."""
    outputs_path, record_path = _entry(cache_dir, key)
    outputs_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        _array_name(i, j): np.asarray(value)
        for i, per_image in enumerate(outputs)
        for j, value in enumerate(per_image)
    }
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    data = buffer.getvalue()
    record = {
        "key": key.fields(),
        "key_digest": key.digest,
        "output_names": list(output_names),
        "n": len(outputs),
        "outputs_sha256": hashlib.sha256(data).hexdigest(),
    }
    _write_atomic(outputs_path, data)
    _write_atomic(record_path, canonical_json(record))


def _entry(cache_dir: Path | str, key: ReferenceKey) -> tuple[Path, Path]:
    folder = Path(cache_dir)
    return folder / f"{key.digest}{OUTPUTS_SUFFIX}", folder / f"{key.digest}{RECORD_SUFFIX}"


def _array_name(image: int, output: int) -> str:
    return f"image{image}_output{output}"


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _onnxruntime() -> Any:
    try:
        import onnxruntime
    except ImportError as exc:
        raise FidelityReferenceError(
            "the fidelity reference needs ONNX Runtime, and none is installed: pip install "
            "onnxruntime (on a Jetson, install NVIDIA's Jetson AI Lab onnxruntime-gpu instead, "
            "as docs/JETSON_SETUP.md says; PyPI's onnxruntime would replace it)"
        ) from exc
    return onnxruntime


@dataclass(frozen=True)
class FidelitySetCheck:
    """A fidelity set that passed the checks: its n and digest, and any warning given."""

    n: int
    image_set_digest: str
    warnings: tuple[str, ...]


def check_fidelity_set(fidelity: ImageSet, calibration: ImageSet | None) -> FidelitySetCheck:
    """Refuse a fidelity set below 200 images or sharing an image with the calibration set.

    Warns on stderr below 500. ``calibration`` is None when the candidate was not calibrated.
    """
    if fidelity.n < FIDELITY_REFUSE_BELOW:
        raise FidelitySetError(
            f"the fidelity set {fidelity.folder} holds {fidelity.n} images; fidelity needs at "
            f"least {FIDELITY_REFUSE_BELOW} (and {FIDELITY_WARN_BELOW} or more is recommended)"
        )
    if calibration is not None:
        try:
            refuse_overlap(calibration, fidelity)
        except ImageInputError as exc:
            raise FidelitySetError(str(exc)) from exc
    warnings: list[str] = []
    if fidelity.n < FIDELITY_WARN_BELOW:
        warnings.append(
            f"the fidelity set {fidelity.folder} holds {fidelity.n} images, fewer than the "
            f"{FIDELITY_WARN_BELOW} recommended; its metrics are less certain"
        )
    for warning in warnings:
        print(f"fidelity: {warning}", file=sys.stderr)
    return FidelitySetCheck(fidelity.n, fidelity.digest, tuple(warnings))
