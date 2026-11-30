"""TensorRT runtime adapter for Calbredge.

Builds a TensorRT engine from a .onnx model file, caches it to disk, and runs
timed inference using the TensorRT 10.x Python API.

Requirements (target hardware only — not needed on dev machines):
  - NVIDIA Jetson (JetPack 6.x) or a CUDA-capable GPU with TensorRT SDK
  - ``tensorrt`` Python package (included in JetPack or TensorRT SDK)
  - ``pycuda`` Python package (pip install pycuda)

Both tensorrt and pycuda are imported lazily so the rest of Calbredge can
be imported on any machine without those packages installed. What only INT8
calibration uses (image_inputs.py, and Pillow through it) is imported where
calibration needs it, so an FP16 or FP32 run, and any other runtime's run,
loads none of it.
"""

import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .adapters import RuntimeAdapter, _get_nvpmodel_mode, classify_run
from .canonical import canonical_json, sha256_hex
from .engine_cache import (
    EngineCacheError,
    build_key_inputs,
    cache_dirs,
    compute_build_key,
    engine_filename,
    find_cached,
    onnx_input_signature,
    resolve_input_profile,
    verify_record,
    write_cached,
)
from .ina3221_sampler import Ina3221WindowSampler, WindowReading
from .models import BenchmarkProtocol, HardwareMetrics
from .stats import LatencyStats, compute_latency_stats

if TYPE_CHECKING:  # calibration only: imported at run time where calibration needs it
    from .image_inputs import ImageSet, Preprocessing

_PRECISION_VALUES = frozenset({"fp32", "fp16", "int8"})


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# Bump whenever _build_engine's builder configuration changes (flags,
# workspace size, profile rule, network creation flags): it is part of the
# engine build key, so every previously cached engine is rebuilt.
TRT_BUILDER_CONFIG_VERSION = 1

# The INT8 calibration recipe: how the user's images (image_inputs.py) become calibration
# batches. TensorRT's MinMax calibrator is fed every image of the folder once, in the folder's
# order, one image per batch (the protocol's batch size), each preprocessed as declared and cast
# to the model input's dtype. MinMax sets each tensor's range to the largest magnitude it saw,
# so rare large values keep their range: the entropy calibrator clips them, and on a YOLOv8
# detector it compresses the few high class scores the detections depend on.
# calibration_recipe() adds the image decoder's versions.
# calibration_digest is over that recipe and the image-set digest; it is part of the build key,
# so change the recipe with the calibrator.
INT8_CALIBRATION = {
    "name": "user_images_minmax",
    "calibrator": "IInt8MinMaxCalibrator",
    "batch_size": 1,
    "order": "folder",
    "cast": "input_dtype",
}
# Fewer images than this are refused; fewer than the warning count are used with a warning.
INT8_CALIBRATION_MIN_IMAGES = 50
INT8_CALIBRATION_WARN_IMAGES = 300
# The model input dtypes a calibration tensor (float32) may be cast to.
_CALIBRATION_DTYPES = (np.float32, np.float16)


class Int8CalibrationError(RuntimeError):
    """INT8 is refused: no usable calibration images, or a model input they can't feed."""


def calibration_recipe() -> dict[str, Any]:
    """INT8_CALIBRATION plus the image decoder's versions, so an upgrade is a new digest."""
    from .image_inputs import decoder_versions

    return {**INT8_CALIBRATION, "decoder": decoder_versions()}


def calibration_digest(image_set: "ImageSet") -> str:
    """The SHA-256 of the canonical JSON of the calibration recipe and the image-set digest."""
    return sha256_hex(
        canonical_json({"image_set": image_set.digest, "recipe": calibration_recipe()})
    )


def refuse_fp16_graph(model_path: Path) -> None:
    """Refuse INT8 for an ONNX graph exported in FP16, before anything is calibrated or built.

    TensorRT calibrates INT8 from the graph's FP32 activations. On an FP16-typed export its
    quantization pass fails (yolov8n's, with ``DynamicRange Assertion min_ <= max_``, whether
    calibrated on noise or on 500 real images), and the same architecture exported in FP32
    calibrates and builds.
    """
    from .graph_variant import fp16_typing

    try:
        found = fp16_typing(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse ONNX model {model_path.name}: {exc}") from exc
    if found:
        raise Int8CalibrationError(
            f"TensorRT INT8 is refused for {model_path.name}: the graph is exported in FP16 "
            f"({'; '.join(found)}). TensorRT calibrates INT8 from an FP32 graph, and its "
            "quantization pass fails on an FP16 export. Export the model in FP32 (with "
            "Ultralytics, without half=True) and calibrate that; FP16 runs of this file are "
            "unaffected."
        )


def load_calibration_set(
    folder: str | Path | None, preprocessing: "Mapping[str, Any] | Preprocessing | None"
) -> "ImageSet":
    """The calibration images, or a refusal: no folder, no preprocessing declared, too few."""
    from .image_inputs import ImageInputError, load_image_set

    if folder is None:
        raise Int8CalibrationError(
            "TensorRT INT8 needs a folder of your own calibration images and their declared "
            "preprocessing; none was given. Calbredge does not calibrate on noise or on images "
            "of its own."
        )
    try:
        image_set = load_image_set(folder, preprocessing)
    except ImageInputError as exc:
        raise Int8CalibrationError(f"TensorRT INT8 calibration: {exc}") from exc
    if image_set.n < INT8_CALIBRATION_MIN_IMAGES:
        raise Int8CalibrationError(
            f"TensorRT INT8 calibration needs at least {INT8_CALIBRATION_MIN_IMAGES} images; "
            f"{image_set.folder} holds {image_set.n}"
        )
    if image_set.n < INT8_CALIBRATION_WARN_IMAGES:
        print(
            f"  Warning: INT8 calibration on {image_set.n} images from {image_set.folder}; "
            f"{INT8_CALIBRATION_WARN_IMAGES} or more represent the model's inputs better",
            file=sys.stderr,
        )
    return image_set


def calibration_input(inputs: list, preprocessing: "Preprocessing") -> tuple[str, tuple, Any]:
    """The one image input to calibrate, as (name, shape, numpy dtype), or a refusal.

    ``inputs`` holds (name, resolved shape, numpy dtype) per network input. The model must have
    exactly one input: a batch-1, 3-channel image in the declared layout with a float32 or
    float16 dtype.
    """
    if len(inputs) != 1:
        raise Int8CalibrationError(
            f"TensorRT INT8 calibration feeds one image input; this model has {len(inputs)} "
            f"inputs ({', '.join(name for name, _, _ in inputs)})"
        )
    name, shape, dtype = inputs[0]
    shape = tuple(int(d) for d in shape)
    channels = 1 if preprocessing.layout == "nchw" else 3
    if len(shape) != 4 or shape[0] != 1 or shape[channels] != 3:
        raise Int8CalibrationError(
            f"TensorRT INT8 calibration: input {name!r} has shape {list(shape)}, not a batch-1, "
            f"3-channel image in the declared layout ({preprocessing.layout})"
        )
    if np.dtype(dtype) not in [np.dtype(d) for d in _CALIBRATION_DTYPES]:
        raise Int8CalibrationError(
            f"TensorRT INT8 calibration: input {name!r} is {np.dtype(dtype).name}; the images "
            "are cast only to float32 or float16"
        )
    return name, shape, dtype


def calibration_batches(image_set: "ImageSet", shape: tuple, dtype) -> Iterator[np.ndarray]:
    """Each image, in the folder's order, as a batch-1 array of ``shape`` cast to ``dtype``."""
    if image_set.preprocessing.layout == "nchw":
        height, width = shape[2], shape[3]
    else:
        height, width = shape[1], shape[2]
    for tensor in image_set.tensors(height, width):
        batch = np.ascontiguousarray(tensor[np.newaxis].astype(dtype))
        if batch.shape != shape:
            raise Int8CalibrationError(
                f"TensorRT INT8 calibration: an image tensor has shape {list(batch.shape)}, "
                f"the input {list(shape)}"
            )
        yield batch


def _trt_dtype_to_numpy(trt_dtype, trt):
    """Map a TensorRT DataType to the corresponding numpy dtype."""
    mapping = {
        trt.DataType.FLOAT: np.float32,
        trt.DataType.HALF: np.float16,
        trt.DataType.INT8: np.int8,
        trt.DataType.INT32: np.int32,
        trt.DataType.BOOL: np.bool_,
        trt.DataType.UINT8: np.uint8,
    }
    return mapping.get(trt_dtype, np.float32)


def _make_calibrator(trt, cuda, image_set: "ImageSet", input_name: str, shape: tuple, dtype):
    """Return an IInt8MinMaxCalibrator fed the calibration images (calibration_batches).

    TensorRT calls ``get_batch`` from its builder; an exception there can't reach the caller, so
    it is kept in ``error`` and the feed ends. ``fed`` counts the images given. After the build
    the adapter refuses the engine unless ``error`` is None and ``fed`` is every image.
    """

    class _ImageCalibrator(trt.IInt8MinMaxCalibrator):
        def __init__(self):
            super().__init__()
            self._batches = calibration_batches(image_set, shape, dtype)
            self._d_buf = cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)
            self.fed = 0
            self.error: BaseException | None = None

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.error is not None:
                return None
            try:
                batch = next(self._batches, None)
                if batch is None:
                    return None
                if list(names) != [input_name]:
                    raise Int8CalibrationError(
                        f"TensorRT asked for calibration inputs {list(names)}, not [{input_name!r}]"
                    )
                cuda.memcpy_htod(self._d_buf, batch)
            except Exception as exc:  # kept, and raised after the build
                self.error = exc
                return None
            self.fed += 1
            return [int(self._d_buf)]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            pass

    return _ImageCalibrator()


@dataclass
class _InferSession:
    """What infer() runs on: its own execution context, CUDA stream and buffers.

    Nothing here is shared with the timed loop, whose context, stream, buffers and tensor
    addresses infer() never touches.
    """

    context: Any
    stream: Any
    inputs: dict = field(default_factory=dict)  # name -> (host array, device buffer)
    outputs: dict = field(default_factory=dict)


class TensorRTAdapter(RuntimeAdapter):
    """RuntimeAdapter for TensorRT FP32 / FP16 / INT8 inference on NVIDIA hardware.

    Accepts a ``.onnx`` model file, builds (or loads from cache) a TensorRT
    engine for the requested precision, allocates pinned host and device
    buffers, and runs asynchronous inference on a CUDA stream.

    Engine files are cached alongside the model, keyed by both precision and the
    active nvpmodel power mode to avoid TensorRT warnings when the engine was
    built under a different clock configuration:
    ``model.onnx.trt.fp16.maxn_super``, ``model.onnx.trt.fp32.25w``, etc.
    The first run at each (precision, power-mode) combination compiles the engine
    (30–90 s); subsequent runs load from cache instantly.

    INT8 is calibrated on a folder of the user's own images with their declared preprocessing
    (``INT8_CALIBRATION``); ``load_model`` refuses INT8 without them, or with fewer than
    ``INT8_CALIBRATION_MIN_IMAGES`` images. There is no fallback to noise.

    Args:
        precision: One of ``"fp32"``, ``"fp16"``, or ``"int8"``.
        calibration_images: The folder of INT8 calibration images (image_inputs.py).
        calibration_preprocessing: Their declared preprocessing (image_inputs.Preprocessing,
            or a mapping of its fields). Both are for INT8 only and refused otherwise.
    """

    def __init__(
        self,
        precision: str = "fp32",
        *,
        calibration_images: str | Path | None = None,
        calibration_preprocessing: "Mapping[str, Any] | Preprocessing | None" = None,
    ) -> None:
        if precision not in _PRECISION_VALUES:
            raise ValueError(
                f"precision must be one of {sorted(_PRECISION_VALUES)}, got {precision!r}"
            )
        if precision != "int8" and (
            calibration_images is not None or calibration_preprocessing is not None
        ):
            raise ValueError(
                f"calibration images and preprocessing are for INT8 only, not {precision}"
            )
        self._precision = precision
        self._calibration_images = calibration_images
        self._calibration_preprocessing = calibration_preprocessing
        self._calibration_set: ImageSet | None = None
        self._engine = None
        self._context = None
        self._stream = None
        self._input_names: list[str] = []
        self._output_names: list[str] = []
        # name → (host_ndarray, device_ptr)
        self._input_buffers: dict = {}
        self._output_buffers: dict = {}
        self.is_loaded: bool = False
        # infer()'s own context, stream and buffers, made on its first call (release_infer).
        self._infer_session: _InferSession | None = None
        # Per input name, the dtype infer() last cast a given array from and to (None: no cast).
        self.last_infer_casts: dict[str, dict[str, str] | None] = {}
        self._trt = None  # tensorrt module, set after import
        self._cuda = None  # pycuda.driver module, set after import

    # ------------------------------------------------------------------
    # Lazy imports
    # ------------------------------------------------------------------

    @staticmethod
    def _import_trt():
        try:
            import tensorrt as trt  # type: ignore

            return trt
        except ImportError as exc:
            raise RuntimeError(
                "tensorrt is not installed. TensorRT requires NVIDIA GPU hardware "
                "(Jetson with JetPack 6.x or a desktop GPU with TensorRT SDK). "
                "See https://developer.nvidia.com/tensorrt for installation instructions."
            ) from exc

    @staticmethod
    def _import_pycuda():
        try:
            import pycuda.autoinit  # noqa: F401 — initialises CUDA context
            import pycuda.driver as cuda  # type: ignore

            return cuda
        except ImportError as exc:
            raise RuntimeError(
                "pycuda is not installed. Install it with: pip install pycuda\n"
                "pycuda is required by the TensorRT adapter for CUDA memory management."
            ) from exc

    # ------------------------------------------------------------------
    # RuntimeAdapter interface
    # ------------------------------------------------------------------

    def load_model(  # type: ignore[override]
        self,
        model_path: str | Path,
        input_shape: list[int] | None = None,
        *,
        model_hash: str | None = None,
        input_signature: list[dict] | None = None,
        engine_cache_fallback_dir: Path | None = None,
    ) -> None:
        """Build or load a cached TensorRT engine from a .onnx file.

        The cache is content-addressed (protocol/calbredge_protocol/engine_cache.py): an engine is
        reused only if its build key, over the model's content hash, precision,
        power mode, resolved input profile, calibration, TensorRT version and
        TRT_BUILDER_CONFIG_VERSION, matches. Anything else builds a new engine
        under a new name; nothing is overwritten. ``model_hash`` and
        ``input_signature`` are computed from the file when not supplied.

        On first call for a given (model, precision) pair the ONNX model is
        compiled into a TensorRT engine — this can take 30–90 s. The serialised
        engine is saved to ``<model_path>.trt.<precision>`` so subsequent calls
        load from disk and complete in seconds.

        Args:
            model_path: Path to a ``.onnx`` model file.
            input_shape: Concrete input tensor shape (e.g. ``[1, 3, 224, 224]``)
                used to resolve dynamic dimensions when building the optimization
                profile.  Should match ``BenchmarkProtocol.input_shape``.
                If ``None``, dynamic dimensions fall back to ``1``.

        Raises:
            ValueError: If ``model_path`` does not have a ``.onnx`` extension.
            FileNotFoundError: If the model file does not exist.
            RuntimeError: If ``tensorrt`` or ``pycuda`` is not installed, if
                          engine compilation fails, or if FP16 or INT8 is
                          requested on a GPU without fast support for it.
        """
        model_path = Path(model_path)

        if model_path.suffix.lower() != ".onnx":
            raise ValueError(
                f"TensorRTAdapter requires a .onnx file but received {model_path.suffix!r}. "
                "Provide an ONNX model; TensorRT will compile it to an engine on first run."
            )
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        # Before anything else: an INT8 load of a graph exported in FP16, or without usable
        # calibration images, is refused. The graph first: it is cheaper than reading the images.
        if self._precision == "int8":
            refuse_fp16_graph(model_path)
            self._calibration_set = load_calibration_set(
                self._calibration_images, self._calibration_preprocessing
            )

        trt = self._import_trt()
        cuda = self._import_pycuda()
        self._trt = trt
        self._cuda = cuda
        # Before the cache lookup, so an engine cached on such a GPU is refused too.
        self._require_fast_precision(trt)

        power_mode = _get_nvpmodel_mode() or "default"
        if model_hash is None:
            model_hash = _sha256_file(model_path)
        if input_signature is None:
            try:
                input_signature = onnx_input_signature(model_path)
            except Exception as exc:
                raise RuntimeError(f"Failed to parse ONNX model {model_path.name}: {exc}") from exc
        trt_version = str(getattr(trt, "__version__", "unknown"))
        calibration = (
            calibration_digest(self._calibration_set) if self._calibration_set is not None else None
        )
        key_inputs = build_key_inputs(
            artifact="tensorrt_engine",
            model_hash=model_hash,
            precision=self._precision,
            power_mode=power_mode,
            input_profile=resolve_input_profile(input_signature, input_shape),
            calibration_digest=calibration,
            compiler_version=trt_version,
            builder_config_version=TRT_BUILDER_CONFIG_VERSION,
        )
        build_key = compute_build_key(key_inputs)
        filename = engine_filename(model_path, self._precision, power_mode, build_key)
        dirs = cache_dirs(model_path, engine_cache_fallback_dir)

        cached = find_cached(dirs, filename)
        if cached is not None:
            engine_path, record = cached
            verify_record(record, build_key)
            print(
                f"  Loading cached TensorRT engine: {engine_path.name} "
                f"(precision={self._precision}, power_mode={power_mode})"
            )
            logger = trt.Logger(trt.Logger.WARNING)
            trt_runtime = trt.Runtime(logger)
            with open(engine_path, "rb") as f:
                engine_bytes = f.read()
            self._engine = trt_runtime.deserialize_cuda_engine(engine_bytes)
        else:
            print(
                f"  Building TensorRT {self._precision.upper()} engine "
                f"for power mode {power_mode!r} (30–90 s on first run) …"
            )
            self._engine, engine_path = self._build_engine(
                trt,
                cuda,
                model_path,
                input_shape,
                dirs=dirs,
                filename=filename,
                build_key=build_key,
                key_inputs=key_inputs,
            )
        # The engine file actually loaded; hashed into the v2 result's engine_hash.
        self._engine_path = engine_path
        # What the engine was built from, recorded in the v2 result (candidate.engine_build).
        self._engine_build = {
            "build_key": build_key,
            "built_from_model_hash": model_hash,
            "tensorrt_version": trt_version,
            "calibration_digest": calibration,
        }

        if self._engine is None:
            raise RuntimeError(
                f"TensorRT engine build failed for {model_path.name} "
                f"(precision={self._precision}). Check the log above for details."
            )

        self._context = self._engine.create_execution_context()
        self._stream = cuda.Stream()

        # Discover input / output tensor names
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
            else:
                self._output_names.append(name)

        # The engine's own I/O, cross-checked against the model's in the v2 result.
        self._engine_io = {
            "inputs": [self._tensor_spec(n, trt) for n in self._input_names],
            "outputs": [self._tensor_spec(n, trt) for n in self._output_names],
        }

        self._allocate_buffers(trt, cuda)
        self.is_loaded = True

    def _require_fast_precision(self, trt) -> None:
        """Refuse FP16 or INT8 on a GPU that TensorRT says has no fast support for it.

        The precision flag allows TensorRT to pick FP16 or INT8 kernels; it doesn't force
        them. On such a GPU the engine may run other kernels while the result records fp16
        or int8. A missing attribute is refused the same way: the support can't be checked.
        """
        attribute = {"fp16": "platform_has_fast_fp16", "int8": "platform_has_fast_int8"}.get(
            self._precision
        )
        if attribute is None:
            return
        builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
        supported = getattr(builder, attribute, None) is True
        del builder
        if not supported:
            name = self._precision.upper()
            raise RuntimeError(
                f"This GPU has no fast {name} support (TensorRT's {attribute} is not True), "
                f"so an {name} engine could run other kernels while the result records "
                f"{self._precision}. Refusing to build or load it. "
                "Run with --runtime tensorrt-fp32 on this GPU."
            )

    def _build_engine(
        self,
        trt,
        cuda,
        model_path: Path,
        input_shape: list[int] | None = None,
        *,
        dirs: list[Path],
        filename: str,
        build_key: str,
        key_inputs: dict,
    ):
        """Compile a TensorRT engine from an ONNX file and cache it (content-addressed).

        Returns (engine, engine_path).
        """
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)

        with open(model_path, "rb") as f:
            onnx_bytes = f.read()

        if not parser.parse(onnx_bytes):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(
                f"Failed to parse ONNX model {model_path.name}:\n" + "\n".join(errors)
            )

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

        # Add an optimization profile so TRT can handle dynamic input shapes.
        # For each dimension that is dynamic (-1), use the corresponding value
        # from input_shape (falling back to 1) as the concrete min/opt/max.
        protocol_shape = input_shape or []
        profile = builder.create_optimization_profile()
        network_profile: dict = {}
        for i in range(network.num_inputs):
            tensor = network.get_input(i)
            concrete_shape = tuple(
                s if s > 0 else (protocol_shape[j] if j < len(protocol_shape) else 1)
                for j, s in enumerate(tensor.shape)
            )
            profile.set_shape(
                tensor.name,
                min=concrete_shape,
                opt=concrete_shape,
                max=concrete_shape,
            )
            network_profile[tensor.name] = {
                "min": list(concrete_shape),
                "opt": list(concrete_shape),
                "max": list(concrete_shape),
            }
        config.add_optimization_profile(profile)
        # The build key was computed from the model's ONNX input signature
        # before building; the profile TensorRT actually got must be the same,
        # or the key would not describe this engine.
        if network_profile != key_inputs["input_profile"]:
            raise EngineCacheError(
                f"input profile from the parsed network {network_profile} does not match "
                f"the build key's {key_inputs['input_profile']}; refusing to cache this engine"
            )

        # load_model has already refused FP16 and INT8 where the GPU has no fast support.
        if self._precision == "fp16":
            config.set_flag(trt.BuilderFlag.FP16)

        calibrator = None
        images = ""  # the calibration images, as error messages name them
        if self._precision == "int8":
            image_set = self._calibration_set
            if image_set is None:
                raise Int8CalibrationError("INT8 engine build without calibration images")
            images = f"{image_set.n} images from {image_set.folder}"
            config.set_flag(trt.BuilderFlag.INT8)
            # The profile's shapes (the protocol's batch size) and the network's input dtypes.
            name, shape, dtype = calibration_input(
                [
                    (
                        network.get_input(i).name,
                        network_profile[network.get_input(i).name]["opt"],
                        _trt_dtype_to_numpy(network.get_input(i).dtype, trt),
                    )
                    for i in range(network.num_inputs)
                ],
                image_set.preprocessing,
            )
            calibrator = _make_calibrator(trt, cuda, image_set, name, shape, dtype)
            config.int8_calibrator = calibrator

        try:
            serialized = builder.build_serialized_network(network, config)
        except Exception as exc:
            if self._precision == "int8":
                raise RuntimeError(
                    f"INT8 engine build failed with calibration on {images}. "
                    "Try tensorrt-fp16 instead."
                ) from exc
            raise

        if calibrator is not None:
            # A failure inside TensorRT's calls to the calibrator ends the feed early; such an
            # engine was calibrated on part of the images and is refused, never cached.
            if calibrator.error is not None:
                raise Int8CalibrationError(
                    f"INT8 calibration failed after {calibrator.fed} of "
                    f"{images}: {calibrator.error}"
                ) from calibrator.error
            if serialized is not None and calibrator.fed != image_set.n:
                raise Int8CalibrationError(
                    f"TensorRT read {calibrator.fed} of {images}; "
                    "an engine calibrated on part of them is refused"
                )

        if serialized is None:
            if self._precision == "int8":
                raise RuntimeError(
                    f"INT8 engine build failed with calibration on {images}. "
                    "Try tensorrt-fp16 instead."
                )
            raise RuntimeError(
                "TensorRT builder returned None: engine serialization failed. "
                "This usually means the model contains unsupported operators or the "
                "requested precision is not supported on this GPU."
            )

        # Persist to the content-addressed cache, atomically, with its build record.
        engine_path = write_cached(
            dirs,
            filename,
            bytes(serialized),
            build_key=build_key,
            inputs=key_inputs,
            extra={"network_input_profile": network_profile},
        )
        print(f"  Engine cached → {engine_path}")

        trt_runtime = trt.Runtime(logger)
        return trt_runtime.deserialize_cuda_engine(bytes(serialized)), engine_path

    def _tensor_spec(self, name: str, trt) -> dict:
        if self._engine is None:
            raise RuntimeError("no engine loaded")
        return {
            "name": name,
            "dtype": np.dtype(_trt_dtype_to_numpy(self._engine.get_tensor_dtype(name), trt)).name,
            "shape": [int(d) for d in self._engine.get_tensor_shape(name)],
        }

    def _allocate_buffers(self, trt, cuda) -> None:
        """Allocate host numpy arrays and device buffers for all I/O tensors.

        Input host buffers are pre-filled with random float32 noise.  The same
        buffers are reused for every inference call to avoid allocating inside
        the timed measurement loop.

        This method runs unconditionally after :meth:`load_model` obtains an
        engine via EITHER path (a fresh :meth:`_build_engine` compile or a
        cache-hit deserialize), with the engine already assigned to
        ``self._engine`` — making it the single place to resolve
        ``resolved_input_shape`` from the engine's own bound tensor shape so
        cached-engine runs record the same provenance as a fresh build,
        instead of falling back to the protocol shape every time after the
        first run of a given (model, precision, power_mode).
        """
        for idx, name in enumerate(self._input_names):
            raw_shape = tuple(self._engine.get_tensor_shape(name))
            if idx == 0:
                # Primary input only. A dynamic dim (TRT reports -1 here,
                # same convention as everywhere else in this file) means the
                # loaded engine does not pin the shape — leave None rather
                # than recording -1.
                self.resolved_input_shape = (
                    [int(d) for d in raw_shape] if all(d > 0 for d in raw_shape) else None
                )
            shape = tuple(1 if d <= 0 else d for d in raw_shape)
            dtype = _trt_dtype_to_numpy(self._engine.get_tensor_dtype(name), trt)
            h_buf = np.random.randn(*shape).astype(dtype)
            d_buf = cuda.mem_alloc(h_buf.nbytes)
            self._input_buffers[name] = (h_buf, d_buf)
            self._context.set_tensor_address(name, int(d_buf))

        for name in self._output_names:
            shape = tuple(1 if d <= 0 else d for d in self._engine.get_tensor_shape(name))
            dtype = _trt_dtype_to_numpy(self._engine.get_tensor_dtype(name), trt)
            h_buf = np.empty(shape, dtype=dtype)
            d_buf = cuda.mem_alloc(h_buf.nbytes)
            self._output_buffers[name] = (h_buf, d_buf)
            self._context.set_tensor_address(name, int(d_buf))

    def warmup(self, inputs: dict, iterations: int) -> None:
        """Queue *iterations* async inference passes; sync before returning.

        Input host buffers were pre-filled in :meth:`_allocate_buffers`.
        The ``inputs`` parameter is accepted for interface compatibility but
        the TRT adapter ignores it — it uses the pre-allocated device buffers.
        """
        if iterations == 0:
            return
        for name, (h_buf, d_buf) in self._input_buffers.items():
            self._cuda.memcpy_htod_async(d_buf, h_buf, self._stream)
        for _ in range(iterations):
            self._context.execute_async_v3(self._stream.handle)
        self._stream.synchronize()

    def run_inference(self, inputs: dict) -> dict:
        """Submit one async inference pass and queue output copies to host.

        Does *not* synchronise the stream.  The caller (:meth:`run_benchmark`)
        calls ``stream.synchronize()`` before stopping the timer so that the
        GPU-to-host copy is included in the measured latency.

        Returns:
            Dict of output name → host numpy array (may not be fully populated
            until the caller synchronises the stream).
        """
        for name, (h_buf, d_buf) in self._input_buffers.items():
            self._cuda.memcpy_htod_async(d_buf, h_buf, self._stream)
        self._context.execute_async_v3(self._stream.handle)
        for name, (h_buf, d_buf) in self._output_buffers.items():
            self._cuda.memcpy_dtoh_async(h_buf, d_buf, self._stream)
        return {name: h_buf for name, (h_buf, _) in self._output_buffers.items()}

    def run_benchmark(self, inputs: dict, protocol: BenchmarkProtocol) -> LatencyStats:
        """Run the benchmark loop with CUDA stream synchronization.

        Overrides the base-class loop to call ``stream.synchronize()`` between
        each :meth:`run_inference` submission and the ``t1`` sample, ensuring
        the timer captures actual GPU execution latency (including the
        device-to-host output copy) rather than just kernel submission latency.

        Power and temperatures come from the INA3221's VDD_IN rail, sampled in a child process
        started before warm-up; the window is marked after warm-up's sync and after the last
        timed iteration, with nothing added inside the loop. When the window has no valid power
        sample, power and energy are null and still recorded as the INA3221's. Only when no
        INA3221 is readable is the post-loop tegrastats snapshot used instead
        (:meth:`collect_hardware_metrics`); ``power_source`` and the telemetry boundary say
        which ran, and each of these cases prints one line to stderr after the loop.
        """
        sampler = Ina3221WindowSampler(rail="VDD_IN").start()
        sampler_started = sampler.available
        try:
            self.warmup(inputs, protocol.warmup_iterations)
            sampler.mark_start()

            samples: list[float] = []
            for _ in range(protocol.measurement_iterations):
                t0 = time.perf_counter()
                self.run_inference(inputs)
                self._stream.synchronize()
                t1 = time.perf_counter()
                samples.append((t1 - t0) * 1000.0)

            sampler.mark_end()
        finally:
            reading = sampler.stop()

        self._last_hardware_metrics: HardwareMetrics | None
        if sampler_started:
            if reading is None or reading.sample_count == 0:
                why = sampler.reason or "every reading in the window was invalid"
                print(
                    f"power: no valid INA3221 sample in the window ({why}); power recorded as null",
                    file=sys.stderr,
                )
            window = (
                reading
                if reading is not None
                else WindowReading(None, None, None, 0, None, None, None)
            )
            peak = window.temperature_peak_celsius
            self._last_hardware_metrics = HardwareMetrics(
                watts_average=window.watts_average,
                watts_peak=window.watts_peak,
                energy_joules_window=window.energy_joules_window,
                temperature_start_celsius=window.temperature_start_celsius,
                temperature_end_celsius=window.temperature_end_celsius,
                temperature_peak_celsius=peak,
                # The same threshold as collect_hardware_metrics.
                thermal_throttle_detected=(peak > 85.0) if peak is not None else None,
                power_source="ina3221_sysfs",
                power_domain="module_rail",
                power_mode=_get_nvpmodel_mode(),
            )
            self._last_telemetry_boundary = "windowed_bracket"
        else:
            self._last_hardware_metrics = self.collect_hardware_metrics()
            if self._is_jetson():
                print(
                    f"power: INA3221 not readable ({sampler.reason}); "
                    "using the post-loop snapshot (provisional)",
                    file=sys.stderr,
                )
        stats = compute_latency_stats(samples)

        if (
            self._last_hardware_metrics is not None
            and self._last_hardware_metrics.watts_average is not None
        ):
            p50_seconds = stats.p50_ms / 1000.0
            self._last_hardware_metrics = HardwareMetrics(
                **{
                    **self._last_hardware_metrics.model_dump(),
                    "joules_per_inference": self._last_hardware_metrics.watts_average * p50_seconds,
                }
            )

        self._last_run_status: str
        self._last_run_status_reason: str | None
        self._last_run_status, self._last_run_status_reason = classify_run(
            stats.p50_ms, stats.p99_ms
        )
        print(f"✓ Benchmark complete: TensorRT {self._precision.upper()}")
        return stats

    # ------------------------------------------------------------------
    # Untimed inference (output fidelity)
    # ------------------------------------------------------------------

    def infer(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one untimed inference on the given arrays; return the outputs as host arrays.

        For output fidelity, outside :meth:`run_benchmark`, which never calls it. It runs on its
        own execution context, CUDA stream and buffers (made on the first call, released by
        :meth:`release_infer` or :meth:`unload`), so the timed loop's context, buffers and
        tensor addresses stay exactly as they were: no input given here can reach what the timed
        loop reuses. It synchronizes its stream before returning.

        Each input is cast to the engine input's dtype as the INT8 calibrator does (a float32
        tensor to a float16 input, for example); only a floating-point array is cast to a
        floating-point input, and any other dtype mismatch is refused. The casts made are in
        :attr:`last_infer_casts`. The returned arrays are copies.

        Raises:
            RuntimeError: If no engine is loaded, or TensorRT does not run the inference.
            ValueError: If the input names, shapes or dtypes don't fit the engine's.
        """
        engine, cuda = self._engine, self._cuda
        if not self.is_loaded or engine is None or cuda is None:
            raise RuntimeError("infer() needs a loaded engine; call load_model first")
        given, expected = sorted(inputs), sorted(self._input_names)
        if given != expected:
            raise ValueError(f"infer() takes the engine's inputs {expected}, got {given}")
        session = self._infer_session or self._make_infer_session(engine, cuda)
        casts: dict[str, dict[str, str] | None] = {}
        for name in self._input_names:
            h_buf, d_buf = session.inputs[name]
            array = np.asarray(inputs[name])
            if array.shape != h_buf.shape:
                raise ValueError(
                    f"infer() input {name!r} has shape {list(array.shape)}, the engine's is "
                    f"{list(h_buf.shape)}"
                )
            if array.dtype != h_buf.dtype:
                if not (
                    np.issubdtype(array.dtype, np.floating)
                    and np.issubdtype(h_buf.dtype, np.floating)
                ):
                    raise ValueError(
                        f"infer() input {name!r} is {array.dtype.name}; the engine's is "
                        f"{h_buf.dtype.name}, and only floating-point arrays are cast"
                    )
                casts[name] = {"from": array.dtype.name, "to": h_buf.dtype.name}
            else:
                casts[name] = None
            np.copyto(h_buf, array.astype(h_buf.dtype, copy=False))
            cuda.memcpy_htod_async(d_buf, h_buf, session.stream)
        if session.context.execute_async_v3(session.stream.handle) is False:
            raise RuntimeError("TensorRT did not run the inference (execute_async_v3 failed)")
        for h_buf, d_buf in session.outputs.values():
            cuda.memcpy_dtoh_async(h_buf, d_buf, session.stream)
        session.stream.synchronize()
        self.last_infer_casts = casts
        return {name: h_buf.copy() for name, (h_buf, _) in session.outputs.items()}

    def release_infer(self) -> None:
        """Free infer()'s context, stream and buffers; the next infer() makes new ones."""
        self._infer_session = None

    def _make_infer_session(self, engine, cuda) -> _InferSession:
        """infer()'s own context, stream and buffers, shaped and typed as the timed loop's."""
        session = _InferSession(engine.create_execution_context(), cuda.Stream())
        for names, timed, own in (
            (self._input_names, self._input_buffers, session.inputs),
            (self._output_names, self._output_buffers, session.outputs),
        ):
            for name in names:
                like = timed[name][0]
                h_buf = np.zeros(like.shape, dtype=like.dtype)
                d_buf = cuda.mem_alloc(h_buf.nbytes)
                own[name] = (h_buf, d_buf)
                session.context.set_tensor_address(name, int(d_buf))
        self._infer_session = session
        return session

    def unload(self) -> None:
        """Release the engine, context, stream, and CUDA buffers.

        Idempotent — safe to call before :meth:`load_model` or multiple times.
        Device memory is freed when the pycuda DeviceAllocation objects are
        garbage-collected; this method drops all references immediately.
        """
        self.release_infer()
        self._context = None
        self._engine = None
        self._stream = None
        self._input_buffers = {}
        self._output_buffers = {}
        self._input_names = []
        self._output_names = []
        self._trt = None
        self._cuda = None
        self.is_loaded = False

    # ------------------------------------------------------------------
    # Additional API
    # ------------------------------------------------------------------

    @property
    def runtime_label(self) -> str:
        """Canonical runtime string for use in BenchmarkResult.runtime."""
        return f"tensorrt-{self._precision}"

    @property
    def input_names(self) -> list[str]:
        """Return model input tensor names (empty before :meth:`load_model`)."""
        return list(self._input_names)
