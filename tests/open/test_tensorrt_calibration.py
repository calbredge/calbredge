"""TensorRT INT8 calibration on the user's own images (tensorrt_adapter.py, image_inputs.py).

INT8 is refused without a folder, without a declared preprocessing or with fewer than 50
images; it warns below 300. The calibrator is fed every image once, in the folder's order, cast
to the model input's dtype, and an engine calibrated on part of the images is refused. The
calibration digest is over the recipe and the image-set digest, and is in the build key.
Everything runs against the fake tensorrt and pycuda modules of test_tensorrt_adapter.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
import pytest
from calbredge_protocol import tensorrt_adapter as trt_adapter
from calbredge_protocol.canonical import canonical_json, sha256_hex
from calbredge_protocol.engine_cache import RECORD_SUFFIX
from calbredge_protocol.graph_variant import fp16_typing
from calbredge_protocol.image_inputs import (
    decoder_versions,
    load_image_set,
    parse_preprocessing,
    preprocess,
)
from calbredge_protocol.tensorrt_adapter import (
    INT8_CALIBRATION,
    Int8CalibrationError,
    TensorRTAdapter,
    _make_calibrator,
    calibration_batches,
    calibration_digest,
    calibration_input,
    calibration_recipe,
    load_calibration_set,
)
from PIL import Image, features

from tests.open.calibration_images import (
    PREPROCESSING,
    SIZE,
    calibration_kwargs,
    drain_calibrator,
    write_images,
)
from tests.open.test_tensorrt_adapter import (
    _engines,
    _make_builder_mock,
    _make_cuda_mock,
    _make_engine_mock,
    _make_trt_mock,
    _patch_modules,
    _write_onnx,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def env(tmp_path):
    """Fake TensorRT whose network input is 1x3xSIZExSIZE ``dtype``; yields what tests need."""
    trt = _make_trt_mock()
    cuda = _make_cuda_mock()
    engine, _ = _make_engine_mock(trt)
    builder, _, config, _, network = _make_builder_mock(trt, engine)
    network.get_input.return_value.shape = [1, 3, SIZE, SIZE]
    drain_calibrator(builder, config)
    with (
        _patch_modules(trt, cuda),
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(trt_adapter, "_get_nvpmodel_mode", lambda: None)
        yield SimpleNamespace(
            trt=trt,
            cuda=cuda,
            builder=builder,
            config=config,
            network=network,
            model=_write_onnx(tmp_path / "model.onnx", shape=(1, 3, SIZE, SIZE)),
        )


def _fed(cuda) -> list[np.ndarray]:
    """The arrays copied to the calibration buffer, in order."""
    return [c.args[1] for c in cuda.memcpy_htod.call_args_list]


# --- refusals ------------------------------------------------------------------------------


def test_int8_without_a_folder_is_refused_before_tensorrt_is_touched(tmp_path, env):
    with pytest.raises(Int8CalibrationError, match="needs a folder of your own calibration"):
        TensorRTAdapter(precision="int8").load_model(env.model)
    env.trt.Builder.assert_not_called()
    assert _engines(env.model, "int8", "default") == []


def test_int8_without_declared_preprocessing_is_refused(tmp_path, env):
    folder = write_images(tmp_path / "calibration", 60)
    adapter = TensorRTAdapter(precision="int8", calibration_images=folder)
    with pytest.raises(Int8CalibrationError, match="no preprocessing is declared"):
        adapter.load_model(env.model)
    env.trt.Builder.assert_not_called()


def test_int8_with_an_invalid_preprocessing_is_refused(tmp_path, env):
    kwargs = calibration_kwargs(tmp_path, preprocessing={**PREPROCESSING, "layout": "chw"})
    with pytest.raises(Int8CalibrationError, match="preprocessing is invalid"):
        TensorRTAdapter(precision="int8", **kwargs).load_model(env.model)


def test_a_folder_holding_something_else_is_refused(tmp_path, env):
    kwargs = calibration_kwargs(tmp_path, 60)
    (kwargs["calibration_images"] / "notes.txt").write_text("x")
    with pytest.raises(Int8CalibrationError, match=r"notes\.txt"):
        TensorRTAdapter(precision="int8", **kwargs).load_model(env.model)


def test_fewer_than_50_images_are_refused(tmp_path, env):
    with pytest.raises(Int8CalibrationError, match=r"at least 50 images; .* holds 49"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path, 49)).load_model(env.model)
    env.trt.Builder.assert_not_called()


def test_50_images_are_used_with_a_warning(tmp_path, env, capsys):
    TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path, 50)).load_model(env.model)
    assert "INT8 calibration on 50 images" in capsys.readouterr().err
    assert len(_fed(env.cuda)) == 50


def _set_args(tmp_path, n):
    kwargs = calibration_kwargs(tmp_path, n)
    return {"folder": kwargs["calibration_images"], "preprocessing": PREPROCESSING}


def test_299_images_warn_and_300_do_not(tmp_path, capsys):
    assert load_calibration_set(**_set_args(tmp_path / "a", 299)).n == 299
    assert "INT8 calibration on 299 images" in capsys.readouterr().err
    assert load_calibration_set(**_set_args(tmp_path / "b", 300)).n == 300
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize(
    "kwargs",
    [{"calibration_images": "imgs"}, {"calibration_preprocessing": PREPROCESSING}],
)
def test_calibration_arguments_are_refused_outside_int8(precision, kwargs):
    with pytest.raises(ValueError, match="for INT8 only"):
        TensorRTAdapter(precision=precision, **kwargs)


def test_an_int8_adapter_can_be_made_without_images():
    """Only loading needs them: the label and the support checks work on a bare adapter."""
    assert TensorRTAdapter(precision="int8").runtime_label == "tensorrt-int8"


# --- an FP16-typed graph ------------------------------------------------------------------


def write_fp16_onnx(path: Path, *, fp16_input: bool = True, fp16_weight: bool = True) -> Path:
    """A tiny graph like yolov8n's FP16 export: a float16 input, float16 initializers, or both."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    io_type = TensorProto.FLOAT16 if fp16_input else TensorProto.FLOAT
    weight = np.zeros((4,), dtype=np.float16 if fp16_weight else np.float32)
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output0"])],
        "fp16",
        [helper.make_tensor_value_info("images", io_type, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", io_type, [1, 3, SIZE, SIZE])],
        initializer=[
            numpy_helper.from_array(weight, "w0"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.int64), "shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_an_fp16_exported_graph_is_refused_before_anything_is_read_or_built(tmp_path, env, capsys):
    """The yolov8n case: TensorRT's quantization pass fails on an FP16 export (min_ <= max_),
    with noise or real images; the refusal comes first, names why and says to export in FP32."""
    model = write_fp16_onnx(tmp_path / "yolov8n.onnx")
    adapter = TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path))
    with pytest.raises(Int8CalibrationError) as refused:
        adapter.load_model(model)
    message = str(refused.value)
    assert "yolov8n.onnx: the graph is exported in FP16" in message
    assert "input 'images' is float16; 1 of its 2 initializers are float16" in message
    assert "Export the model in FP32" in message
    env.trt.Builder.assert_not_called()
    env.cuda.memcpy_htod.assert_not_called()
    assert adapter._calibration_set is None  # the images were never read
    assert "INT8 calibration on" not in capsys.readouterr().err
    assert _engines(model, "int8", "default") == []


def test_float16_initializers_alone_are_refused(tmp_path, env):
    model = write_fp16_onnx(tmp_path / "m.onnx", fp16_input=False)
    with pytest.raises(Int8CalibrationError, match=r"\(1 of its 2 initializers are float16\)"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(model)


def test_a_float16_input_alone_is_refused(tmp_path, env):
    model = write_fp16_onnx(tmp_path / "m.onnx", fp16_weight=False)
    with pytest.raises(Int8CalibrationError, match=r"\(input 'images' is float16\)"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(model)


def test_an_fp32_graph_is_not_fp16_typed(env):
    assert fp16_typing(env.model) == []


def test_fp16_runs_of_an_fp16_graph_are_unaffected(tmp_path, env):
    model = write_fp16_onnx(tmp_path / "yolov8n.onnx")
    TensorRTAdapter(precision="fp16").load_model(model)
    assert len(_engines(model, "fp16", "default")) == 1


def test_an_unreadable_graph_is_refused_as_unparseable(tmp_path, env):
    model = tmp_path / "broken.onnx"
    model.write_bytes(b"not an onnx file")
    with pytest.raises(RuntimeError, match=r"Failed to parse ONNX model broken\.onnx"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(model)
    env.trt.Builder.assert_not_called()


# --- the calibration digest ----------------------------------------------------------------


def test_the_recipe_is_pinned():
    assert INT8_CALIBRATION == {
        "name": "user_images_minmax",
        "calibrator": "IInt8MinMaxCalibrator",
        "batch_size": 1,
        "order": "folder",
        "cast": "input_dtype",
    }


def test_the_digest_is_over_the_recipe_and_the_image_set(tmp_path):
    image_set = load_calibration_set(**_set_args(tmp_path, 50))
    recipe = {**INT8_CALIBRATION, "decoder": decoder_versions()}
    expected = sha256_hex(canonical_json({"image_set": image_set.digest, "recipe": recipe}))
    assert calibration_digest(image_set) == expected


def test_the_recipe_records_the_decoder_versions():
    assert decoder_versions() == {
        "pillow": PIL.__version__,
        "libjpeg": features.version("jpg"),
        "libjpeg_turbo": features.version("libjpeg_turbo"),
    }
    assert calibration_recipe()["decoder"] == decoder_versions()


@pytest.mark.parametrize(
    ("target", "name", "value"),
    [
        (PIL, "__version__", "99.0.0"),
        (features, "version", lambda feature: f"other-{feature}"),
    ],
)
def test_a_decoder_upgrade_is_a_new_digest_and_build_key(tmp_path, env, target, name, value):
    """The same images and preprocessing under another Pillow or libjpeg build another engine."""
    kwargs = calibration_kwargs(tmp_path)
    before = TensorRTAdapter(precision="int8", **kwargs)
    before.load_model(env.model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(target, name, value)
        after = TensorRTAdapter(precision="int8", **kwargs)
        after.load_model(env.model)
    assert before._engine_build["calibration_digest"] != after._engine_build["calibration_digest"]
    assert before._engine_build["build_key"] != after._engine_build["build_key"]
    assert env.builder.build_serialized_network.call_count == 2


def test_the_image_set_digest_is_free_of_the_decoder_versions(tmp_path, monkeypatch):
    folder = write_images(tmp_path / "c", 2)
    before = load_image_set(folder, PREPROCESSING).digest
    monkeypatch.setattr(PIL, "__version__", "99.0.0")
    monkeypatch.setattr(features, "version", lambda feature: f"other-{feature}")
    assert load_image_set(folder, PREPROCESSING).digest == before


def test_the_digest_changes_with_one_byte_the_order_or_the_preprocessing(tmp_path):
    folder = write_images(tmp_path / "calibration", 50)
    base = calibration_digest(load_image_set(folder, PREPROCESSING))
    bgr = calibration_digest(load_image_set(folder, {**PREPROCESSING, "channel_order": "bgr"}))
    (folder / "000.png").rename(folder / "999.png")  # the first image moves to the end
    reordered = calibration_digest(load_image_set(folder, PREPROCESSING))
    Image.new("RGB", (4, 4), (1, 2, 3)).save(folder / "999.png")
    edited = calibration_digest(load_image_set(folder, PREPROCESSING))
    assert len({base, bgr, reordered, edited}) == 4


def test_the_digest_is_in_engine_build_and_the_build_key(tmp_path, env):
    kwargs = calibration_kwargs(tmp_path)
    adapter = TensorRTAdapter(precision="int8", **kwargs)
    adapter.load_model(env.model)
    expected = calibration_digest(load_image_set(kwargs["calibration_images"], PREPROCESSING))
    assert adapter._engine_build["calibration_digest"] == expected
    (engine,) = _engines(env.model, "int8", "default")
    record = json.loads(
        engine.with_name(engine.name[: -len(".engine")] + RECORD_SUFFIX).read_text()
    )
    assert record["inputs"]["calibration_digest"] == expected


def test_another_image_set_builds_another_engine(tmp_path, env):
    first = TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path / "a", 50))
    first.load_model(env.model)
    again = TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path / "a", 50))
    again.load_model(env.model)
    other = TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path / "b", 51))
    other.load_model(env.model)
    assert env.builder.build_serialized_network.call_count == 2
    assert first._engine_build["build_key"] == again._engine_build["build_key"]
    assert first._engine_build["build_key"] != other._engine_build["build_key"]
    assert len(_engines(env.model, "int8", "default")) == 2


def test_fp16_records_no_calibration_and_feeds_nothing(env):
    adapter = TensorRTAdapter(precision="fp16")
    adapter.load_model(env.model)
    assert adapter._engine_build["calibration_digest"] is None
    env.cuda.memcpy_htod.assert_not_called()


# --- the feed: order and cast --------------------------------------------------------------


def test_every_image_is_fed_once_in_the_folder_order(tmp_path, env):
    kwargs = calibration_kwargs(tmp_path, 50)
    TensorRTAdapter(precision="int8", **kwargs).load_model(env.model)
    fed = _fed(env.cuda)
    assert [int(batch[0, 0, 0, 0]) for batch in fed] == list(range(50))
    image_set = load_image_set(kwargs["calibration_images"], PREPROCESSING)
    for batch, tensor in zip(fed, image_set.tensors(SIZE, SIZE), strict=True):
        np.testing.assert_array_equal(batch, tensor[np.newaxis])


def test_an_fp16_input_is_fed_fp16(tmp_path, env):
    """yolov8n's input is FP16: the float32 tensors are cast to it."""
    env.network.get_input.return_value.dtype = env.trt.DataType.HALF
    TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(env.model)
    fed = _fed(env.cuda)
    assert {batch.dtype for batch in fed} == {np.dtype(np.float16)}
    assert all(batch.shape == (1, 3, SIZE, SIZE) and batch.flags.c_contiguous for batch in fed)


def test_the_cast_is_the_preprocessed_tensor_cast(tmp_path):
    pre = {**PREPROCESSING, "mean": [10.0, 20.0, 30.0], "std": [3.0, 7.0, 0.1]}
    folder = write_images(tmp_path / "c", 3)
    image_set = load_image_set(folder, pre)
    batches = list(calibration_batches(image_set, (1, 3, SIZE, SIZE), np.float16))
    for batch, path in zip(batches, image_set.paths, strict=True):
        with Image.open(path) as image:
            want = preprocess(image, parse_preprocessing(pre), SIZE, SIZE)
        np.testing.assert_array_equal(batch, want[np.newaxis].astype(np.float16))


def test_an_nhwc_input_takes_height_and_width_from_its_own_axes(tmp_path):
    pre = {**PREPROCESSING, "layout": "nhwc"}
    image_set = load_image_set(write_images(tmp_path / "c", 2), pre)
    batches = list(calibration_batches(image_set, (1, 6, 5, 3), np.float32))
    assert [b.shape for b in batches] == [(1, 6, 5, 3), (1, 6, 5, 3)]


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (
            [("a", (1, 3, 8, 8), np.float32), ("b", (1, 3, 8, 8), np.float32)],
            "one image input; this model has 2",
        ),
        ([("a", (2, 3, 8, 8), np.float32)], "not a batch-1"),
        ([("a", (1, 8, 8, 3), np.float32)], "not a batch-1, 3-channel"),
        ([("a", (1, 3, 8), np.float32)], "not a batch-1"),
        ([("a", (1, 3, 8, 8), np.int8)], "cast only to float32 or float16"),
        ([("a", (1, 3, 8, 8), np.uint8)], "cast only to float32 or float16"),
    ],
)
def test_inputs_the_images_cannot_feed_are_refused(inputs, message):
    with pytest.raises(Int8CalibrationError, match=message):
        calibration_input(inputs, parse_preprocessing(PREPROCESSING))


def test_a_tensor_that_does_not_fit_the_input_is_refused(tmp_path):
    """calibration_input rules this out; the feed checks every batch's shape all the same."""
    image_set = load_image_set(write_images(tmp_path / "c", 1), {**PREPROCESSING, "layout": "nhwc"})
    with pytest.raises(Int8CalibrationError, match=r"shape \[1, 3, 8, 3\], the input"):
        list(calibration_batches(image_set, (1, 3, 8, 8), np.float32))


def test_an_int8_build_without_a_calibration_set_is_refused(env, monkeypatch):
    """The build refuses on its own too, whatever load_model let through."""
    monkeypatch.setattr(trt_adapter, "load_calibration_set", lambda *_: None)
    with pytest.raises(Int8CalibrationError, match="without calibration images"):
        TensorRTAdapter(precision="int8").load_model(env.model)
    env.builder.build_serialized_network.assert_not_called()


def test_a_model_input_the_images_cannot_feed_is_refused_at_build(tmp_path, env):
    env.network.get_input.return_value.dtype = env.trt.DataType.INT32
    with pytest.raises(Int8CalibrationError, match="int32"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(env.model)
    env.builder.build_serialized_network.assert_not_called()
    assert _engines(env.model, "int8", "default") == []


# --- the calibrator ------------------------------------------------------------------------


def _calibrator(tmp_path, n=3, dtype=np.float32):
    trt, cuda = _make_trt_mock(), _make_cuda_mock()
    image_set = load_image_set(write_images(tmp_path / "c", n), PREPROCESSING)
    cal = _make_calibrator(trt, cuda, image_set, "images", (1, 3, SIZE, SIZE), dtype)
    return cal, cuda, image_set


def test_the_calibrator_gives_batch_1_then_none_after_the_last_image(tmp_path):
    cal, cuda, _ = _calibrator(tmp_path, 3)
    assert cal.get_batch_size() == 1
    assert [cal.get_batch(["images"]) is not None for _ in range(3)] == [True] * 3
    assert cal.get_batch(["images"]) is None
    assert cal.fed == 3
    assert cal.error is None
    cuda.mem_alloc.assert_called_once_with(3 * SIZE * SIZE * 4)


def test_the_calibrator_is_tensorrts_minmax_calibrator(tmp_path):
    trt = _make_trt_mock()
    image_set = load_image_set(write_images(tmp_path / "c", 3), PREPROCESSING)
    shape = (1, 3, SIZE, SIZE)
    cal = _make_calibrator(trt, _make_cuda_mock(), image_set, "images", shape, np.float32)
    assert isinstance(cal, trt.IInt8MinMaxCalibrator)


def test_the_calibrator_keeps_no_cache(tmp_path):
    cal, _, _ = _calibrator(tmp_path)
    assert cal.read_calibration_cache() is None
    cal.write_calibration_cache(b"x")
    assert cal.read_calibration_cache() is None


def test_the_calibrator_keeps_an_error_and_stops(tmp_path):
    cal, _, image_set = _calibrator(tmp_path, 3)
    assert cal.get_batch(["images"]) is not None
    Image.new("RGB", (4, 4), (9, 9, 9)).save(image_set.paths[1])
    assert cal.get_batch(["images"]) is None
    assert "changed after the image set was read" in str(cal.error)
    assert cal.get_batch(["images"]) is None
    assert cal.fed == 1


def test_the_calibrator_refuses_other_input_names(tmp_path):
    cal, _, _ = _calibrator(tmp_path)
    assert cal.get_batch(["other"]) is None
    assert isinstance(cal.error, Int8CalibrationError)


def test_an_image_changed_during_calibration_refuses_the_engine(tmp_path, env):
    kwargs = calibration_kwargs(tmp_path, 50)
    adapter = TensorRTAdapter(precision="int8", **kwargs)
    original = env.builder.build_serialized_network.side_effect

    def build(network, config):
        Image.new("RGB", (4, 4), (9, 9, 9)).save(kwargs["calibration_images"] / "010.png")
        return original(network, config)

    env.builder.build_serialized_network.side_effect = build
    with pytest.raises(Int8CalibrationError, match="failed after 10 of 50 images"):
        adapter.load_model(env.model)
    assert _engines(env.model, "int8", "default") == []


def test_an_engine_calibrated_on_part_of_the_images_is_refused(tmp_path, env):
    drain_calibrator(env.builder, env.config, limit=10)
    with pytest.raises(Int8CalibrationError, match="read 10 of 50 images"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(env.model)
    assert _engines(env.model, "int8", "default") == []


def test_a_failed_build_names_the_images(tmp_path, env):
    drain_calibrator(env.builder, env.config, result=None)
    with pytest.raises(RuntimeError, match="INT8 engine build failed with calibration on 50"):
        TensorRTAdapter(precision="int8", **calibration_kwargs(tmp_path)).load_model(env.model)
