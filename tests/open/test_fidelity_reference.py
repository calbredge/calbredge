"""Tests for the FP32 fidelity reference (protocol/calbredge_protocol/fidelity_reference.py).

The reference runs a small synthesized graph in ONNX Runtime on the CPU over a folder of
images, so its outputs can be checked against numpy. The cache tests cover a hit, and a miss
when any one of the key's fields changes; the fidelity-set tests cover the 200 and 500
boundaries and the overlap refusal.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from calbredge.hasher import compute_model_hash
from calbredge_protocol import fidelity_reference as ref
from calbredge_protocol.fidelity_reference import (
    FIDELITY_REFUSE_BELOW,
    FIDELITY_WARN_BELOW,
    FidelityReferenceError,
    FidelitySetError,
    ReferenceKey,
    check_fidelity_set,
    load_cached,
    reference_key,
    reference_outputs,
    run_reference,
    write_cached,
)
from calbredge_protocol.image_inputs import ImageSet, load_image_set, parse_preprocessing
from PIL import Image, features

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

pytestmark = pytest.mark.unit

SIZE = 8
SPEC = {
    "channel_order": "rgb",
    "layout": "nchw",
    "resize": "stretch",
    "mean": [0, 0, 0],
    "std": [1, 1, 1],
}
KEY_FIELDS = (
    "model_hash",
    "image_set_digest",
    "onnxruntime_distribution",
    "onnxruntime_version",
    "execution_provider",
    "graph_optimization_level",
    "intra_op_num_threads",
    "inter_op_num_threads",
    "decoder",
)


def _model(
    path: Path,
    *,
    shape=("batch", 3, SIZE, SIZE),
    scale=2.0,
    fp16=False,
    elem_type=TensorProto.FLOAT,
    extra_input=False,
) -> Path:
    """A graph with two outputs: ``scaled`` (the input times ``scale``) and ``total`` (its sum)."""
    inputs = [helper.make_tensor_value_info("pixels", elem_type, list(shape))]
    if extra_input:
        inputs.append(helper.make_tensor_value_info("other", TensorProto.FLOAT, [1]))
    if fp16:
        initializers = [helper.make_tensor("k16", TensorProto.FLOAT16, [], [scale])]
        nodes = [helper.make_node("Cast", ["k16"], ["k"], to=TensorProto.FLOAT)]
    else:
        initializers = [helper.make_tensor("k", elem_type, [], [scale])]
        nodes = []
    nodes += [
        helper.make_node("Mul", ["pixels", "k"], ["scaled"]),
        helper.make_node("ReduceSum", ["pixels"], ["total"], keepdims=0),
    ]
    outputs = [
        helper.make_tensor_value_info("scaled", elem_type, list(shape)),
        helper.make_tensor_value_info("total", elem_type, []),
    ]
    graph = helper.make_graph(nodes, "reference_test", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _images(tmp_path: Path, count=3, name="images", start=0) -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(start, start + count):
        Image.new("RGB", (5, 7), (i * 30 % 256, 100 + i, 250 - i)).save(folder / f"{i:03d}.png")
    return folder


def _set(folder: Path, **changes) -> ImageSet:
    return load_image_set(folder, {**SPEC, **changes})


@pytest.fixture
def model(tmp_path):
    return _model(tmp_path / "model.onnx")


@pytest.fixture
def images(tmp_path):
    return _set(_images(tmp_path))


# --- the reference ---------------------------------------------------------------------------


def test_outputs_are_the_graph_run_on_each_image_in_order(model, images):
    names, outputs = run_reference(model, images)
    assert names == ("scaled", "total")
    expected = list(images.tensors(SIZE, SIZE))
    assert len(outputs) == images.n == 3
    for (scaled, total), tensor in zip(outputs, expected, strict=True):
        assert scaled.dtype == np.float32
        assert scaled.shape == (1, 3, SIZE, SIZE)  # batch dimension kept, as returned
        np.testing.assert_array_equal(scaled[0], tensor * 2)
        np.testing.assert_allclose(total, tensor.sum(), rtol=1e-6)


def test_nhwc_layout_reads_height_and_width_from_its_axes(tmp_path):
    model = _model(tmp_path / "nhwc.onnx", shape=(1, SIZE + 2, SIZE, 3))
    image_set = _set(_images(tmp_path), layout="nhwc")
    _, outputs = run_reference(model, image_set)
    assert outputs[0][0].shape == (1, SIZE + 2, SIZE, 3)


def test_the_session_is_cpu_only_one_thread_with_optimisation_disabled(model, images, monkeypatch):
    import onnxruntime as ort

    seen = {}
    real = ort.InferenceSession

    def spy(path, sess_options=None, providers=None):
        assert sess_options is not None
        seen["providers"] = providers
        seen["level"] = sess_options.graph_optimization_level
        seen["intra"] = sess_options.intra_op_num_threads
        seen["inter"] = sess_options.inter_op_num_threads
        seen["mode"] = sess_options.execution_mode
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(ort, "InferenceSession", spy)
    run_reference(model, images)
    assert seen == {
        "providers": ["CPUExecutionProvider"],
        "level": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "intra": 1,
        "inter": 1,
        "mode": ort.ExecutionMode.ORT_SEQUENTIAL,
    }


def test_a_provider_other_than_the_cpu_is_refused(model, images, monkeypatch):
    import onnxruntime as ort

    real = ort.InferenceSession

    class OtherProvider:
        def __init__(self, *args, **kwargs):
            self._session = real(*args, **kwargs)

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", OtherProvider)
    with pytest.raises(FidelityReferenceError, match="not CPUExecutionProvider alone"):
        run_reference(model, images)


def test_an_fp16_graph_is_refused_never_cast(tmp_path, images):
    model = _model(tmp_path / "fp16.onnx", fp16=True)
    with pytest.raises(FidelityReferenceError, match=r"exported in FP16.*initializers are float16"):
        run_reference(model, images)


def test_a_float16_input_is_refused(tmp_path, images):
    model = _model(tmp_path / "fp16in.onnx", elem_type=TensorProto.FLOAT16)
    with pytest.raises(FidelityReferenceError, match="input 'pixels' is float16"):
        run_reference(model, images)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"extra_input": True}, "has 2 inputs"),
        ({"elem_type": TensorProto.DOUBLE}, "is tensor\\(double\\), not tensor\\(float\\)"),
        ({"shape": (1, 3, SIZE * SIZE)}, "has rank 3"),
        ({"shape": (2, 3, SIZE, SIZE)}, "fixed batch of 2"),
        ({"shape": (1, 3, "h", "w")}, "no fixed height and width"),
        ({"shape": (1, 1, SIZE, SIZE)}, "has 1 channels"),
    ],
)
def test_an_input_the_image_set_cannot_feed_is_refused(tmp_path, images, kwargs, match):
    model = _model(tmp_path / "bad.onnx", **kwargs)
    with pytest.raises(FidelityReferenceError, match=match):
        run_reference(model, images)


def test_onnxruntime_missing_is_refused_by_name(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_ort(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ort)
    with pytest.raises(FidelityReferenceError, match="pip install onnxruntime"):
        ref.onnxruntime_version()


# --- the key ---------------------------------------------------------------------------------


def test_the_key_holds_exactly_its_fields(model, images):
    key = reference_key(model, images)
    assert tuple(key.fields()) == KEY_FIELDS
    assert tuple(f.name for f in dataclasses.fields(ReferenceKey)) == KEY_FIELDS


def test_the_key_records_what_is_installed(model, images):
    import onnxruntime as ort
    import PIL

    key = reference_key(model, images)
    assert key.model_hash == compute_model_hash(model)  # the agent's model_hash
    assert key.image_set_digest == images.digest
    assert key.onnxruntime_version == ort.__version__
    assert key.onnxruntime_distribution == _installed_distribution()
    assert key.execution_provider == "CPUExecutionProvider"
    assert key.graph_optimization_level == "ORT_DISABLE_ALL"
    assert key.intra_op_num_threads == 1
    assert key.inter_op_num_threads == 1
    assert key.decoder == {
        "pillow": PIL.__version__,
        "libjpeg": features.version("jpg"),
        "libjpeg_turbo": features.version("libjpeg_turbo"),
    }


def _installed_distribution() -> str:
    from importlib import metadata

    (name,) = metadata.packages_distributions()["onnxruntime"]
    return name.lower().replace("_", "-")


@pytest.mark.parametrize(
    ("provided", "expected"),
    [
        (["onnxruntime"], "onnxruntime"),
        (["onnxruntime-gpu"], "onnxruntime-gpu"),
        (["onnxruntime_gpu"], "onnxruntime-gpu"),
        (["ONNXRuntime.GPU", "onnxruntime-gpu"], "onnxruntime-gpu"),  # one build, two spellings
    ],
)
def test_the_distribution_is_read_from_the_metadata_and_normalised(monkeypatch, provided, expected):
    monkeypatch.setattr(ref, "_providing_onnxruntime", lambda: tuple(provided))
    assert ref.onnxruntime_distribution() == expected


def test_the_providing_distributions_come_from_the_package_metadata(monkeypatch):
    fake = {"onnxruntime": ["onnxruntime-gpu"], "numpy": ["numpy"]}
    monkeypatch.setattr(ref.metadata, "packages_distributions", lambda: fake)
    assert ref._providing_onnxruntime.__wrapped__() == ("onnxruntime-gpu",)


def test_no_distribution_providing_onnxruntime_is_refused(monkeypatch):
    monkeypatch.setattr(ref, "_providing_onnxruntime", tuple)
    with pytest.raises(FidelityReferenceError, match="no installed distribution's metadata"):
        ref.onnxruntime_distribution()


def test_two_distributions_providing_onnxruntime_are_refused(monkeypatch):
    both = ("onnxruntime", "onnxruntime-gpu")
    monkeypatch.setattr(ref, "_providing_onnxruntime", lambda: both)
    with pytest.raises(FidelityReferenceError, match="onnxruntime and onnxruntime-gpu are all"):
        ref.onnxruntime_distribution()


def test_the_image_set_digest_covers_the_preprocessing(tmp_path, model):
    folder = _images(tmp_path)
    a = reference_key(model, _set(folder))
    b = reference_key(model, _set(folder, mean=[1, 0, 0]))
    assert a.image_set_digest != b.image_set_digest


# --- the cache -------------------------------------------------------------------------------


def test_a_second_call_is_a_cache_hit_without_running_the_graph(
    tmp_path, model, images, monkeypatch
):
    cache = tmp_path / "cache"
    first = reference_outputs(model, images, cache)
    assert not first.from_cache
    assert sorted(p.suffix for p in cache.iterdir()) == [".json", ".npz"]

    def never(*args, **kwargs):
        raise AssertionError("the graph ran on a cache hit")

    monkeypatch.setattr(ref, "run_reference", never)
    second = reference_outputs(model, images, cache)
    assert second.from_cache
    assert second.key == first.key
    assert second.output_names == first.output_names
    assert second.n == first.n == 3
    for got, want in zip(second.outputs, first.outputs, strict=True):
        for g, w in zip(got, want, strict=True):
            assert g.dtype == w.dtype
            np.testing.assert_array_equal(g, w)


def _changed(key: ReferenceKey, field: str) -> ReferenceKey:
    if field == "decoder":
        return dataclasses.replace(key, decoder={**key.decoder, "pillow": "0.0.0"})
    if isinstance(getattr(key, field), int):
        return dataclasses.replace(key, **{field: getattr(key, field) + 1})
    return dataclasses.replace(key, **{field: getattr(key, field) + "-changed"})


@pytest.mark.parametrize("field", KEY_FIELDS)
def test_changing_any_one_of_the_key_fields_is_a_miss(tmp_path, model, images, field):
    cache = tmp_path / "cache"
    key = reference_key(model, images)
    names, outputs = run_reference(model, images)
    write_cached(cache, key, names, outputs)
    assert load_cached(cache, key) is not None
    other = _changed(key, field)
    assert other.digest != key.digest
    assert load_cached(cache, other) is None


@pytest.mark.parametrize(
    "change",
    [
        "model",
        "images",
        "preprocessing",
        "distribution",
        "onnxruntime",
        "intra_op_threads",
        "inter_op_threads",
        "decoder",
        "libjpeg_turbo",
    ],
)
def test_a_real_change_recomputes(tmp_path, model, images, monkeypatch, change):
    cache = tmp_path / "cache"
    reference_outputs(model, images, cache)
    if change == "model":
        model = _model(tmp_path / "other.onnx", scale=3.0)
    elif change == "images":
        images = _set(_images(tmp_path, name="more", count=4))
    elif change == "preprocessing":
        images = _set(images.folder, channel_order="bgr")
    elif change == "distribution":
        # the same version, another build of it
        monkeypatch.setattr(ref, "onnxruntime_distribution", lambda: "onnxruntime-gpu-other")
    elif change == "onnxruntime":
        monkeypatch.setattr(ref, "onnxruntime_version", lambda: "99.0.0")
    elif change == "intra_op_threads":
        monkeypatch.setattr(ref, "REFERENCE_INTRA_OP_THREADS", 2)
    elif change == "inter_op_threads":
        monkeypatch.setattr(ref, "REFERENCE_INTER_OP_THREADS", 2)
    elif change == "decoder":
        real = ref.decoder_versions()
        monkeypatch.setattr(ref, "decoder_versions", lambda: {**real, "pillow": "1"})
    else:
        real = ref.decoder_versions()
        monkeypatch.setattr(ref, "decoder_versions", lambda: {**real, "libjpeg_turbo": None})
    again = reference_outputs(model, images, cache)
    assert not again.from_cache
    assert len(list(cache.glob("*.npz"))) == 2


def test_the_provider_and_level_constants_are_in_the_key(model, images, monkeypatch):
    base = reference_key(model, images)
    monkeypatch.setattr(ref, "REFERENCE_PROVIDER", "OtherExecutionProvider")
    assert reference_key(model, images).digest != base.digest
    monkeypatch.undo()
    monkeypatch.setattr(ref, "REFERENCE_OPTIMIZATION", "ORT_ENABLE_ALL")
    assert reference_key(model, images).digest != base.digest


def test_outputs_without_their_record_are_absent(tmp_path, model, images):
    cache = tmp_path / "cache"
    first = reference_outputs(model, images, cache)
    (cache / f"{first.key.digest}.json").unlink()
    assert load_cached(cache, first.key) is None
    assert not reference_outputs(model, images, cache).from_cache


def test_an_edited_record_is_refused(tmp_path, model, images):
    cache = tmp_path / "cache"
    key = reference_outputs(model, images, cache).key
    record_path = cache / f"{key.digest}.json"
    record = json.loads(record_path.read_text())
    record["key"]["onnxruntime_version"] = "edited"
    record_path.write_text(json.dumps(record))
    with pytest.raises(FidelityReferenceError, match="does not hold this key's fields"):
        load_cached(cache, key)


def test_edited_outputs_are_refused(tmp_path, model, images):
    cache = tmp_path / "cache"
    key = reference_outputs(model, images, cache).key
    outputs_path = cache / f"{key.digest}.npz"
    outputs_path.write_bytes(outputs_path.read_bytes() + b"x")
    with pytest.raises(FidelityReferenceError, match="do not match their record's SHA-256"):
        reference_outputs(model, images, cache)


def test_an_inconsistent_record_is_refused(tmp_path, model, images):
    cache = tmp_path / "cache"
    key = reference_outputs(model, images, cache).key
    record_path = cache / f"{key.digest}.json"
    record = json.loads(record_path.read_text())
    record["n"] = 4
    record_path.write_text(json.dumps(record))
    with pytest.raises(FidelityReferenceError, match="inconsistent"):
        load_cached(cache, key)


def test_a_missing_model_is_refused(tmp_path, images):
    with pytest.raises(FidelityReferenceError, match="model file not found"):
        reference_key(tmp_path / "absent.onnx", images)


# --- the fidelity set ------------------------------------------------------------------------


def _fake_set(n: int, prefix="f") -> ImageSet:
    """An ImageSet of n distinct files, without the files: the checks read only its digests."""
    return ImageSet(
        Path(f"/sets/{prefix}"),
        tuple(Path(f"/sets/{prefix}/{i:04d}.png") for i in range(n)),
        tuple(f"{prefix}{i:063d}" for i in range(n)),
        parse_preprocessing(SPEC),
    )


@pytest.mark.parametrize("n", [0, 1, FIDELITY_REFUSE_BELOW - 1])
def test_below_200_is_refused(n):
    with pytest.raises(FidelitySetError, match=f"holds {n} images; fidelity needs at least 200"):
        check_fidelity_set(_fake_set(n), None)


@pytest.mark.parametrize("n", [FIDELITY_REFUSE_BELOW, FIDELITY_WARN_BELOW - 1])
def test_200_to_499_is_warned_and_n_recorded(n, capsys):
    result = check_fidelity_set(_fake_set(n), None)
    assert result.n == n
    assert len(result.warnings) == 1
    assert f"holds {n} images, fewer than the 500 recommended" in result.warnings[0]
    assert result.warnings[0] in capsys.readouterr().err


@pytest.mark.parametrize("n", [FIDELITY_WARN_BELOW, 1000])
def test_500_or_more_passes_without_a_warning(n, capsys):
    fidelity = _fake_set(n)
    result = check_fidelity_set(fidelity, _fake_set(300, prefix="c"))
    assert result.n == n
    assert result.image_set_digest == fidelity.digest
    assert result.warnings == ()
    assert capsys.readouterr().err == ""


def test_overlap_with_the_calibration_set_is_refused_by_file_digest():
    fidelity = _fake_set(500)
    calibration = _fake_set(300, prefix="c")
    shared = dataclasses.replace(
        calibration, file_digests=(*calibration.file_digests[:-1], fidelity.file_digests[42])
    )
    with pytest.raises(FidelitySetError, match="share 1 image"):
        check_fidelity_set(fidelity, shared)


def test_the_size_is_refused_before_the_overlap_is_checked():
    fidelity = _fake_set(10)
    with pytest.raises(FidelitySetError, match="fidelity needs at least 200"):
        check_fidelity_set(fidelity, fidelity)


def test_overlap_on_real_folders_is_found_by_content_not_name(tmp_path):
    calibration = _set(_images(tmp_path, name="calib", count=3))
    fidelity_folder = _images(tmp_path, name="fid", count=3, start=10)
    (fidelity_folder / "renamed.png").write_bytes((calibration.folder / "001.png").read_bytes())
    fidelity = _set(fidelity_folder)
    big = dataclasses.replace(
        fidelity,
        paths=fidelity.paths + tuple(Path(f"/pad/{i}.png") for i in range(300)),
        file_digests=fidelity.file_digests + tuple(f"pad{i:061d}" for i in range(300)),
    )
    with pytest.raises(FidelitySetError, match=r"001\.png = renamed\.png"):
        check_fidelity_set(big, calibration)
