"""TensorRTAdapter.infer(): one untimed inference on given arrays, for output fidelity.

infer() runs on its own execution context, CUDA stream and buffers, so nothing it is given can
reach what the timed loop reuses (test_tensorrt_adapter.py's TestTimedLoopOrder guards that the
timed loop never calls it and that its buffers stay as they were). These tests cover what it
does: the outputs, the cast to the engine's input dtype, the refusals, and its session's life.
Everything runs against the fake tensorrt and pycuda modules of test_tensorrt_adapter.py.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from calbredge_protocol.tensorrt_adapter import TensorRTAdapter

from tests.open.test_tensorrt_adapter import (
    _make_builder_mock,
    _make_cuda_mock,
    _make_engine_mock,
    _make_trt_mock,
    _patch_modules,
    _write_onnx,
)

pytestmark = pytest.mark.unit

INPUT, OUTPUT = (1, 3, 640, 640), (1, 84, 8400)


def _device_buffers(cuda) -> list[MagicMock]:
    """Make cuda.mem_alloc hand out distinct device buffers, each with its own address."""
    made: list[MagicMock] = []

    def alloc(nbytes):
        buffer = MagicMock(name=f"device{len(made)}")
        buffer.__int__.return_value = 1000 + len(made)
        made.append(buffer)
        return buffer

    cuda.mem_alloc.side_effect = alloc
    return made


@pytest.fixture
def fakes():
    """(trt, cuda, engine, timed context): the fake modules, patched in, as in trt_mocks."""
    trt, cuda = _make_trt_mock(), _make_cuda_mock()
    engine, context = _make_engine_mock(trt)
    _make_builder_mock(trt, engine)
    with (
        _patch_modules(trt, cuda),
        patch("calbredge_protocol.tensorrt_adapter._get_nvpmodel_mode", return_value=None),
    ):
        yield trt, cuda, engine, context


@pytest.fixture
def loaded(tmp_path, fakes):
    """A loaded FP16 adapter; infer()'s context and stream are fakes distinct from the timed."""
    _trt, cuda, engine, timed_context = fakes
    _device_buffers(cuda)
    adapter = TensorRTAdapter(precision="fp16")
    adapter.load_model(_write_onnx(tmp_path / "model.onnx"))
    infer_context, infer_stream = MagicMock(name="infer_context"), MagicMock(name="infer_stream")
    infer_context.execute_async_v3.return_value = True
    engine.create_execution_context.return_value = infer_context
    cuda.Stream.return_value = infer_stream
    return adapter, cuda, engine, timed_context, infer_context, infer_stream


def _image(value: float = 0.5, dtype=np.float32) -> dict:
    return {"images": np.full(INPUT, value, dtype=dtype)}


def test_infer_returns_the_outputs_as_host_copies(loaded):
    adapter, cuda, _, _, _, infer_stream = loaded
    cuda.memcpy_dtoh_async.side_effect = lambda host, device, stream: host.fill(7.0)

    outputs = adapter.infer(_image())

    assert list(outputs) == ["output0"]
    assert outputs["output0"].shape == OUTPUT
    assert np.all(outputs["output0"] == 7.0)
    infer_stream.synchronize.assert_called_once_with()
    outputs["output0"][...] = 0.0  # a copy: changing it changes nothing infer() keeps
    session_out = adapter._infer_session.outputs["output0"][0]
    assert np.all(session_out == 7.0)


def test_infer_runs_on_its_own_context_stream_and_buffers(loaded):
    adapter, cuda, _, timed_context, infer_context, infer_stream = loaded
    timed_addresses = list(timed_context.set_tensor_address.call_args_list)

    adapter.infer(_image())

    timed_context.execute_async_v3.assert_not_called()
    infer_context.execute_async_v3.assert_called_once_with(infer_stream.handle)
    assert timed_context.set_tensor_address.call_args_list == timed_addresses
    session = adapter._infer_session
    own = {name: int(device) for name, (_, device) in {**session.inputs, **session.outputs}.items()}
    timed = {
        name: int(device)
        for name, (_, device) in {**adapter._input_buffers, **adapter._output_buffers}.items()
    }
    assert set(own.values()).isdisjoint(timed.values())
    assert sorted(c.args for c in infer_context.set_tensor_address.call_args_list) == sorted(
        own.items()
    )
    for call in cuda.memcpy_htod_async.call_args_list + cuda.memcpy_dtoh_async.call_args_list:
        assert call.args[2] is infer_stream


def test_the_given_values_are_copied_in(loaded):
    adapter, cuda, *_ = loaded
    adapter.infer(_image(0.25))
    (device, host, _stream), _ = cuda.memcpy_htod_async.call_args  # pycuda: destination first
    assert host is adapter._infer_session.inputs["images"][0]
    assert device is adapter._infer_session.inputs["images"][1]
    assert np.all(host == 0.25)


def test_a_float32_array_is_cast_to_a_float16_input(tmp_path, fakes):
    """yolov8n's input is FP16: a float32 tensor is cast to it, as the calibrator casts."""
    trt, cuda, engine, _ = fakes
    engine.get_tensor_dtype.return_value = trt.DataType.HALF
    adapter = TensorRTAdapter(precision="fp16")
    adapter.load_model(_write_onnx(tmp_path / "model.onnx"))
    engine.create_execution_context.return_value.execute_async_v3.return_value = True
    given = np.linspace(0, 1, np.prod(INPUT), dtype=np.float32).reshape(INPUT)

    adapter.infer({"images": given})

    (_, host, _), _ = cuda.memcpy_htod_async.call_args
    assert host.dtype == np.float16
    np.testing.assert_array_equal(host, given.astype(np.float16))
    assert adapter.last_infer_casts == {"images": {"from": "float32", "to": "float16"}}


def test_no_cast_is_recorded_when_the_dtypes_match(loaded):
    adapter, *_ = loaded
    adapter.infer(_image())
    assert adapter.last_infer_casts == {"images": None}


def test_infer_before_load_is_refused():
    with pytest.raises(RuntimeError, match="needs a loaded engine"):
        TensorRTAdapter().infer(_image())


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({}, r"takes the engine's inputs \['images'\], got \[\]"),
        ({"pixel_values": np.zeros(INPUT, np.float32)}, "got \\['pixel_values'\\]"),
        ({"images": np.zeros((1, 3, 224, 224), np.float32)}, "has shape \\[1, 3, 224, 224\\]"),
        ({"images": np.zeros(INPUT, np.uint8)}, "is uint8; .* only floating-point arrays"),
    ],
)
def test_inputs_that_do_not_fit_the_engine_are_refused(loaded, inputs, message):
    adapter, cuda, *_ = loaded
    with pytest.raises(ValueError, match=message):
        adapter.infer(inputs)
    cuda.memcpy_htod_async.assert_not_called()


def test_a_failed_execution_is_refused(loaded):
    adapter, _, _, _, infer_context, _ = loaded
    infer_context.execute_async_v3.return_value = False
    with pytest.raises(RuntimeError, match="did not run the inference"):
        adapter.infer(_image())


def test_the_session_is_made_once_and_released(loaded):
    adapter, _, engine, *_ = loaded
    made_before = engine.create_execution_context.call_count
    adapter.infer(_image())
    adapter.infer(_image())
    assert engine.create_execution_context.call_count == made_before + 1
    adapter.release_infer()
    assert adapter._infer_session is None
    adapter.infer(_image())
    assert engine.create_execution_context.call_count == made_before + 2


def test_unload_releases_the_session(loaded):
    adapter, *_ = loaded
    adapter.infer(_image())
    adapter.unload()
    assert adapter._infer_session is None
    with pytest.raises(RuntimeError, match="needs a loaded engine"):
        adapter.infer(_image())
