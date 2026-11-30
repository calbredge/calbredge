"""Print the Calbredge and Pillow modules a fresh interpreter loads for one path, as JSON.

Run by test_import_footprint.py in a subprocess, so nothing a test imported is counted:

    python import_footprint_probe.py import|rknn-fp16|tensorrt-fp16 <scratch folder>

``import`` imports calbredge.cli. ``rknn-fp16`` and ``tensorrt-fp16`` run ``calbredge run``
on a tiny ONNX model, through the adapter's load, its timed loop and the result, with the
runtime faked: a stub ``rknnlite`` and an existing ``.rknn`` file, or mock ``tensorrt`` and
``pycuda`` modules. The fakes are built from the standard library and unittest.mock only, so
they load no module of ours. Only ``calbredge``, ``calbredge_protocol``, ``calbredge_gate``
and ``PIL`` modules are printed.
"""

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

FIRST_PARTY = ("calbredge", "calbredge_protocol", "calbredge_gate", "PIL")
SHAPE = [1, 3, 8, 8]


def _model(folder: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output0"])],
        "identity",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, SHAPE)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = folder / "m.onnx"
    onnx.save(model, str(path))
    return path


def _protocol(folder: Path) -> Path:
    path = folder / "protocol.yaml"
    path.write_text(
        'protocol_version: "1.0"\nwarmup_iterations: 2\nmeasurement_iterations: 10\n'
        f'batch_size: 1\ninput_shape: {SHAPE}\npower_mode: "default"\nruntime_config: {{}}\n'
    )
    return path


def _fake_rknnlite(model: Path) -> None:
    import numpy as np

    class RKNNLite:
        NPU_CORE_AUTO, NPU_CORE_0, NPU_CORE_0_1_2 = 0, 1, 7

        def __init__(self, *args, **kwargs):
            self.calls = 0

        def load_rknn(self, path):
            return 0

        def init_runtime(self, *args, **kwargs):
            return 0

        def inference(self, inputs=None, **kwargs):
            self.calls += 1  # varying outputs, so the load-time canary passes
            return [np.random.default_rng(self.calls).random(SHAPE, dtype=np.float32)]

        def release(self):
            pass

    api = types.ModuleType("rknnlite.api")
    api.RKNNLite = RKNNLite  # type: ignore[attr-defined]
    package = types.ModuleType("rknnlite")
    package.api = api  # type: ignore[attr-defined]
    sys.modules.update({"rknnlite": package, "rknnlite.api": api})
    Path(f"{model}.rknn.fp16.default").write_bytes(b"stub")


def _fake_tensorrt() -> None:
    trt = MagicMock(name="tensorrt")
    trt.__version__ = "10.3.0"
    trt.Logger.WARNING = 0
    for name, members in {
        "TensorIOMode": {"INPUT": 0, "OUTPUT": 1},
        "DataType": {"FLOAT": 0, "HALF": 1, "INT8": 2, "INT32": 3, "BOOL": 4, "UINT8": 5},
        "BuilderFlag": {"FP16": 1, "INT8": 2},
        "MemoryPoolType": {"WORKSPACE": 0},
        "NetworkDefinitionCreationFlag": {"EXPLICIT_BATCH": 0},
    }.items():
        setattr(trt, name, types.SimpleNamespace(**members))
    names = ["images", "output0"]
    engine = MagicMock()
    engine.num_io_tensors = 2
    engine.get_tensor_name.side_effect = lambda i: names[i]
    engine.get_tensor_mode.side_effect = lambda n: (
        trt.TensorIOMode.INPUT if n == "images" else trt.TensorIOMode.OUTPUT
    )
    engine.get_tensor_shape.side_effect = lambda n: SHAPE
    engine.get_tensor_dtype.return_value = trt.DataType.FLOAT
    network = MagicMock()
    network.num_inputs = network.num_outputs = 1
    network.get_input.return_value = types.SimpleNamespace(
        name="images", shape=SHAPE, dtype=trt.DataType.FLOAT
    )
    parser = MagicMock()
    parser.parse.return_value = True
    parser.num_errors = 0
    builder = MagicMock()
    builder.platform_has_fast_fp16 = builder.platform_has_fast_int8 = True
    builder.create_network.return_value = network
    builder.build_serialized_network.return_value = b"engine"
    trt.Builder.return_value = builder
    trt.OnnxParser.return_value = parser
    trt.Runtime.return_value.deserialize_cuda_engine.return_value = engine
    cuda = MagicMock(name="pycuda.driver")
    cuda.Stream.return_value.handle = 42
    sys.modules.update(
        {
            "tensorrt": trt,
            "pycuda": types.ModuleType("pycuda"),
            "pycuda.driver": cuda,
            "pycuda.autoinit": types.ModuleType("pycuda.autoinit"),
        }
    )


def main() -> None:
    mode, folder = sys.argv[1], Path(sys.argv[2])
    if mode not in ("import", "rknn-fp16", "tensorrt-fp16"):
        raise SystemExit(f"unknown mode {mode!r}")
    if mode != "import":
        model, protocol = _model(folder), _protocol(folder)
        if mode == "rknn-fp16":
            _fake_rknnlite(model)
        else:
            _fake_tensorrt()
    from calbredge import cli

    if mode != "import":
        from click.testing import CliRunner

        if mode == "tensorrt-fp16":  # nvpmodel needs sudo; the adapter records None without it
            cli_trt = sys.modules["calbredge_protocol.tensorrt_adapter"]
            cli_trt._get_nvpmodel_mode = lambda: None  # type: ignore[attr-defined]
        args = ["run", "--model", str(model), "--runtime", mode, "--protocol", str(protocol)]
        result = CliRunner().invoke(cli.main, [*args, "--offline", "--no-bundle"])
        if result.exit_code != 0:
            raise SystemExit(f"{mode} run failed ({result.exit_code}):\n{result.output}")
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in FIRST_PARTY)
    print(json.dumps(loaded))


if __name__ == "__main__":
    main()
