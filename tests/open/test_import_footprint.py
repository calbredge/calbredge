"""A run that isn't TensorRT INT8 loads exactly main's modules: no calibration or fidelity code.

Every module a run imports adds objects the garbage collector traverses during the timed loop:
on the RK3588, Pillow and image_inputs.py loaded at import (about 3,000 more tracked objects)
raised p99 by 1 to 2% while p50 held. So the calibration and fidelity modules, and Pillow, are
imported only where INT8 calibration or `calbredge fidelity` uses them.

Each path runs in a fresh interpreter (import_footprint_probe.py), and the Calbredge and Pillow
modules it loads must be the set below. A change that adds a module to these paths on purpose
updates the set, and says why in its commit.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PROBE = Path(__file__).parent / "import_footprint_probe.py"

IMPORT_CLI = frozenset(
    {
        "calbredge",
        "calbredge.affinity",
        "calbredge.bundle",
        "calbredge.cli",
        "calbredge.clock_state",
        "calbredge.collector",
        "calbredge.converter",
        "calbredge.debug",
        "calbredge.fingerprint",
        "calbredge.hasher",
        "calbredge.host_v2",
        "calbredge.onnx_contract",
        "calbredge.result_builder",
        "calbredge.uploader",
        "calbredge.validate_rknn",
        "calbredge_protocol",
        "calbredge_protocol.adapters",
        "calbredge_protocol.autodetect",
        "calbredge_protocol.bundled",
        "calbredge_protocol.canonical",
        "calbredge_protocol.derive_v2",
        "calbredge_protocol.engine_cache",
        "calbredge_protocol.graph_variant",
        "calbredge_protocol.ina3221_sampler",
        "calbredge_protocol.loader",
        "calbredge_protocol.mock_adapter",
        "calbredge_protocol.models",
        "calbredge_protocol.onnx_adapter",
        "calbredge_protocol.power_meter",
        "calbredge_protocol.result_v2",
        "calbredge_protocol.rknn_adapter",
        "calbredge_protocol.rknn_artifact",
        "calbredge_protocol.stats",
        "calbredge_protocol.tensorrt_adapter",
        "calbredge_protocol.tflite_adapter",
        "calbredge_protocol.throughput",
    }
)
# `calbredge run` also reads the protocol's origin line (calbredge.init) and prints (term).
RUN = IMPORT_CLI | {"calbredge.init", "calbredge.project", "calbredge.term"}
NEVER = (
    "PIL",
    "calbredge_protocol.image_inputs",
    "calbredge_protocol.fidelity",
    "calbredge.fidelity",
)


def _loaded(mode: str, tmp_path: Path) -> set[str]:
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "PYTHONPATH": ":".join(sys.path)}
    # An interpreter built with a shared libpython (actions/setup-python's) finds it only
    # through the loader path its installer exported; without it the probe can't start.
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        if name in os.environ:
            env[name] = os.environ[name]
    done = subprocess.run(
        [sys.executable, str(PROBE), mode, str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return set(json.loads(done.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("import", IMPORT_CLI), ("rknn-fp16", RUN), ("tensorrt-fp16", RUN)],
)
def test_the_path_loads_mains_modules(mode, expected, tmp_path):
    loaded = _loaded(mode, tmp_path)
    assert not [m for m in loaded if m.startswith(NEVER)], "calibration or fidelity code loaded"
    assert loaded == expected, {
        "extra": sorted(loaded - expected),
        "missing": sorted(expected - loaded),
    }
