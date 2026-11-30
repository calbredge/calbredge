"""A folder of calibration images and a fake TensorRT build that reads the calibrator.

Shared by test_tensorrt_calibration.py and test_tensorrt_adapter.py; a module of its own, so
neither test file imports the other.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image

PREPROCESSING = {
    "channel_order": "rgb",
    "layout": "nchw",
    "resize": "stretch",
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
}
SIZE = 8  # a small fake network input (1x3x8x8), so preprocessing stays cheap


def write_images(folder: Path, n: int) -> Path:
    """``n`` small PNGs named 000.png, 001.png, ..., each one flat colour: red = its index."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (4, 4), (i % 256, 7, 200)).save(folder / f"{i:03d}.png")
    return folder


def calibration_kwargs(tmp_path: Path, n: int = 50, preprocessing=None) -> dict:
    """The INT8 constructor arguments for a folder of ``n`` images."""
    return {
        "calibration_images": write_images(tmp_path / "calibration", n),
        "calibration_preprocessing": dict(preprocessing or PREPROCESSING),
    }


def drain_calibrator(
    builder, config, *, limit: int | None = None, result: bytes | None = b"fake_engine"
):
    """Make the fake builder read the calibrator the way TensorRT does: until it gives None."""

    def build(network, cfg):
        calibrator = config.int8_calibrator
        if isinstance(calibrator, MagicMock):  # FP16 or FP32: no calibrator was set
            return result
        read = 0
        while limit is None or read < limit:
            if calibrator.get_batch(["images"]) is None:
                break
            read += 1
        return result

    builder.build_serialized_network.side_effect = build


def calibrator_read_to_the_end(_trt, _cuda, image_set, *_):
    """In place of _make_calibrator: a calibrator TensorRT read every image of."""
    return SimpleNamespace(error=None, fed=image_set.n)
