"""A folder of the user's images, turned into model inputs by a declared preprocessing.

INT8 calibration and output fidelity both run on a folder of the user's own images. This module
is the one place that reads such a folder and turns its images into tensors, so the calibrator,
the FP32 reference and the candidate all see exactly the same inputs.

- **The folder.** Every image directly in it, in name order. Hidden files (a leading ``.``) are
  ignored; anything else that is not an image (a subdirectory, a text file) is refused by name,
  never skipped. Each file is read once when the set is loaded and recorded by its SHA-256; a
  file that changes afterwards is refused when its tensor is made. An image whose EXIF
  orientation is not 1 is named in a warning on stderr and kept: the orientation is never
  applied, so it is used as stored, not as a photo viewer shows it.
- **The preprocessing.** Declared, never assumed: ``channel_order``, ``layout``, ``resize``,
  ``mean`` and ``std``, plus ``pad_value`` for ``letterbox`` and ``crop_fraction`` for
  ``center_crop``. With none declared, loading is refused.
- **The image-set digest.** The SHA-256 of the canonical JSON (canonical.py) of each file's
  SHA-256 in name order and the canonical preprocessing: the declared fields that apply to its
  resize mode, plus the two fixed rules, ``colour_conversion: pil_convert_rgb`` and ``filter:
  bilinear``, so a change of either rule would be a change of digest. Changing the order, one
  byte of one file, or one preprocessing field changes it. File names are not part of it.

A tensor is made from an image as follows. The image is decoded with Pillow and converted to
RGB with Pillow's ``convert("RGB")``; no 8-bit image is refused or skipped for its mode. An
alpha channel is dropped; a greyscale (``L``) image's value goes to all three channels; a CMYK
image becomes R = ``255 * (1 - C) * (1 - K)``, and G and B the same with M and Y (C, M, Y, K in
0 to 1), with any embedded ICC profile ignored. A 16-bit or float image (Pillow's ``I``,
``I;16`` and its variants, ``F``, or a 16-bit-per-channel PNG, which Pillow would otherwise
reduce to 8 bits) is refused when the set is loaded: its values become 0 to 255 pixels only by
a scaling rule, none can be declared yet, and they are never clipped or truncated. EXIF
orientation is not applied. It is resized to the
model's height and width with Pillow's bilinear filter: ``stretch`` resizes to that size
directly; ``letterbox`` scales it to fit inside, keeping its aspect ratio, and centres it on a
canvas filled with ``pad_value``; ``center_crop`` scales it, keeping its aspect ratio, to cover
the size divided by ``crop_fraction`` and cuts out the centre. Its channels are put in
``channel_order``. Each value is then ``(pixel - mean) / std`` in float32, with the pixel in
0 to 255 and ``mean`` and ``std`` listed in ``channel_order``. Last, it is laid out as ``nchw``
(channels, height, width) or ``nhwc`` (height, width, channels), without a batch dimension.
"""

import hashlib
import io
import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import PIL
from PIL import Image, UnidentifiedImageError, features
from pydantic import AfterValidator, BaseModel, ConfigDict, ValidationError, model_validator

from calbredge_protocol.canonical import canonical_json, sha256_hex

IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png"})
# How an image of any mode becomes RGB: Pillow's convert("RGB"). Part of the canonical
# preprocessing.
COLOUR_CONVERSION = "pil_convert_rgb"
# The resampling filter every resize uses. Part of the canonical preprocessing.
RESIZE_FILTER = "bilinear"
_EXIF_ORIENTATION = 0x0112

ChannelOrder = Literal["rgb", "bgr"]
Layout = Literal["nchw", "nhwc"]
ResizeMode = Literal["stretch", "letterbox", "center_crop"]


class ImageInputError(ValueError):
    """The folder or the preprocessing can't be used."""


class PreprocessingNotDeclared(ImageInputError):
    """No preprocessing was declared, and none is assumed."""


def _three_finite(values: list[float]) -> list[float]:
    if len(values) != 3:
        raise ValueError(f"needs one value per channel (3), got {len(values)}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("values must be finite")
    return values


PerChannel = Annotated[list[float], AfterValidator(_three_finite)]


class Preprocessing(BaseModel):
    """How an image becomes a model input (the module docstring says exactly how)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    channel_order: ChannelOrder
    layout: Layout
    resize: ResizeMode
    mean: PerChannel
    std: PerChannel
    pad_value: int | None = None
    crop_fraction: float | None = None

    @model_validator(mode="after")
    def _check(self) -> "Preprocessing":
        if any(s <= 0 for s in self.std):
            raise ValueError("std values must be greater than 0")
        if (self.resize == "letterbox") != (self.pad_value is not None):
            raise ValueError("pad_value is required with resize letterbox, and only with it")
        if self.pad_value is not None and not 0 <= self.pad_value <= 255:
            raise ValueError("pad_value must be 0 to 255")
        if (self.resize == "center_crop") != (self.crop_fraction is not None):
            raise ValueError("crop_fraction is required with resize center_crop, and only with it")
        if self.crop_fraction is not None and not (
            math.isfinite(self.crop_fraction) and 0 < self.crop_fraction <= 1
        ):
            raise ValueError("crop_fraction must be greater than 0 and at most 1")
        return self

    def canonical(self) -> dict[str, Any]:
        """The fields that apply to this resize mode, and the two fixed rules, as JSON values."""
        return {
            **self.model_dump(exclude_none=True),
            "colour_conversion": COLOUR_CONVERSION,
            "filter": RESIZE_FILTER,
        }


def parse_preprocessing(raw: Mapping[str, Any] | Preprocessing | None) -> Preprocessing:
    """The declared preprocessing, or a refusal saying what to declare."""
    if raw is None:
        raise PreprocessingNotDeclared(
            "no preprocessing is declared for these images, and none is assumed: declare "
            "channel_order (rgb or bgr), layout (nchw or nhwc), resize (stretch, letterbox with "
            "pad_value, or center_crop with crop_fraction), mean and std (per channel, in 0 to "
            "255 pixel units)"
        )
    if isinstance(raw, Preprocessing):
        return raw
    if not isinstance(raw, Mapping):
        raise ImageInputError(f"the preprocessing must be a mapping, not {type(raw).__name__}")
    try:
        return Preprocessing.model_validate(dict(raw))
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'preprocessing'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ImageInputError(f"the declared preprocessing is invalid: {problems}") from exc


def image_set_digest(file_digests: tuple[str, ...], preprocessing: Preprocessing) -> str:
    """The SHA-256 of each file's SHA-256 in order and the canonical preprocessing."""
    return sha256_hex(
        canonical_json({"files": list(file_digests), "preprocessing": preprocessing.canonical()})
    )


@dataclass(frozen=True)
class ImageSet:
    """A folder's images in name order, each recorded by its SHA-256, and their preprocessing."""

    folder: Path
    paths: tuple[Path, ...]
    file_digests: tuple[str, ...]
    preprocessing: Preprocessing
    # Images whose EXIF orientation is not 1: used as stored, and named in a warning.
    oriented: tuple[Path, ...] = ()

    @property
    def n(self) -> int:
        return len(self.paths)

    @property
    def digest(self) -> str:
        return image_set_digest(self.file_digests, self.preprocessing)

    def tensors(self, height: int, width: int) -> Iterator[np.ndarray]:
        """Each image's tensor, in order; refused if a file changed since the set was loaded."""
        _check_size(height, width)
        for path, digest in zip(self.paths, self.file_digests, strict=True):
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ImageInputError(f"{path} changed after the image set was read")
            with Image.open(io.BytesIO(data)) as image:
                yield preprocess(image, self.preprocessing, height, width)


def load_image_set(
    folder: Path | str, preprocessing: Mapping[str, Any] | Preprocessing | None
) -> ImageSet:
    """Read a folder of images, in name order, with its declared preprocessing."""
    spec = parse_preprocessing(preprocessing)
    folder = Path(folder)
    if not folder.is_dir():
        raise ImageInputError(f"{folder} is not a folder")
    paths: list[Path] = []
    refused: list[str] = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(entry)
        else:
            refused.append(entry.name)
    if refused:
        raise ImageInputError(
            f"{folder} holds entries that are not images ({', '.join(refused)}); the folder "
            f"must hold only {', '.join(sorted(IMAGE_SUFFIXES))} files"
        )
    if not paths:
        raise ImageInputError(f"{folder} holds no images")
    digests = []
    oriented = []
    for path in paths:
        data = path.read_bytes()
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                _refuse_high_bit_depth(image, str(path))
                if _exif_orientation(image) != 1:
                    oriented.append(path)
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ImageInputError(f"{path} can't be read as an image: {exc}") from exc
        digests.append(hashlib.sha256(data).hexdigest())
    if oriented:
        shown = ", ".join(p.name for p in oriented[:5])
        more = f" and {len(oriented) - 5} more" if len(oriented) > 5 else ""
        print(
            f"images: {len(oriented)} image(s) in {folder} carry an EXIF orientation other than 1 "
            f"({shown}{more}); it is not applied, so they are used as stored, not as a photo "
            "viewer shows them",
            file=sys.stderr,
        )
    return ImageSet(folder, tuple(paths), tuple(digests), spec, tuple(oriented))


def _high_bit_depth(image: Image.Image) -> str | None:
    """What makes this image more than 8 bits per channel, or None.

    The mode for ``I``, ``I;16`` and its variants and ``F``. A 16-bit-per-channel PNG opens as
    an 8-bit mode (``RGB``, ``RGBA``, ``LA``) that Pillow fills by dropping the low byte, so its
    file's sample format is read too, before the image is decoded.
    """
    if image.mode in ("I", "F") or image.mode.startswith("I;"):
        return f"mode {image.mode}"
    for tile in getattr(image, "tile", None) or ():  # only an image opened from a file has one
        # A tile is (codec, extents, offset, args): a plain tuple before Pillow 11, a named
        # tuple (ImageFile._Tile) from 11 on. Indexing reads both.
        args = tile[3] if len(tile) > 3 else None
        rawmode = args if isinstance(args, str) else (args[0] if args else None)
        if isinstance(rawmode, str) and ";16" in rawmode:
            return f"16 bits per channel ({rawmode})"
    return None


def _refuse_high_bit_depth(image: Image.Image, name: str) -> None:
    depth = _high_bit_depth(image)
    if depth is not None:
        raise ImageInputError(
            f"{name} is a 16-bit or float image ({depth}); its values become 0 to 255 pixels "
            "only by a declared scaling rule, and none can be declared yet (they are never "
            "clipped). Convert it to 8 bits per channel."
        )


def _exif_orientation(image: Image.Image) -> int:
    """The EXIF orientation tag, 1 (as stored) when there is none or it can't be read."""
    try:
        value = image.getexif().get(_EXIF_ORIENTATION, 1)
    except (OSError, ValueError, SyntaxError):
        return 1
    return value if isinstance(value, int) else 1


def preprocess(
    image: Image.Image, preprocessing: Preprocessing, height: int, width: int
) -> np.ndarray:
    """One image as a float32 tensor of the given height and width, without a batch dimension."""
    _check_size(height, width)
    _refuse_high_bit_depth(image, "the image")
    resized = _resize(image.convert("RGB"), preprocessing, height, width)
    pixels = np.asarray(resized, dtype=np.uint8)
    if preprocessing.channel_order == "bgr":
        pixels = pixels[..., ::-1]
    mean = np.asarray(preprocessing.mean, dtype=np.float32)
    std = np.asarray(preprocessing.std, dtype=np.float32)
    values = (pixels.astype(np.float32) - mean) / std
    if preprocessing.layout == "nchw":
        values = values.transpose(2, 0, 1)
    return np.ascontiguousarray(values, dtype=np.float32)


def _resize(image: Image.Image, preprocessing: Preprocessing, height: int, width: int):
    w, h = image.size
    if preprocessing.resize == "stretch":
        return image.resize((width, height), Image.Resampling.BILINEAR)
    if preprocessing.resize == "letterbox":
        scale = min(width / w, height / h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        fill = int(preprocessing.pad_value or 0)
        canvas = Image.new("RGB", (width, height), (fill, fill, fill))
        canvas.paste(
            image.resize((new_w, new_h), Image.Resampling.BILINEAR),
            ((width - new_w) // 2, (height - new_h) // 2),
        )
        return canvas
    fraction = float(preprocessing.crop_fraction or 1.0)
    scale = max(width / fraction / w, height / fraction / h)
    new_w, new_h = max(width, round(w * scale)), max(height, round(h * scale))
    left, top = round((new_w - width) / 2), round((new_h - height) / 2)
    return image.resize((new_w, new_h), Image.Resampling.BILINEAR).crop(
        (left, top, left + width, top + height)
    )


def _check_size(height: int, width: int) -> None:
    if isinstance(height, bool) or isinstance(width, bool):
        raise ImageInputError("height and width must be whole numbers")
    if not (isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0):
        raise ImageInputError(f"height and width must be positive integers, got {height}x{width}")


def decoder_versions() -> dict[str, str | None]:
    """The versions of what decodes the images: Pillow, and the libjpeg it was built with.

    ``libjpeg`` is the libjpeg API level Pillow reports (``"6.2"`` for libjpeg-turbo);
    ``libjpeg_turbo`` is libjpeg-turbo's own version, None when Pillow is built without it.
    They are not in the image-set digest: the same files and preprocessing are the same set,
    whatever decodes them.
    """
    return {
        "pillow": PIL.__version__,
        "libjpeg": features.version("jpg"),
        "libjpeg_turbo": features.version("libjpeg_turbo"),
    }


def overlapping_files(a: ImageSet, b: ImageSet) -> list[tuple[Path, Path]]:
    """Every pair of files, one from each set, with the same content (by SHA-256)."""
    in_b: dict[str, list[Path]] = {}
    for path, digest in zip(b.paths, b.file_digests, strict=True):
        in_b.setdefault(digest, []).append(path)
    return [
        (path_a, path_b)
        for path_a, digest in zip(a.paths, a.file_digests, strict=True)
        for path_b in in_b.get(digest, [])
    ]


def refuse_overlap(calibration: ImageSet, fidelity: ImageSet) -> None:
    """Refuse a calibration set and a fidelity set that share any image."""
    pairs = overlapping_files(calibration, fidelity)
    if pairs:
        shown = ", ".join(f"{a.name} = {b.name}" for a, b in pairs[:5])
        more = f" and {len(pairs) - 5} more" if len(pairs) > 5 else ""
        raise ImageInputError(
            f"the calibration and fidelity folders share {len(pairs)} image(s) ({shown}{more}); "
            "fidelity must be measured on images the calibration never saw"
        )
