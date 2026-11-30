"""Tests for the image loader (protocol/calbredge_protocol/image_inputs.py).

The loader is what calibration and fidelity both read the user's images through, so a wrong
channel order, resize or digest would be silent everywhere downstream. The colour tests use an
image whose three channels differ, so an RGB/BGR swap or a layout mix-up changes the values.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
from calbredge_protocol.canonical import canonical_json, sha256_hex
from calbredge_protocol.image_inputs import (
    ImageInputError,
    ImageSet,
    Preprocessing,
    PreprocessingNotDeclared,
    image_set_digest,
    load_image_set,
    overlapping_files,
    parse_preprocessing,
    preprocess,
    refuse_overlap,
)
from PIL import Image

pytestmark = pytest.mark.unit

RED, GREEN, BLUE = 200, 100, 30
PLAIN = {
    "channel_order": "rgb",
    "layout": "nhwc",
    "resize": "stretch",
    "mean": [0, 0, 0],
    "std": [1, 1, 1],
}


def _spec(**changes) -> Preprocessing:
    return parse_preprocessing({**PLAIN, **changes})


def _solid(width=4, height=4, colour=(RED, GREEN, BLUE)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def _write(folder: Path, name: str, image: Image.Image) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    image.save(path)
    return path


def _folder(tmp_path: Path, names=("a.png", "b.png", "c.png"), name="images") -> Path:
    folder = tmp_path / name
    for i, file_name in enumerate(names):
        _write(folder, file_name, _solid(colour=(i * 40, 10 + i, 250 - i)))
    return folder


# --- preprocessing declaration ---------------------------------------------------------------


def test_no_preprocessing_is_refused_never_assumed(tmp_path):
    with pytest.raises(PreprocessingNotDeclared, match="none is assumed"):
        parse_preprocessing(None)
    with pytest.raises(PreprocessingNotDeclared):
        load_image_set(_folder(tmp_path), None)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"channel_order": "rbg"}, "channel_order"),
        ({"layout": "chw"}, "layout"),
        ({"resize": "fit"}, "resize"),
        ({"mean": [0, 0]}, "one value per channel"),
        ({"std": [1, 0, 1]}, "greater than 0"),
        ({"std": [1, float("nan"), 1]}, "finite"),
        ({"resize": "letterbox"}, "pad_value is required"),
        ({"pad_value": 114}, "pad_value is required with resize letterbox, and only"),
        ({"resize": "letterbox", "pad_value": 256}, "0 to 255"),
        ({"resize": "center_crop"}, "crop_fraction is required"),
        ({"resize": "center_crop", "crop_fraction": 0}, "at most 1"),
        ({"resize": "center_crop", "crop_fraction": 1.5}, "at most 1"),
        ({"interpolation": "bicubic"}, "interpolation"),
    ],
)
def test_an_invalid_preprocessing_is_refused_with_the_field(changes, message):
    with pytest.raises(ImageInputError, match=message):
        _spec(**changes)


def test_a_parsed_preprocessing_is_taken_as_it_is(tmp_path):
    spec = _spec()
    assert parse_preprocessing(spec) is spec
    assert load_image_set(_folder(tmp_path), spec).preprocessing is spec


def test_a_preprocessing_that_is_not_a_mapping_is_refused():
    with pytest.raises(ImageInputError, match="mapping"):
        parse_preprocessing(["rgb"])  # type: ignore[arg-type]


def test_canonical_form_holds_only_the_fields_the_resize_mode_uses():
    assert _spec().canonical() == {
        **PLAIN,
        "colour_conversion": "pil_convert_rgb",
        "filter": "bilinear",
    }
    assert "pad_value" not in _spec().canonical()
    assert "crop_fraction" not in _spec().canonical()
    assert _spec(resize="letterbox", pad_value=114).canonical()["pad_value"] == 114
    assert _spec(resize="center_crop", crop_fraction=0.875).canonical()["crop_fraction"] == 0.875


# --- channel order, layout, normalisation ----------------------------------------------------


def test_rgb_keeps_the_channels_in_the_files_order():
    out = preprocess(_solid(), _spec(), 2, 2)
    assert out.dtype == np.float32
    assert out.shape == (2, 2, 3)
    assert out[0, 0].tolist() == [RED, GREEN, BLUE]


def test_bgr_reverses_the_channels():
    out = preprocess(_solid(), _spec(channel_order="bgr"), 2, 2)
    assert out[0, 0].tolist() == [BLUE, GREEN, RED]


def test_nchw_puts_channels_first():
    out = preprocess(_solid(), _spec(layout="nchw"), 2, 3)
    assert out.shape == (3, 2, 3)
    assert out[:, 0, 0].tolist() == [RED, GREEN, BLUE]
    assert out.flags["C_CONTIGUOUS"]


def test_mean_and_std_apply_per_channel_in_the_declared_order():
    spec = _spec(channel_order="bgr", mean=[30, 100, 200], std=[1, 2, 4])
    # BGR: blue first, so mean[0] and std[0] apply to blue.
    assert preprocess(_solid(), spec, 1, 1)[0, 0].tolist() == [0.0, 0.0, 0.0]
    spec = _spec(mean=[0, 0, 0], std=[255, 255, 255])
    assert preprocess(_solid(), spec, 1, 1)[0, 0].tolist() == pytest.approx(
        [RED / 255, GREEN / 255, BLUE / 255]
    )


def test_alpha_and_greyscale_images_become_rgb():
    rgba = Image.new("RGBA", (2, 2), (RED, GREEN, BLUE, 7))
    assert preprocess(rgba, _spec(), 2, 2)[0, 0].tolist() == [RED, GREEN, BLUE]
    grey = Image.new("L", (2, 2), 90)
    assert preprocess(grey, _spec(), 2, 2)[0, 0].tolist() == [90, 90, 90]


def _png_16bit_rgb(path: Path, value=(1000, 2000, 3000)) -> Path:
    """A 2x2 PNG with 16 bits per channel (Pillow can't write one in RGB)."""
    import struct
    import zlib

    row = b"\x00" + struct.pack(">6H", *value, *value)

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * 2))
        + chunk(b"IEND", b"")
    )
    return path


def test_a_16bit_greyscale_file_is_refused_never_clipped(tmp_path):
    """Pillow 11 and later open it as mode I;16, older Pillow as mode I; both are refused."""
    folder = _folder(tmp_path)
    Image.fromarray(np.full((2, 2), 1000, dtype=np.uint16)).save(folder / "d_grey16.png")
    with pytest.raises(
        ImageInputError, match=r"d_grey16\.png is a 16-bit or float image \(mode I(;16)?\)"
    ):
        load_image_set(folder, PLAIN)


def test_a_16bit_rgb_png_is_refused_though_pillow_opens_it_as_rgb(tmp_path):
    """Pillow would open it as RGB and keep the high byte: (1000, 2000, 3000) as (3, 7, 11)."""
    folder = _folder(tmp_path)
    path = _png_16bit_rgb(folder / "d_rgb16.png")
    with Image.open(path) as image:
        assert image.mode == "RGB"
    with pytest.raises(ImageInputError, match=r"16 bits per channel \(RGB;16B\).*scaling rule"):
        load_image_set(folder, PLAIN)


def test_the_sample_format_is_read_from_a_plain_tuple_tile_too(tmp_path):
    """Before Pillow 11 a tile is a plain tuple, without the named tuple's ``.args``."""
    from calbredge_protocol.image_inputs import _high_bit_depth

    path = _png_16bit_rgb(tmp_path / "rgb16.png")
    with Image.open(path) as image:
        setattr(image, "tile", [tuple(tile) for tile in image.tile])  # Pillow < 11's shape
        assert all(type(tile) is tuple for tile in image.tile)
        assert _high_bit_depth(image) == "16 bits per channel (RGB;16B)"
    with Image.open(_write(tmp_path, "rgb8.png", _solid())) as image:
        setattr(image, "tile", [tuple(tile) for tile in image.tile])
        assert _high_bit_depth(image) is None


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16B", "F"])
def test_a_16bit_or_float_image_is_refused_by_preprocess(mode):
    with pytest.raises(ImageInputError, match=f"mode {re.escape(mode)}.*never clipped"):
        preprocess(Image.new(mode, (2, 2)), _spec(), 2, 2)


def test_greyscale_and_cmyk_files_are_converted_never_refused_or_skipped(tmp_path):
    """COCO has both: an L JPEG's value goes to all three channels; a CMYK JPEG becomes
    255 * (1 - C) * (1 - K) per channel (here C, M, Y, K = 10, 20, 30, 40 of 255)."""
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("L", (4, 4), 90).save(folder / "a_grey.jpg", quality=100)
    Image.new("CMYK", (4, 4), (10, 20, 30, 40)).save(folder / "b_cmyk.jpg", quality=100)
    _write(folder, "c_rgb.png", _solid(4, 4))
    image_set = load_image_set(folder, PLAIN)
    assert image_set.n == 3
    with Image.open(folder / "b_cmyk.jpg") as cmyk:
        assert cmyk.mode == "CMYK"
    grey, cmyk_pixels, rgb = (t[0, 0].tolist() for t in image_set.tensors(4, 4))
    assert grey == [90, 90, 90]
    assert cmyk_pixels == [207, 198, 190]  # 245*215/255, 235*215/255, 225*215/255, rounded
    assert rgb == [RED, GREEN, BLUE]


@pytest.mark.parametrize(("height", "width"), [(0, 4), (4, -1), (2.0, 2), (True, 2)])
def test_an_invalid_size_is_refused(height, width):
    with pytest.raises(ImageInputError, match="height and width"):
        preprocess(_solid(), _spec(), height, width)  # type: ignore[arg-type]


# --- resize modes ----------------------------------------------------------------------------


def _left_right(width=8, height=4) -> Image.Image:
    """Left half red, right half blue."""
    image = Image.new("RGB", (width, height), (255, 0, 0))
    image.paste((0, 0, 255), (width // 2, 0, width, height))
    return image


def test_stretch_resizes_to_the_size_ignoring_aspect():
    out = preprocess(_left_right(8, 4), _spec(), 4, 4)
    assert out.shape == (4, 4, 3)
    assert out[0, 0].tolist() == [255, 0, 0]
    assert out[0, 3].tolist() == [0, 0, 255]


def test_letterbox_keeps_aspect_and_pads_with_the_pad_value():
    # An 8x4 image into 8x8: scaled 1x, centred, two pad rows above and below.
    out = preprocess(_left_right(8, 4), _spec(resize="letterbox", pad_value=114), 8, 8)
    assert out.shape == (8, 8, 3)
    for row in (0, 1, 6, 7):
        assert (out[row] == 114).all()
    assert out[2, 0].tolist() == [255, 0, 0]
    assert out[5, 7].tolist() == [0, 0, 255]


def _centre_square(size=8, inner=4) -> Image.Image:
    """Red, with a blue square of side ``inner`` in the middle."""
    image = Image.new("RGB", (size, size), (255, 0, 0))
    start = (size - inner) // 2
    image.paste((0, 0, 255), (start, start, start + inner, start + inner))
    return image


def test_center_crop_cuts_the_centre_after_covering_the_size_over_the_fraction():
    image = _centre_square()
    # Fraction 0.5: the 8x8 image already covers 4/0.5 = 8, so it isn't scaled, and the centre
    # 4x4 is exactly the blue square.
    out = preprocess(image, _spec(resize="center_crop", crop_fraction=0.5), 4, 4)
    assert out.shape == (4, 4, 3)
    assert (out == np.asarray([0, 0, 255], dtype=np.float32)).all()
    # Fraction 1: scaled to 4x4 and nothing is cut, so the red border is still at the corners
    # (the bilinear filter blends a little blue into them).
    out = preprocess(image, _spec(resize="center_crop", crop_fraction=1.0), 4, 4)
    assert out[0, 0].tolist() == pytest.approx([255, 0, 0], abs=10)
    assert out[3, 3].tolist() == pytest.approx([255, 0, 0], abs=10)


def test_center_crop_keeps_aspect_on_a_wide_image():
    # 16x8 into 4x4 at fraction 1: scaled to 8x4, then the centre 4 columns, which straddle
    # the red/blue edge; a stretch would have kept the whole width.
    out = preprocess(_left_right(16, 8), _spec(resize="center_crop", crop_fraction=1.0), 4, 4)
    assert out[0, 0].tolist() == [255, 0, 0]
    assert out[0, 3].tolist() == [0, 0, 255]


def test_the_three_resize_modes_differ_on_a_non_square_image():
    image = _left_right(8, 4)
    stretch = preprocess(image, _spec(), 8, 8)
    letterbox = preprocess(image, _spec(resize="letterbox", pad_value=0), 8, 8)
    crop = preprocess(image, _spec(resize="center_crop", crop_fraction=1.0), 8, 8)
    assert not np.array_equal(stretch, letterbox)
    assert not np.array_equal(stretch, crop)
    assert not np.array_equal(letterbox, crop)


# --- the folder ------------------------------------------------------------------------------


def test_a_folder_is_read_in_name_order_with_each_files_digest(tmp_path):
    folder = _folder(tmp_path, names=("b.png", "a.PNG", "c.jpg"))
    image_set = load_image_set(folder, PLAIN)
    assert [p.name for p in image_set.paths] == ["a.PNG", "b.png", "c.jpg"]
    assert image_set.n == 3
    assert image_set.file_digests == tuple(
        hashlib.sha256(p.read_bytes()).hexdigest() for p in image_set.paths
    )


def test_hidden_files_are_ignored(tmp_path):
    folder = _folder(tmp_path)
    (folder / ".DS_Store").write_bytes(b"\x00")
    assert load_image_set(folder, PLAIN).n == 3


@pytest.mark.parametrize("extra", ["notes.txt", "sub"])
def test_anything_else_in_the_folder_is_refused_by_name(tmp_path, extra):
    folder = _folder(tmp_path)
    if extra == "sub":
        (folder / extra).mkdir()
    else:
        (folder / extra).write_text("x")
    with pytest.raises(ImageInputError, match=extra):
        load_image_set(folder, PLAIN)


def test_a_missing_or_empty_folder_is_refused(tmp_path):
    with pytest.raises(ImageInputError, match="not a folder"):
        load_image_set(tmp_path / "missing", PLAIN)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ImageInputError, match="no images"):
        load_image_set(tmp_path / "empty", PLAIN)


def test_a_file_that_is_not_an_image_is_refused(tmp_path):
    folder = _folder(tmp_path)
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(ImageInputError, match=r"broken\.jpg"):
        load_image_set(folder, PLAIN)


def test_tensors_come_in_order_at_the_models_size(tmp_path):
    image_set = load_image_set(_folder(tmp_path), {**PLAIN, "layout": "nchw"})
    tensors = list(image_set.tensors(3, 5))
    assert [t.shape for t in tensors] == [(3, 3, 5)] * 3
    assert [t[0, 0, 0] for t in tensors] == [0.0, 40.0, 80.0]


def test_a_file_changed_after_loading_is_refused(tmp_path):
    folder = _folder(tmp_path)
    image_set = load_image_set(folder, PLAIN)
    _write(folder, "b.png", _solid(colour=(1, 2, 3)))
    tensors = image_set.tensors(2, 2)
    next(tensors)
    with pytest.raises(ImageInputError, match="changed after"):
        next(tensors)


# --- the image-set digest --------------------------------------------------------------------


def test_the_digest_is_the_files_in_order_and_the_canonical_preprocessing(tmp_path):
    image_set = load_image_set(_folder(tmp_path), PLAIN)
    expected = sha256_hex(
        canonical_json(
            {"files": list(image_set.file_digests), "preprocessing": _spec().canonical()}
        )
    )
    assert image_set.digest == expected


def test_the_digest_is_pinned():
    """The digest's form must not change across releases: this value is fixed."""
    digests = ("a" * 64, "b" * 64)
    assert image_set_digest(digests, _spec()) == sha256_hex(
        b'{"files":["' + b"a" * 64 + b'","' + b"b" * 64 + b'"],"preprocessing":'
        b'{"channel_order":"rgb","colour_conversion":"pil_convert_rgb","filter":"bilinear",'
        b'"layout":"nhwc","mean":[0,0,0],"resize":"stretch","std":[1,1,1]}}'
    )


def test_the_digest_is_stable_across_loads_and_folder_names(tmp_path):
    first = load_image_set(_folder(tmp_path, name="one"), PLAIN)
    again = load_image_set(tmp_path / "one", PLAIN)
    elsewhere = load_image_set(_folder(tmp_path, name="two"), PLAIN)
    assert first.digest == again.digest == elsewhere.digest


def test_the_digest_follows_the_order(tmp_path):
    base = load_image_set(_folder(tmp_path, name="one"), PLAIN)
    reordered = ImageSet(base.folder, base.paths[::-1], base.file_digests[::-1], base.preprocessing)
    assert reordered.digest != base.digest
    # Renaming so the order changes changes the digest too.
    folder = tmp_path / "one"
    (folder / "a.png").rename(folder / "z.png")
    assert load_image_set(folder, PLAIN).digest != base.digest


def test_the_digest_follows_one_byte_of_one_file(tmp_path):
    # BMP is uncompressed, so one pixel value is one byte and the file stays valid.
    folder = _folder(tmp_path, names=("a.bmp", "b.bmp"))
    base = load_image_set(folder, PLAIN).digest
    path = folder / "b.bmp"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    assert load_image_set(folder, PLAIN).digest != base


@pytest.mark.parametrize(
    "changes",
    [
        {"channel_order": "bgr"},
        {"layout": "nchw"},
        {"resize": "letterbox", "pad_value": 114},
        {"resize": "center_crop", "crop_fraction": 0.875},
        {"mean": [0, 0, 0.5]},
        {"std": [1, 1, 2]},
    ],
)
def test_the_digest_follows_each_preprocessing_field(tmp_path, changes):
    folder = _folder(tmp_path)
    base = load_image_set(folder, PLAIN).digest
    assert load_image_set(folder, {**PLAIN, **changes}).digest != base


def test_the_digest_covers_the_colour_conversion(monkeypatch):
    import calbredge_protocol.image_inputs as image_inputs

    digests = ("a" * 64,)
    base = image_set_digest(digests, _spec())
    monkeypatch.setattr(image_inputs, "COLOUR_CONVERSION", "icc_to_srgb")
    assert image_set_digest(digests, _spec()) != base


def test_the_digest_covers_the_resize_filter(monkeypatch):
    import calbredge_protocol.image_inputs as image_inputs

    digests = ("a" * 64,)
    base = image_set_digest(digests, _spec())
    monkeypatch.setattr(image_inputs, "RESIZE_FILTER", "bicubic")
    assert image_set_digest(digests, _spec()) != base


def test_the_digest_follows_the_mode_parameters():
    digests = ("a" * 64,)
    assert image_set_digest(digests, _spec(resize="letterbox", pad_value=114)) != image_set_digest(
        digests, _spec(resize="letterbox", pad_value=0)
    )
    assert image_set_digest(
        digests, _spec(resize="center_crop", crop_fraction=0.875)
    ) != image_set_digest(digests, _spec(resize="center_crop", crop_fraction=0.9))


def test_ints_and_floats_of_equal_value_give_one_digest():
    digests = ("a" * 64,)
    assert image_set_digest(digests, _spec(mean=[0, 0, 0])) == image_set_digest(
        digests, _spec(mean=[0.0, 0.0, 0.0])
    )


# --- overlap between two sets ----------------------------------------------------------------


def test_sets_with_no_shared_image_do_not_overlap(tmp_path):
    a = load_image_set(_folder(tmp_path, names=("a.png",), name="cal"), PLAIN)
    b_folder = tmp_path / "fid"
    _write(b_folder, "x.png", _solid(colour=(9, 9, 9)))
    b = load_image_set(b_folder, PLAIN)
    assert overlapping_files(a, b) == []
    refuse_overlap(a, b)


def test_overlap_is_found_by_content_whatever_the_names(tmp_path):
    cal = _folder(tmp_path, names=("a.png", "b.png"), name="cal")
    fid = tmp_path / "fid"
    fid.mkdir()
    (fid / "renamed.png").write_bytes((cal / "b.png").read_bytes())
    _write(fid, "own.png", _solid(colour=(9, 9, 9)))
    a, b = load_image_set(cal, PLAIN), load_image_set(fid, PLAIN)
    assert overlapping_files(a, b) == [(cal / "b.png", fid / "renamed.png")]
    with pytest.raises(ImageInputError, match=r"share 1 image\(s\) \(b.png = renamed.png\)"):
        refuse_overlap(a, b)


def test_overlap_ignores_the_preprocessing(tmp_path):
    cal = _folder(tmp_path, names=("a.png",), name="cal")
    a = load_image_set(cal, PLAIN)
    b = load_image_set(cal, {**PLAIN, "channel_order": "bgr"})
    assert len(overlapping_files(a, b)) == 1


def test_a_large_overlap_is_summarised(tmp_path):
    names = tuple(f"{i:02d}.png" for i in range(7))
    a = load_image_set(_folder(tmp_path, names=names, name="cal"), PLAIN)
    with pytest.raises(ImageInputError, match=r"share 7 image.*and 2 more"):
        refuse_overlap(a, a)


# --- EXIF orientation: warned, never applied -------------------------------------------------


def _jpeg_with_orientation(folder: Path, name: str, orientation: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[0x0112] = orientation
    path = folder / name
    _left_right(8, 4).save(path, exif=exif, quality=95)
    return path


def test_an_image_with_exif_orientation_is_warned_about_and_used_as_stored(tmp_path, capsys):
    folder = tmp_path / "photos"
    _jpeg_with_orientation(folder, "rotated.jpg", 6)
    _jpeg_with_orientation(folder, "upright.jpg", 1)
    image_set = load_image_set(folder, PLAIN)
    assert [p.name for p in image_set.oriented] == ["rotated.jpg"]
    err = capsys.readouterr().err
    assert "1 image(s)" in err
    assert "rotated.jpg" in err
    assert "upright.jpg" not in err
    assert "not applied" in err
    # Not rotated: the stored 8x4 image, red on the left, stretched to 4x8 as stored.
    tensor = next(image_set.tensors(4, 8))
    assert tensor[0, 0].tolist() == pytest.approx([255, 0, 0], abs=12)
    assert tensor[0, 7].tolist() == pytest.approx([0, 0, 255], abs=12)


def test_no_warning_without_an_orientation_other_than_1(tmp_path, capsys):
    folder = tmp_path / "photos"
    _jpeg_with_orientation(folder, "upright.jpg", 1)
    _write(folder, "plain.png", _solid())
    assert load_image_set(folder, PLAIN).oriented == ()
    assert capsys.readouterr().err == ""


def test_many_oriented_images_are_summarised(tmp_path, capsys):
    folder = tmp_path / "photos"
    for i in range(7):
        _jpeg_with_orientation(folder, f"{i}.jpg", 8)
    assert load_image_set(folder, PLAIN).n == 7
    assert "7 image(s)" in capsys.readouterr().err


@pytest.mark.parametrize("exif", [OSError("bad exif"), {0x0112: "6"}])
def test_an_unreadable_or_odd_orientation_counts_as_1(tmp_path, monkeypatch, exif):
    folder = _folder(tmp_path)

    def fake_getexif(self):
        if isinstance(exif, Exception):
            raise exif
        return exif

    monkeypatch.setattr(Image.Image, "getexif", fake_getexif)
    assert load_image_set(folder, PLAIN).oriented == ()
