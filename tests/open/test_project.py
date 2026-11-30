"""The project file, .calbredge/project.yaml (agent/calbredge/project.py).

Strict loader, discovery by walking up from the current directory, the writer, and the
atomic update of a target's baseline pointer.
"""

import re
from pathlib import Path

import pytest
import yaml
from calbredge import project as project_module
from calbredge.project import (
    Project,
    ProjectError,
    Target,
    find_project_file,
    load_project,
    read_project,
    render_project,
    set_baseline,
    trailing_comment,
    update_project,
    write_project,
)

pytestmark = pytest.mark.unit

VALID = {
    "schema_version": "1",
    "model": "models/m.onnx",
    "protocol": ".calbredge/protocol.yaml",
    "policy": ".calbredge/policy.yaml",
    "quality_evidence": None,
    "targets": [{"runtime": "tensorrt-fp16", "baseline": None}],
}


def _write(root: Path, data) -> Path:
    file = root / ".calbredge" / "project.yaml"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False))
    return file


def _with(**changes) -> dict:
    return {**VALID, **changes}


# --- loading ----------------------------------------------------------------------------


def test_a_valid_file_loads(tmp_path):
    loaded = read_project(_write(tmp_path, VALID))
    assert loaded.root == tmp_path
    assert loaded.model == "models/m.onnx"
    assert loaded.target == Target(runtime="tensorrt-fp16", baseline=None)
    assert loaded.quality_evidence is None
    assert loaded.path(loaded.model) == tmp_path / "models" / "m.onnx"
    assert loaded.file == tmp_path / ".calbredge" / "project.yaml"


def test_quality_evidence_may_be_omitted(tmp_path):
    data = dict(VALID)
    del data["quality_evidence"]
    assert read_project(_write(tmp_path, data)).quality_evidence is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_with(modle="x.onnx"), "unknown key(s) modle"),
        (
            _with(targets=[{"runtime": "tensorrt-fp16", "baselin": None}]),
            "unknown key(s) in targets[0]",
        ),
        ({k: v for k, v in VALID.items() if k != "protocol"}, "missing key(s) protocol"),
        (_with(schema_version=1), 'quoted whole number, e.g. "1"'),
        (_with(schema_version="one"), "quoted whole number"),
        (_with(model="/abs/m.onnx"), "relative to the project directory"),
        (_with(model=""), "model must be a path"),
        (_with(policy=True), "policy must be a path"),
        (_with(targets=[]), "targets must be a list with one entry"),
        (_with(targets={"runtime": "tensorrt-fp16"}), "targets must be a list"),
        (_with(targets=[{"runtime": "TensorRT FP16"}]), "must be a runtime label"),
        (_with(targets=[{"baseline": None}]), "must be a runtime label"),
        (_with(targets=[{"runtime": "tensorrt-fp16", "baseline": "/abs/b.yaml"}]), "relative"),
        ("- just\n- a list\n", "must be a YAML mapping"),
    ],
)
def test_invalid_files_are_refused(tmp_path, data, message):
    with pytest.raises(ProjectError, match=re.escape(message)):
        read_project(_write(tmp_path, data))


def test_a_newer_schema_says_upgrade(tmp_path):
    # A newer file may also use keys this version doesn't know: the version is checked first.
    data = _with(schema_version="3", targets_by_hardware=[])
    with pytest.raises(ProjectError, match="upgrade calbredge"):
        read_project(_write(tmp_path, data))


def test_more_targets_than_supported_says_upgrade(tmp_path):
    two = [{"runtime": "tensorrt-fp16"}, {"runtime": "tensorrt-fp32"}]
    with pytest.raises(ProjectError, match="upgrade calbredge for multi-target"):
        read_project(_write(tmp_path, _with(targets=two)))


def test_unreadable_yaml_is_a_project_error(tmp_path):
    with pytest.raises(ProjectError, match="could not read"):
        read_project(_write(tmp_path, "model: [unclosed\n"))


# --- discovery --------------------------------------------------------------------------


def test_the_file_is_found_by_walking_up(tmp_path, monkeypatch):
    file = _write(tmp_path, VALID)
    nested = tmp_path / "src" / "deep" / "er"
    nested.mkdir(parents=True)
    assert find_project_file(nested) == file
    monkeypatch.chdir(nested)
    assert load_project().root == tmp_path


def test_the_nearest_project_wins(tmp_path):
    _write(tmp_path, VALID)
    inner_file = _write(tmp_path / "sub", _with(model="inner.onnx"))
    (tmp_path / "sub" / "x").mkdir()
    assert find_project_file(tmp_path / "sub" / "x") == inner_file


def test_a_calbredge_dir_without_a_project_file_is_skipped(tmp_path):
    (tmp_path / "home" / ".calbredge" / "runs").mkdir(parents=True)  # the data directory
    with pytest.raises(ProjectError, match="run `calbredge init`"):
        find_project_file(tmp_path / "home")


def test_a_missing_file_says_run_init(tmp_path):
    with pytest.raises(
        ProjectError, match=r"no \.calbredge/project\.yaml in .* run `calbredge init`"
    ):
        load_project(tmp_path)


# --- writing ----------------------------------------------------------------------------


def _project(root, **changes) -> Project:
    fields = {
        "root": root,
        "model": "models/m.onnx",
        "protocol": ".calbredge/protocol.yaml",
        "policy": ".calbredge/policy.yaml",
        "targets": (Target("tensorrt-fp16"),),
        **changes,
    }
    return Project(**fields)


def test_a_project_without_a_policy_is_written_and_read(tmp_path):
    """The policy is optional: open init alone writes none."""
    written = _project(tmp_path, policy=None)
    file = write_project(written)
    assert "policy: null\n" in file.read_text()
    assert read_project(file) == written
    file.write_text(file.read_text().replace("policy: null\n", ""))
    assert read_project(file).policy is None


def test_the_writer_round_trips(tmp_path):
    written = _project(tmp_path, quality_evidence="qa/evidence.yaml")
    file = write_project(written)
    assert read_project(file) == written
    text = file.read_text()
    assert text.startswith("schema_version: '1'\nmodel: models/m.onnx\n")
    assert list(yaml.safe_load(text)) == list(VALID)


def test_the_writer_quotes_what_yaml_would_misread(tmp_path):
    tricky = _project(tmp_path, model="on", policy="1.0")
    assert read_project(write_project(tricky)) == tricky


def test_the_writer_never_overwrites_by_accident(tmp_path):
    write_project(_project(tmp_path))
    with pytest.raises(ProjectError, match="already exists"):
        write_project(_project(tmp_path, model="other.onnx"))
    write_project(_project(tmp_path, model="other.onnx"), overwrite=True)
    assert read_project(tmp_path / ".calbredge" / "project.yaml").model == "other.onnx"


def test_the_writer_refuses_an_invalid_project(tmp_path):
    with pytest.raises(ProjectError, match="relative"):
        write_project(_project(tmp_path, model="/abs.onnx"))
    assert not (tmp_path / ".calbredge" / "project.yaml").exists()


# --- the baseline pointer ---------------------------------------------------------------


def test_set_baseline_changes_only_the_pointer(tmp_path):
    file = write_project(_project(tmp_path, quality_evidence="qa.yaml"))
    before = read_project(file)
    updated = set_baseline(file, ".calbredge/baselines/b1.yaml")
    assert updated.target.baseline == ".calbredge/baselines/b1.yaml"
    assert read_project(file) == updated
    assert updated.model == before.model
    assert updated.quality_evidence == "qa.yaml"
    assert updated.target.runtime == before.target.runtime
    # A second approval moves the pointer again; nothing else is written or left behind.
    set_baseline(file, ".calbredge/baselines/b2.yaml")
    assert read_project(file).target.baseline == ".calbredge/baselines/b2.yaml"
    assert sorted(p.name for p in file.parent.iterdir()) == ["project.yaml"]


def test_set_baseline_rereads_the_file(tmp_path):
    file = write_project(_project(tmp_path))
    file.write_text(render_project(_project(tmp_path, policy="edited/policy.yaml")))
    assert set_baseline(file, "b.yaml").policy == "edited/policy.yaml"


def test_set_baseline_refuses_an_absolute_pointer(tmp_path):
    file = write_project(_project(tmp_path))
    with pytest.raises(ProjectError, match="relative"):
        set_baseline(file, "/abs/b.yaml")
    assert read_project(file).target.baseline is None


def test_a_failed_write_leaves_the_old_file_whole(tmp_path, monkeypatch):
    file = write_project(_project(tmp_path))
    original = file.read_bytes()

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(project_module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        set_baseline(file, "b.yaml")
    assert file.read_bytes() == original
    assert sorted(p.name for p in file.parent.iterdir()) == ["project.yaml"]


# --- schema 2: the images and the declared fidelity task --------------------------------

PREPROCESSING = {
    "channel_order": "rgb",
    "layout": "nchw",
    "resize": "letterbox",
    "pad_value": 114,
    "mean": [0, 0, 0],
    "std": [255, 255, 255],
}
DETECTOR = {
    "task": "yolov8_detector",
    "score_threshold": 0.25,
    "nms_iou": 0.45,
    "presence_min_images": 5,
}
SCHEMA_2 = {
    "preprocessing": PREPROCESSING,
    "calibration_images": "images/calib",
    "fidelity_images": "images/fidelity",
    "fidelity": DETECTOR,
    "fidelity_evidence": ".calbredge/fidelity/tensorrt-int8.json",
}


def test_a_project_without_the_new_keys_is_still_written_as_1(tmp_path):
    text = write_project(_project(tmp_path)).read_text()
    assert text.startswith("schema_version: '1'\n")
    assert not any(key in text for key in SCHEMA_2)


@pytest.mark.parametrize("key", list(SCHEMA_2))
def test_any_new_key_writes_schema_2_and_round_trips(tmp_path, key):
    written = _project(tmp_path, **{key: SCHEMA_2[key]})
    file = write_project(written)
    data = yaml.safe_load(file.read_text())
    assert data["schema_version"] == "2"
    assert list(data)[-5:] == list(SCHEMA_2)  # every schema-2 key, after the schema-1 ones
    assert read_project(file) == written


def test_a_full_schema_2_file_loads(tmp_path):
    loaded = read_project(_write(tmp_path, _with(schema_version="2", **SCHEMA_2)))
    assert loaded.preprocessing == PREPROCESSING
    assert loaded.fidelity == DETECTOR
    assert loaded.fidelity_evidence == ".calbredge/fidelity/tensorrt-int8.json"
    assert loaded.schema_version == "2"


def test_a_schema_1_file_with_a_new_key_says_to_set_2(tmp_path):
    with pytest.raises(ProjectError, match='set schema_version to "2"'):
        read_project(_write(tmp_path, _with(fidelity_images="images/fidelity")))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"preprocessing": {**PREPROCESSING, "resize": "stretch"}}, "pad_value"),
        ({"preprocessing": {"channel_order": "rgb"}}, "preprocessing is invalid"),
        ({"preprocessing": "rgb"}, "must be a mapping"),
        ({"calibration_images": "/abs/calib"}, "relative"),
        ({"fidelity": {"task": "segmentation"}}, "results-only"),
        ({"fidelity": {"task": "classifier", "nms_iou": 0.45}}, "not for fidelity.task"),
        ({"fidelity": {"task": "yolov8_detector", "nms_iou": 0.45}}, "needs score_threshold"),
        ({"fidelity": {**DETECTOR, "score_threshold": 1.0}}, "above 0 and below 1"),
        ({"fidelity": {**DETECTOR, "presence_min_images": 0}}, "1 or more"),
        ({"fidelity": {**DETECTOR, "presence_min_images": True}}, "1 or more"),
    ],
)
def test_invalid_schema_2_values_are_refused(tmp_path, changes, message):
    with pytest.raises(ProjectError, match=re.escape(message)):
        read_project(_write(tmp_path, _with(schema_version="2", **changes)))


STARTER = "# a starter, to uncomment:\n# preprocessing:\n#   layout: nchw\n"


def test_a_trailing_comment_is_written_and_kept_by_rewrites(tmp_path):
    file = write_project(_project(tmp_path), comment=STARTER)
    assert file.read_text().endswith("\n" + STARTER)
    assert trailing_comment(file.read_text()) == STARTER
    set_baseline(file, ".calbredge/baselines/b1.yaml")
    update_project(file, fidelity_evidence=".calbredge/fidelity/tensorrt-int8.json")
    text = file.read_text()
    assert text.endswith("\n" + STARTER)
    assert yaml.safe_load(text)["schema_version"] == "2"
    assert read_project(file).target.baseline == ".calbredge/baselines/b1.yaml"


def test_a_comment_must_be_comment_lines(tmp_path):
    with pytest.raises(ProjectError, match="comment lines only"):
        write_project(_project(tmp_path), comment="# fine\npreprocessing: {}\n")


def test_no_trailing_comment_is_empty():
    assert trailing_comment("schema_version: '1'\n") == ""
    assert trailing_comment("a: 1\n\n# one\n\n# two\n") == "# one\n\n# two\n"
