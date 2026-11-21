"""fidopt compare's measures and fidopt check-app's readings, without the corpus and without a GPU:
`python tests/test_compare.py` or pytest."""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import SimpleITK as sitk

from fidopt import compare as bench
from fidopt.appcheck import killed, needed, scores, sound, stage_training
from fidopt.compare import _short, boundary, compile_app, difference, matched, refusal, settings_of, smallest


def test_a_label_map_apart_on_one_boundary_voxel():
    reference = np.zeros((6, 6, 6), np.uint8)
    reference[2:4, 2:4, 2:4] = 5
    candidate = reference.copy()
    candidate[1, 2, 2] = 5  # one voxel grown across the cube's face
    d = difference("segmentation", reference, candidate)
    assert d["voxels_apart"] == 1 and d["on_boundary"] == 1.0
    assert abs(d["dice_min"] - 2 * 8 / 17) < 1e-9 and list(d["dice_worst"]) == [5]
    assert boundary(reference).sum() == 8 + 6 * 4 and not boundary(reference)[0, 0, 0]
    assert difference("segmentation", reference, reference)["apart"] == 0.0


def test_an_interior_voxel_apart_is_not_on_a_boundary():
    reference = np.full((5, 5, 5), 3, np.uint8)
    candidate = reference.copy()
    candidate[2, 2, 2] = 7  # a label the reference never writes
    d = difference("segmentation", reference, candidate)
    assert d["on_boundary"] == 0.0 and d["dice_worst"][7] == {"dice": 0.0, "reference_voxels": 0, "candidate_voxels": 1}
    assert d["dice_min_large"] == 1.0  # label 3, 124 voxels, is under LARGE: none counts


def test_a_large_structure_lost_in_a_small_share_apart_is_named():
    reference = np.zeros((100, 100, 100), np.uint8)
    reference[:40] = 1
    reference[60:61, :40, :40] = 2  # 1600 voxels, then lost
    candidate = reference.copy()
    candidate[candidate == 2] = 0
    d = difference("segmentation", reference, candidate)
    assert d["apart"] == 0.0016 and d["dice_min_large"] == 0.0 and d["dice_worst"][2]["reference_voxels"] == 1600


def test_an_image_and_a_field():
    reference = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 1
    d = difference("synthesis", reference, reference + 0.5)
    assert d["mae"] == 0.5 and d["max"] == 0.5 and 0 < d["relative_l2"] < 0.05
    field = np.zeros((2, 3, 4, 3), np.float32)
    moved = field.copy()
    moved[0, 0, 0] = (3, 4, 0)
    d = difference("registration", field, moved)
    assert d["max_mm"] == 5.0 and d["mean_mm"] == 5.0 / 24
    assert "error" in difference("synthesis", reference, reference[:1])


def test_an_output_is_sound_on_the_grid_with_named_labels():
    image = sitk.Image((8, 9, 10), sitk.sitkFloat32)
    image.SetSpacing((0.5, 1.0, 2.0))
    labels = sitk.Image((8, 9, 10), sitk.sitkUInt8)
    labels.CopyInformation(image)
    labels[1, 1, 1], labels[2, 2, 2] = 3, 9
    with tempfile.TemporaryDirectory() as tmp:
        sitk.WriteImage(labels, f"{tmp}/a.mha")
        assert sound("segmentation", Path(f"{tmp}/a.mha"), image, {"3": {}, "9": {}}) is None
        assert "[9]" in sound("segmentation", Path(f"{tmp}/a.mha"), image, {"3": {}})
        moved = sitk.Image(labels)
        moved.SetOrigin((5.0, 0.0, 0.0))
        sitk.WriteImage(moved, f"{tmp}/b.mha")
        assert "grid" in sound("segmentation", Path(f"{tmp}/b.mha"), image, {"3": {}, "9": {}})
        broken = sitk.Image(image) + float("nan")
        sitk.WriteImage(broken, f"{tmp}/c.mha")
        assert "non-finite" in sound("synthesis", Path(f"{tmp}/c.mha"), image, {})


def test_a_training_case_is_staged_as_config_names_its_groups():
    config = {"Trainer": {"Dataset": {"dataset_filenames": ["./Dataset:a:mha"], "groups_src": {
        "CT": {"groups_dest": {"CT": {"is_input": True}}}, "SEG": {"groups_dest": {"SEG": None}}}}}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a, b = sitk.Image((4, 4, 4), sitk.sitkFloat32) + 1.0, sitk.Image((4, 4, 4), sitk.sitkUInt8)
        sitk.WriteImage(a, str(tmp / "image.mha"))
        sitk.WriteImage(b, str(tmp / "truth.mha"))
        folder = stage_training(config, tmp / "image.mha", tmp / "truth.mha", tmp / "train")
        assert sorted(p.name for p in folder.iterdir()) == ["CASE_000", "CASE_001"]
        assert sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "CASE_001" / "CT.mha"))).max() == 1.0
        assert sitk.ReadImage(str(folder / "CASE_000" / "SEG.mha")).GetPixelID() == sitk.sitkUInt8


def test_the_scores_of_an_evaluation_are_its_means_and_a_null_is_no_score():
    # KonfAI writes a metric with no value as null, its count still a number: the count is no score
    aggregates = {"Dice:1": {"mean": 0.9, "count": 1.0}, "Dice:2": {"mean": None, "max": None, "count": 0.0}}
    assert scores(aggregates) == {"Dice:1": 0.9, "Dice:2": None}
    assert not any(v is not None for v in scores({"Dice": {"mean": None, "count": 0.0}}).values())


def test_a_killed_command_says_so():
    assert killed(-9) == killed(137) == "killed (memory)"
    assert killed(-15) == "killed (signal 15)" and killed(0) == killed(1) == killed(124) == ""


def test_config_yml_and_fine_tune_need_the_same_thing():
    folder = Path(tempfile.mkdtemp())
    assert needed({"models": ["a.pt"], "tta": 0}, folder) == {"Prediction.yml": None, "Evaluation.yml": None,
                                                              "Uncertainty.yml": "nothing to stack", "Config.yml": None}
    reason = "Cellpose trains on instance labels, the corpus has none"
    assert needed({"models": ["a.pt"], "no_fine_tune": reason}, folder)["Config.yml"] == reason
    assert needed({"models": []}, folder)["Config.yml"] == "no weights to fine-tune"
    assert needed({"models": ["a.pt", "b.pt"]}, folder)["Uncertainty.yml"] is None
    # models that Prediction.yml concatenates are parts of one map, not copies to stack
    (folder / "Prediction.yml").write_text("Predictor:\n  Model:\n    combine: Concat\n")
    assert needed({"models": ["a.pt", "b.pt"]}, folder)["Uncertainty.yml"] == "nothing to stack"
    assert needed({"models": ["a.pt", "b.pt"], "tta": 2}, folder)["Uncertainty.yml"] is None


def test_two_empty_maps_compare_nothing():
    empty = np.zeros((3, 4, 5), np.uint8)
    d = difference("segmentation", empty, empty)
    assert "empty" in d and _short(d, "apart").startswith("n/a")


def test_a_kept_map_takes_the_smallest_type():
    assert smallest(np.array([0, 5, 255], np.int64)).dtype == np.uint8
    assert smallest(np.array([0, 300], np.int32)).dtype == np.uint16
    assert smallest(np.array([-1, 5], np.int64)).dtype.itemsize <= 2
    assert smallest(np.array([0.5], np.float32)).dtype == np.float32


def test_instances_are_matched_by_overlap():
    reference = np.zeros((10, 10), np.int32)
    reference[1:4, 1:4], reference[6:9, 6:9] = 1, 2
    candidate = np.zeros_like(reference)
    candidate[1:4, 1:4], candidate[6:9, 6:9], candidate[0, 9] = 2, 1, 7  # the same cells numbered otherwise, and one more
    renumbered = matched(reference, candidate)
    assert (renumbered[reference > 0] == reference[reference > 0]).all() and renumbered[0, 9] == 3
    assert difference("segmentation", reference, renumbered)["voxels_apart"] == 1
    assert difference("segmentation", reference, candidate)["voxels_apart"] == 19


def test_compare_keeps_reuses_and_says_n_a():
    """The bench's runs with the methods replaced by arrays: --reference-only and --keep, then --reference-from."""
    reference = np.zeros((4, 6, 6), np.int64)
    reference[1:3, 1:4, 1:4], reference[1:3, 4:6, 4:6] = 1, 2
    swapped = np.where(reference == 1, 2, np.where(reference == 2, 1, 0))
    given, ran = {"reference": reference, "candidate": reference}, []

    def output(method, case, work, gpu, timeout, more=None):
        ran.append(method)
        return {"seconds": 0.0}, given[method], ""
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(bench, "output", output), mock.patch.dict(os.environ, {"FIDOPT_WORK": tmp}), \
            mock.patch.object(bench, "method_info", lambda m: {"task": "segmentation"}), \
            mock.patch.object(bench, "cases", lambda dataset, names: [SimpleNamespace(name="c/1")]):
        keep = Path(tmp) / "keep"
        assert bench.compare("reference", "candidate", "D", None, keep=keep, reference_only=True)
        kept = np.load(keep / "c_1" / "reference.npz")["values"]
        assert ran == ["reference"] and kept.dtype == np.uint8 and (kept == reference).all()
        ran.clear()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            assert bench.compare("reference", "candidate", "D", None, reference_from=keep, repeat=True)
        assert ran == ["reference", "candidate"] and "keeps no reference again" in said.getvalue()  # the spread's run, said
        given["candidate"] = swapped
        assert not bench.compare("reference", "candidate", "D", None, reference_from=keep)
        assert bench.compare("reference", "candidate", "D", None, reference_from=keep, instances=True)
        given["reference"] = given["candidate"] = np.zeros_like(reference)
        out = Path(tmp) / "out.json"
        assert not bench.compare("reference", "candidate", "D", None, out=out)
        assert json.loads(out.read_text())["cases"]["c/1"]["candidate vs reference"]["matches"] is None


def test_a_compiled_copy_links_its_weights():
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"FIDOPT_PORTABLE_PYTHON": sys.executable}):
        source = Path(tmp) / "App"
        source.mkdir()
        (source / "app.json").write_text(json.dumps({"models": ["w.pt"], "inputs": {}}))
        (source / "w.pt").write_bytes(b"0" * 10)
        (source / "Prediction.yml").write_text("Predictor: {}\n")
        sitk.WriteImage(sitk.Image((4, 4, 4), sitk.sitkFloat32), f"{tmp}/image.mha")
        compiled = compile_app(source, Path(tmp) / "copy" / "App", [Path(f"{tmp}/image.mha")])
        copy = Path(tmp) / "copy" / "App"
        assert (copy / "w.pt").is_symlink() and not (copy / "Prediction.yml").is_symlink() and not (copy / "Dataset").exists()
        assert compiled.returncode != 0 and refusal(compiled.stderr) != "compile failed"


def test_a_compiled_app_hands_the_compiler_its_extension():
    # A stand-in compiler that writes down what it was given.
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "site" / "konfai"
        fake.mkdir(parents=True)
        (fake / "__init__.py").write_text("")
        (fake / "portable.py").write_text(
            "import json\n"
            "def compile_prediction(prediction, models, output, **given):\n"
            "    open(output, 'w').write(json.dumps(given))\n"
        )
        sitk.WriteImage(sitk.Image((4, 4, 4), sitk.sitkFloat32), f"{tmp}/image.mha")
        environ = {"FIDOPT_PORTABLE_PYTHON": sys.executable, "PYTHONPATH": str(fake.parent)}
        for wasm in (None, "app_extension.wasm"):
            source = Path(tmp) / f"App{bool(wasm)}"
            source.mkdir()
            (source / "app.json").write_text(json.dumps({"models": [], "inputs": {}}))
            (source / "Prediction.yml").write_text("Predictor: {}\n")
            if wasm:
                (source / wasm).write_bytes(b"\0asm")
            copy = Path(tmp) / "copy" / source.name
            with mock.patch.dict(os.environ, environ):
                assert compile_app(source, copy, [Path(f"{tmp}/image.mha")]).returncode == 0
            given = json.loads((copy / "prediction.json").read_text())
            assert given == ({"extension": str(copy.resolve() / wasm)} if wasm else {})


def test_a_refused_compile_says_why_and_what_to_do():
    stderr = """Traceback (most recent call last):
  File "portable.py", line 2369, in _refuse_python_on_the_case
    raise ConfigError(
konfai.utils.errors.ConfigError: 
[Config] the model's module 'Segmentation' reads the case's attributes.
\u2192\tPredict this app with konfai itself (konfai-apps infer).
"""
    assert refusal(stderr).startswith("[Config] the model's module 'Segmentation' reads") and refusal(stderr).endswith("(konfai-apps infer).")
    assert refusal("") == "compile failed"
    imported = """Traceback (most recent call last):
  File "model.py", line 3, in <module>
ModuleNotFoundError: No module named 'fill_voids'
stages outside OP_MAP: model:LungPostprocess
"""
    assert refusal(imported).startswith("the compiler's Python") and refusal(imported).endswith("stages outside OP_MAP: model:LungPostprocess")


def test_the_settings_of_konfai_apps_arguments():
    assert settings_of("--tta 3 --set sigma=0.55 --set=a.b=1") == ["sigma=0.55", "a.b=1"]
    assert settings_of("") == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("OK")
