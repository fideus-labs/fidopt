"""fidopt compare's measures and fidopt check-app's readings, without the corpus and without a GPU:
`python tests/test_compare.py` or pytest."""
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from fidopt.appcheck import _numbers, sound, stage_training
from fidopt.compare import boundary, difference, refusal, settings_of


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


def test_the_scores_of_an_evaluation_are_its_numbers():
    assert _numbers({"Dice": {"mean": 0.9, "std": 0.1, "count": 2}, "ok": True, "name": "x", "l": [1, 2]}) == [0.9, 0.1, 2.0, 1.0, 2.0]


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


def test_the_settings_of_konfai_apps_arguments():
    assert settings_of("--tta 3 --set sigma=0.55 --set=a.b=1") == ["sigma=0.55", "a.b=1"]
    assert settings_of("") == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("OK")
