"""Segmentation from prompts (fidopt/run/prompted.py), without the corpus and without a GPU: pytest tests/test_prompted.py.

The boxes and the clicks are held to the challenge organizers' own code (cvpr25_reference.py). A whole session runs a
stand-in method that paints the boxes and the clicks it is given: it improves with its corrections when it reads the
points in the contract's order (i, j, k), and not when it reads them reversed, which is the error the contract invites.
"""
import json
import os
import sys
import textwrap
from collections import namedtuple
from unittest import mock

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from fidopt.run import prompted
from fidopt import run
from fidopt.corpus import store, Case

import cvpr25_reference as reference  # the challenge's own code, with its connected components (cc3d)


def ellipsoid(shape, center, radii) -> np.ndarray:
    grid = np.indices(shape, dtype=float)
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii)) <= 1


def blobs(rng: np.random.RandomState, shape) -> np.ndarray:
    """A lumpy lesion: a few overlapping ellipsoids."""
    mask = np.zeros(shape, bool)
    for _ in range(rng.randint(1, 4)):
        center = [rng.uniform(0.3, 0.7) * s for s in shape]
        mask |= ellipsoid(shape, center, [rng.uniform(2, 0.3 * s) for s in shape])
    return mask


def test_boxes_are_the_challenges():
    rng = np.random.RandomState(0)
    for trial in range(40):
        shape = (rng.randint(8, 30), rng.randint(20, 300), rng.randint(20, 300))  # slices not square, some over 256
        mask = blobs(rng, shape)
        shift = trial % 6
        theirs = {k: int(v) for k, v in reference.mask3D_to_bbox(mask, shift).items()}
        assert prompted.box(mask, shift) == theirs


def test_clicks_are_the_challenges():
    rng = np.random.RandomState(1)
    for trial in range(60):
        shape = (rng.randint(6, 24), rng.randint(10, 40), rng.randint(10, 40))
        target = blobs(rng, shape)
        kind = trial % 5
        if kind == 0:
            segmented = np.zeros(shape, bool)  # the click protocol's first prompt
        elif kind == 1:
            segmented = ndimage.binary_dilation(target, iterations=2)  # spills over
        elif kind == 2:
            segmented = ndimage.binary_erosion(target, iterations=1)  # misses the rim: ties everywhere
        elif kind == 3:
            segmented = np.roll(target, rng.randint(1, 4), axis=rng.randint(3))  # shifted
        else:
            segmented = target ^ (rng.rand(*shape) < 0.02)  # scattered errors, many equal components
        theirs = reference.click(segmented.astype(np.uint8), target.astype(np.uint8))
        ours = prompted.correction(segmented, target)
        if theirs is None:
            assert ours is None
            continue
        assert ours == ([int(v) for v in theirs[0][::-1]], theirs[1] == "fg"), trial


def test_a_right_mask_gets_no_click():
    target = ellipsoid((10, 20, 20), (5, 10, 10), (3, 5, 5))
    assert prompted.correction(target.copy(), target) is None


def test_targets_are_lesions_of_at_least_a_tenth_of_a_milliliter():
    truth = np.zeros((20, 40, 40), np.uint8)
    truth[ellipsoid(truth.shape, (10, 10, 10), (4, 6, 6))] = 2
    truth[ellipsoid(truth.shape, (10, 10, 21), (4, 6, 6))] = 2  # touches the first: one lesion
    truth[ellipsoid(truth.shape, (10, 30, 30), (4, 6, 6))] = 2  # apart: another
    truth[ellipsoid(truth.shape, (3, 30, 8), (1, 1, 1))] = 2  # 7 voxels of 1 mm3: below 0.1 mL
    truth[ellipsoid(truth.shape, (15, 30, 10), (3, 5, 5))] = 1  # the organ, not a lesion
    instances, found = prompted.targets(truth, (1.0, 1.0, 1.0), {2: "liver_tumour"})
    assert [t["id"] for t in found] == [1, 2] and {t["structure"] for t in found} == {"liver_tumour"}
    assert set(np.unique(instances)) == {0, 1, 2}
    assert instances[10, 10, 10] == instances[10, 10, 21] == 1 and instances[10, 30, 30] == 2
    assert instances[3, 30, 8] == 0 and instances[15, 30, 10] == 0


def test_a_case_gives_ten_targets_at_most():
    truth = np.zeros((12, 40, 130), np.uint8)
    for k in range(13):
        truth[ellipsoid(truth.shape, (6, 20, 5 + 10 * k), (3, 5, 4))] = 2
    everyone, found = prompted.targets(truth, (1.0, 1.0, 1.0), {2: "liver_tumour"})
    assert len(found) == 13  # without a seed, every lesion: what a case of ten or fewer gives either way
    instances, drawn = prompted.targets(truth, (1.0, 1.0, 1.0), {2: "liver_tumour"}, draw=7)
    assert [t["id"] for t in drawn] == list(range(1, 11)) and set(np.unique(instances)) == set(range(11))
    kept = [int(everyone[instances == t["id"]][0]) for t in drawn]  # each target is one whole lesion, in their order
    assert kept == sorted(kept) and all((instances == t["id"]).sum() == (everyone == k).sum() for t, k in zip(drawn, kept))
    again = prompted.targets(truth, (1.0, 1.0, 1.0), {2: "liver_tumour"}, draw=7)
    assert np.array_equal(again[0], instances) and again[1] == drawn  # the same draw from the same seed


def test_lesion_structures():
    def labels(*names, **more):
        return {"truth": {"labels": {str(i): n for i, n in enumerate(names, 1)}}, **more}
    assert prompted.lesions(labels("kidneys", "kidney_tumour", "kidney_cyst")) == {2: "kidney_tumour"}
    assert prompted.lesions(labels("soft_tissue_sarcoma", "peritumoral_oedema")) == {1: "soft_tissue_sarcoma"}
    assert prompted.lesions(labels("liver", "liver_tumor")) == {2: "liver_tumor"}
    assert prompted.lesions(labels("abdominal_lymph_node")) == {1: "abdominal_lymph_node"}
    assert prompted.lesions(labels("vestibular_schwannoma")) == {1: "vestibular_schwannoma"}
    assert prompted.lesions(labels("uterine_wall", "myoma", "nabothian_cyst")) == {2: "myoma"}
    assert prompted.lesions(labels("non_enhancing_tumour_core", "peritumoral_oedema", "enhancing_tumour")) == {}
    assert prompted.lesions(labels("multiple_sclerosis_lesion")) == {}
    assert prompted.lesions(labels("skin_lesion", dimension=2)) == {}


STAND_IN = """
import json, os, sys
import numpy as np, SimpleITK as sitk
from fidopt.corpus import store  # the case's image is its OME-Zarr store, as an app reads it

reversed_ = bool(os.environ.get("STAND_IN_REVERSED"))


def ball(shape, at, radius=4):
    grid = np.indices(shape)
    return sum((g - c) ** 2 for g, c in zip(grid, at)) <= radius ** 2


def voxel(point):  # the contract's (i, j, k) is the array's [k, j, i]; the reversed reading is the classic error
    return list(point) if reversed_ else list(point[::-1])


assert sys.argv[1] == "--serve"
print("loading the model", flush=True)
print("fidopt: ready", flush=True)
for line in sys.stdin:
    m = json.loads(line)
    image = store.read(m["image"])
    shape = image.GetSize()[::-1]
    out = (np.zeros(shape, np.uint16) if m["previous"] is None
           else sitk.GetArrayFromImage(sitk.ReadImage(m["previous"])).astype(np.uint16))
    for t in m["targets"]:
        if m["step"] == 0 and "box" in t:
            b = t["box"]
            out[b["z_min"]:b["z_max"] + 1, b["z_mid_y_min"]:b["z_mid_y_max"] + 1, b["z_mid_x_min"]:b["z_mid_x_max"] + 1] = t["id"]
        elif m["step"] == 0:
            out[ball(shape, voxel(t["point"]), 3)] = t["id"]
        elif t["clicks"]:
            c = t["clicks"][-1]
            painted = ball(shape, voxel(c["at"]))
            if c["positive"]:
                out[painted] = t["id"]
            else:
                out[painted & (out == t["id"])] = 0
    mask = sitk.GetImageFromArray(out)
    mask.CopyInformation(image)
    sitk.WriteImage(mask, m["out"])
    print("fidopt: done", flush=True)
"""


@pytest.fixture
def stand_in(tmp_path):
    """The stand-in, run as the runner of prompted apps runs an app (its facts, what app.json would say, in
    stand_in/app.json), and a case: an oblique, anisotropic grid with two lesions."""
    folder_ = tmp_path / "stand_in"
    folder_.mkdir()
    (folder_ / "app.json").write_text(json.dumps({"display_name": "stand-in", "task": "segmentation", "protocols": ["box", "click"]}))
    (folder_ / "stand_in.py").write_text(textwrap.dedent(STAND_IN))
    script = folder_ / "run.sh"
    script.write_text(f'#!/bin/bash\nexec "{sys.executable}" "{folder_ / "stand_in.py"}" "$@"\n')
    script.chmod(0o755)
    folder = tmp_path / "data" / "case_1"
    (folder / "truth").mkdir(parents=True)
    shape = (24, 48, 64)  # (k, j, i)
    truth = np.zeros(shape, np.uint8)
    truth[ellipsoid(shape, (9, 30, 20), (5, 10, 14))] = 2
    truth[ellipsoid(shape, (16, 14, 48), (4, 6, 6))] = 2
    image = sitk.GetImageFromArray((truth * 100 + np.random.RandomState(0).normal(0, 5, shape)).astype(np.float32))
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetDirection((0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    labels = sitk.GetImageFromArray(truth)
    labels.CopyInformation(image)
    store.write(image, str(folder / "image.ome.zarr"))
    store.write(labels, str(folder / "truth" / "labels.ome.zarr"))
    info = {"task": "segmentation", "modalities": ["ct"], "truth": {"labels": {"1": "liver", "2": "liver_tumour"}}}
    with mock.patch.object(run, "command", lambda _: ([str(script)], {})), mock.patch.object(run, "described", lambda _: True), \
            mock.patch.object(run, "method_info", lambda _: json.loads((folder_ / "app.json").read_text())), \
            mock.patch.object(prompted, "descriptor", lambda _: info), mock.patch.dict("os.environ", {"FIDOPT_WORK": str(tmp_path / "work")}):
        yield Case("Stand", "case_1", folder), tmp_path / "work"
    prompted.close()


def scored(method, case, work, timeout, protocol):
    """A session's row as a run has it: its steps, then their scores."""
    row, final = prompted.produce(method, case, work, "cpu", timeout, protocol)
    if row.get("targets"):
        row |= prompted.evaluate(case.dataset, {case: work / "SEG.nii.gz"})[0][case.name]
    return row, final


@pytest.mark.parametrize("protocol", prompted.PROTOCOLS)
def test_a_session_reads_the_points_in_the_contracts_order(stand_in, protocol, monkeypatch):
    case, scratch = stand_in
    rows = {}
    for reading in ("right", "reversed"):
        monkeypatch.setenv("STAND_IN_REVERSED", "1" if reading == "reversed" else "")
        work = scratch / reading / protocol
        work.mkdir(parents=True)
        rows[reading], final = scored("stand_in", case, work, 60, protocol)  # the next reading is another process
        assert "error" not in rows[reading] and "step_errors" not in rows[reading], rows[reading]
        assert rows[reading]["targets"] == 2 and len(rows[reading]["dice_steps"]) == prompted.CORRECTIONS + 1
        assert (work / "SEG.nii.gz").exists() and not list(work.glob("step*.nii"))
        shown = sitk.GetArrayFromImage(sitk.ReadImage(str(work / "SEG.nii.gz")))  # the result image: the lesions' label
        assert set(np.unique(shown)) == {0, 2}
        assert final.GetSize() == (64, 48, 24)
    right, wrong = rows["right"], rows["reversed"]
    assert right["dice"] > right["dice_first"] + 0.05  # the corrections help a method that reads them right
    assert right["dice"] - right["dice_first"] > wrong["dice"] - wrong["dice_first"] + 0.05
    assert 0 <= right["dice_auc"] <= prompted.CORRECTIONS - 1
    assert right["load_seconds"] >= 0 and len(right["step_seconds"]) == prompted.CORRECTIONS + 1


def test_the_load_of_a_session_leaves_out_what_its_launcher_takes(tmp_path):
    launcher = tmp_path / "python"  # ready between two samples of its processes
    launcher.write_text(f'#!/bin/sh\nsleep 1.1\n{sys.executable} "$@"\n')
    launcher.chmod(0o755)
    app = ["-c", "import sys; print('fidopt: ready', flush=True); sys.stdin.read()"]
    with mock.patch.object(run, "method_info", lambda _: {}), mock.patch.object(run, "started", lambda *_: ([str(launcher), *app], dict(os.environ))):
        session = prompted.Session("m", "cpu", tmp_path / "log", 60, "ct", tmp_path)
    session.close()
    assert session.load_seconds < 0.8


def test_a_box_alone_scores_what_its_cuboid_scores(stand_in):
    case, scratch = stand_in
    work = scratch / "box"
    work.mkdir(parents=True)
    row, _ = scored("stand_in", case, work, 60, "box")
    truth = sitk.GetArrayFromImage(store.read(str(case.folder / "truth" / "labels.ome.zarr")))
    instances, found = prompted.targets(truth, (2.5, 0.9, 0.8), {2: "liver_tumour"})
    expected = []
    for t in found:
        b = prompted.box(instances == t["id"], np.random.RandomState(prompted.seed(case, t["id"])).randint(0, 6))
        cuboid = np.zeros(truth.shape, bool)
        cuboid[b["z_min"]:b["z_max"] + 1, b["z_mid_y_min"]:b["z_mid_y_max"] + 1, b["z_mid_x_min"]:b["z_mid_x_max"] + 1] = True
        target = instances == t["id"]
        expected.append(2 * (cuboid & target).sum() / (cuboid.sum() + target.sum()))
    assert row["dice_first"] == pytest.approx(np.mean(expected), abs=1e-4)


def test_a_method_that_stops_fails_its_steps_not_the_run(stand_in):
    case, scratch = stand_in
    script = scratch.parent / "stand_in" / "stand_in.py"
    script.write_text(script.read_text().replace('print("fidopt: done", flush=True)', 'sys.exit(3)'))
    work = scratch / "stops"
    work.mkdir(parents=True)
    row, _ = scored("stand_in", case, work, 120, "click")
    assert row["dice"] == 0 and "the method stopped" in (row.get("error", "") + row.get("step_errors", ""))


def test_a_session_that_links_to_the_truth_has_no_mask(stand_in, tmp_path):
    """What it returns is read outside the sandbox, where the link would lead to the truth; and the corpus is not named to it."""
    case, scratch = stand_in
    script = scratch.parent / "stand_in" / "stand_in.py"
    script.write_text(script.read_text().replace("for line in sys.stdin:\n", f"""for line in sys.stdin:
    asked = json.loads(line)
    assert {str(case.folder)!r} not in line
    import os
    os.symlink({str(case.folder / "truth" / "labels.ome.zarr")!r}, asked["out"])
    print("fidopt: done", flush=True)
    continue
"""))
    (scratch / "links").mkdir(parents=True)
    row, _ = scored("stand_in", case, scratch / "links", 60, "box")
    assert row["error"].startswith("step 0: no mask at step0.nii")


def test_a_session_that_puts_a_link_in_place_of_its_folder_reads_and_deletes_nothing_there(stand_in, tmp_path):
    case, scratch = stand_in
    (elsewhere := tmp_path / "elsewhere").mkdir()
    mask = sitk.Cast(store.read(case.folder / "truth" / "labels.ome.zarr") > 0, sitk.sitkUInt8)  # read, it would score
    sitk.WriteImage(mask, str(elsewhere / "step0.nii"))
    script = scratch.parent / "stand_in" / "stand_in.py"
    script.write_text(script.read_text().replace("for line in sys.stdin:\n", f"""for line in sys.stdin:
    import os
    folder = os.path.dirname(json.loads(line)["out"])
    if not os.path.islink(folder):
        os.rename(folder, folder + ".kept")
        os.symlink({str(elsewhere)!r}, folder)
    print("fidopt: done", flush=True)
    continue
"""))
    (scratch / "folder").mkdir(parents=True)
    row, _ = scored("stand_in", case, scratch / "folder", 60, "box")
    assert row["error"].startswith("step 0: no mask at step0.nii") and (elsewhere / "step0.nii").exists()


def test_a_step_that_times_out_stops_the_session_and_fails_its_case_steps_not_the_next_case(stand_in, monkeypatch):
    case, scratch = stand_in
    script = scratch.parent / "stand_in" / "stand_in.py"
    script.write_text(script.read_text().replace("for line in sys.stdin:\n", "import time\nfor line in sys.stdin:\n    time.sleep(3)\n"))
    work = scratch / "slow"
    work.mkdir(parents=True)
    prompted._started("stand_in", case.dataset, "cpu", 60, scratch / ".session")  # its start has its own limit, which a busy machine would pass
    row, final = scored("stand_in", case, work, 1, "box")
    assert row["error"].startswith("step 0: no answer after") and row["dice_steps"] == [0.0] * (prompted.CORRECTIONS + 1)
    # a limit of the method only once it had the hour of a case
    monkeypatch.setattr(prompted, "TIMEOUT", 1)
    (scratch / "late").mkdir()
    prompted._started("stand_in", case.dataset, "cpu", 60, scratch / ".session")
    assert scored("stand_in", case, scratch / "late", 1, "box")[0]["error"].startswith("out of time: step 0: no answer after")
    assert not sitk.GetArrayFromImage(final).any()  # the map of a case that stopped is empty


def test_each_target_is_scored_at_the_tolerance_of_its_structure(tmp_path, monkeypatch):
    """Two cases, and the same id a liver in one and a tumor in the other: each surface Dice at its own structure's
    tolerance, 3 mm and 0.5 mm, for a mask 2 voxels of 1 mm off."""
    monkeypatch.setattr(prompted, "descriptor", lambda _: {"truth": {"tolerance_mm": {"liver": 3.0, "tumor": 0.5}}})
    truth = np.zeros((24, 24, 24), np.uint16)
    truth[4:12, 4:12, 2:10], truth[4:12, 4:12, 14:20] = 1, 2
    outputs, Named = {}, namedtuple("Named", "name slug")
    for name, structures in (("a", ("liver", "tumor")), ("b", ("tumor", "liver"))):
        folder = tmp_path / name
        folder.mkdir()
        sitk.WriteImage(sitk.GetImageFromArray(truth), str(folder / "TARGETS.mha"))
        for step in range(prompted.CORRECTIONS + 1):
            sitk.WriteImage(sitk.GetImageFromArray(np.roll(truth, 2, 0)), str(folder / f"STEP{step}.mha"))
        (folder / "targets.json").write_text(json.dumps([{"id": i, "structure": s} for i, s in enumerate(structures, 1)]))
        outputs[Named(name, name)] = folder / "SEG.nii.gz"
    rows, _ = prompted.evaluate("any", outputs)
    for row in rows.values():
        score = {t["structure"]: t for t in row["per_target"]}
        assert score["liver"]["dice"] == score["tumor"]["dice"] == [0.75] * (prompted.CORRECTIONS + 1)
        assert score["liver"]["sdice"][-1] == 1 and 0.2 < score["tumor"]["sdice"][-1] < 0.9


def test_a_mask_off_the_image_s_grid_or_unreadable_fails_its_step(tmp_path):
    image = sitk.Image(8, 9, 10, sitk.sitkFloat32)
    shifted = sitk.Image(8, 9, 10, sitk.sitkUInt8)
    shifted.SetOrigin((5.0, 0.0, 0.0))
    sitk.WriteImage(shifted, str(tmp_path / "shifted.nii"))
    (tmp_path / "broken.nii").write_bytes(b"not an image")
    fractional = sitk.Image(8, 9, 10, sitk.sitkFloat32) + 1.5
    sitk.WriteImage(fractional, str(tmp_path / "fractional.nii"))
    sitk.WriteImage(sitk.Image([8, 9, 10], sitk.sitkVectorUInt8, 2), str(tmp_path / "vector.nii"))
    for name, why in (("shifted", "not on the image's grid"), ("broken", "cannot be read"), ("fractional", "not a label map"),
                      ("vector", "2 components")):
        mask, error = prompted._read_mask(tmp_path / f"{name}.nii", image)
        assert mask is None and why in error, (name, error)


def test_a_rejected_mask_is_not_the_next_step_s_last_mask(stand_in, monkeypatch):
    case, scratch = stand_in
    script = scratch.parent / "stand_in" / "stand_in.py"
    given = scratch / "previous.txt"  # the last mask each step is handed
    script.write_text(script.read_text().replace(
        "    m = json.loads(line)\n", f"    m = json.loads(line)\n    open({str(given)!r}, 'a').write(str(m['previous']) + '\\n')\n"))
    monkeypatch.setattr(prompted, "_read_mask", lambda path, image, folder: (None, "rejected"))
    work = scratch / "rejected"
    work.mkdir(parents=True)
    row, _ = prompted.produce("stand_in", case, work, "cpu", 30, "click")
    assert row["error"].startswith("step 0: rejected")
    assert given.read_text().split() == ["None"] * (prompted.CORRECTIONS + 1)


def test_a_method_that_takes_no_correction_runs_once_and_keeps_its_first_mask(stand_in):
    case, scratch = stand_in
    info = scratch.parent / "stand_in" / "app.json"
    info.write_text(json.dumps({**json.loads(info.read_text()), "corrections": False}))
    work = scratch / "once"
    work.mkdir(parents=True)
    row, _ = scored("stand_in", case, work, 60, "box")
    assert len(row["step_seconds"]) == 1 and "error" not in row and "step_errors" not in row
    assert row["dice_first"] > 0 and row["dice_steps"] == [row["dice_first"]] * (prompted.CORRECTIONS + 1)
