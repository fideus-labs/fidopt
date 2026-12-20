"""The contracts a change can break, without the corpus and without a GPU: `python -m pytest tests/test_contracts.py`."""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

import reference_scorer as score  # the reference scorer the rows of KonfAI are checked against
from conftest import hub, local_hub, manifest, methods_in, sample_hub, scripted
from fidopt import build, corpus, evaluation, fields, large, run, tables
from fidopt.corpus import Case, datasets, descriptor


def grid(size=(20, 24, 28)) -> sitk.Image:
    """An oblique, anisotropic grid: a convention that only holds on an identity direction fails on it."""
    image = sitk.Image(size, sitk.sitkFloat32)
    image.SetSpacing((0.7, 1.1, 2.5))
    image.SetOrigin((-40.0, 25.0, 10.0))
    image.SetDirection(Rotation.from_rotvec([0.2, -0.3, 0.4]).as_matrix().ravel().tolist())
    return image


def constant(fixed: sitk.Image, shift) -> sitk.Image:
    array = np.broadcast_to(np.float32(shift), (*fixed.GetSize()[::-1], 3)).copy()
    field = sitk.GetImageFromArray(array, isVector=True)
    field.CopyInformation(fixed)
    return field


def test_a_voxel_displacement_is_u_equals_direction_spacing_d():
    fixed = grid()
    d = np.zeros((*fixed.GetSize(), 3))
    d[..., 0] = 2  # two voxels along the first index axis
    field = fields.from_voxels(d, fixed)
    expected = 2 * 0.7 * np.array(fixed.GetDirection()).reshape(3, 3)[:, 0]
    assert np.allclose(sitk.GetArrayFromImage(field)[3, 4, 5], expected, atol=1e-5)
    assert np.allclose(score.to_voxels(field), d, atol=1e-5)


def test_the_landmark_error_follows_x_plus_u():
    fixed, shift = grid(), np.array([3.0, -2.0, 1.5])
    points = np.array([fixed.TransformContinuousIndexToPhysicalPoint(p) for p in ([5.2, 7.9, 11.4], [10.0, 12.0, 9.0])])
    out = score.target_registration_error(constant(fixed, shift), points, points + shift)
    assert out["landmarks"] == 2 and out["tre"] < 1e-4 and abs(out["tre_before"] - np.linalg.norm(shift)) < 1e-9
    assert score.target_registration_error(constant(fixed, -shift), points, points + shift)["tre"] > 7


def test_a_label_sampled_outside_the_moving_image_is_background():
    fixed = grid()
    labels = sitk.Image(fixed.GetSize(), sitk.sitkUInt8) + 1
    labels.CopyInformation(fixed)
    # 0.4 voxel past the first index: ITK's nearest neighbour alone would still return the edge voxel
    outside = -0.4 * 0.7 * np.array(fixed.GetDirection()).reshape(3, 3)[:, 0]
    warped = score.warp_labels(labels, fixed, constant(fixed, outside))
    assert (warped[:, :, 0] == 0).all() and (warped[:, :, 1:] == 1).all()


def test_the_jacobian_is_that_of_the_physical_map():
    fixed = grid()
    gradient = np.array([[0.10, 0.02, 0.0], [0.0, -0.05, 0.03], [0.01, 0.0, 0.20]])  # u(x) = gradient x
    k, j, i = np.indices(fixed.GetSize()[::-1])
    to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
    x = np.stack([i, j, k], -1) @ to_world.T + fixed.GetOrigin()
    field = sitk.GetImageFromArray((x @ gradient.T).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    assert np.allclose(score.jacobian(field)[2:-2, 2:-2, 2:-2], np.linalg.det(np.eye(3) + gradient), atol=1e-3)


def test_a_label_the_warp_emptied_counts_zero():
    truth = np.array([1, 1, 2, 2])
    assert score.overlap(truth, np.array([1, 1, 0, 0]), [1, 2]) == 0.5


def test_a_learn2reg_file_is_read_as_the_same_field(monkeypatch, tmp_path):
    fixed = grid((8, 9, 10))
    rng = np.random.default_rng(0)
    field = sitk.GetImageFromArray(rng.standard_normal((10, 9, 8, 3)).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    sitk.WriteImage(fixed, f"{tmp_path}/fixed.nii.gz")
    voxels = score.to_voxels(field).astype(np.float32)  # [i, j, k, 3]
    stacked = sitk.JoinSeries([sitk.GetImageFromArray(np.ascontiguousarray(voxels[..., c].transpose(2, 1, 0)))
                               for c in range(3)])  # the 4D file a Learn2Reg submission is
    sitk.WriteImage(stacked, f"{tmp_path}/a.nii.gz")
    monkeypatch.setattr(run, "descriptor", lambda dataset: {})  # a registration dataset
    row, read = run.submitted(Case("x", "a", tmp_path), tmp_path, voxels=True)
    assert not row and np.allclose(sitk.GetArrayFromImage(read), sitk.GetArrayFromImage(field), atol=1e-4)
    assert "error" in run.submitted(Case("x", "missing", tmp_path), tmp_path, voxels=True)[0]


def test_the_corpus_rigid_moves_image_labels_and_landmarks_together(monkeypatch):
    """After the alignment, what was at the landmark y of the moving image is at the new landmark, in the image and
    in the labels, which keep their own grid and every voxel: only their headers moved."""
    fixed = grid((24, 26, 28))
    transform = sitk.Euler3DTransform(fixed.TransformContinuousIndexToPhysicalPoint([12, 13, 14]), 0.1, -0.05, 0.08, (3.0, -2.0, 1.5))
    y = np.array(transform.TransformPoint(fixed.TransformContinuousIndexToPhysicalPoint([11, 12, 13])))  # where the blob is
    spacing, centre = np.array([1.0, 0.9, 1.2]), np.array([14, 15, 13])
    array = np.zeros((30, 30, 30), np.float32)
    array[centre[2] - 2:centre[2] + 3, centre[1] - 2:centre[1] + 3, centre[0] - 2:centre[0] + 3] = 100
    blob = sitk.GetImageFromArray(array)
    blob.SetSpacing(spacing.tolist())  # a moving image on its own grid
    blob.SetOrigin((y - centre * spacing).tolist())
    monkeypatch.setattr(build, "alignment", lambda dataset, name, folder, how: transform)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "truth").mkdir()
        sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
        sitk.WriteImage(blob, f"{folder}/moving.nii.gz")
        sitk.WriteImage(sitk.Cast(blob > 50, sitk.sitkUInt8), f"{folder}/truth/moving_labels.nii.gz")
        np.savetxt(f"{folder}/truth/moving_landmarks.csv", [y], delimiter=",")
        build.align("x", "a", Path(folder), "elastix-rigid")
        image, labels = sitk.ReadImage(f"{folder}/moving.nii.gz"), sitk.ReadImage(f"{folder}/truth/moving_labels.nii.gz")
        point = np.loadtxt(f"{folder}/truth/moving_landmarks.csv", delimiter=",")
    assert image.GetSize() == blob.GetSize() and np.array_equal(sitk.GetArrayFromImage(image), array)  # nothing resampled
    assert np.allclose(transform.TransformPoint(point.tolist()), y, atol=1e-6)  # T(new landmark) = old landmark
    for volume in (image, labels):  # the blob's centre, voxel (14, 15, 13), is at the new landmark: exact, to the header's float32
        assert np.linalg.norm(np.array(volume.TransformContinuousIndexToPhysicalPoint(centre.astype(float).tolist())) - point) < 1e-4
    monkeypatch.setattr(build, "alignment", lambda dataset, name, folder, how: sitk.AffineTransform(3))
    with tempfile.TemporaryDirectory() as folder:
        sitk.WriteImage(blob, f"{folder}/moving.nii.gz")
        shear = sitk.AffineTransform(3)
        shear.SetMatrix((1, 0.2, 0, 0, 1, 0, 0, 0, 1))
        monkeypatch.setattr(build, "alignment", lambda dataset, name, folder, how: shear)
        try:
            build.align("x", "a", Path(folder), "elastix-rigid")
            raise AssertionError("an affine start was applied")
        except SystemExit:
            pass  # a header holds a rotation and a translation, no more


def test_a_start_far_from_the_truth_gives_way_to_the_truth_once(monkeypatch, tmp_path):
    """A start that leaves the landmarks 40 mm apart where the truth's translation puts them together is redone, elastix
    rigid from that translation, through the headers, and recorded; a start 2 mm off is kept; a copy built before the
    record is corrected once. Building again reads the record: the same files.
    The centroids that check a start from the labels are those of whole labels only."""
    fixed = sitk.GetImageFromArray(smooth((34, 32, 30)))
    fixed.SetSpacing((1.0, 1.1, 1.2)), fixed.SetOrigin((-10.0, 4.0, 2.0))
    moving, shift = sitk.Image(fixed), np.array([5.0, -3.0, 7.0])
    moving.SetOrigin((np.array(fixed.GetOrigin()) + shift).tolist())  # what the fixed image shows at x, the moving one shows at x + shift
    points = np.random.default_rng(0).uniform(2, 26, (12, 3))  # in voxels, the same in both
    layout = {"fixed": "fixed.mha", "moving": "moving.mha", "fixed_landmarks": "fixed.csv", "moving_landmarks": "moving.csv",
              "landmarks": {"unit": "voxel", "first_index": 0}}
    off = {"far": np.array([0.0, 0.0, 40.0]), "near": np.array([0.0, 2.0, 0.0])}
    monkeypatch.setattr(build, "alignment", lambda dataset, name, folder, how: sitk.TranslationTransform(3, (shift + off[name]).tolist()))
    with large_corpus(monkeypatch, tmp_path) as folder:
        for name in off:
            (Path(folder) / "source" / name).mkdir(parents=True)
            for file, content in (("fixed.mha", fixed), ("moving.mha", moving)):
                sitk.WriteImage(content, f"{folder}/source/{name}/{file}")
            for file in ("fixed.csv", "moving.csv"):
                np.savetxt(f"{folder}/source/{name}/{file}", points, delimiter=",")
        (corpus.folders()[0] / "Start3D").mkdir(parents=True)
        (corpus.folders()[0] / "Start3D" / "dataset.json").write_text(json.dumps(
            {"cases": list(off), "anatomy": "synthetic", "aligned": False, "alignment": "elastix-translation",
             "modalities": ["mr", "mr"], "source": {"layout": layout}}))
        build.build("Start3D", Path(folder) / "source", None, record=True)
        records = json.loads((corpus.folders()[0] / "Start3D" / "alignment" / "checked.json").read_text())
        assert records["far"]["points"] == "landmarks" and records["far"]["start"] == 40 and records["far"]["truth"] == 0
        assert records["far"]["by"] == "elastix-rigid" and np.allclose(records["far"]["correction"], [1, 0, 0, 0, 1, 0, 0, 0, 1, *-off["far"]], atol=0.3)
        assert "correction" not in records["near"]
        case = Path(folder) / "data" / "Start3D" / "far"
        assert np.allclose(*(np.loadtxt(case / "truth" / f"{side}_landmarks.csv", delimiter=",") for side in ("fixed", "moving")), atol=0.5)
        assert np.allclose(large.read(case / "moving.ome.zarr").GetOrigin(), fixed.GetOrigin(), atol=0.5)
        assert build.verify("Start3D")
        build.build("Start3D", Path(folder) / "source", None, record=False)
        assert build.verify("Start3D")  # the record read, not computed again: the same files
        labels = np.zeros((20, 20, 20), np.uint8)
        labels[5:15, 5:15, 5:15], labels[0:8, 10:18, 10:18] = 1, 2  # 2 touches a face
        sitk.WriteImage(sitk.GetImageFromArray(labels), f"{folder}/labels.nii.gz")
        assert list(build._centroids(Path(folder) / "labels.nii.gz")) == [1]


def test_an_mr_head_open_at_the_neck_is_a_whole_body():
    """A head whose bright scalp is a shell open at the neck, darker inside, with a tiny bright spot elsewhere: the
    body is the whole head, filled, not the shell nor the spot."""
    zz, yy, xx = np.mgrid[:60, :64, :64]
    r = np.sqrt(((xx - 32) / 25) ** 2 + ((yy - 32) / 25) ** 2 + ((zz - 34) / 22) ** 2)
    head = np.where((r < 1) & (zz > 8), np.where(r > 0.85, 800.0, 150.0), 5.0)  # scalp bright, brain grey, air dark
    head[2:4, 2:4, 2:4] = 2000.0
    inside = (r < 0.8) & (zz > 12)
    for spacing in (1.0, 0.025):  # a mouse brain's light sheet is on a 25 µm grid: the same voxels, the same body
        image = sitk.GetImageFromArray(head.astype(np.float32))
        image.SetSpacing([spacing] * 3)
        mask = sitk.GetArrayFromImage(build.body(image, "mr")) > 0
        assert mask[inside].mean() > 0.99 and mask.mean() < 0.6 and not mask[2:4, 2:4, 2:4].any(), spacing
    big = sitk.Image([600, 500, 400], sitk.sitkFloat32)  # larger than the shaping grid: shrunk, shaped, brought back
    big.SetSpacing([0.025] * 3)
    big = sitk.Paste(big, sitk.Image([300, 250, 200], sitk.sitkFloat32) + 100.0, [300, 250, 200], [0, 0, 0], [150, 125, 100])
    body = build.body(big, "mr")  # held: a view of a temporary image reads freed memory
    assert abs(sitk.GetArrayViewFromImage(body).mean() - 1 / 8) < 0.01


def test_elastix_finds_the_starting_alignment_from_the_intensities():
    """elastix on mutual information inside each image's body finds a known translation, and a known rotation with
    it, between two CT images of which the moving one has a field of view far longer and a scanner table at its end,
    which would pull a start from the images' centres away; its transform is fixed point -> moving point, as the
    corpus stores it."""
    zz, yy, xx = np.mgrid[:48, :52, :56]
    inside = ((xx - 28) / 20) ** 2 + ((yy - 24) / 16) ** 2 + ((zz - 24) / 20) ** 2 < 1
    fixed = sitk.GetImageFromArray(np.where(inside, smooth((48, 52, 56)).astype(np.float32) - 200, -1000.0).astype(np.float32))
    fixed.SetSpacing((1.0, 1.1, 0.9)), fixed.SetOrigin((-20.0, 5.0, 3.0))
    centre = fixed.TransformContinuousIndexToPhysicalPoint([28.0, 26.0, 24.0])
    for how, known in (("elastix-translation", sitk.TranslationTransform(3, (4.0, -3.0, 2.5))),
                       ("elastix-rigid", sitk.Euler3DTransform(centre, 0.12, -0.08, 0.1, (3.0, 2.0, -2.0)))):
        # moved by T, on a field of view that runs 200 voxels further along y, with the table at its far end
        wide = sitk.Image([56, 252, 48], sitk.sitkFloat32)
        wide.SetSpacing(fixed.GetSpacing()), wide.SetOrigin((-20.0, 5.0 - 200 * 1.1, 3.0))
        moving = sitk.Resample(fixed, wide, known.GetInverse(), sitk.sitkLinear, -1000.0)
        table = sitk.GetArrayFromImage(moving)
        table[:, 4:12, :] = 300.0
        moving = sitk.GetImageFromArray(table)
        moving.CopyInformation(wide)
        with tempfile.TemporaryDirectory() as folder:
            sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz"), sitk.WriteImage(moving, f"{folder}/moving.nii.gz")
            found = build._elastix_alignment(Path(folder) / "fixed.nii.gz", Path(folder) / "moving.nii.gz", how, ["ct", "ct"])
        points = [fixed.TransformContinuousIndexToPhysicalPoint(p) for p in ([10, 10, 10], [40, 30, 20], [20, 45, 40])]
        assert max(np.linalg.norm(np.subtract(found.TransformPoint(p), known.TransformPoint(p))) for p in points) < 0.5, how


def test_the_oriented_start_finds_a_specimen_turned_by_half_a_turn(tmp_path):
    """Two scans of one specimen in a block that fills both fields of view, the moving one turned 180 degrees about z:
    rigid elastix from the unturned start cannot get there, the oriented start (24 axis-aligned rotations, the run
    kept by its densest parts) does."""
    zz, yy, xx = np.mgrid[:40, :40, :40]
    bone = (((xx - 14) / 6) ** 2 + ((yy - 20) / 9) ** 2 + ((zz - 20) / 7) ** 2 < 1) | ((xx > 22) & (xx < 32) & (abs(yy - 12) < 3) & (abs(zz - 26) < 4))
    fixed = sitk.GetImageFromArray(np.where(bone, 1200.0, 0.0).astype(np.float32) + smooth((40, 40, 40)).astype(np.float32) * 0.2)
    centre = fixed.TransformContinuousIndexToPhysicalPoint([19.5, 19.5, 19.5])
    known = sitk.Euler3DTransform(centre, 0.0, 0.0, np.pi, (0.0, 0.0, 0.0))
    moving = sitk.Resample(fixed, fixed, known.GetInverse(), sitk.sitkLinear, 0.0)
    sitk.WriteImage(fixed, f"{tmp_path}/fixed.nii.gz"), sitk.WriteImage(moving, f"{tmp_path}/moving.nii.gz")
    found = build._elastix_alignment(tmp_path / "fixed.nii.gz", tmp_path / "moving.nii.gz", "elastix-rigid-oriented", ["ct", "ct"])
    points = [fixed.TransformContinuousIndexToPhysicalPoint(q) for q in ([10, 10, 10], [30, 25, 15], [20, 32, 30])]
    assert max(np.linalg.norm(np.subtract(found.TransformPoint(q), known.TransformPoint(q))) for q in points) < 1.5

def test_the_correlation_start_finds_a_crop_far_off_in_the_headers():
    """Two crops of one textured body, 30 mm apart and with headers that say nothing of it: the cross-correlation
    start gives the translation between them, moving point - fixed point, within a few grid steps (elastix refines
    it: the correlation is not normalised, so it leans towards more overlap)."""
    whole = sitk.GetImageFromArray(smooth((80, 80, 80)).astype(np.float32))
    fixed, moving = whole[10:50, 10:50, 10:50], whole[25:65, 30:70, 20:60]  # x, y, z
    fixed.SetOrigin((0.0, 0.0, 0.0)), moving.SetOrigin((100.0, -40.0, 7.0))
    images = [sitk.Cast(i, sitk.sitkFloat32) for i in (fixed, moving)]
    found = build._correlated(images, [build.body(i, "ct") for i in images])
    # the fixed point at index 25 sits at moving index 10 (x), 5 (y), 15 (z)
    assert np.allclose(found, np.array([100.0 - 15, -40.0 - 20, 7.0 - 10]), atol=1.5), found


def test_a_known_warp_moves_the_truth_exactly(monkeypatch):
    """A pair aligned by construction, then warped: each moving landmark is where the warp sends its fixed point back
    (T(y) = x), and the new moving image shows there what the fixed image shows at x."""
    zz, yy, xx = np.mgrid[:32, :30, :28].astype(np.float32)
    smooth = sitk.GetImageFromArray(100 * np.exp(-((xx - 14) ** 2 + (yy - 15) ** 2 + (zz - 16) ** 2) / 60) + 5)
    smooth.SetSpacing((1.0, 1.1, 0.9))
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "truth").mkdir()
        sitk.WriteImage(smooth, f"{folder}/fixed.nii.gz")
        sitk.WriteImage(smooth, f"{folder}/moving.nii.gz")
        spec = {"amplitude_mm": 3.0, "spacing_mm": 8.0, "points": 25}
        build.warp("x", "a", Path(folder), spec)
        transform = build.warp_transform("x", "a", smooth, spec)  # drawn again from its seed: the same one
        moving = sitk.ReadImage(f"{folder}/moving.nii.gz")
        x, y = (np.loadtxt(f"{folder}/truth/{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
    assert len(x) == len(y) == 25
    assert np.allclose([transform.TransformPoint(p.tolist()) for p in y], x, atol=1e-3)
    sample = lambda image, p: sitk.Resample(image, sitk.Image([1, 1, 1], sitk.sitkFloat32), sitk.TranslationTransform(3, p.tolist()),
                                            sitk.sitkLinear, 0.0, sitk.sitkFloat32)[0, 0, 0]
    assert max(abs(sample(moving, q) - sample(smooth, p)) for p, q in zip(x, y)) < 2.0


def test_other_label_sets_are_scored_and_never_ranked(tmp_path):
    """A second label map (tumours that shrink, a network's organs) is scored like the labels, under its own keys, and
    the ranking never reads it."""
    fixed = grid((12, 12, 12))
    labels = sitk.Image([12, 12, 12], sitk.sitkUInt8)
    labels.CopyInformation(fixed)
    labels[3:8, 3:8, 3:8] = 1
    (tmp_path / "truth").mkdir()
    sitk.WriteImage(fixed, f"{tmp_path}/fixed.nii.gz")
    sitk.WriteImage(fixed, f"{tmp_path}/moving.nii.gz")
    for side in ("fixed", "moving"):
        sitk.WriteImage(labels, f"{tmp_path}/truth/{side}_labels_tumour.nii.gz")
    row = score.score(Case("x", "a", tmp_path), fields.zero(fixed))
    assert row["dice_tumour"] == 1.0 and "dice" not in row
    assert "dice_tumour" not in tables.METRICS


def test_the_least_squares_rigid_finds_a_known_one():
    known = sitk.Euler3DTransform((10.0, -5.0, 30.0), 0.2, -0.1, 0.15, (12.0, -7.0, 4.0))
    x = np.random.default_rng(1).uniform(-50, 50, (40, 3))
    y = np.array([known.TransformPoint(p) for p in x.tolist()])
    found = build.least_squares(x, y)
    assert np.allclose([found.TransformPoint(p) for p in x.tolist()], y, atol=1e-9)
    assert abs(np.linalg.det(np.array(found.GetMatrix()).reshape(3, 3)) - 1) < 1e-12


def test_the_draw_follows_the_seed_the_strata_and_leaves_development_out(monkeypatch):
    from fidopt import corpus
    pool = [f"a{i}" for i in range(14)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(5)] + ["a14", "a15", "a16"]
    spec = {"draw": {"seed": 1, "count": 10, "strata": {"a": [n for n in pool if n[0] == "a"], "b": [n for n in pool if n[0] == "b"],
                                                       "c": [n for n in pool if n[0] == "c"]}}, "development": ["a14", "a15", "a16"]}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: spec)
    drawn = corpus.draw("x", pool)
    assert len(drawn) == 10 and not set(drawn) & set(spec["development"])
    assert [sum(n[0] == k for n in drawn) for k in "abc"] == [5, 3, 2]  # 14, 8 and 5 of 27: 5.2, 3.0 and 1.9
    assert drawn == corpus.draw("x", pool[::-1])                        # the order the pool comes in does not matter
    assert drawn != corpus.draw("y", pool)                              # each dataset has its own draw
    # development cases since taken from another split: held out, the draw replays from the descriptor alone
    spec["draw"]["held_out"], spec["development"] = spec["development"], ["t0", "t1"]
    assert corpus.draw("x", pool) == drawn


def test_more_development_cases_leave_the_test_cases_as_drawn(monkeypatch):
    from fidopt import corpus
    pool = [f"a{i}" for i in range(14)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(5)] + ["a14", "a15", "a16"]
    spec = {"draw": {"seed": 1, "count": 10, "strata": {k: [n for n in pool if n[0] == k] for k in "abc"}},
            "development": ["a14", "a15", "a16"]}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: spec)
    spec["cases"] = corpus.draw("x", pool)
    more = corpus.development("x", pool, 10)
    assert len(more) == 10 and more[:3] == ["a14", "a15", "a16"] and not set(more) & set(spec["cases"])
    assert corpus.draw("x", pool, more) == spec["cases"]           # the test cases stay those drawn
    assert len(corpus.development("x", pool, 99)) < 99              # never more than the pool can give
    other = next(n for n in pool if n not in spec["cases"] + spec["development"])
    assert other not in corpus.development("x", pool, 99, avoid=[other])  # a test patient's other scan never enters
    training = [f"t{i}" for i in range(6)]                           # another split: the draw has no say over it
    assert corpus.development("x", training, 99) == spec["development"] + corpus.shuffled(training, "1:x")[::-1]
    mixed = pool + training                                          # prepare.py --pool lists every split it holds
    assert corpus.test_split("x", mixed) == pool and corpus.draw("x", corpus.test_split("x", mixed)) == spec["cases"]
    grown = corpus.development("x", mixed, 99)                      # the other split gives too, never a test case
    assert set(training) <= set(grown) and not set(grown) & set(spec["cases"])
    under_y = corpus.draw("y", pool), corpus.shuffled(training, "1:y")[::-1]
    spec["draw"]["name"] = "y"                                       # a draw made under another name keeps its order
    assert corpus.draw("x", pool) == under_y[0] != spec["cases"]
    assert corpus.development("x", training, 99) == spec["development"] + under_y[1]
    del spec["draw"]["name"]
    spec["draw"]["held_out"] = [other]
    spec["cases"] = corpus.draw("x", pool)
    assert other not in corpus.development("x", pool, 99)           # nor a case the draw holds out
    whole = {"draw": {"seed": 1, "count": 3}, "cases": ["s1", "s2", "s3"], "development": []}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: whole)  # a provider's test split taken whole, no strata
    assert corpus.test_split("w", ["s1", "t1", "s2", "s3", "t2"]) == ["s1", "s2", "s3"]
    assert set(corpus.development("w", ["s1", "s2", "s3", "t1", "t2"], 2)) == {"t1", "t2"}


def test_development_cases_come_from_every_stratum_in_proportion(monkeypatch):
    """As the test draw: a stratum of a quarter of the pool gives a quarter of the development cases, not none."""
    from fidopt import corpus
    pool = [f"a{i}" for i in range(300)] + [f"b{i}" for i in range(100)]
    spec = {"draw": {"seed": 1, "count": 20, "strata": {k: [n for n in pool if n[0] == k] for k in "ab"}}}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: spec)
    spec["cases"] = corpus.draw("x", pool)
    more = corpus.development("x", pool, 10)
    assert [sum(n[0] == k for n in more) for k in "ab"] == [8, 2] and corpus.draw("x", pool, more) == spec["cases"]

def test_tuning_ranks_settings_on_development_pairs_only(monkeypatch):
    from fidopt import tune
    pairs = {"d1": {"dice": 0.5}, "d2": {"dice": 0.7}}
    rows = {("identity", "none"): {c: {"case": c, "dice": 0.1} for c in pairs},
            ("m", "good"): {c: {"case": c, **v} for c, v in pairs.items()},
            ("m", "bad"): {c: {"case": c, "dice": 0.2} for c in pairs},
            ("other", "good"): {c: {"case": c, "dice": 0.99} for c in pairs}}
    spec = {"development": list(pairs), "cases": ["t1"]}
    monkeypatch.setattr(tune, "descriptor", lambda dataset: spec)
    monkeypatch.setattr(tables, "descriptor", tune.descriptor)
    monkeypatch.setattr(tune.tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {k: {c: r for c, r in v.items() if c in (cases or spec["cases"])} for k, v in rows.items()})
    board = tune.board("x", {"good": {"method": "m"}, "bad": {"method": "m"}}, list(pairs))
    assert set(board) == {"good", "bad"}                       # another method's rows under the same label stay out
    assert board["good"]["rank"] < board["bad"]["rank"] and abs(board["good"]["dice"] - 0.6) < 1e-9


def test_a_development_run_is_scored_apart_and_boarded_on_its_own(monkeypatch, tmp_path):
    """fidopt run --dev runs the development cases of $FIDOPT_DEV and writes its rows under $FIDOPT_DEV/results, never
    among the benchmark's, running them again each time, whatever an interrupted run kept; fidopt table --dev ranks
    those rows alone. A dataset without development cases, or a test case asked for, is refused."""
    from fidopt import cli, site, tune  # noqa: F401  # imported before the corpus is patched: each binds it on import
    with contextlib.redirect_stdout(io.StringIO()) as out:
        root = tmp_path
        repository, dev = root / "repository", root / "dev"
        (repository / "datasets" / "Reg").mkdir(parents=True)
        (repository / "apps" / "zero").mkdir(parents=True)  # a method that writes the zero field
        (repository / "apps" / "zero" / "app.json").write_text(json.dumps(manifest({"title": "z", "summary": "z", "device": "cpu"})))
        script = repository / "apps" / "zero" / "run.sh"
        script.write_text(f"#!/bin/sh\nexec {sys.executable} -c 'import sys, SimpleITK as s, numpy as n; f = s.ReadImage(sys.argv[1]); "
                          "d = s.GetImageFromArray(n.zeros((*f.GetSize()[::-1], 3), n.float32), isVector=True); "
                          "d.CopyInformation(f); s.WriteImage(d, sys.argv[3] + \"/DVF.nii.gz\")' \"$@\"\n")
        script.chmod(0o755)
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps({
            "title": "r", "anatomy": "abdomen", "setting": "x", "modalities": ["ct", "ct"], "aligned": True, "origin": [],
            "cases": ["t1"], "development": ["d1", "d2"], "source": {"layout": {}},
            "truth": {"labels": {"1": "liver"}, "quality": {"labels": "expert"}}}))
        (repository / "datasets" / "Empty").mkdir()
        shutil.copy(repository / "datasets" / "Reg" / "dataset.json", repository / "datasets" / "Empty" / "dataset.json")
        empty = json.loads((repository / "datasets" / "Empty" / "dataset.json").read_text())
        (repository / "datasets" / "Empty" / "dataset.json").write_text(json.dumps({**empty, "development": []}))
        fixed = grid((16, 18, 20))
        labels = sitk.Image(fixed.GetSize(), sitk.sitkUInt8)
        labels.CopyInformation(fixed)
        labels[4:10, 5:11, 6:12] = 1
        for name in ("d1", "d2"):
            case = dev / "Reg" / name
            (case / "truth").mkdir(parents=True)
            for image, path in ((fixed + 100, case / "fixed.nii.gz"), (fixed + 100, case / "moving.nii.gz"),
                                (labels, case / "truth" / "fixed_labels.nii.gz"), (labels, case / "truth" / "moving_labels.nii.gz")):
                sitk.WriteImage(image, str(path))
        local_hub(monkeypatch, repository)
        scripted(monkeypatch, {"zero": script})
        monkeypatch.setattr(tables.published, "rows", lambda dataset, protocol=None: {})
        monkeypatch.setenv("FIDOPT_DATA", str(root / "test"))
        monkeypatch.setenv("FIDOPT_DEV", str(dev))
        monkeypatch.setenv("FIDOPT_WORK", str(root / "work"))
        monkeypatch.setenv("FIDOPT_TRAIN", str(root / "train"))
        monkeypatch.setenv("FIDOPT_RESULTS", "")  # recorded before it is cleared: what fidopt run --dev sets there is taken back too
        monkeypatch.delenv("FIDOPT_RESULTS")
        monkeypatch.setattr(sys, "argv", ["fidopt", "run", "zero", "Reg", "--dev", "--machine", "m", "--gpu", "cpu"])
        cli.main()
        own = dev / "results" / "m" / "zero" / "Reg.json"
        rows = json.loads((dev / "results" / "none" / "identity" / "Reg.json").read_text())
        assert [row["case"] for row in rows] == ["d1", "d2"] and not (repository / "results").exists()
        own.write_text(json.dumps([{**row, "dice": -1.0} for row in json.loads(own.read_text())]))
        stale = root / "work" / "fidopt-runs" / "m__zero__Reg" / "d1"  # what a run interrupted after d1 kept
        stale.mkdir(parents=True)
        (stale / "cost.json").write_text("{}")
        sitk.WriteImage(constant(fixed, (9.0, 0.0, 0.0)), str(stale / "DVF.nii.gz"))
        cli.main()  # the method may have changed: its development cases run again
        zero = {row["case"]: row["dice"] for row in rows}
        assert {row["case"]: row["dice"] for row in json.loads(own.read_text())} == zero
        def refused(*argv):
            sys.argv = ["fidopt", "run", "zero", *argv, "--dev", "--machine", "m"]
            try:
                cli.main()
            except SystemExit:
                return True
            return False
        assert refused("Empty") and not (dev / "results" / "m" / "zero" / "Empty.json").exists()
        assert refused("Reg", "--case", "t1")  # a test case is not run as a development one
        # more development cases, built on this machine from the prepared data: listed beside them, the repository's
        # descriptor untouched, never a test case, and the next development run takes them in
        prepared, described = root / "prepared", (repository / "datasets" / "Reg" / "dataset.json").read_text()
        for name in ("t1", "d1", "d2", "e1", "e2", "e3", "f1", "f2"):
            shutil.copytree(dev / "Reg" / "d1", prepared / name)
        layout = {"fixed": "fixed.nii.gz", "moving": "moving.nii.gz", "fixed_labels": "truth/fixed_labels.nii.gz",
                  "moving_labels": "truth/moving_labels.nii.gz"}
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps({**json.loads(described), "source": {"layout": layout}}))
        described = (repository / "datasets" / "Reg" / "dataset.json").read_text()
        sys.argv = ["fidopt", "build", "Reg", "--from", str(prepared), "--dev", "--count", "4", "--nifti"]
        cli.main()
        more = tune.pairs_of("Reg")
        assert more[:2] == ["d1", "d2"] and len(more) == 4 and set(more[2:]) < {"e1", "e2", "e3", "f1", "f2"}
        assert all((dev / "Reg" / name / "fixed.nii.gz").exists() for name in more)
        assert (repository / "datasets" / "Reg" / "dataset.json").read_text() == described
        sys.argv = ["fidopt", "run", "zero", "Reg", "--dev", "--machine", "m", "--gpu", "cpu"]
        cli.main()
        assert [row["case"] for row in json.loads(own.read_text())] == more
        computed = root / "computed"  # fields computed elsewhere, scored on the development cases too
        computed.mkdir()
        for name in ("d1", "d2"):
            sitk.WriteImage(fields.zero(fixed), str(computed / f"{name}.nii.gz"))
        sys.argv = ["fidopt", "score", "elsewhere", "Reg", "--outputs", str(computed), "--dev"]
        cli.main()
        scored = json.loads((dev / "results" / "submitted" / "elsewhere" / "Reg.json").read_text())
        assert [row["case"] for row in scored] == more and sum("error" in row for row in scored) == 2  # no field for the added
        sys.argv = ["fidopt", "table", "Reg", "--dev", "--json"]
        cli.main()
        printed = out.getvalue().strip().splitlines()[-1]
        # fidopt get does the same from the provider: the dataset's prepare.py lists the pool and fetches the cases
        (repository / "datasets" / "Reg" / "prepare.py").write_text(
            '"""\n    python prepare.py --pool OUT\n    python prepare.py RAW OUT [CASE ...]\n"""\nimport shutil, sys\nfrom pathlib import Path\n'
            f"source = Path({str(prepared)!r})\n"
            "if sys.argv[1] == '--pool':\n    [(Path(sys.argv[2]) / c.name).mkdir(parents=True) for c in source.iterdir()]\n"
            "else:\n    [shutil.copytree(source / c, Path(sys.argv[2]) / c) for c in sys.argv[3:]]\n")
        fetched = {**json.loads(described), "source": {"layout": layout, "fetch": "RAW OUT"}}
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps(fetched))
        sys.argv = ["fidopt", "get", "Reg", "--count", "5"]
        cli.main()
        grown = tune.pairs_of("Reg")
        assert grown[:4] == more and len(grown) == 5 and (dev / "Reg" / grown[4] / "fixed.ome.zarr").exists()
        sys.argv = ["fidopt", "build", "Reg", "--from", str(prepared), "--dev", "--count", "3", "--nifti"]
        cli.main()
        assert tune.pairs_of("Reg") == grown  # brought up, never down
        # the cases a method may train on: neither test, development nor named to avoid, into $FIDOPT_TRAIN
        left = sorted({"e1", "e2", "e3", "f1", "f2"} - set(grown))
        (root / "avoid.txt").write_text(left[0] + "\n")
        sys.argv = ["fidopt", "get", "Reg", "--train", "--avoid", str(root / "avoid.txt")]
        cli.main()
        assert sorted(p.name for p in (root / "train" / "Reg").iterdir() if p.is_dir()) == left[1:]
    board = json.loads(printed)
    assert sorted((line["method"], line["cases"], line["of"]) for line in board["Reg"]) == \
        [("elsewhere", 4, 4), ("identity", 4, 4), ("zero", 4, 4)]


def test_shared_subjects_name_the_test_cases_they_share():
    """A case that shares a subject with a test case is named with it: fidopt get gives it with a warning, and run
    and score warn when it is on the machine."""
    specs = {"A": {"cases": ["a1"], "shared_subjects": {"datasets": ["B"], "cases": {"x9": "A/a1"}}}, "B": {"cases": ["b1"]}}
    with mock.patch.object(corpus, "descriptor", specs.get):
        assert corpus.shared("A", ["a2", "b1", "x9", "z"]) == {"b1": "B/b1", "x9": "A/a1"}


def test_skip_shared_leaves_out_a_shared_case_of_the_descriptors_development_cases(monkeypatch, tmp_path):
    from fidopt import cli, tune
    monkeypatch.setattr(tune, "pairs_of", lambda dataset: ["a", "b"])
    monkeypatch.setattr(corpus, "shared", lambda dataset, names: {n: "T/t" for n in names if n == "b"})
    warned = []
    monkeypatch.setattr(tune, "warn_shared", lambda dataset, names: warned.append(names))
    assert cli.chosen("x", tmp_path, None, False, None, True) == ["a"] and not warned
    assert cli.chosen("x", tmp_path, None, False, None, False) == ["a", "b"] and warned  # warned of, kept


def test_a_result_computed_elsewhere_is_read_whatever_the_task(monkeypatch, tmp_path):
    """fidopt score reads <case>.nii.gz for every task (a case <pair>/<side> as <pair>__<side>): a label map in the
    dataset's ids, a synthetic image, each on the case image's grid. A missing or unreadable file, a map with
    fractional values or a result off the grid is a failed case."""
    root = tmp_path
    image = grid((8, 9, 10)) + 1
    sitk.WriteImage(image, str(root / "image.nii.gz"))
    case, out = Case("D", "pair/side", root), root / "out"
    out.mkdir()
    labels = sitk.Image(image.GetSize(), sitk.sitkFloat32)
    labels.CopyInformation(image)
    labels[2:5, 2:5, 2:5] = 2
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"task": "segmentation"})
    assert run.submitted(case, out, False)[0] == {"error": "no label map submitted"}
    sitk.WriteImage(labels, str(out / "pair__side.nii.gz"))
    cost, read = run.submitted(case, out, False)
    assert cost == {} and read.GetPixelID() == sitk.sitkInt32 and sitk.GetArrayViewFromImage(read).max() == 2
    sitk.WriteImage(labels * 0.3, str(out / "pair__side.nii.gz"))
    assert "not a label map" in run.submitted(case, out, False)[0]["error"]
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"task": "synthesis"})
    assert run.submitted(case, out, False)[0] == {}  # a synthetic image may hold any finite value
    sitk.WriteImage(grid((8, 9, 11)), str(out / "pair__side.nii.gz"))
    assert "error" in run.submitted(case, out, False)[0]
    moved = image + 0
    moved.SetOrigin([o + 100 for o in image.GetOrigin()])  # the right size and spacing, 100 mm away
    sitk.WriteImage(moved, str(out / "pair__side.nii.gz"))
    assert "origin" in run.submitted(case, out, False)[0]["error"]
    (out / "pair__side.nii.gz").write_bytes(b"not an image")  # a failed case, not a failed scoring run
    assert "error" in run.submitted(case, out, False)[0]
    # a label map holds whole numbers within int32's range, whatever its type
    flaw = corpus.label_map_flaw
    assert flaw(np.array([0, 2**31 - 1], np.uint64)) is None and flaw(np.array([2.0, 7.0])) is None
    assert flaw(np.array([3, 2**31], np.uint64)) and flaw(np.array([np.inf], np.float32))
def test_an_empty_list_of_cases_is_no_case_at_all(monkeypatch, tmp_path):
    # a dataset with no development pair, tuned on: its empty list must not fall back to the test cases
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: {"cases": ["t1"], "development": []})
    monkeypatch.setattr(tables, "descriptor", corpus.descriptor)
    monkeypatch.setattr(tables, "builds", lambda dataset, cases: dict.fromkeys(cases))  # no build recorded
    rows = tmp_path / "machine" / "method"
    rows.mkdir(parents=True)
    (rows / "x.json").write_text(json.dumps([{"case": "t1", "dice": 0.5}]))
    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path))
    assert corpus.cases("x", []) == [] and tables.load("x", []) == {} and tables.load("x")


def test_a_run_fails_only_where_every_case_asked_for_failed(tmp_path):
    from fidopt.cli import failed_everywhere
    failed_everywhere(tmp_path / "none.json", None)  # every case reused from the published rows: nothing ran here
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"case": "a", "error": "no field"}, {"case": "b", "tre": 1.0}]))
    failed_everywhere(rows, None)
    try:  # the failed case alone, asked for, fails
        failed_everywhere(rows, ["a"])
    except SystemExit as stop:
        assert "no field" in str(stop)
    else:
        raise AssertionError("a run that failed on every case asked for exits 1")


def test_a_tuned_run_hands_its_settings_to_the_app_after_those_its_app_json_gives(monkeypatch, tmp_path):
    from fidopt import run as runner
    hub(monkeypatch, tmp_path, methods={"me/Apps:A": {"set": ["base=1"]}})
    monkeypatch.setenv("FIDOPT_SET", "a=1\nb=2\n")
    assert runner.command("me/Apps:A")[1] == {"FIDOPT_APP": "me/Apps:A", "FIDOPT_APP_SET": "base=1\na=1\nb=2"}
    made = {"case": "c", "built": "b", "app": "r:A", "app_revision": "1", "konfai": "1.9.0"}
    assert runner.reusable(made, "b", {}, {"app": "r:A", "app_revision": "1", "konfai": "1.9.0"})
    assert not runner.reusable(made, "b", {}, {"app": "r:A", "app_revision": "2", "konfai": "1.9.0"})  # the app republished since
    assert not runner.reusable(made, "b", {}, {"app": "r:A", "app_revision": "1", "konfai": "1.9.1"})


def test_a_run_interrupted_under_other_settings_is_not_resumed():
    from fidopt.run import work_folder
    plain = work_folder("m", "me/Apps:A#b", "d", {})
    assert plain == "m__me--Apps--A--b__d" and "#" not in work_folder("m", "me/Apps:A#b", "d", {"set": ["a=1"]})
    assert work_folder("m", "x", "d", {"set": ["a=1"]}) != work_folder("m", "x", "d", {"set": ["a=2"]})


def test_a_configuration_that_failed_on_every_case_is_shown_failed_and_placed_last(monkeypatch, tmp_path):
    """Its line's mean is the unregistered pair's (tables.line), not a score of its own: a tuning's board says "failed"
    in its place, no rank places it above a configuration that ran, and one that failed on some cases says how many."""
    import contextlib, io
    from fidopt import run as runner, tune
    pairs = ["d1", "d2"]
    rows = {("identity", "none"): {c: {"case": c, "dice": 0.6} for c in pairs},
            ("m", "broken"): {c: {"case": c, "error": "no such preset"} for c in pairs},
            ("m", "half"): {"d1": {"case": "d1", "dice": 0.9}, "d2": {"case": "d2", "error": "out of memory"}},
            ("m", "good"): {c: {"case": c, "dice": 0.7} for c in pairs}}
    spec = {"development": pairs, "cases": ["t1"]}
    monkeypatch.setattr(tune, "family", lambda name: ["x"])
    monkeypatch.setattr(tune, "pairs_of", lambda dataset: pairs)
    monkeypatch.setattr(tune, "descriptor", lambda dataset: spec)
    monkeypatch.setattr(tables, "descriptor", tune.descriptor)
    monkeypatch.setattr(tune.tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {k: {c: r for c, r in v.items() if c in cases} for k, v in rows.items()})
    monkeypatch.setattr(runner, "applies", lambda method, dataset: True)
    monkeypatch.setattr(runner, "refusal", lambda method, dataset: None)
    monkeypatch.setattr(runner, "run", lambda *given, **named: None)
    printed = io.StringIO()
    # the whole environment, taken back: tune.tune sets FIDOPT_DATA and FIDOPT_RESULTS and clears FIDOPT_SET
    with mock.patch.dict(os.environ, FIDOPT_DEV=str(tmp_path)), contextlib.redirect_stdout(printed):
        summary = tune.tune({label: {"method": "m"} for label in ("broken", "half", "good")}, "family", "cpu", 1.0)
    assert summary["order"][-1] == "broken" and "rank" not in summary["boards"]["x"]["broken"], summary["order"]
    shown = {line.split()[0]: line for line in printed.getvalue().splitlines() if line.strip()}
    assert "failed" in shown["broken"] and "0.600" not in shown["broken"], shown["broken"]  # not the unregistered 0.6 as its own
    assert "failed 1/2 on x" in shown["half"] and "failed" not in shown["good"], shown


def test_tuning_leaves_out_what_cannot_run_and_says_so(monkeypatch, tmp_path):
    import pytest
    from fidopt import run as runner, tune
    seen = []
    monkeypatch.setattr(tune, "family", lambda name: ["flat", "empty", "good"])
    monkeypatch.setattr(tune, "pairs_of", {"flat": ["p"], "empty": [], "good": ["p"]}.__getitem__)
    monkeypatch.setattr(tune, "board", lambda dataset, tries, pairs: {label: {"rank": 1.0, "dice": 0.5} for label in tries})
    monkeypatch.setattr(tune, "descriptor", lambda dataset: {})
    applied = []  # an app of a try's own folder is looked for there: FIDOPT_APPS is set before refusal() reads it
    monkeypatch.setattr(runner, "applies", lambda method, dataset: method == "identity" or dataset == "good")
    monkeypatch.setattr(runner, "refusal", lambda method, dataset: applied.append((method, os.environ.get("FIDOPT_APPS")))
                        or (None if method == "identity" or dataset == "good" else "it takes ct"))
    monkeypatch.setattr(runner, "described", lambda method: method != "identity")
    monkeypatch.setattr(runner, "method_info", lambda method: {"protocols": ["box"]} if method == "prompted" else {})
    monkeypatch.setattr(runner, "run", lambda method, dataset, *rest, **given: seen.append((method, dataset, os.environ.get("FIDOPT_SET"))))
    with pytest.raises(SystemExit, match="runs from prompts"):  # a prompted app has no tuning board
        tune.tune({"p": {"method": "prompted"}}, "family", "cpu", 1.0)
    with pytest.raises(SystemExit, match="identity is no app to take these settings"):  # refused before any run
        tune.tune({"zero": {"method": "identity", "set": ["a=1"]}}, "family", "cpu", 1.0)
    # the whole environment, taken back: tune.tune sets FIDOPT_DATA and FIDOPT_RESULTS and clears FIDOPT_SET
    with mock.patch.dict(os.environ, FIDOPT_DEV=str(tmp_path)):
        (tmp_path / "results").mkdir()
        (tmp_path / "apps").mkdir()
        tune.tune({"mine": {"method": "mine", "apps": str(tmp_path / "apps")}}, "family", "cpu", 1.0)
        assert ("mine", str(tmp_path / "apps")) in applied
        summary = tune.tune({"try": {"method": "m", "set": ["a=1"]}}, "family", "cpu", 1.0)
    assert ("m", "good", "a=1") in seen and not any(m == "m" and d != "good" for m, d, _ in seen)
    assert [e["dataset"] for e in summary["skipped"]] == ["flat", "empty"] and list(summary["boards"]) == ["good"]
    assert summary["order"] == ["try"]


def test_development_pairs_grow_beside_the_cases_and_the_descriptor_stays(monkeypatch, tmp_path):
    from fidopt import tune
    monkeypatch.setattr(tune, "drawn", lambda dataset, pool, count, avoid, have: [*have, *sorted(set(pool) - set(have))][:count])
    monkeypatch.setattr(tune, "descriptor", lambda dataset: {"development": ["a"]})
    monkeypatch.setenv("FIDOPT_DEV", str(tmp_path))
    source = tmp_path / "source"
    for name in "abc":
        (source / name).mkdir(parents=True)
    assert tune.pairs_of("x") == ["a"]
    names = tune.grow("x", source, 2)
    assert names == ["a", "b"] and tune.pairs_of("x") == ["a"]  # not listed until they are built
    tune.keep("x", names)  # on a fresh root, nothing built yet
    assert tune.pairs_of("x") == ["a", "b"]
    tune.keep("x", ["a", "c"])  # brought up before, the descriptor's order aside: kept, never redrawn nor cut
    assert tune.grow("x", source, 1) == ["a", "c"] and tune.grow("x", source, 3) == ["a", "c", "b"]


def test_a_2d_field_is_scored_as_a_3d_one():
    fixed = sitk.Image((40, 30), sitk.sitkUInt8)
    fixed.SetSpacing((0.5, 0.8))
    fixed.SetOrigin((3.0, -2.0))
    fixed.SetDirection(Rotation.from_rotvec([0, 0, 0.3]).as_matrix()[:2, :2].ravel().tolist())
    shift = np.array([1.5, -2.4])  # mm, along the world axes
    labels = sitk.GetArrayFromImage(fixed)
    labels[10:20, 12:25] = 1
    fixed_labels = sitk.GetImageFromArray(labels)
    fixed_labels.CopyInformation(fixed)
    moving_labels = sitk.Resample(fixed_labels, fixed, sitk.TranslationTransform(2, (-shift).tolist()), sitk.sitkNearestNeighbor)
    field = sitk.GetImageFromArray(np.broadcast_to(np.float32(shift), (30, 40, 2)).copy(), isVector=True)
    field.CopyInformation(fixed)
    x = np.array([fixed.TransformContinuousIndexToPhysicalPoint((20.0, 15.0))])
    assert np.isclose(score.target_registration_error(field, x, x + shift)["tre"], 0, atol=1e-4)
    assert np.isclose(score.target_registration_error(fields.zero(fixed), x, x + shift)["tre_before"], np.linalg.norm(shift))
    warped = score.warp_labels(moving_labels, fixed, field)
    assert score.overlap(labels, warped, [1]) > 0.9 > score.overlap(labels, score.warp_labels(moving_labels, fixed, fields.zero(fixed)), [1])
    assert np.allclose(score.jacobian(field), 1) and np.allclose(score.to_voxels(fields.from_voxels(score.to_voxels(field), fixed)), score.to_voxels(field))


def colour_image(size=(64, 48)) -> sitk.Image:
    """A 2D colour photograph on an oblique, anisotropic grid: a bright disc on black, three 8-bit components a pixel."""
    yy, xx = np.mgrid[:size[1], :size[0]]
    disc = 200.0 * (((xx - size[0] / 2) / (0.4 * size[0])) ** 2 + ((yy - size[1] / 2) / (0.4 * size[1])) ** 2 < 1)
    image = sitk.GetImageFromArray(np.stack([disc, 0.6 * disc, 0.3 * disc], -1).astype(np.uint8), isVector=True)
    image.SetSpacing((0.5, 0.8))
    image.SetOrigin((3.0, -2.0))
    image.SetDirection(Rotation.from_rotvec([0, 0, 0.3]).as_matrix()[:2, :2].ravel().tolist())
    return image


def test_konfai_scores_a_2d_case_as_the_reference_scorer_does(monkeypatch, tmp_path):
    """A colour 2D case with a field that folds: KonfAI's rows equal score.py's on every measure, and the landmark error
    is the one the field was built to leave (an 8 mm sine along the first index axis, landmarks on voxel centres)."""
    from fidopt import evaluation
    folder = tmp_path
    (folder / "truth").mkdir()
    fixed = colour_image()
    sitk.WriteImage(fixed, str(folder / "fixed.nii.gz"))
    labels = np.zeros((48, 64), np.uint8)
    labels[10:30, 12:40], labels[32:44, 20:50] = 1, 2
    shift = np.array([1.5, -2.4])
    fixed_labels = sitk.GetImageFromArray(labels)
    fixed_labels.CopyInformation(fixed)
    sitk.WriteImage(fixed_labels, str(folder / "truth" / "fixed_labels.nii.gz"))
    sitk.WriteImage(sitk.Resample(fixed_labels, fixed, sitk.TranslationTransform(2, (-shift).tolist()), sitk.sitkNearestNeighbor),
                    str(folder / "truth" / "moving_labels.nii.gz"))
    bump = 8 * np.sin(np.linspace(0, 2 * np.pi, 64))  # mm along the world x axis, varying along the first index axis
    u = np.broadcast_to(np.float32(shift), (48, 64, 2)).copy()
    u[..., 0] += bump.astype(np.float32)
    field = sitk.GetImageFromArray(u, isVector=True)
    field.CopyInformation(fixed)
    sitk.WriteImage(field, str(folder / "DVF.nii.gz"))
    index = [(20, 15), (40, 30), (10, 8), (55, 40)]
    points = np.array([fixed.TransformIndexToPhysicalPoint(p) for p in index])
    np.savetxt(folder / "truth" / "fixed_landmarks.csv", points, delimiter=",")
    np.savetxt(folder / "truth" / "moving_landmarks.csv", points + shift, delimiter=",")
    case = Case("x2d", "a", folder)
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {})
    row = evaluation.evaluate("x2d", {case: folder / "DVF.nii.gz"})[0]["a"]
    reference = score.score(case, field)
    for key in ("dice", "dice_before", "hd95", "labels_lost", "landmarks", "tre", "tre_before", "tre_p95", "sdlogj",
                "sdlogj_body", "folds", "folds_body"):
        assert np.isclose(row[key], reference[key], rtol=1e-6, atol=1e-5), (key, row[key], reference[key])
    assert row["per_label"] == reference["per_label"] and row["folds"] > 0.05  # the sine folds a quarter of the columns
    assert np.isclose(row["tre"], np.mean([abs(bump[i]) for i, _ in index]), atol=1e-5)
    assert np.isclose(row["tre_before"], np.linalg.norm(shift)) and 0 < row["folds_body"] < 1
    assert np.isclose(row["rtre"], row["tre"] / np.linalg.norm(np.multiply((64, 48), (0.5, 0.8))))


def test_a_case_stored_as_ome_zarr_is_the_same_image_and_scores_the_same(monkeypatch, tmp_path):
    """An oblique volume, a colour image and a label map come back from their stores voxel for voxel, with their type
    and geometry; a label map's coarser levels hold labels and sit where the image is; and a case converted in place
    gives the row its NIfTI gave."""
    from fidopt import store
    rng = np.random.default_rng(3)
    turn = sitk.Euler3DTransform((0, 0, 0), 0.12, -0.2, 0.31).GetMatrix()
    folder = tmp_path / "a"
    (folder / "truth").mkdir(parents=True)
    fixed = sitk.GetImageFromArray(rng.integers(-1000, 2000, (70, 90, 150)).astype(np.int16))
    fixed.SetSpacing((0.7, 1.1, 2.3)), fixed.SetOrigin((-31.5, 12.25, 400.125)), fixed.SetDirection(turn)
    labels = np.zeros((70, 90, 150), np.uint16)
    labels[10:40, 20:60, 30:90], labels[45:60, 30:70, 100:140] = 3, 700
    fixed_labels = sitk.GetImageFromArray(labels)
    fixed_labels.CopyInformation(fixed)
    shift = (2.0, -1.5, 3.0)
    moved = sitk.Resample(fixed_labels, fixed, sitk.TranslationTransform(3, shift), sitk.sitkNearestNeighbor)
    for name, image in (("fixed", fixed), ("moving", fixed), ("truth/fixed_labels", fixed_labels), ("truth/moving_labels", moved)):
        sitk.WriteImage(image, str(folder / f"{name}.nii.gz"))
    points = np.array([fixed.TransformIndexToPhysicalPoint(p) for p in [(20, 15, 10), (100, 60, 40), (140, 80, 65)]])
    np.savetxt(folder / "truth" / "fixed_landmarks.csv", points, delimiter=",")
    np.savetxt(folder / "truth" / "moving_landmarks.csv", points + shift, delimiter=",")
    field = sitk.GetImageFromArray(np.broadcast_to(np.float32(shift) / 2, (70, 90, 150, 3)).copy(), isVector=True)
    field.CopyInformation(fixed)
    sitk.WriteImage(field, f"{tmp_path}/DVF.nii.gz")
    case = Case("x", "a", folder)
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {})
    before = evaluation.evaluate("x", {case: tmp_path / "DVF.nii.gz"})[0]["a"]
    fixed, fixed_labels = sitk.ReadImage(str(case.fixed)), sitk.ReadImage(str(case.labels[0]))  # as NIfTI keeps them
    assert len(store.convert(folder)) == 4 and not list(folder.rglob("*.nii.gz"))
    assert case.fixed.name == "fixed.ome.zarr" and case.labels[1].name == "moving_labels.ome.zarr" and not case.large
    assert store.same(store.read(case.fixed), fixed) and store.same(store.read(case.labels[0]), fixed_labels)
    assert store.geometry(case.fixed).GetDirection() == fixed.GetDirection()
    after = evaluation.evaluate("x", {case: tmp_path / "DVF.nii.gz"})[0]["a"]
    assert before == after and 0 < before["dice"] < 1 and before["tre"] > 0
    coarse = large.read(case.labels[0], 1)  # the most frequent label of each block, where the image is
    assert set(np.unique(sitk.GetArrayFromImage(coarse))) == {0, 3, 700} and coarse.GetDirection() == fixed.GetDirection()
    assert np.allclose(coarse.GetOrigin(), fixed.TransformContinuousIndexToPhysicalPoint((0.5, 0.5, 0.5)))
    handed, log = [], tmp_path / "log"  # what a run hands an app: the stores as they are, nothing written beside them
    log.write_text("refused")
    monkeypatch.setattr(run, "_launch", lambda method, inputs, *rest: (handed.extend(inputs), (1, {}, log))[1])
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"modalities": ["ct", "ct"]})
    assert run.register("app", case, tmp_path / "work" / "b", "cpu", 1)[0]["error"] == "refused"
    assert handed[:2] == [str(case.fixed), str(case.moving)] and not (tmp_path / "work" / "b_inputs").exists()
    colour = colour_image((40, 36))
    store.write(colour, tmp_path / "photo.ome.zarr")
    assert store.same(store.read(tmp_path / "photo.ome.zarr"), colour)


def test_the_corpus_aligns_a_2d_colour_pair_and_its_landmarks(monkeypatch):
    """Landmarks in pixels become 2D world points, the least squares fits are 2D, and the colour moving image is placed
    by its header with its landmarks, its pixels and colours as they were."""
    fixed = colour_image((40, 36))
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "truth").mkdir()
        sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
        Path(f"{folder}/points.txt").write_text("12 7 99 99\n30.5 20 99 99\n")
        build._landmarks(Path(f"{folder}/points.txt"), Path(f"{folder}/fixed.nii.gz"), Path(f"{folder}/out.csv"),
                         {"unit": "voxel", "first_index": 0})
        assert np.allclose(np.loadtxt(f"{folder}/out.csv", delimiter=","), [fixed.TransformContinuousIndexToPhysicalPoint(p) for p in ((12, 7), (30.5, 20))])
    known = sitk.Euler2DTransform((4.0, -1.0), 0.2, (3.0, -2.0))
    x = np.random.default_rng(2).uniform(-30, 30, (12, 2))
    y = np.array([known.TransformPoint(p) for p in x.tolist()])
    found = build.least_squares(x, y)
    assert np.allclose([found.TransformPoint(p) for p in x.tolist()], y, atol=1e-9) and np.isclose(np.linalg.det(np.array(found.GetMatrix()).reshape(2, 2)), 1)
    moving = colour_image((50, 44))
    moving.SetOrigin((-1.0, -4.0))  # on its own grid
    landmark = np.array(moving.TransformContinuousIndexToPhysicalPoint((25.0, 22.0)))  # the disc's centre
    monkeypatch.setattr(build, "alignment", lambda dataset, name, folder, how: known)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "truth").mkdir()
        sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
        sitk.WriteImage(moving, f"{folder}/moving.nii.gz")
        np.savetxt(f"{folder}/truth/moving_landmarks.csv", [landmark], delimiter=",")
        build.align("x", "a", Path(folder), "elastix-rigid")
        image = sitk.ReadImage(f"{folder}/moving.nii.gz")
        point = np.loadtxt(f"{folder}/truth/moving_landmarks.csv", delimiter=",")
    assert image.GetSize() == moving.GetSize() and np.array_equal(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(moving))
    assert np.allclose(known.TransformPoint(point.tolist()), landmark, atol=1e-6)  # T(new landmark) = old landmark
    assert np.allclose(image.TransformContinuousIndexToPhysicalPoint((25.0, 22.0)), point, atol=1e-4)  # the disc's centre is there


def test_a_multi_channel_dataset_goes_to_the_methods_that_name_channels_it_holds(monkeypatch, tmp_path):
    """BraTS' four sequences in one image: a method naming channels it holds runs on it and is given those, in its
    order (one as a scalar image); a method naming one it lacks, or none, does not. A single image goes to a method that
    reads one channel at most."""
    from fidopt import run
    datasets = {"BraTS": {"task": "segmentation", "modalities": ["mr"], "anatomy": "brain", "channels": ["t1", "t1c", "t2", "flair"]},
                "T1": {"task": "segmentation", "modalities": ["mr"], "anatomy": "brain"}}
    methods = {"four": {"task": "segmentation", "channels": ["t1", "t1c", "t2", "flair"]}, "other": {"task": "segmentation", "channels": ["flair", "t1"]},
               "t1": {"task": "segmentation", "channels": ["t1"]}, "pd": {"task": "segmentation", "channels": ["t1", "pd"]},
               "one": {"task": "segmentation"}}
    monkeypatch.setattr(run, "method_info", methods.__getitem__)
    monkeypatch.setattr(run, "descriptor", datasets.__getitem__)
    assert run.applies("four", "BraTS") and run.applies("other", "BraTS") and run.applies("t1", "BraTS")
    assert not run.applies("pd", "BraTS") and not run.applies("one", "BraTS")
    assert run.applies("one", "T1") and run.applies("t1", "T1") and not run.applies("four", "T1")
    image = sitk.Compose([sitk.Image([4, 3, 2], sitk.sitkFloat32) + v for v in (1, 2, 3, 4)])
    sitk.WriteImage(image, str(tmp_path / "brats.nii.gz"))
    have = datasets["BraTS"]["channels"]
    assert run.channels(tmp_path / "brats.nii.gz", have, have, tmp_path / "given") == tmp_path / "brats.nii.gz"
    picked = sitk.ReadImage(str(run.channels(tmp_path / "brats.nii.gz", have, ["flair", "t1"], tmp_path / "given")))
    assert picked.GetNumberOfComponentsPerPixel() == 2 and picked[0, 0, 0] == (4, 1)
    one = sitk.ReadImage(str(run.channels(tmp_path / "brats.nii.gz", have, ["t2"], tmp_path / "given")))
    assert one.GetNumberOfComponentsPerPixel() == 1 and one[0, 0, 0] == 3


def test_a_3d_only_method_stays_off_a_2d_dataset(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path, {"Flat": {"dimension": 2, "anatomy": "retina", "modalities": ["photo", "photo"]}},
        {"both": {"dimensions": [2, 3]}, "volumes": {}})
    assert run.applies("identity", "Flat") and run.applies("both", "Flat") and not run.applies("volumes", "Flat")


def test_the_source_as_given_is_the_floor_of_every_synthesis(monkeypatch, tmp_path):
    """``identity``, the source as given, is the floor of every synthesis, across modalities too, the first sequence
    of a source of several; it is ranked, unlike the zero field, and stands nowhere for a failed case: no image does."""
    import types
    synthesis = {"task": "synthesis", "anatomy": "brain", "cases": ["c1", "c2"]}
    hub(monkeypatch, tmp_path / "hub", {"T2": {**synthesis, "modalities": ["mr", "mr"]}, "MRCT": {**synthesis, "modalities": ["mr", "ct"]},
                                        "Sequences": {**synthesis, "modalities": ["mr", "mr"], "channels": ["t1", "t2"]}})
    assert all(run.applies("identity", d) for d in ("T2", "MRCT", "Sequences"))
    sequences = sitk.Compose([sitk.Image(4, 4, 4, sitk.sitkFloat32) + v for v in (1.0, 2.0, 3.0)])
    sitk.WriteImage(sequences, str(Path(tmp_path, "image.nii.gz")))
    _, out = run.synthesize("identity", types.SimpleNamespace(image=Path(tmp_path, "image.nii.gz")), tmp_path, "cpu", 1)
    assert out.GetNumberOfComponentsPerPixel() == 1 and sitk.GetArrayFromImage(out).max() == 1.0
    lines = {("identity", "none"): {"cases": 2, "of": 2, "mae": 3.0}, ("m", "x"): {"cases": 2, "of": 2, "mae": 2.0}}
    assert dict(tables.ranked(lines, zero_ranked=True))[("identity", "none")]["rank"] == 2
    cases = descriptor("T2")["cases"]
    monkeypatch.setattr(tables, "reference", lambda dataset, names=None: {c: {"mae": 3.0} for c in cases})
    out = tables.line("T2", "m", {cases[0]: {"mae": 2.0}, cases[1]: {"error": "failed"}}, cases)
    assert (out["cases"], out["failed"], out["mae"]) == (1, 1, 2.0)


def test_a_result_image_is_found_where_it_waits_or_on_the_hub(monkeypatch, tmp_path):
    """A segmentation or synthesis row made before its result image is run again: the image is looked for under
    FIDOPT_RESULT_IMAGES, in the batch being sent and on the hub, a case's '/' kept as '__' in its folder name."""
    import types
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    from fidopt import previews
    root = Path(tmp_path, "images")
    (root / "m" / "x" / "D" / "P1__fixed").mkdir(parents=True)
    (Path(tmp_path, "images.outgoing") / "m" / "x" / "D" / "P2").mkdir(parents=True)
    monkeypatch.setenv("FIDOPT_RESULT_IMAGES", str(root))
    monkeypatch.setattr(previews, "repo", lambda dataset: "fideus-labs/fidopt-results")
    monkeypatch.setattr(HfApi, "list_repo_tree", lambda self, repo, path_in_repo, repo_type: [types.SimpleNamespace(path=f"{path_in_repo}/P3")])
    assert previews.imaged("m", "x", "D") == {"P1/fixed", "P2", "P3"}
    def absent(self, *a, **k):
        raise EntryNotFoundError("none")
    monkeypatch.setattr(HfApi, "list_repo_tree", absent)
    assert previews.imaged("m", "x", "D") == {"P1/fixed", "P2"}
    monkeypatch.setattr(HfApi, "list_repo_tree", lambda self, *a, **k: 1 / 0)  # offline
    assert previews.imaged("m", "x", "D") is None


def test_a_row_knows_the_build_it_was_scored_on(monkeypatch, tmp_path):
    """A case's build is the digest of its recorded checksums, the source dataset's for a derived case: it changes
    when the case is rebuilt, not when another case is, so that a stale row is run again."""
    local_hub(monkeypatch, tmp_path)
    for name, info in (("Pairs", {}), ("PairsSeg", {"from": {"dataset": "Pairs", "images": ["fixed", "moving"]}})):
        (tmp_path / "datasets" / name).mkdir(parents=True)
        (tmp_path / "datasets" / name / "dataset.json").write_text(json.dumps(info))
    sums = tmp_path / "datasets" / "Pairs" / "checksums.json"
    sums.write_text(json.dumps({"p1/fixed.ome.zarr": "a", "p1/moving.ome.zarr": "b", "p10/fixed.ome.zarr": "c"}))
    pair, side = Case("Pairs", "p1", tmp_path / "data" / "Pairs" / "p1"), Case("PairsSeg", "p1/fixed", tmp_path / "data" / "Pairs" / "p1")
    before = run.built(pair)
    assert before and run.built(side) == before  # a derived case is its source pair's build
    sums.write_text(json.dumps({"p1/fixed.ome.zarr": "a", "p1/moving.ome.zarr": "b", "p10/fixed.ome.zarr": "changed"}))
    assert run.built(pair) == before  # p10 is not p1
    sums.write_text(json.dumps({"p1/fixed.ome.zarr": "a", "p1/moving.ome.zarr": "rebuilt", "p10/fixed.ome.zarr": "c"}))
    assert run.built(pair) != before
    assert run.built(Case("Pairs", "p2", tmp_path / "data" / "Pairs" / "p2")) is None  # nothing recorded


def test_automatic_labels_verify_within_a_tolerance_and_everything_else_exactly(monkeypatch, tmp_path):
    """A development case's automatic labels and the landmarks made from them pass verify when another machine's
    network moved a few voxels (their fingerprint holds), not when it moved many; an image is still exact."""
    from fidopt import store
    info = {"development": ["p"], "truth": {"quality": {"labels": "automatic", "landmarks": "automatic"}}, "source": {"layout": {}}}
    labels = np.zeros((40, 50, 60), np.uint8)
    labels[5:35, 10:40, 10:50], labels[20:30, 20:30, 20:30] = 1, 2
    points = np.array([[1.5, 2.25, 3.0], [10.0, -4.5, 7.75]])
    local_hub(monkeypatch, tmp_path)
    with mock.patch.dict(os.environ, FIDOPT_DATA=f"{tmp_path}/data"), mock.patch.object(build, "descriptor", lambda dataset: info):
        case = tmp_path / "data" / "D" / "p"
        (case / "truth").mkdir(parents=True)
        (tmp_path / "datasets" / "D").mkdir(parents=True)
        (tmp_path / "datasets" / "D" / "dataset.json").write_text(json.dumps(info))

        def made(image=labels, landmarks=points, values=labels):
            store.write(sitk.GetImageFromArray(image), case / "truth" / "fixed_labels.ome.zarr")
            np.savetxt(case / "truth" / "fixed_landmarks.csv", landmarks, fmt="%.17g", delimiter=",")
            store.write(sitk.GetImageFromArray(values.astype(np.int16)), case / "fixed.ome.zarr")

        def verified() -> tuple[bool, str]:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return build.verify("D", dev=True), out.getvalue()

        made()
        build.record_checksums("D", dev=True)
        marks = json.loads((tmp_path / "datasets" / "D" / "fingerprints_development.json").read_text())
        assert sorted(marks) == ["p/truth/fixed_labels.ome.zarr", "p/truth/fixed_landmarks.csv"]  # the image has none
        few, many, image = labels.copy(), labels.copy(), labels.copy()
        few[20, 20, 20:30], few[0, 0, :3] = 1, 3  # ten voxels of label 2 to 1, and three of a label of its own
        many[5:15] = 0  # a third of label 1
        image[0, 0, 0] = 9
        made(few, points + 0.01)
        assert verified() == (True, "D/p/truth/fixed_labels.ome.zarr: within tolerance (automatic labels)\n"
                                    "D/p/truth/fixed_landmarks.csv: within tolerance (automatic labels)\n"
                                    "D: 3 files as recorded\n")
        made(many)
        assert verified() == (False, "D/p/truth/fixed_labels.ome.zarr: differs\nD: of 3 files, 1 differs\n")
        made(landmarks=points + [0, 0, 2])
        assert not verified()[0]
        made(values=image)
        assert verified() == (False, "D/p/fixed.ome.zarr: differs\nD: of 3 files, 1 differs\n")


def test_a_rigid_registration_goes_to_methods_that_run_their_rigid_stage_alone(monkeypatch, tmp_path):
    """A dataset scored as a rigid registration is run by a method whose app.json says "rigid", and by the zero
    field; its runner is then told so by FIDOPT_REGISTRATION."""
    data = {"modalities": ["ct", "us"], "anatomy": "spine", "registration": "rigid"}
    monkeypatch.setattr(run, "descriptor", lambda dataset: data)
    monkeypatch.setattr(run, "method_info", lambda method: {"title": method, "modalities": ["ct", "us"], "rigid": method == "elastix"})
    assert run.applies("elastix", "x") and not run.applies("deeds", "x")
    monkeypatch.setattr(run, "method_info", lambda method: {"title": method, "modalities": ["ct", "us"], "rigid": True, "monomodal": True})
    assert run.applies("greedy", "x")  # its rigid stage takes CT and ultrasound; its deformable one would not
    monkeypatch.setattr(run, "method_info", lambda method: {"title": method, "modalities": ["ct", "us"], "rigid": method == "elastix"})
    data.pop("registration")
    assert run.applies("deeds", "x")
    (tmp_path / "run.sh").write_text('#!/bin/bash\necho "mode=$FIDOPT_REGISTRATION"\n')
    (tmp_path / "run.sh").chmod(0o755)
    scripted(monkeypatch, {"m": tmp_path / "run.sh"})
    code, _, log = run._launch("m", [], tmp_path / "work", "cpu", 30, {"FIDOPT_REGISTRATION": "rigid"})
    assert code == 0 and "mode=rigid" in log.read_text()


def test_a_method_that_compares_intensities_runs_on_one_intensity_space(monkeypatch, tmp_path):
    pair = {"anatomy": "thorax"}
    hub(monkeypatch, tmp_path, {"CBCT": {**pair, "modalities": ["ct", "cbct"]}, "MRCT": {**pair, "modalities": ["mr", "ct"]},
                                "T1T2": {**pair, "modalities": ["mr", "mr"], "contrasts": ["t1", "t2"]}},
        {"mono": {"monomodal": True}, "any": {}})
    assert run.applies("mono", "CBCT")  # a CBCT is a CT on another scale
    assert not run.applies("mono", "MRCT")  # two modalities
    assert not run.applies("mono", "T1T2") and run.applies("any", "T1T2")  # two contrasts of one modality


def test_a_method_that_needs_masks_runs_where_the_cases_have_them(monkeypatch, tmp_path):
    pair = {"anatomy": "lung", "modalities": ["ct", "ct"]}
    hub(monkeypatch, tmp_path, {"Masked": pair, "Bare": pair}, {"keypoints": {"masks": "required"}})
    (tmp_path / "datasets" / "Masked" / "checksums.json").write_text(json.dumps({"c1/fixed_mask.ome.zarr": "x"}))
    (tmp_path / "datasets" / "Bare" / "checksums.json").write_text(json.dumps({"c1/fixed.ome.zarr": "x"}))
    assert run.applies("keypoints", "Masked") and not run.applies("keypoints", "Bare")


def test_a_contained_run_sees_its_files_alone_and_writes_its_folder_alone(tmp_path):
    folder = tmp_path
    case, work, apps = folder / "case", folder / "work", folder / "apps"
    for path in (case / "truth", work, apps):
        path.mkdir(parents=True)
    image = case / "image.nii.gz"
    image.write_text("x")
    runner = str(run.RUNNER / "konfai_app" / "run.sh")
    environment = {"FIDOPT_APPS": str(apps), "FIDOPT_APP": "me/Apps:X", "FIDOPT_APP_SET": "a=1\nb=2", "CUDA_VISIBLE_DEVICES": "1",
                   "FIDOPT_TOKEN": "secret", "HOME": "/home/me"}
    stored = case / "mask.ome.zarr"
    stored.mkdir()
    docker, _ = run.contained("img", "box", [runner, str(stored), str(work), "ct", ""], environment, work)
    assert f"{stored}:{stored}:ro" in docker  # a store is a folder, mounted as the one image it is
    docker, given = run.contained("img", "box", [runner, str(image), str(case / "image2.nii.gz"), str(work), "ct", ""], environment, work)
    mounts = [docker[i + 1] for i, a in enumerate(docker) if a == "-v"]
    assert f"{image}:{image}:ro" in mounts and f"{work}:{work}" in mounts and f"{apps}:{apps}:ro" in mounts
    assert not any(m.startswith(f"{case}:") or m.startswith(f"{case / 'truth'}") or m.startswith(":") for m in mounts)  # no folder of the case
    assert all(m.endswith(":ro") for m in mounts if not m.startswith(f"{work}:"))
    for flag in ("--network", "--read-only", "--cap-drop"):
        assert flag in docker
    assert docker[docker.index("--network") + 1] == "none" and docker[-6:] == [runner, str(image), str(case / "image2.nii.gz"), str(work), "ct", ""]
    passed = [docker[i + 1] for i, a in enumerate(docker) if a == "-e"]
    assert "FIDOPT_TOKEN" not in passed and "FIDOPT_APP_SET" in passed and given["FIDOPT_APP_SET"] == "a=1\nb=2"
    assert {"HOME=/tmp", "HF_HUB_OFFLINE=1", "CUDA_VISIBLE_DEVICES=0", "NVIDIA_VISIBLE_DEVICES=1"} <= set(passed)
    assert docker[docker.index("--gpus") + 1] == "device=1"
    try:
        run.contained("img", "box", [str(tmp_path / "impact_reg" / "run.sh")], environment, work)
        raise AssertionError("a script that is no runner of the apps ran in a container")
    except SystemExit:
        pass


def test_a_link_a_contained_app_leaves_is_not_followed(monkeypatch, tmp_path):
    folder = tmp_path
    hub(monkeypatch, folder, methods={"me/Apps:X": {}})
    work, apps, bin_ = folder / "work", folder / "local", folder / "bin"
    for path in (work, apps, bin_):
        path.mkdir()
    (bin_ / "docker").write_text("""#!/bin/sh
[ "$1" = run ] || exit 1
for a; do case "$a" in *:*:ro|-*) ;; */work:*/work) w=${a%%:*} ;; esac; done
ln -s /etc/hostname "$w/SEG.nii.gz"
""")
    (bin_ / "docker").chmod(0o755)
    with mock.patch.dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", FIDOPT_CONTAINER="img", FIDOPT_APPS=str(apps)):
        os.environ.pop("FIDOPT_SET", None)
        code, cost, _ = run._launch("me/Apps:X", [str(work)], work, "cpu", 30)
    assert code == 0 and not (work / "SEG.nii.gz").exists() and not (work / "SEG.nii.gz").is_symlink()


def test_training_takes_no_test_development_held_out_or_avoided_case(monkeypatch, tmp_path):
    from fidopt import tune
    hub(monkeypatch, tmp_path / "hub", {"Pairs": {"cases": ["t1", "t2"], "development": ["d1"], "draw": {"held_out": ["h1"]}},
                                        "Images": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"]}}})
    pool = ["t1", "t2", "d1", "h1", "pair_9001_9002", "pair_9003_9004", "pair_9005_9006"]
    with mock.patch.dict(os.environ, FIDOPT_DEV=str(tmp_path)):
        assert tune.trainable("Pairs", pool, ["pair_9003_9004"]) == ["pair_9001_9002", "pair_9005_9006"]
    try:
        tune.trainable("Images", [], [])
        raise AssertionError("trained on a dataset that takes its cases from another")
    except SystemExit:
        pass


def test_scout_sees_a_test_case_on_its_images_and_the_output_alone(tmp_path):
    """No truth reaches KonfAI Scout for a test case, whatever the case holds on disk; a development case's goes with it
    (one of its dataset's development pairs, or a case of $FIDOPT_DEV that is not a test case). The inspection is the
    method's app's (``konfai-apps inspect``): a fake runner records the files each flag hands it, a case by the folder
    and the name of its first file; a method without an app goes to Scout's own command line, by its roles. Each report
    has its counts beside it; an environment without Scout, or a runner that cannot inspect an app, stops --scout before
    anything runs."""
    import argparse
    import types
    from fidopt import scout
    handed, able, stop = {}, [True], [None]

    drawn = []  # the cases drawn for a reader after their inspection, with the roles they were drawn from

    def runner(arguments, **_):
        if arguments[1:2] == [str(scout.READERS)]:  # python scout_readers.py CASE.json REPORT
            described = json.loads(Path(arguments[2]).read_text())
            drawn.append((described["name"], set(described["inputs"])))
        elif "export" in arguments:  # python -m konfai_scout.cli export REPORT --level counts --out FILE
            Path(arguments[-1]).write_text(json.dumps({"level": arguments[arguments.index("--level") + 1], "verdict": "acceptable"}))
        elif arguments[1:4] == ["-m", "konfai_scout.cli", "inspect"]:  # ... --task T --out OUT --input ROLE=FILE ...
            roles = dict(arguments[at + 1].split("=", 1) for at, argument in enumerate(arguments) if argument == "--input")
            Path(arguments[arguments.index("--out") + 1]).mkdir(parents=True)
            first = Path(next(iter(roles.values())))
            handed[f"{first.parent.name}/{first.name}"] = set(roles)
        elif arguments[1] == "inspect" and "--help" not in arguments:  # konfai-apps inspect APP -o OUT ... FLAG FILES...
            assert arguments[2] == "repository:App" and arguments[arguments.index("--gpu") + 1] == "0"  # the run's GPU
            parser = argparse.ArgumentParser()
            for flag in scout.FLAGS:
                parser.add_argument(flag, dest=flag, action="append", nargs="+")  # a flag as often as it is given
            given = {flag: groups for flag, groups in vars(parser.parse_known_args(arguments[3:])[0]).items() if groups}
            for position, first in enumerate(map(Path, given["-i"][0])):  # the cases pair by position
                (Path(arguments[arguments.index("-o") + 1]) / f"P{position:03d}").mkdir(parents=True)
                if stop[0] is not None and position < stop[0]:  # concluded before the case the run fails on
                    (Path(arguments[arguments.index("-o") + 1]) / f"P{position:03d}" / "report.json").write_text('{"conclusion": {"verdict": "acceptable"}}')
                files = {flag: [Path(group[position]).name for group in groups] for flag, groups in given.items()}
                handed[f"{first.parent.name}/{first.name}"] = files | ({"labels": arguments[arguments.index("--labels") + 1]} if "--labels" in arguments else {})
            if stop[0] is not None:
                return types.SimpleNamespace(returncode=1)
        return types.SimpleNamespace(returncode=0 if able[0] else 1)

    with mock.patch.object(scout.subprocess, "run", runner), mock.patch.object(scout, "app_of", lambda method: "repository:App"), \
            mock.patch.object(corpus, "_index", lambda: {p.parent.name: p.parent for p in (tmp_path / "datasets").glob("*/dataset.json")}), \
            mock.patch.dict(os.environ, FIDOPT_RESULTS=f"{tmp_path}/results", FIDOPT_WORK=str(tmp_path)):
        top = tmp_path
        for name, info in {"Pairs": {"cases": ["t1"], "development": ["d1"]},
                           "Organs": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed", "moving"]}, "truth": {"labels": {"1": "liver"}}},
                           "Synth": {"task": "synthesis", "from": {"dataset": "Pairs", "source": "moving", "target": "fixed"}}}.items():
            (top / "datasets" / name).mkdir(parents=True)
            (top / "datasets" / name / "dataset.json").write_text(json.dumps(info))
        for case in ("test/Pairs/t1", "test/Pairs/d1", "dev/Pairs/d2", "dev/Pairs/t1"):  # the last a test case linked among the development ones
            (top / case / "truth").mkdir(parents=True)
            for name in ("fixed", "moving", "fixed_mask", "moving_mask", "truth/fixed_labels", "truth/moving_labels"):
                (top / case / f"{name}.nii.gz").touch()
            for name in ("fixed", "moving"):
                (top / case / "truth" / f"{name}_landmarks.csv").write_text("1,2,3\n")
        (top / "out.nii.gz").touch()
        options = scout.config("anthropic:claude-opus-5-5", True, "deep", None)
        assert options == ["--provider", "anthropic", "--depth", "deep", "--model", "claude-opus-5-5", "--allow-cloud-images"]

        def seen(data, dataset, names, dev=True):
            handed.clear()
            with mock.patch.dict(os.environ, FIDOPT_DATA=f"{tmp_path}/{data}", FIDOPT_DEV=f"{tmp_path}/dev"):
                if not dev:
                    del os.environ["FIDOPT_DEV"]
                cases = corpus.cases(dataset, names)
                done = scout.inspect_outputs(dataset, {case: top / "out.nii.gz" for case in cases}, "m", "box", options, "0")
            assert all(json.loads((done / case.slug / "counts.json").read_text())["level"] == "counts" for case in cases)
            assert [name for name, _ in drawn[-len(cases):]] == [case.name for case in cases]
            assert all(not ({"truth", "target", "fixed_labels"} & roles) for name, roles in drawn[-len(cases):] if name.startswith("t1"))  # a test case: no truth
            return dict(handed)

        images = {"-i": ["fixed.nii.gz", "moving.nii.gz", "out.nii.gz"]}
        truth = {"--gt": ["fixed_labels.nii.gz", "moving_labels.nii.gz", "fixed_landmarks.fcsv", "moving_landmarks.fcsv"], "--mask": ["fixed_mask.nii.gz"]}
        for dev in (True, False):  # the development pairs: $FIDOPT_DEV's, or the descriptor's without it
            found = seen("test", "Pairs", ["t1", "d1"], dev)
            assert found == {"t1/fixed.nii.gz": images, "d1/fixed.nii.gz": images | truth}
        found = seen("dev", "Pairs", ["d2", "t1"])
        assert found == {"d2/fixed.nii.gz": images | truth, "t1/fixed.nii.gz": images}
        found = seen("test", "Organs", ["t1/fixed", "d1/moving"])  # the output is in the dataset's label ids: its names go with it
        assert found["t1/fixed.nii.gz"] == {"-i": ["fixed.nii.gz", "out.nii.gz"], "labels": "1=liver"}
        assert set(found["d1/moving.nii.gz"]) == {"-i", "--gt", "--mask", "labels"}
        found = seen("test", "Synth", ["t1", "d1"])  # the target is the pair's other image, outside truth/: kept out by its role
        assert found["t1/moving.nii.gz"] == {"-i": ["moving.nii.gz", "out.nii.gz"]}
        assert found["d1/moving.nii.gz"] == {"-i": ["moving.nii.gz", "out.nii.gz"], "--gt": ["fixed.nii.gz"], "--mask": ["moving_mask.nii.gz"]}
        assert (top / "results/box/m/Organs.scout/t1__fixed/counts.json").exists()
        shutil.rmtree(top / "results/box/m/Organs.scout")
        stop[0] = 1  # one run for both, failed on the second: the first keeps its report and counts, the second has none
        try:
            seen("test", "Organs", ["t1/fixed", "t1/moving"])
            raise AssertionError("a failed inspection went on")
        except SystemExit:
            pass
        assert (top / "results/box/m/Organs.scout/t1__fixed/counts.json").exists()
        assert not (top / "results/box/m/Organs.scout/t1__moving").exists()
        stop[0] = None
        with mock.patch.object(scout, "app_of", lambda method: None):  # no app: Scout is told the roles itself
            found = seen("test", "Pairs", ["t1", "d1"])
        roles = {"fixed", "moving", "field"}
        assert found == {"t1/fixed.nii.gz": roles, "d1/fixed.nii.gz": roles | {"fixed_mask", "fixed_labels", "moving_labels", "fixed_landmarks", "moving_landmarks"}}
        scout.ready("m")  # its runner inspects
        able[0] = False
        for refused, said in ((lambda: scout.config("mock", False, "standard", None), "konfai-scout"), (lambda: scout.ready("m"), "konfai-apps inspect")):
            try:
                refused()
                raise AssertionError("--scout ran where nothing can inspect")
            except SystemExit as stopped:
                assert said in str(stopped)
        with mock.patch.object(scout, "app_of", lambda method: None):
            scout.ready("m")  # without an app it goes to Scout's own command line: konfai-apps is not asked
    assert scout.app_of("a_method_that_is_not_one") is None


def test_what_a_reader_needs_is_kept_beside_a_report_and_a_retouch_goes_back_in_its_place(tmp_path):
    """For each error Scout stands behind, scout_readers.py, run where Scout is (the apps' Python), keeps its place
    drawn three ways and the region around it, as the site's workbench reads it (web/bench.js): a header, the image,
    the reference's labels, the result's. A retouch of that region, in a pull request on the corpus as the workbench
    opens it, is put back in the reference by corrections.apply, voxel for voxel."""
    import gzip

    import pytest
    import SimpleITK as sitk

    from fidopt import corrections, scout, site

    python = scout._tool("FIDOPT_APP_PYTHON", "python")
    if not scout._runs((python, "-c", "import konfai_scout.views")):
        pytest.skip("no KonfAI Scout where the apps run (methods/konfai_app/venv, or FIDOPT_APP_PYTHON)")
    top = tmp_path
    truth = np.zeros((30, 40, 50), np.uint16)
    truth[10:20, 10:30, 10:40] = 1024  # an id past a byte, as a brain atlas has: it must come back whole
    paths = {}
    for role, array in (("image", np.random.default_rng(0).normal(0, 50, truth.shape).astype(np.float32)), ("truth", truth),
                        ("prediction", np.roll(truth, 2, axis=2))):
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((1.0, 1.5, 2.0))
        image.SetOrigin((-10.0, 5.0, 100.0))
        sitk.WriteImage(image, str(top / f"{role}.nii.gz"))
        paths[role] = str(top / f"{role}.nii.gz")
    (top / "case.json").write_text(json.dumps({"task": "segmentation", "name": "c1", "inputs": paths, "labels": {"1024": "liver"}}))
    report = {"case": {"task": "segmentation", "inputs": {role: {"path": path} for role, path in paths.items()}},
              "observations": [{"id": "o001", "kind": "suspected_error", "confidence": 0.7, "plane": "axial",
                                "box_mm": {"min": [0.0, 20.0, 120.0], "max": [30.0, 50.0, 140.0]}},
                               {"id": "o002", "kind": "suspected_error", "confidence": 0.2, "box_mm": {"min": [0, 20, 120], "max": [30, 50, 140]}}]}
    kept = top / "results" / "box" / "m" / "Set.scout" / "c1"
    kept.mkdir(parents=True)
    (kept / "report.json").write_text(json.dumps(report))
    drawn = subprocess.run([python, str(scout.READERS), str(top / "case.json"), str(kept)], capture_output=True, text=True, check=True)
    assert drawn.stdout.split()[-1] == "1"  # the doubt at 0.2 is not asked of a reader
    assert sorted(p.name for p in (kept / "judge").iterdir()) == ["o001-contours.png", "o001-image.png", "o001-prediction.png", "o001-whole.png", "o001.region"]
    region = gzip.decompress((kept / "judge" / "o001.region").read_bytes())
    size = int.from_bytes(region[:4], "little")
    head, n = json.loads(region[4:4 + size]), None
    n = int(np.prod(head["shape"]))
    assert head["labels"] == {"1024": "liver"} and head["result"] and [layer["name"] for layer in head["layers"]] == ["image"]
    assert len(region) == 4 + size + 2 * n + 2 * n + 2 * n  # the image, then the reference's labels and the result's, 16 bits each
    place = tuple(slice(start, start + side) for start, side in zip(head["start"], head["shape"]))
    drawn = np.frombuffer(region, "<u2", n, 4 + size + 2 * n).reshape(head["shape"])
    assert (drawn == truth[place]).all()
    retouched = drawn.copy()
    retouched[0, 0, :5] = 1024
    changed = int((retouched != drawn).sum())
    sent = json.dumps({"shape": head["shape"], "start": head["start"], "key": site.keyed(kept), "remark": "o001"}).encode()
    folder = "corrections/Set/c1/20261125T120000-reader"  # pull request 7, on a hub of folders
    (top / "hub" / folder).mkdir(parents=True)
    base, at = "a" * 40, "b" * 40  # the published results it was drawn on, the pull request's head
    (top / "hub" / folder / "correction.json").write_text(json.dumps({"dataset": "Set", "case": "c1", "kind": "retouch", "base": base,
                                                                      "files": ["retouch.json", "retouch.bin"]}))
    (top / "hub" / folder / "retouch.json").write_bytes(sent)
    (top / "hub" / folder / "retouch.bin").write_bytes(retouched.tobytes())
    diff = "".join(f"diff --git a/{folder}/{name} b/{folder}/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{folder}/{name}\n@@ -0,0 +1 @@\n+...\n"
                   for name in ("correction.json", "retouch.bin", "retouch.json"))
    shown = (kept / "judge" / "o001.region").read_bytes()
    with mock.patch.dict(os.environ, {"FIDOPT_RESULTS": str(top / "results")}), mock.patch.object(corrections, "_diff", lambda repository, pr: diff if pr == 7 else ""), \
            mock.patch.object(corrections, "_head", lambda pr: at if pr == 7 else 1 / 0), \
            mock.patch.object(corrections, "_download", lambda commit, path: top / "hub" / path if commit == at else 1 / 0), \
            mock.patch.object(corrections, "_region_at", lambda commit, key, remark: shown if (commit, remark) == (base, "o001") else None):
        written = sitk.ReadImage(str(corrections.apply(7, top / "new.nii.gz")))
    assert changed and int((sitk.GetArrayFromImage(written) != truth).sum()) == changed
    assert written.GetSpacing() == (1.0, 1.5, 2.0) and written.GetOrigin() == (-10.0, 5.0, 100.0)

    # the workbench's assistant: a reader's clicks on that region become a step of the prompted contract
    import types
    asked = []

    class Session:
        def __init__(self, *given):
            pass

        def step(self, message, timeout):
            asked.append(message)
            sitk.WriteImage(sitk.Cast(sitk.ReadImage(message["image"]) * 0 + 1, sitk.sitkUInt8), message["out"])
            return None, 0.0

    prompted = types.ModuleType("fidopt.prompted")
    prompted.Session = Session
    with mock.patch.dict(sys.modules, {"fidopt.prompted": prompted}):
        from fidopt.assist import Assistant
        clicks = [{"at": [1, 2, 3], "positive": True}, {"at": [4, 5, 6], "positive": False}]
        mask = Assistant("m").step(kept / "judge" / "o001.region", {"clicks": clicks}, (retouched > 0).astype(np.uint8).tobytes())
    target = asked[0]["targets"][0]  # (z, y, x) on the workbench, (i, j, k) in the contract; the first click is its point
    assert target["point"] == [3, 2, 1] and target["clicks"] == [{"at": [6, 5, 4], "positive": False}]
    assert asked[0]["protocol"] == "click" and asked[0]["previous"] and len(mask) == n and set(mask) == {1}
    assert sitk.ReadImage(asked[0]["image"]).GetSize() == tuple(head["shape"][::-1])


def test_the_region_kept_for_the_workbench_holds_its_remark():
    """A remark's window, widened by its margin, is cut to the workbench's side around the remark itself: at an edge
    of the image, where the margin is cut short on one side, the remark stays whole."""
    from fidopt.scout_readers import _kept
    assert _kept(slice(10, 120), slice(35, 95), 176) == (10, 120)  # narrow enough: kept whole
    assert _kept(slice(0, 201), slice(0, 176), 176) == (0, 176) and _kept(slice(199, 400), slice(224, 400), 176) == (224, 400)
    assert _kept(slice(100, 400), slice(125, 375), 176) == (162, 338)  # a remark wider than the side: its middle


def test_a_case_scout_has_not_inspected_is_run_again(tmp_path):
    """A scored output is not kept: under --scout, a case without a report (Scout added since, or interrupted) runs again;
    a failed case, which has no output, does not."""
    import types
    from fidopt import tasks
    ran = []
    fake = types.SimpleNamespace(output="DVF.nii.gz", produce=lambda method, case, *rest: ran.append(case.name) or ({"error": "x"}, None))
    with mock.patch.dict(os.environ, FIDOPT_RESULTS=str(tmp_path), FIDOPT_WORK=str(tmp_path)), \
            mock.patch.object(run, "refusal", lambda *a: None), mock.patch.object(run, "descriptor", lambda d: {}), \
            mock.patch.object(tasks, "of", lambda info: fake), mock.patch.object(run, "built", lambda case: "b"), \
            mock.patch.object(run, "present", lambda d, names: [Case("X", name, tmp_path / "X" / name) for name in names]):
        os.environ.pop("FIDOPT_RESULT_IMAGES", None)
        rows = tmp_path / "box" / "m" / "X.json"
        rows.parent.mkdir(parents=True)
        (rows.parent / "X.scout" / "seen").mkdir(parents=True)
        (rows.parent / "X.scout" / "seen" / "counts.json").write_text("{}")
        (rows.parent / "X.scout" / "unseen").mkdir()
        (rows.parent / "X.scout" / "unseen" / "report.md").write_text("of an output that is replaced")
        for scout in (None, "a config"):
            rows.write_text(json.dumps([{"case": "seen", "built": "b"}, {"case": "unseen", "built": "b"}, {"case": "failed", "error": "x", "built": "b"}]))
            run.run("m", "X", ["seen", "unseen", "failed"], "cpu", "box", 1.0, scout=scout)
        assert ran == ["unseen"]
        assert not (rows.parent / "X.scout" / "unseen").exists()  # an output that runs again leaves no report of the one before


def test_a_run_interrupted_resumes_only_what_this_method_computed(tmp_path):
    """A case an interrupted run computed is taken up again only for the build and the method it was computed for."""
    import types
    from fidopt import tasks
    ran = []
    fake = types.SimpleNamespace(output="DVF.nii.gz", produce=lambda method, case, *rest: ran.append(case.name) or ({"error": "x"}, None))
    with mock.patch.dict(os.environ, FIDOPT_RESULTS=str(tmp_path), FIDOPT_WORK=str(tmp_path)), \
            mock.patch.object(run, "refusal", lambda *a: None), mock.patch.object(run, "descriptor", lambda d: {}), \
            mock.patch.object(tasks, "of", lambda info: fake), mock.patch.object(run, "built", lambda case: "b"), \
            mock.patch.object(run, "present", lambda d, names: [Case("X", name, tmp_path / "X" / name) for name in names]):
        kept = tmp_path / "fidopt-runs" / run.work_folder("box", "m", "X", {})
        for name, defined in (("same", {}), ("other", {"version": "1"})):  # "other": of the method as it was before
            (kept / name).mkdir(parents=True)
            (kept / name / "cost.json").write_text(json.dumps({"seconds": 1, "_built": "b", "_defined": defined}))
        run.run("m", "X", ["same", "other"], "cpu", "box", 1.0)
    assert ran == ["other"]


def test_a_new_truth_runs_the_cases_it_changed_and_carries_the_others(tmp_path):
    """A new version of a truth rebuilds the cases it corrects: those run again and are scored against it; a row of a
    case left as it was holds for it too, and says so."""
    import types
    from fidopt import tasks
    ran = []
    fake = types.SimpleNamespace(output="DVF.nii.gz", produce=lambda method, case, *rest: ran.append(case.name) or ({"error": "x"}, None))
    info = {"truth": {"versions": [{"id": "A"}, {"id": "B"}]}}
    folder = str(tmp_path)
    with mock.patch.dict(os.environ, FIDOPT_RESULTS=folder, FIDOPT_WORK=folder), \
            mock.patch.object(run, "refusal", lambda *a: None), mock.patch.object(run, "descriptor", lambda d: info), \
            mock.patch.object(tasks, "of", lambda info: fake), mock.patch.object(run, "built", lambda case: f"{case.name}-now"), \
            mock.patch.object(run, "present", lambda d, names: [Case("X", name, tmp_path / "X" / name) for name in names]):
        os.environ.pop("FIDOPT_RESULT_IMAGES", None)
        rows = tmp_path / "box" / "m" / "X.json"
        rows.parent.mkdir(parents=True)
        rows.write_text(json.dumps([{"case": "kept", "built": "kept-now", "truth": "A"}, {"case": "corrected", "built": "corrected-before", "truth": "A"}]))
        run.run("m", "X", ["kept", "corrected"], "cpu", "box", 1.0)
        assert ran == ["corrected"]
        assert {r["case"]: r["truth"] for r in json.loads(rows.read_text())} == {"kept": "B", "corrected": "B"}


def test_a_run_is_contained_only_for_an_app_from_a_folder():
    with mock.patch.dict(os.environ, FIDOPT_CONTAINER="img"):
        os.environ.pop("FIDOPT_APPS", None)
        assert run.container() is None
    with mock.patch.dict(os.environ, FIDOPT_CONTAINER="img", FIDOPT_APPS="/apps"):
        assert run.container() == "img"


def test_an_app_runs_as_it_is_unless_it_runs_only_through_its_presets(monkeypatch, tmp_path):
    """The benchmark's methods are its apps and each of their presets; a preset says its own facts over its app's, and
    an app that runs only through its presets is no method by itself."""
    import pytest
    pair = {"anatomy": "retina", "modalities": ["photo", "photo"]}
    hub(monkeypatch, tmp_path, {"Pairs": pair, "Lungs": {**pair, "anatomy": "lung"}},
        {"me/Apps:Tool": {"presets": {"paper": {"set": ["grid=2"], "description": "The paper's grid.", "anatomy": ["lung"]}}},
         "me/Apps:Prompted": {"presets_only": True, "presets": {"eye": {"set": ["structure=eye"]}}}})
    assert run.methods() == ["me/Apps:Prompted#eye", "me/Apps:Tool", "me/Apps:Tool#paper"]
    assert run.applies("me/Apps:Tool", "Pairs") and not run.applies("me/Apps:Tool#paper", "Pairs") and run.applies("me/Apps:Tool#paper", "Lungs")
    assert run.applies("me/Apps:Prompted#eye", "Pairs") and not run.applies("me/Apps:Prompted", "Pairs")
    assert run.method_info("me/Apps:Tool#paper")["summary"] == "The paper's grid."
    with pytest.raises(SystemExit, match="no preset other"):
        run.method_info("me/Apps:Tool#other")
    assert run.described("me/Apps:Tool#paper") and not run.described("me/Apps:Tool#other")  # a line of a preset its app lost
    # a method's name is its app's, as konfai-apps reads one; in a path its /, : and # are written --
    assert run.split("me/Apps@abc123:Tool#paper") == ("me/Apps:Tool", "abc123", "paper") and run.split("identity") == ("identity", "", "")
    assert corpus.slug("me/Apps:Tool#paper") == "me--Apps--Tool--paper" and corpus.unslug("me--Apps--Tool--paper") == "me/Apps:Tool#paper"
    assert corpus.unslug(corpus.slug("me/Apps:Tool")) == "me/Apps:Tool" and corpus.unslug("identity") == "identity"
    with pytest.raises(SystemExit, match="holds no --"):  # it would read back as another method's
        corpus.slug("me/Apps@fix--x:Tool")


def test_a_method_runs_as_its_app_through_the_runner_of_its_task(monkeypatch, tmp_path):
    """A method is a KonfAI app, run through its task's runner, which is told the app by the method's name, the settings
    its app.json gives every run of the benchmark and the test-time copies it states."""
    hub(monkeypatch, tmp_path, methods={
        "me/Apps:Plain": {"licence": "MIT"}, "me/Apps:Bare": {}, "me/Apps:Flipped": {"task": "segmentation", "tta": 3},
        "me/Apps:Mine": {"task": "segmentation", "licence": "MIT", "set": ["fast=true"],
                         "presets": {"l2r": {"set": ["code=l2r"]}, "theirs": {"set": ["weights=theirs"], "license": "GPL-3.0", "tier": 2}}}})
    runner = lambda name: str(run.RUNNER / name / "run.sh")
    assert run.command("me/Apps:Plain") == ([runner("konfai_app")], {"FIDOPT_APP": "me/Apps:Plain", "FIDOPT_APP_SET": ""})
    assert run.command("me/Apps:Flipped")[1]["FIDOPT_APP_TTA"] == "3"  # the authors' flips, which konfai-apps runs only when told
    # a preset is the app's own: konfai-apps applies its settings, the runner is given the benchmark's alone
    assert run.command("me/Apps:Mine#l2r") == ([runner("konfai_segmentation")], {"FIDOPT_APP": "me/Apps:Mine#l2r", "FIDOPT_APP_SET": "fast=true"})
    assert corpus.restricted_licence(run.method_info("me/Apps:Bare")) == "no licence declared"
    assert corpus.restricted_licence(run.method_info("me/Apps:Plain")) is None
    # a preset says what differs for it in the preset itself, its licence included; the settings it runs by are not facts
    assert corpus.restricted_licence(run.method_info("me/Apps:Mine#l2r")) is None and run.method_info("me/Apps:Mine#l2r")["set"] == ["fast=true"]
    assert corpus.restricted_licence(run.method_info("me/Apps:Mine#theirs")) == "GPL-3.0" and run.method_info("me/Apps:Mine#theirs")["tier"] == 2
    for script in run.RUNNER.glob("*/*.sh"):  # an apostrophe in an inline program once closed its quote
        assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0, script
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path))
    assert run.provenance("me/Apps:Plain") == {}  # an app from a folder: its digest says what ran, not a revision of the hub


def test_weights_learnt_from_data_that_is_not_open_are_shown_apart_and_never_scored_on_that_data(monkeypatch, tmp_path):
    from fidopt.corpus import restricted_licence
    assert restricted_licence({"licence": "MIT"}) is None and restricted_licence({"licence": "GPL-3.0"}) == "GPL-3.0"
    assert restricted_licence({"licence": "MIT AND Apache-2.0"}) is None and restricted_licence({"licence": "MIT AND GPL-3.0"}) == "MIT AND GPL-3.0"
    assert restricted_licence({"licence": "Apache-2.0", "training_licence": "CC-BY-4.0 AND CC0-1.0"}) is None
    assert restricted_licence({"licence": "Apache-2.0", "training_licence": "CC-BY-NC-4.0"}) == "trained on CC-BY-NC-4.0 data"
    hub(monkeypatch, tmp_path, {"Syn": {"task": "synthesis", "anatomy": "pelvis", "modalities": ["mr", "ct"]},
                                "Reg": {"anatomy": "abdomen", "modalities": ["ct", "ct"]}},
        {"apps": {"task": "synthesis", "presets_only": True, "presets": {"seen": {"trained_on": ["Syn"]}, "unseen": {}}},
         "learnt": {"trained_on": ["Reg"]}})
    assert not run.applies("apps#seen", "Syn")  # its weights learnt from the dataset's pairs
    assert run.applies("apps#unseen", "Syn") and not run.applies("learnt", "Reg")

def test_a_method_under_a_licence_that_is_not_open_is_ranked_and_marked(monkeypatch, tmp_path):
    """A method whose licence is not among the open ones is ranked with the others, its licence marked on its line."""
    from fidopt import run
    rows = {"a": {"case": "a", "dice": 0.9}, "b": {"case": "b", "dice": 0.8}}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {("open", "m"): rows, ("closed", "m"): rows,
                                                                    ("other", "m"): {"a": {"case": "a", "dice": 0.5}, "b": {"case": "b", "dice": 0.4}}, ("tuned", "m"): rows})
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"], "task": "registration"})
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    monkeypatch.setattr(run, "method_info", lambda method: {"licence": "MIT" if method in ("open", "other") else "CC-BY-NC-4.0",
                                                            **({"tier": 2} if method == "tuned" else {})})
    monkeypatch.setattr(run, "refusal", lambda method, dataset: None)
    methods_in(monkeypatch, tmp_path)
    for name in ("open", "closed", "other", "tuned"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "app.json").write_text("{}")
    board = tables.board("x")
    assert sorted(k[0] for k, _ in board[:2]) == ["closed", "open"] and board[2][0][0] == "other"
    closed = dict(board)[("closed", "m")]
    assert closed["licence"] == "CC-BY-NC-4.0" and closed["rank"] == 1.5 and "licence" not in dict(board)[("open", "m")]
    tuned = dict(board)[("tuned", "m")]  # a line of the challenge's settings, never ranked, says its licence too
    assert tuned["licence"] == "CC-BY-NC-4.0" and tuned["tier"] == 2 and "rank" not in tuned


def test_a_failed_case_counts_as_no_registration(monkeypatch):
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"]})
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {"a": {"dice": 0.2}, "b": {"dice": 0.4}})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    out = tables.line("x", "m", {"a": {"case": "a", "dice": 0.9, "seconds": 10}, "b": {"case": "b", "error": "out of memory"}})
    assert out["failed"] == 1 and abs(out["dice"] - (0.9 + 0.4) / 2) < 1e-12 and out["seconds"] == 10


def test_a_run_another_process_interrupts_is_run_again_once_the_gpu_is_free(monkeypatch, tmp_path):
    work, waits, codes = tmp_path / "w", [], [run.SHARED, 0]
    work.mkdir()

    def measure(arguments, environment, log, timeout, box=None, gpu="cpu"):
        assert not (work / "left").exists()  # what the stopped run wrote is gone
        (work / "left").write_text("x")
        return codes.pop(0), {"seconds": 1.0}

    monkeypatch.setattr(run, "command", lambda method: (["true"], {}))
    monkeypatch.setattr(run, "container", lambda: None)
    monkeypatch.setattr(run, "exclusive", waits.append)
    monkeypatch.setattr(run, "measure", measure)
    code, cost, _ = run._launch("m", [], work, "0", 10)
    assert code == 0 and waits == ["0", "0"] and cost == {"seconds": 1.0}


def test_a_gpu_another_process_keeps_stops_the_command(monkeypatch):
    monkeypatch.setattr(run, "_gpu_apps", lambda gpu="": {4242: 900.0})
    monkeypatch.setattr(run, "WAIT", 0)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="4242"):
        run.exclusive("0")
    run.exclusive("cpu")  # a run on the CPU waits for no GPU


def test_a_child_a_run_started_is_its_own_on_the_gpu_another_process_is_not():
    child = subprocess.Popen(["sleep", "5"])
    try:
        assert run.foreign({child.pid: 100.0, 1: 50.0}, [os.getpid()]) == [1]
    finally:
        child.kill()


def test_a_method_writing_part_of_the_structures_is_scored_on_those_its_coverage_shown(monkeypatch, tmp_path):
    """A sub-task that writes the glands of a head and neck set is not scored 0 on the 24 structures it never writes;
    a structure it writes but missed on a case still counts 0."""
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"], "task": "segmentation", "truth": {"labels": {"1": "spleen", "2": "liver", "3": "stomach"}}})
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    methods_in(monkeypatch, tmp_path)
    for name, structures in (("part", ["spleen", "liver"]), ("all", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "app.json").write_text(json.dumps(manifest({"structures": structures} if structures else {})))
    rows = {"a": {"case": "a", "per_structure": {"spleen": [0.9, 2.0, 0.8], "liver": [0.7, 4.0, 0.6], "stomach": [0.0, None, 0.0]}},
            "b": {"case": "b", "per_structure": {"spleen": [0.0, None, 0.0], "liver": [0.8, 3.0, 0.7], "stomach": [0.0, None, 0.0]}}}
    for r in rows.values():
        r["dice"] = float(np.mean([v[0] for v in r["per_structure"].values()]))
    part, whole = tables.line("x", "part", rows), tables.line("x", "all", rows)
    assert part["coverage"] == [2, 3] and abs(part["dice"] - (0.8 + 0.4) / 2) < 1e-9  # spleen missed on b: 0, stomach left out
    assert "coverage" not in whole and abs(whole["dice"] - (1.6 / 3 + 0.8 / 3) / 2) < 1e-9

def test_the_ranking_is_the_mean_rank_over_the_shared_metrics():
    lines = {("a", "m"): {"cases": 2, "of": 2, "dice": 0.8, "sdlogj": 0.3}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.7, "sdlogj": 0.1},
             ("c", "m"): {"cases": 1, "of": 2, "dice": 0.99, "sdlogj": 0.0}}
    order = tables.ranked(lines)
    assert [k[0] for k, _ in order] == ["a", "b", "c"] and order[0][1]["rank"] == order[1][1]["rank"] == 1.5
    assert "rank" not in order[2][1]  # an incomplete line is shown, not ranked
    again = {("a", "old"): {"cases": 2, "of": 2, "dice": 0.5, "date": "2026-01-01"}, ("a", "new"): {"cases": 2, "of": 2, "dice": 0.6, "date": "2026-02-01"},
             ("identity", "none"): {"cases": 2, "of": 2, "dice": 0.4}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.55}}
    order = dict(tables.ranked(again))
    assert order[("a", "new")]["rank"] == 1 and order[("b", "m")]["rank"] == 2  # one ranked line a method: the latest
    assert "rank" not in order[("a", "old")] and "rank" not in order[("identity", "none")]  # the reference is not ranked
    nothing = dict(tables.ranked({("a", "m"): {"cases": 2, "of": 2, "failed": 2, "dice": 0.4}, ("b", "m"): {"cases": 2, "of": 2, "failed": 1, "dice": 0.3}}))
    assert "rank" not in nothing[("a", "m")] and nothing[("b", "m")]["rank"] == 1  # a line that failed everywhere is not ranked
    stale = dict(tables.ranked({("a", "m"): {"cases": 2, "of": 2, "sdlogj": 0.01}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.3, "sdlogj": 0.2}}))
    assert "rank" not in stale[("a", "m")] and stale[("b", "m")]["rank"] == 1  # a line without the main measure is not ranked


def test_a_synthesis_board_without_its_floor_ranks_nothing(monkeypatch):
    """The source as given is a synthesis's floor: without its line, a method far below it would pass for the best."""
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"task": "synthesis", "cases": ["a", "b"]})
    monkeypatch.setattr(tables, "line", lambda dataset, method, rows, cases=None, protocol=None: {"cases": 2, "of": 2, "mae": rows})
    lines = {("m", "x"): 900.0, ("n", "x"): 950.0}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else dict(lines))
    monkeypatch.setattr(run, "refusal", lambda method, dataset: None)
    assert [k[0] for k, v in tables.board("S") if "rank" not in v] == ["m", "n"]
    monkeypatch.setattr(tables, "line", lambda dataset, method, rows, cases=None, protocol=None: {"cases": 1 if method == "identity" else 2, "of": 2, "mae": rows})
    lines[("identity", "none")] = 300.0
    assert not any("rank" in v for _, v in tables.board("S"))  # a floor on one case of two is none
    monkeypatch.setattr(tables, "line", lambda dataset, method, rows, cases=None, protocol=None: {"cases": 2, "of": 2, "mae": rows})
    assert {k[0]: v.get("rank") for k, v in tables.board("S")} == {"identity": 1, "m": 2, "n": 3}
    from fidopt import tune  # the development board, the same way
    monkeypatch.setattr(tune, "pairs_of", lambda dataset: ["a", "b"])
    assert {k[0]: v.get("rank") for k, v in tables.development_board("S")} == {"identity": 1, "m": 2, "n": 3}
    del lines[("identity", "none")]
    assert not any("rank" in v for _, v in tables.development_board("S"))


def test_a_board_ranks_on_what_the_methods_did(monkeypatch, tmp_path):
    """Equal values share their rank, a missing one ranks last; a method's ranked line is the one that failed least; a
    zero field under a method's name and a segmentation line writing fewer structures than another are shown, not ranked."""
    def board(lines):
        return dict(tables.ranked({k: {"cases": 2, "of": 2, **v} for k, v in lines.items()}))
    tie = board({("a", "m"): {"dice": 0.8, "sdlogj": 0.0}, ("b", "m"): {"dice": 0.9, "sdlogj": 0.0}})
    assert tie[("b", "m")]["rank"] == 1.25 and tie[("a", "m")]["rank"] == 1.75  # the same SDlogJ: 1.5 each
    missing = board({("a", "m"): {"dice": 0.5, "hd95": float("nan")}, ("b", "m"): {"dice": 0.4, "hd95": 3.0}, ("c", "m"): {"dice": 0.3, "hd95": 5.0}})
    assert [missing[(m, "m")]["rank"] for m in "abc"] == [2.0, 1.5, 2.5]
    pick = board({("a", "good"): {"failed": 0, "dice": 0.8, "date": "2026-01-01"}, ("a", "rerun"): {"failed": 1, "dice": 0.5, "date": "2026-02-01"}})
    assert pick[("a", "good")]["rank"] == 1 and "rank" not in pick[("a", "rerun")]  # a later rerun that failed does not replace it
    zero = {"x": 0.3, "y": 0.4}
    copy = board({("identity", "none"): {"dice": 0.35, "_cases": {"dice": zero}}, ("copy", "m"): {"dice": 0.35, "_cases": {"dice": dict(zero)}},
                  ("b", "m"): {"dice": 0.5, "_cases": {"dice": {"x": 0.5, "y": 0.5}}}})
    assert "rank" not in copy[("copy", "m")] and copy[("b", "m")]["rank"] == 1
    stale = board({("identity", "a-old"): {}, ("identity", "none"): {"dice": 0.35, "_cases": {"dice": zero}},
                   ("copy", "m"): {"dice": 0.35, "_cases": {"dice": dict(zero)}}, ("b", "m"): {"dice": 0.5, "_cases": {"dice": {"x": 0.5, "y": 0.5}}}})
    assert "rank" not in stale[("copy", "m")]  # an identity line whose rows are all stale does not hide the copy
    part = board({("a", "m"): {"dice": 0.9, "coverage": [2, 3]}, ("b", "m"): {"dice": 0.7}})
    assert "rank" not in part[("a", "m")] and part[("b", "m")]["rank"] == 1
    # a structure a method leaves out has no distance: a segmentation's HD95 is shown, never ranked
    hub(monkeypatch, tmp_path, {"Seg": {"task": "segmentation"}, "Reg": {}})
    assert "hd95" in corpus.descriptor("Seg")["unranked"] and "hd95" not in corpus.descriptor("Reg").get("unranked", [])


def test_a_failed_registration_never_helps_its_line(monkeypatch):
    """A failed case is the unregistered pair, its SDlogJ the line's worst (the zero field's 0 would reward the
    failure); without an unregistered row to stand in, the line is incomplete."""
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b", "c"]})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    rows = {"a": {"case": "a", "dice": 0.9, "sdlogj": 0.2}, "b": {"case": "b", "dice": 0.8, "sdlogj": 0.4}, "c": {"case": "c", "error": "out of memory"}}
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {c: {"case": c, "dice": 0.5, "sdlogj": 0.0} for c in "abc"})
    out = tables.line("x", "m", rows)
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {c: {"case": c, "dice": 0.5, "sdlogj": 0.0} for c in "ab"})
    alone = tables.line("x", "m", rows)
    assert out["cases"] == 3 and abs(out["dice"] - 2.2 / 3) < 1e-12 and abs(out["sdlogj"] - 1.0 / 3) < 1e-12
    assert alone["cases"] == 2 and alone["of"] == 3


def test_a_row_of_another_build_is_left_off_the_board(monkeypatch, tmp_path):
    monkeypatch.setattr(tables, "builds", lambda dataset, names: {"a": "new", "b": None})
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"]})  # b: no build recorded, nothing to tell
    monkeypatch.setattr(tables.published, "rows", lambda dataset, protocol=None: {("m", "box"): {"a": {"case": "a", "built": "old", "dice": 0.9}, "b": {"case": "b", "dice": 0.5}},
                                                                   ("n", "box"): {"a": {"case": "a", "built": "new", "dice": 0.7}},
                                                                   ("o", "box"): {"a": {"case": "a", "built": "old", "dice": 0.6}},
                                                                   ("p", "box"): {"z": {"case": "z", "dice": 0.6}}})
    monkeypatch.setattr(tables, "results", lambda: tmp_path)
    loaded = tables.load("x", ["a", "b"])
    assert set(loaded[("m", "box")]) == {"b"} and set(loaded[("n", "box")]) == {"a"}
    assert loaded[("o", "box")] == {} and ("p", "box") not in loaded  # every row stale: shown incomplete; none here: no line


def test_a_registration_is_scored_on_the_declared_labels_its_maps_hold(tmp_path):
    """A label the maps hold but truth.labels does not declare is not scored; one declared but in no map is not either."""
    case = Case("D", "c", tmp_path)
    (case.folder / "truth").mkdir()
    labels = sitk.Image((6, 6, 6), sitk.sitkUInt8)
    labels[1:3, 1:3, 1:3], labels[3:5, 3:5, 3:5] = 1, 2
    for side in ("fixed", "moving"):
        sitk.WriteImage(labels, f"{tmp_path}/truth/{side}_labels.nii.gz")
    with mock.patch.object(evaluation, "descriptor", lambda dataset: {"truth": {"labels": {"1": "liver", "3": "spleen"}}}):
        assert evaluation.labels("D", [case]) == [1]
    with mock.patch.object(evaluation, "descriptor", lambda dataset: {}):
        assert evaluation.labels("E", [case]) == [1, 2]  # nothing declared: what the maps hold


def test_an_emptied_label_is_an_infinite_distance_the_organisers_way():
    info = {"official": {"sdlogj_in_mask": False, "labels": [1, 2]}}
    row = {"spacing": [2.0, 2.0, 2.0], "labels": [1, 2], "per_label": {"1": [0.8, 4.0], "2": [0.0, None]}}
    out = tables.official_case(info, row)
    assert out["DSC"] == 0.4 and out["HD95"] == np.inf


def test_a_track_ranks_by_the_mean_place_as_the_site_does(monkeypatch):
    boards = {"d1": [(("A", "x"), {"rank": 1.0}), (("B", "x"), {"rank": 2.0}), (("C", "x"), {"rank": 3.0})],
              "d2": [(("A", "x"), {"rank": 7 / 3}), (("B", "x"), {"rank": 5 / 3}), (("C", "x"), {"rank": 2.0})]}
    monkeypatch.setattr(tables, "board", lambda dataset, protocol=None: [] if protocol else boards[dataset])
    monkeypatch.setattr(tables, "entered", lambda name, research=False: ["d1", "d2"])
    order = tables.track("t")
    assert [(m, v["rank"]) for m, v in order] == [("B", 1.5), ("A", 2.0), ("C", 2.5)]


def test_lint_finds_what_a_dataset_a_method_or_a_note_lacks(monkeypatch, tmp_path):
    """fidopt lint: a whole dataset passes; a descriptor without its fields or its LICENSE.md, a derived one away from its
    source's licence, a track defined two ways, subjects shared one way (with a dataset on the hub), a method without a device, a note on no dataset
    fail. --fix writes the LICENSE.md its descriptor gives, and a licence changed makes it stale."""
    from fidopt import lint, published
    good = {"title": "t", "anatomy": "lung", "setting": "same patient", "modalities": ["ct", "ct"], "aligned": True, "origin": [],
            "truth": {"labels": {"1": "lung"}}, "cases": ["c1", "c2"], "spdx": "CC-BY-4.0", "use": "open",
            "tracks": {"lung": {"title": "Lung CT"}}, "credit": "A. Author et al., A lung set, Sci Data 2020"}
    hub(monkeypatch, tmp_path, {
        "Good": good, "Bare": {"cases": ["c1"], "spdx": "CC-BY-4.0", "use": "open"},
        "Elsewhere": {"task": "segmentation", "from": {"dataset": "Good", "images": ["fixed"]}, "use": "non-commercial",
                      "title": "e", "anatomy": "lung", "modalities": ["ct"], "truth": {}, "origin": []},
        "Twice": {**good, "tracks": {"lung": {"title": "Lung CT, another title"}}},
        "OneWay": {**good, "tracks": {}, "shared_subjects": {"datasets": ["Good", "Unpublished"], "cases": {"x": "Good/c9", "y": "Unpublished/u1"}}}},
        {"whole": {"title": "w", "device": "cpu"}, "deviceless": {"title": "d", "device": "tpu"}, "unsaid": {"title": "u", "device": None}})
    usage = '"""\n    python prepare.py RAW OUT [CASE ...]\n    python prepare.py --pool OUT\n"""\n'
    for name in ("Good", "Twice", "OneWay"):
        (tmp_path / "datasets" / name / "checksums.json").write_text(json.dumps({"c1/fixed.ome.zarr": "x", "c2/fixed.ome.zarr": "x"}))
        (tmp_path / "datasets" / name / "prepare.py").write_text(usage)
    assert corpus.standard_prepare(tmp_path / "datasets" / "Good" / "prepare.py"), "the usage lines changed: write them here"
    assert any("LICENSE.md" in p for p in lint.dataset("Good"))
    with contextlib.redirect_stdout(io.StringIO()):
        lint.lint(["Good"], fix=True)
    text = (tmp_path / "datasets" / "Good" / "LICENSE.md").read_text()
    assert "[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode)" in text and "any purpose" in text
    assert "Credit: A. Author" in text and "Changes:" in text
    assert lint.dataset("Good") == [] and lint.method("whole") == []
    with mock.patch.object(lint, "descriptor", lambda name: {**descriptor(name), "spdx": "CC-BY-NC-4.0"}):
        assert any("LICENSE.md" in p for p in lint.dataset("Good"))
    with mock.patch.object(lint, "descriptor", lambda name: {k: v for k, v in descriptor(name).items() if k != "credit"}):
        assert any("(credit)" in p for p in lint.dataset("Good"))  # an attribution licence asks to name the creators
    assert any("lacks" in p for p in lint.dataset("Bare")) and any("prepare.py" in p for p in lint.dataset("Bare"))
    assert any("beside its source" in p for p in lint.dataset("Elsewhere"))
    assert any("track lung" in p for p in lint.dataset("Twice"))
    assert len([p for p in lint.dataset("OneWay") if "Good" in p]) == 2  # not named back, and c9 is no test case
    assert not [p for p in lint.dataset("OneWay") if "Unpublished" in p]  # a dataset not on the hub is named, never checked
    for reader, found in (("Good", False), ("Missing", True)):  # another dataset's prepare.py: only one on the hub runs
        (tmp_path / "datasets" / "Twice" / "prepare.py").write_text(usage + f'READER = folder("{reader}") / "prepare.py"\n')
        assert any("Missing, which is no dataset" in p for p in lint.dataset("Twice")) == found
    assert lint.method("deviceless")
    assert "unsaid" not in run.methods()  # an app that does not say what it is run on is not a method
    monkeypatch.setattr(published, "notes", lambda: [{"method": "whole", "dataset": "Nowhere", "note": "n"}])
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert lint.lint([]) == 1 and lint.lint(["Good"]) == 0
    assert "note whole on Nowhere" in out.getvalue() and "deviceless" in out.getvalue()


def test_the_geometry_segmenter_imports():
    """segmentation_models_pytorch imports torchvision, whose operators load only on the torch they were built for."""
    import segmentation_models_pytorch  # noqa: F401


def test_the_evaluation_takes_the_blocks_a_truth_allows_and_names_the_rows(monkeypatch, tmp_path):
    from fidopt import evaluation
    folder = tmp_path
    hub(monkeypatch, tmp_path / "hub", {"Brains": {"anatomy": "brain", "modalities": ["mr", "mr"], "truth": {"labels": {"1": "hippocampus_left"}}}})
    (folder / "truth").mkdir()
    for name in ("fixed_labels.nii.gz", "moving_labels.nii.gz", "fixed_labels_tumour.nii.gz", "moving_labels_tumour.nii.gz"):
        sitk.WriteImage(sitk.Image(4, 4, 4, sitk.sitkUInt8) + 1, str(folder / "truth" / name))
    case = Case("Brains", "x", folder)
    runs = evaluation.blocks("Brains", [case], folder / "Warped")  # evaluation/registration.yml, filled
    (metrics, groups), (small, _) = runs["streamed"], runs["whole"]
    assert set(metrics) == {"DVF", "MOVING_LABELS", "UNWARPED_LABELS", "MOVING_LABELS_tumour", "UNWARPED_LABELS_tumour"}
    regularity = {"JacobianLogStd": {"offset": 3, "margin": 2}, "JacobianFolding": {}}  # Learn2Reg's SDlogJ, the folds
    assert metrics["DVF"] == {"None": regularity, "BODY": regularity}  # the whole field; the body: Otsu's, of the fixed image
    assert groups["FIXED"] == {"BODY": {"Otsu": {}}}
    # a stored map gives the warped one and the "before"; the fixed one keeps the labels both maps hold (Learn2Reg)
    assert set(groups["MOVING_LABELS_tumour"]) == {"MOVING_LABELS_tumour", "UNWARPED_LABELS_tumour"}
    assert groups["MOVING_LABELS_tumour"]["MOVING_LABELS_tumour"]["Save"] == {"dataset": f"{folder / 'Warped'}:mha", "group": "WARPED_LABELS_tumour"}
    assert groups["FIXED_LABELS"]["FIXED_LABELS"] == {"KeepLabels": {"group": "MOVING_LABELS"}}
    assert groups["MOVING_LABELS"]["UNWARPED_LABELS"]["Resample"]["reference"] == "{case}"  # KonfAI's own placeholder, left as it is
    assert set(small) == {"WARPED_LABELS", "WARPED_LABELS_tumour"}  # HD95 on the saved warped maps, apart
    # a dataset without landmarks or masks asks for none: a group no case holds is refused by the evaluator
    assert "MOVED_LANDMARKS" not in small
    report = {"case": {
        "DVF:None:JacobianLogStd": {"x": 0.1}, "DVF:BODY:JacobianFolding": {"x": 0.0},
        "MOVING_LABELS:FIXED_LABELS:Dice": {"x": 0.5}, "MOVING_LABELS:FIXED_LABELS:Dice:1": {"x": 0.5},
        # label 2 erased by the warp: KonfAI scores it the grid's diagonal, and its mean takes it in
        "WARPED_LABELS:FIXED_LABELS:HD95:1": {"x": 2.0}, "WARPED_LABELS:FIXED_LABELS:HD95:2": {"x": 6.93},
        "WARPED_LABELS:FIXED_LABELS:HD95": {"x": 4.465}, "WARPED_LABELS:FIXED_LABELS:MissingLabels": {"x": 1.0},
        "MOVED_LANDMARKS:MOVING_LANDMARKS:TRE#2": {"x": 1.95},
        "MOVING_LABELS:FIXED_LABELS:Dice:2": {"x": 0.0},
        "UNWARPED_LABELS:FIXED_LABELS:Dice": {"x": 0.4},
        "MOVING_LABELS_tumour:FIXED_LABELS_tumour:Dice": {"x": 0.9},
        "MOVING_LABELS_empty:FIXED_LABELS_empty:Dice": {"x": None},  # no label shared: the evaluator's NaN
        "MOVED_LANDMARKS:MOVING_LANDMARKS:TRE": {"x": 1.5}, "MOVED_LANDMARKS:MOVING_LANDMARKS:TRE:Landmarks_0": {"x": 1.0},
        "MOVED_LANDMARKS:MOVING_LANDMARKS:TRE:Landmarks_1": {"x": 2.0}, "FIXED_LANDMARKS:MOVING_LANDMARKS:TRE": {"x": 3.0},
    }}
    row = evaluation.rows(report)["x"]
    assert row["sdlogj"] == 0.1 and row["folds_body"] == 0.0
    assert row["dice"] == 0.5 and row["dice_before"] == 0.4 and row["dice_tumour"] == 0.9
    assert row["hd95"] == 2.0 and row["labels_lost"] == 1 and row["labels"] == [1, 2]  # label 2 erased: no distance, left out
    assert row["per_label"] == {"1": [0.5, 2.0], "2": [0.0, None]}
    assert row["tre"] == 1.5 and row["tre_before"] == 3.0 and row["landmarks"] == 2 and row["tre_p95"] == 1.95
    assert np.isnan(row["dice_empty"]) and row["labels_empty"] == [] and np.isnan(row["hd95_empty"]) and row["labels_lost_empty"] == 0



def built(folder: Path, dataset: str, files: dict, info: dict) -> Case:
    """``files`` (images, or rows of points) as a provider's case, MetaImage and CSV, built as the one case of a large
    dataset described by ``info``, and verified."""
    source = folder / "source" / "a"
    source.mkdir(parents=True)
    for name, content in files.items():
        sitk.WriteImage(content, str(source / name), False) if isinstance(content, sitk.Image) else np.savetxt(source / name, content, delimiter=",")
    (corpus.folders()[0] / dataset).mkdir(parents=True)
    (corpus.folders()[0] / dataset / "dataset.json").write_text(json.dumps({"cases": ["a"], "large": True, "anatomy": "synthetic", **info}))
    build.build(dataset, folder / "source", None, record=True)
    assert build.verify(dataset)
    return Case(dataset, "a", folder / "data" / dataset / "a")


def smooth(shape, seed=0, top=1000) -> np.ndarray:
    volume = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), max(shape) / 25)
    return ((volume - volume.min()) / np.ptp(volume) * top).astype(np.int16 if top > 255 else np.uint8)


def pair_3d(folder: Path) -> tuple[Case, sitk.Image, sitk.Transform]:
    """A 3D large case: a moving image on its own grid, rigidly moved and aligned by the corpus on its landmarks, given
    in voxels of each image; the provider's moving image and the transform, to compare with."""
    labels = np.zeros((70, 80, 90), np.uint8)
    labels[20:50, 25:60, 30:70], labels[30:45, 40:55, 40:60] = 1, 2
    fixed, fixed_labels = sitk.GetImageFromArray(smooth((70, 80, 90))), sitk.GetImageFromArray(labels)
    fixed.SetSpacing((1.0, 0.9, 1.1)), fixed.SetOrigin((-20.0, 5.0, 3.0)), fixed_labels.CopyInformation(fixed)
    rigid = sitk.Euler3DTransform(fixed.TransformContinuousIndexToPhysicalPoint([45, 40, 35]), 0.05, -0.03, 0.08, (4.0, -3.0, 2.0))
    grid = sitk.Image([96, 84, 74], sitk.sitkInt16)
    grid.SetSpacing((1.05, 0.95, 1.0)), grid.SetOrigin((-25.0, 0.0, 0.0))
    inverse = rigid.GetInverse()
    moving = sitk.Resample(fixed, grid, inverse, sitk.sitkLinear, 0.0)
    points = np.array([fixed.TransformContinuousIndexToPhysicalPoint(p) for p in
                       np.random.default_rng(1).uniform([15, 15, 15], [75, 65, 55], (20, 3)).tolist()])
    files = {"fixed.mha": fixed, "moving.mha": moving, "fixed_labels.mha": fixed_labels,
             "moving_labels.mha": sitk.Resample(fixed_labels, grid, inverse, sitk.sitkNearestNeighbor, 0),
             "fixed.csv": [fixed.TransformPhysicalPointToContinuousIndex(p) for p in points.tolist()],
             "moving.csv": [grid.TransformPhysicalPointToContinuousIndex(inverse.TransformPoint(p))  # a pair that no rigid transform matches
                            for p in (points + np.random.default_rng(2).normal(0, 1.5, points.shape)).tolist()]}
    layout = {"fixed": "fixed.mha", "moving": "moving.mha", "fixed_labels": "fixed_labels.mha", "moving_labels": "moving_labels.mha",
              "fixed_landmarks": "fixed.csv", "moving_landmarks": "moving.csv", "landmarks": {"unit": "voxel", "first_index": 0}}
    case = built(folder, "Large3D", files, {"aligned": False, "alignment": "landmarks", "modalities": ["mr", "mr"], "source": {"layout": layout}})
    return case, moving, sitk.ReadTransform(str(corpus.folders()[0] / "Large3D" / "alignment" / "a.tfm"))


@contextlib.contextmanager
def large_corpus(monkeypatch, folder: Path, chunks=None, label_voxels=None):
    """A repository and a corpus of their own in ``folder``, and large.py's sizes made small enough for a test to
    cross many blocks and levels."""
    local_hub(monkeypatch, folder / "repository")
    monkeypatch.setenv("FIDOPT_DATA", str(folder / "data"))
    monkeypatch.setattr(large, "CHUNKS", chunks or {2: (64, 256), 3: (16, 32)})
    monkeypatch.setattr(large, "LABEL_VOXELS", label_voxels or large.LABEL_VOXELS)
    evaluation._LABELS.clear()
    try:
        yield folder
    finally:
        evaluation._LABELS.clear()


def test_a_large_image_is_stored_as_levels_that_cover_it(monkeypatch, tmp_path):
    """Level 0 is the provider's pixels and channels; each level halves the axes, rounded up, and covers the image;
    a label map keeps its labels; the checksum of a store is one entry that follows its content."""
    import dask.array as da
    rgb = np.random.default_rng(0).integers(0, 255, (3, 1001, 777), dtype=np.uint8)
    labels = np.zeros((60, 50, 40), np.uint8)
    labels[10:30, 5:40, 3:20], labels[35:59, 20:49, 25:39] = 3, 7
    with large_corpus(monkeypatch, tmp_path) as folder:
        path = Path(folder) / "rgb.ome.zarr"
        large.write(da.from_array(rgb, chunks=(3, 300, 300)), path, (0.5, 0.25), (-3.0, 10.0))
        image = large.read(path)
        assert np.array_equal(np.moveaxis(sitk.GetArrayFromImage(image), -1, 0), rgb) and image.GetOrigin() == (-3.0, 10.0)
        sizes = [large.grid(path, k).size for k in range(5)]
        assert sizes == [(777, 1001), (389, 501), (195, 251), (98, 126), (49, 63)]
        assert all(fields.covers(fields.zero(large.read(path, k)), large.grid(path)) for k in range(5))
        assert large.grid(path, 2).origin == (-3.0 + 1.5 * 0.5, 10.0 + 1.5 * 0.25)  # the centre of 4 x 4 voxels of level 0
        once = build.digest(path)
        large.write(da.from_array(rgb, chunks=(3, 500, 500)), path, (0.5, 0.25), (-3.0, 10.0))
        assert build.digest(path) == once  # whatever the blocks it was computed in
        rgb[1, 500, 400] += 1
        large.write(da.from_array(rgb, chunks=(3, 300, 300)), path, (0.5, 0.25), (-3.0, 10.0))
        assert build.digest(path) != once
        path = Path(folder) / "labels.ome.zarr"
        large.write(da.from_array(labels, chunks=16), path, (1.0, 1.1, 1.2), (0.0, 0.0, 0.0), labels=True)
        assert all(set(np.unique(sitk.GetArrayFromImage(large.read(path, k)))) == {0, 3, 7} for k in range(3))


def test_an_oblique_store_is_refused_as_a_large_source(tmp_path):
    """The corpus's store keeps no direction: a provider's OME-Zarr image on oblique axes is refused, as a file is."""
    import dask.array as da
    path = tmp_path / "oblique.ome.zarr"
    turn = Rotation.from_rotvec([0.0, 0.0, 0.3]).as_matrix().ravel().tolist()
    large.write(da.zeros((8, 9, 10), np.uint8, chunks=8), path, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), direction=turn)
    try:
        large.source(path)
        raise AssertionError("an oblique store was read as if on the world axes")
    except SystemExit as refused:
        assert "world axes" in str(refused)


def test_a_large_pair_is_aligned_block_by_block_as_in_memory(monkeypatch):
    """The out-of-core alignment places the moving store by its header, as build.align places an image: its voxels
    kept, what it showed at T(x) now at x, in 3D and on an RGB slide; the corpus keeps one checksum a store."""
    with tempfile.TemporaryDirectory() as folder, large_corpus(monkeypatch, Path(folder)):
        case, moving, transform = pair_3d(Path(folder))
        assert case.large and case.fixed.name == "fixed.ome.zarr" and case.labels[1].name == "moving_labels.ome.zarr"
        fixed = sitk.ReadImage(f"{folder}/source/a/fixed.mha")
        placed = large.read(case.moving)
        assert np.array_equal(sitk.GetArrayFromImage(placed), sitk.GetArrayFromImage(moving))  # nothing resampled
        before, after = (sitk.Resample(image, fixed, t, sitk.sitkLinear, 0.0) for image, t in ((moving, transform), (placed, sitk.Transform())))
        assert np.abs(sitk.GetArrayFromImage(before) - sitk.GetArrayFromImage(after)).max() < 1e-3  # at x, what it showed at T(x)
        y = [moving.TransformContinuousIndexToPhysicalPoint(p) for p in np.loadtxt(f"{folder}/source/a/moving.csv", delimiter=",").tolist()]
        assert np.allclose([transform.TransformPoint(p) for p in np.loadtxt(case.landmarks[1], delimiter=",").tolist()], y, atol=1e-6)
        sums = json.loads((corpus.folders()[0] / "Large3D" / "checksums.json").read_text())
        assert sorted(sums) == ["a/fixed.ome.zarr", "a/moving.ome.zarr", "a/truth/fixed_labels.ome.zarr", "a/truth/fixed_landmarks.csv",
                                "a/truth/moving_labels.ome.zarr", "a/truth/moving_landmarks.csv"]
    import dask.array as da
    rgb = smooth((900, 1100, 3), top=255)
    slide = sitk.GetImageFromArray(rgb, isVector=True)
    slide.SetSpacing((0.5, 0.5)), slide.SetOrigin((3.0, -7.0))
    grid = sitk.Image([1000, 800], sitk.sitkUInt8)
    grid.SetSpacing((0.45, 0.55))
    turn = sitk.Euler2DTransform((200.0, 220.0), 0.2, (12.0, -9.0))
    with tempfile.TemporaryDirectory() as folder, large_corpus(monkeypatch, Path(folder)):
        (Path(folder) / "truth").mkdir()
        large.write(da.from_array(np.moveaxis(rgb, -1, 0), chunks=256), Path(folder) / "moving.ome.zarr", slide.GetSpacing(), slide.GetOrigin())
        large.write(da.zeros((800, 1000), np.uint8, chunks=256), Path(folder) / "fixed.ome.zarr", grid.GetSpacing(), grid.GetOrigin())
        monkeypatch.setattr(build, "alignment", lambda *arguments: turn)
        large.align("x", "a", Path(folder), "landmarks")  # the transform stood in for: no image to read
        placed = large.read(Path(folder) / "moving.ome.zarr")
        assert np.array_equal(sitk.GetArrayFromImage(placed), rgb)  # every pixel and colour kept
        assert np.allclose(turn.TransformPoint(placed.TransformContinuousIndexToPhysicalPoint((400.0, 300.0))),
                           slide.TransformContinuousIndexToPhysicalPoint((400.0, 300.0)), atol=1e-6)


def test_a_known_warp_on_a_large_case_gives_the_voxels_and_points_of_the_whole_image(monkeypatch, tmp_path):
    """A known warp drawn on a large case's geometry moves its moving image and labels shard by shard to the voxels
    sitk.Resample gives on the whole image, its displacement crossing many shards; its landmarks land where the warp
    sends them, and its new points are pairs of the warp."""
    import dask.array as da
    spec = {"amplitude_mm": 6, "spacing_mm": 20, "points": 40}
    with large_corpus(monkeypatch, tmp_path) as folder:
        case = Path(folder) / "a"
        (case / "truth").mkdir(parents=True)
        image, labels = smooth((56, 60, 64)), (smooth((56, 60, 64), seed=1) > 500).astype(np.uint8)
        for array, path, is_labels in ((image, case / "fixed.ome.zarr", False), (image[::-1], case / "moving.ome.zarr", False),
                                       (labels, case / "truth" / "moving_labels.ome.zarr", True)):
            large.write(da.from_array(array, chunks=16), path, (1.0, 1.1, 0.9), (4.0, -2.0, 7.0), labels=is_labels)
        y = np.array([[20.0, 15.0, 30.0], [40.0, 50.0, 25.0]])
        np.savetxt(case / "truth" / "moving_landmarks.csv", y, delimiter=",")
        moving, moving_labels = large.read(case / "moving.ome.zarr"), large.read(case / "truth" / "moving_labels.ome.zarr")
        large.warp("x", "a", case, spec)
        fixed = large.read(case / "fixed.ome.zarr")
        transform = build.warp_transform("x", "a", fixed, spec)  # drawn again from its seed: the same one
        whole = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, float(image.min()), moving.GetPixelID())
        assert np.array_equal(sitk.GetArrayFromImage(large.read(case / "moving.ome.zarr")), sitk.GetArrayFromImage(whole))
        whole = sitk.Resample(moving_labels, fixed, transform, sitk.sitkNearestNeighbor, 0, moving_labels.GetPixelID())
        assert np.array_equal(sitk.GetArrayFromImage(large.read(case / "truth" / "moving_labels.ome.zarr")), sitk.GetArrayFromImage(whole))
        moved = np.loadtxt(case / "truth" / "moving_landmarks.csv", delimiter=",")
        assert np.allclose([transform.TransformPoint(p) for p in moved[:2].tolist()], y, atol=1e-5)
        x = np.loadtxt(case / "truth" / "fixed_landmarks.csv", delimiter=",")
        assert len(x) == len(moved) - 2 == 40 and np.allclose([transform.TransformPoint(p) for p in moved[2:].tolist()], x, atol=1e-5)
        index = np.array([fixed.TransformPhysicalPointToContinuousIndex(p) for p in moved[2:].tolist()])
        assert np.all(index >= -0.5) and np.all(index <= np.array(fixed.GetSize()) - 0.5)  # every drawn pair is in the moving image
        shift = np.abs(sitk.GetArrayFromImage(sitk.TransformToDisplacementField(transform, sitk.sitkVectorFloat64, fixed.GetSize(),
                                                                                  fixed.GetOrigin(), fixed.GetSpacing())))
        assert shift.max() > 3  # mm: points cross the borders of the 16-voxel shards


def test_a_case_built_again_is_built_afresh(monkeypatch, tmp_path):
    """Building a case over its former build gives the same files: the warp's points are drawn once, not added to
    those of the former build, and a file the former build left is gone; its test cases are built by who holds the
    secret their warp is drawn with, and refused, the former build untouched, without it."""
    image = sitk.GetImageFromArray(smooth((40, 44, 48)))
    monkeypatch.setenv(build.SECRET, "the maintainers'")
    with large_corpus(monkeypatch, tmp_path) as folder:
        case = built(Path(folder), "Warped", {"fixed.mha": image, "moving.mha": image},
                     {"aligned": True, "modalities": ["mr", "mr"], "warp": {"amplitude_mm": 3, "spacing_mm": 12, "points": 30},
                      "source": {"layout": {"fixed": "fixed.mha", "moving": "moving.mha"}}})
        first = np.loadtxt(case.folder / "truth" / "fixed_landmarks.csv", delimiter=",")
        (case.folder / "truth" / "left_over.csv").write_text("1,2,3\n")
        build.build("Warped", Path(folder) / "source", None, record=False)
        assert np.array_equal(np.loadtxt(case.folder / "truth" / "fixed_landmarks.csv", delimiter=","), first) and len(first) == 30
        assert not (case.folder / "truth" / "left_over.csv").exists() and build.verify("Warped")
        monkeypatch.delenv(build.SECRET)
        with pytest.raises(SystemExit, match=build.SECRET):
            build.build("Warped", Path(folder) / "source", None, record=False)
        assert build.verify("Warped")


def test_a_test_case_s_warp_takes_the_secret_and_a_development_case_s_does_not():
    """The same seed gives the same draw; the maintainers' secret gives another, which nobody without it draws again."""
    image = sitk.Image([20, 20, 20], sitk.sitkFloat32)
    spec = {"amplitude_mm": 3.0, "spacing_mm": 8.0}
    public, again = (build.warp_transform("x", "a", image, spec).GetParameters() for _ in range(2))
    secret, other = (build.warp_transform("x", "a", image, spec, s).GetParameters() for s in ("one", "two"))
    assert public == again and len({public, secret, other}) == 3
    assert build.warp_transform("x", "a", image, spec, "one").GetParameters() == secret


def test_a_coarse_field_is_checked_against_the_fixed_image_it_covers(monkeypatch, tmp_path):
    import dask.array as da
    with large_corpus(monkeypatch, tmp_path) as folder:
        path = Path(folder) / "fixed.ome.zarr"
        large.write(da.zeros((61, 52, 43), np.int16, chunks=16), path, (1.0, 1.1, 1.2), (5.0, -3.0, 2.0))
        fixed = large.grid(path)

        def checked(field):
            sitk.WriteImage(field, f"{folder}/field.mha")  # ITK reads a NaN of a NIfTI file as 0
            try:
                return fields.read(f"{folder}/field.mha", fixed, coarse=True)
            except ValueError:
                return None

        level = fields.zero(large.read(path, 2))
        assert checked(level) is not None  # a level's grid covers the image, its last voxel repeated
        assert checked(level[:-1, :, :]) is None  # one voxel short at the end of x
        turned = sitk.Image(level)
        turned.SetDirection(Rotation.from_rotvec([0, 0, 0.1]).as_matrix().ravel().tolist())
        assert checked(turned) is None
        broken = sitk.Image(level)
        broken[0, 0, 0] = (float("nan"), 0.0, 0.0)
        assert checked(broken) is None
        assert checked(sitk.Image(level.GetSize(), sitk.sitkVectorFloat32, 2)) is None  # two components in 3D
        try:
            fields.read(f"{folder}/field.mha", large.read(path))  # off the large path, the fixed grid is required
            raise AssertionError("a field on another grid passed")
        except ValueError:
            pass


def scored_twice(case: Case, field: sitk.Image, folder: Path) -> tuple[dict, dict]:
    """KonfAI's row for ``field`` on a large case, and score.py's numbers on the same level and points: the labels at
    the case's label level through the field as ITK reads it there, the landmarks at full resolution, the regularity
    on the field's own grid."""
    path = folder / "field.nii.gz"
    sitk.WriteImage(field, str(path))
    row = evaluation.evaluate(case.dataset, {case: path})[0][case.name]
    truth, moving = (large.read(p, large.labels_level(case)) for p in case.labels)
    sitk.WriteImage(truth, str(folder / "f.nii.gz")), sitk.WriteImage(moving, str(folder / "m.nii.gz"))
    on_labels = sitk.Resample(field, truth, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat32)
    expected = score.label_metrics(folder / "f.nii.gz", folder / "m.nii.gz", truth, on_labels, fields.zero(truth))
    if case.landmarks:
        expected.update(score.target_registration_error(field, *map(score.landmarks, case.landmarks)))
    fixed = large.read(case.fixed, large.level(case.fixed, np.prod(field.GetSize())))
    expected.update(score.regularity(field, sitk.Resample(fixed, field, sitk.Transform(), sitk.sitkLinear, 0.0), None))
    return row, expected


def test_a_large_case_is_scored_like_score_py_at_its_levels(monkeypatch):
    """A coarse field on a large case, in 3D and in 2D: KonfAI's row equals score.py's numbers at the level the
    labels are scored at, and at full resolution for the landmarks; a run records the level, and the zero field, on
    the coarsest level, is the unregistered pair."""
    tolerance = {"dice": 1e-6, "dice_before": 1e-6, "hd95": 1e-3, "tre": 1e-5, "tre_before": 1e-5, "tre_p95": 1e-5,
                 "sdlogj": 1e-6, "sdlogj_body": 1e-4, "folds": 1e-9, "folds_body": 1e-9}
    with tempfile.TemporaryDirectory() as folder, large_corpus(monkeypatch, Path(folder), label_voxels=2**16):
        case, _, _ = pair_3d(Path(folder))
        level = large.read(case.fixed, 1)
        u = gaussian_filter(np.random.default_rng(2).standard_normal((*level.GetSize()[::-1], 3)), (4, 4, 4, 0)) * 30
        field = sitk.GetImageFromArray(u.astype(np.float32), isVector=True)
        field.CopyInformation(level)
        row, expected = scored_twice(case, field, Path(folder))
        assert large.labels_level(case) == 1 and row["landmarks"] == 20
        assert all(abs(row[k] - expected[k]) < t for k, t in tolerance.items()), {k: (row[k], expected[k]) for k in tolerance}
        with contextlib.redirect_stdout(io.StringIO()):  # the row it prints
            row = json.loads(run.run("identity", "Large3D", None, "cpu", "none", 60).read_text())[0]
        assert row["labels_level"] == 1 and row["spacing"] == list(large.grid(case.fixed, -1).spacing)
        assert row["dice"] == row["dice_before"] and abs(row["tre"] - row["tre_before"]) < 1e-9 and row["sdlogj"] < 1e-7  # KonfAI's rounding of a constant
    with tempfile.TemporaryDirectory() as folder, large_corpus(monkeypatch, Path(folder), label_voxels=2**18):
        labels = np.zeros((1800, 2400), np.uint8)
        labels[300:1200, 400:1500], labels[900:1600, 1300:2200] = 1, 2
        fixed, fixed_labels = sitk.GetImageFromArray(smooth((1800, 2400), top=255)), sitk.GetImageFromArray(labels)
        fixed.SetSpacing((0.5, 0.5)), fixed_labels.CopyInformation(fixed)
        shift = sitk.TranslationTransform(2, (-6.0, 4.0))  # the moving image at x + (6, -4) shows the fixed one at x
        files = {"fixed.mha": fixed, "moving.mha": sitk.Resample(fixed, fixed, shift, sitk.sitkLinear, 0.0), "fixed_labels.mha": fixed_labels,
                 "moving_labels.mha": sitk.Resample(fixed_labels, fixed_labels, shift, sitk.sitkNearestNeighbor, 0)}
        layout = {"fixed": "fixed.mha", "moving": "moving.mha", "fixed_labels": "fixed_labels.mha", "moving_labels": "moving_labels.mha"}
        case = built(Path(folder), "Large2D", files, {"aligned": True, "modalities": ["mr", "mr"], "source": {"layout": layout}})
        level = large.read(case.fixed, 4)
        field = sitk.GetImageFromArray(np.broadcast_to(np.float32([6.0, -4.0]), (*level.GetSize()[::-1], 2)).copy(), isVector=True)
        field.CopyInformation(level)
        row, expected = scored_twice(case, field, Path(folder))
        assert large.labels_level(case) == 3 and row["dice"] > row["dice_before"]
        assert all(abs(row[k] - expected[k]) < t for k, t in tolerance.items() if k in expected), {k: (row.get(k), expected[k]) for k in expected if k in tolerance}


def test_a_method_is_given_the_levels_it_can_hold(monkeypatch, tmp_path):
    """A method that reads no OME-Zarr gets each image and its mask at the finest level within its memory, as NIfTI;
    one that reads OME-Zarr gets the stores."""
    import dask.array as da
    with large_corpus(monkeypatch, tmp_path) as folder:
        case = Case("x", "a", Path(folder) / "a")
        for name in ("fixed", "moving", "fixed_mask"):
            large.write(da.zeros((61, 52, 43), np.uint8, chunks=16), case.folder / f"{name}.ome.zarr", (1.0, 1.1, 1.2), (0.0, 0.0, 0.0), labels="mask" in name)
        monkeypatch.setattr(large, "MAX_VOXELS", 20000)
        given = large.inputs(case, Path(folder) / "inputs", {})
        assert given[1:] == [f"{folder}/inputs/moving.nii.gz", f"{folder}/inputs/fixed_mask.nii.gz", ""]
        assert [sitk.ReadImage(p).GetSize() for p in given[:3]] == [(22, 26, 31)] * 3  # level 1, 17732 voxels; level 0, 136396
        monkeypatch.setattr(large, "MAX_VOXELS", 2**24)
        assert sitk.ReadImage(large.inputs(case, Path(folder) / "inputs", {"max_side": 30})[0]).GetSize() == (11, 13, 16)  # NiftyReg's kind of limit
        assert large.inputs(case, Path(folder) / "inputs", {"ome_zarr": True})[:2] == [str(case.fixed), str(case.moving)]


def test_a_method_is_admitted_by_its_licence_alone(monkeypatch, tmp_path):
    """The admitted licences are an exact list, read in the app.json the method is run from; nothing else is read."""
    from fidopt import check
    with contextlib.redirect_stdout(io.StringIO()):
        hub(monkeypatch, tmp_path, methods={"mit": {"licence": "MIT"}, "gpl": {"licence": "GPL-3.0"}, "none": {},
                                            "modified": {"licence": "FireANTs License 1.0 (modified Apache-2.0)"},
                                            "me/Apps:Open": {"licence": "GPL-3.0-only"}})
        assert check.licence("mit") and not check.licence("gpl") and not check.licence("none") and not check.licence("modified")
        # an app run from a folder (FIDOPT_APPS) is admitted by what that folder's app.json declares
        (tmp_path / "local" / "Open").mkdir(parents=True)
        (tmp_path / "local" / "Open" / "app.json").write_text(json.dumps({"license": "BSD-3-Clause"}))
        assert not check.licence("me/Apps:Open")
        monkeypatch.setenv("FIDOPT_APPS", str(tmp_path / "local"))
        assert check.licence("me/Apps:Open")


def test_structures_meet_by_name_through_aliases_and_merges():
    """A dataset's labels and a method's terminology meet by name: spelling, side and aliases aside, a merge gathers
    several of the method's ids, and a structure the method lacks matches nothing."""
    from fidopt import structures
    assert structures.normalise("Right Kidney") == structures.normalise("kidney_right") == structures.normalise("Kidney (R)") == "kidney_right"
    assert structures.canonical("Oesophagus") == "esophagus"
    dataset = {"1": "spleen", "2": "right kidney", "3": "kidneys", "4": "oesophagus", "5": "left lung", "6": "pancreas"}
    method = {"1": "spleen", "2": "kidney_right", "3": "kidney_left", "4": "esophagus", "5": "lung_upper_lobe_left", "6": "lung_lower_lobe_left"}
    assert structures.match(dataset, method) == {1: [1], 2: [2], 3: [2, 3], 4: [4], 5: [5, 6], 6: []}
    prediction = np.array([[0, 1, 2], [3, 4, 5], [6, 0, 1]])
    remapped = structures.remap(prediction, structures.match(dataset, method))
    # the right kidney keeps the label that names it alone, the left one goes to the kidneys', the left lobes to 5
    assert remapped.tolist() == [[0, 1, 2], [3, 4, 5], [5, 0, 1]]
    table = json.loads(structures.STRUCTURES.read_text())
    names = list(table["aliases"]) + list(table["merges"]) + [p for parts in table["merges"].values() for p in parts]
    assert all(structures.normalise(structures.normalise(n)) == structures.normalise(n) for n in names)  # stable
    assert all(structures.canonical(p) == structures.normalise(p) for parts in table["merges"].values() for p in parts)
    assert structures.match({"1": "vertebrae_C1", "2": "rib_left_1"}, {"7": "vertebrae_C1", "8": "rib_left_1"}) == {1: [7], 2: [8]}
    lungs = {"1": "lungs"}  # both lungs, from a method's two lungs or from its five lobes
    assert structures.match(lungs, {"3": "lung_left", "4": "lung_right"}) == {1: [3, 4]}
    assert structures.match(lungs, {str(i): n for i, n in enumerate(("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                                                                        "lung_middle_lobe_right", "lung_lower_lobe_right"), 1)}) == {1: [1, 2, 3, 4, 5]}
    # a merge of merges: the cortex is both sides', each side its Desikan-Killiany regions (SynthSeg's parcellation)
    assert structures.match({"1": "cerebral cortex", "2": "Left Cerebral Cortex"},
                            {"3": "ctx-lh-insula", "4": "ctx-rh-insula", "5": "ctx-lh-cuneus"}) == {1: [3, 4, 5], 2: [3, 5]}
    # a structure listed with one of its parts: the part keeps its voxels, in either order of the dataset's labels,
    # and when the method writes the part alone (the two then match the same ids)
    cortex, left = ("1", "cerebral cortex"), ("2", "Left Cerebral Cortex")
    for listed in (dict([cortex, left]), dict([left, cortex])):
        for method, remapped in (({"3": "ctx-lh-insula", "4": "ctx-rh-insula", "5": "ctx-lh-cuneus"}, [0, 2, 1, 2]),
                                 ({"3": "ctx-lh-insula", "5": "ctx-lh-cuneus"}, [0, 2, 0, 2])):
            found = structures.remap(np.array([0, 3, 4, 5]), structures.match(listed, method))
            assert found.tolist() == remapped, (listed, method)


def test_a_segmentation_is_scored_by_named_structure_with_the_missing_ones_at_zero(monkeypatch, tmp_path):
    """A segmentation case holds one image and a label map named in the descriptor; a method writes its own labels
    and names; the row scores every structure by name through the merges, a structure the method lacks at 0, and
    says how many it produced of how many the dataset names."""
    from fidopt import run
    with contextlib.redirect_stdout(io.StringIO()):
        root = tmp_path
        repository = root / "repository"
        for name in ("Pairs", "SegTest"):
            (repository / "datasets" / name).mkdir(parents=True)
        image, truth = np.zeros((20, 24, 28), np.float32), np.zeros((20, 24, 28), np.float32)  # labels as floats, as some datasets deliver them
        image[4:10, 4:12, 4:14], truth[4:10, 4:12, 4:14] = 100, 1  # the spleen
        image[12:18, 12:20, 14:24], truth[12:18, 12:20, 14:24] = 200, 2  # the kidneys, one label
        pair = root / "data" / "Pairs" / "p1"  # a registration pair; the segmentation case is its fixed image, "p1/fixed"
        (pair / "truth").mkdir(parents=True)
        ignore = np.zeros((20, 24, 28), np.uint8)
        ignore[12:15] = 1  # a protocol's region, over part of the kidneys: taken out of both maps, so the Dice stays 1
        for array, path in ((image, pair / "fixed.nii.gz"), (image, pair / "moving.nii.gz"), (truth, pair / "truth" / "fixed_labels.nii.gz"), (ignore, pair / "truth" / "fixed_ignore.nii.gz")):
            volume = sitk.GetImageFromArray(array)
            volume.SetSpacing((1.5, 1.5, 2.0))
            sitk.WriteImage(volume, str(path))
        (repository / "datasets" / "Pairs" / "dataset.json").write_text(json.dumps({
            "title": "p", "anatomy": "abdomen", "setting": "x", "modalities": ["ct", "ct"], "aligned": True, "origin": [], "cases": ["p1"],
            "truth": {"labels": {"1": "spleen", "2": "kidneys", "3": "liver"}, "quality": {"labels": "expert"}}, "source": {"layout": {}}}))
        (repository / "datasets" / "SegTest" / "dataset.json").write_text(json.dumps({
            "title": "t", "task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"]}, "anatomy": "abdomen", "modalities": ["ct"], "origin": [],
            "truth": {"tolerance_mm": {"kidneys": 3.0}}}))  # a tolerance for the kidneys, 1 mm for the others: two surface Dice
        # a method that finds the kidney blob and calls it its left kidney (7), with no spleen among its outputs
        methods = repository / "methods"
        (methods / "blobs").mkdir(parents=True)
        (methods / "blobs" / "app.json").write_text(json.dumps(manifest({"title": "blobs", "task": "segmentation", "device": "cpu",
                                                                         "summary": "", "source": "", "version": "0", "licence": "MIT", "paper": ""})))
        script = methods / "blobs" / "run.sh"
        script.write_text(f"#!/bin/bash\nexec {sys.executable} - \"$@\" <<'PY'\n"
                          "import json, sys\nimport numpy as np, SimpleITK as sitk\n"
                          "image = sitk.ReadImage(sys.argv[1]); a = sitk.GetArrayFromImage(image)\n"
                          "out = np.zeros(a.shape, np.int32); out[a == 200] = 7; out[0, 0, 0] = 10\n"  # one voxel of liver where there is none
                          "seg = sitk.GetImageFromArray(out); seg.CopyInformation(image); sitk.WriteImage(seg, sys.argv[2] + '/SEG.nii.gz')\n"
                          "json.dump({'7': 'kidney_left', '8': 'kidney_right', '10': 'liver'}, open(sys.argv[2] + '/terminology.json', 'w'))\nPY\n")
        script.chmod(0o755)
        local_hub(monkeypatch, repository)
        methods_in(monkeypatch, methods)
        scripted(monkeypatch, {"blobs": script})
        monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
        monkeypatch.setenv("FIDOPT_RESULTS", str(root / "results"))
        evaluation._LABELS.clear()
        row = json.loads(run.run("blobs", "SegTest", None, "cpu", "test", 120).read_text())[0]
        board = tables.line("SegTest", "blobs", {row["case"]: row})
        assert "error" not in row, row
        assert row["case"] == "p1/fixed"  # a case taken from a pair's side keeps its name, staged and logged without the slash
        assert row["per_structure"]["kidneys"] == [1.0, 0.0, 1.0]  # the merge gathers the left kidney
        assert row["per_structure"]["spleen"] == [0.0, None, 0.0] and row["missing"] == ["spleen"]
        assert row["structures"] == 1 and row["of"] == 2 and row["hd95"] == 0.0
        assert row["spurious"] == ["liver"] and row["per_structure"]["liver"][0] == 0.0 and row["absent"] == ["liver"]  # written where the truth has none
        assert abs(row["dice"] - 1 / 3) < 1e-6 and abs(row["sdice"] - 1 / 3) < 1e-6  # spleen 0, kidneys 1, the spurious liver 0
        assert abs(board["dice"] - 1 / 3) < 1e-6 and board["cases"] == 1


def test_a_tolerance_a_structure_is_one_surface_dice_each(monkeypatch):
    from fidopt import evaluation
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"labels": {"1": "lung_left", "2": "lung_right", "3": "lung_covid_infiltrate"},
                                                                             "tolerance_mm": {"lung_covid_infiltrate": 3.0}}})
    whole = evaluation.blocks_segmentation("x")["whole"][0]["PRED"]["TRUTH"]
    assert whole == {"HD95": {"labels": [1, 2, 3]},
                     "SurfaceDice": {"tolerance": 1.0, "labels": [1, 2]}, "SurfaceDice#2": {"tolerance": 3.0, "labels": [3]}}


def test_a_synthesis_asks_for_its_geometry_and_shows_it_unranked(monkeypatch):
    """With truth.geometry, the anatomy is segmented on both images by a KonfAI app (KonfAIInference) and compared;
    the row carries it as seg_dice and seg_hd95, which the boards show and never rank."""
    from fidopt import evaluation
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"geometry": True}})
    (_, groups), (whole, _) = evaluation.blocks_synthesis("x", [Case("x", "a", Path("."))]).values()
    assert set(groups) == {"TARGET", "SYN"} and "konfai_apps.transforms:KonfAIInference" in groups["SYN"]["SYN_STRUCTURES"]
    assert set(whole) == {"SYN", "SYN_STRUCTURES"} and set(whole["SYN_STRUCTURES"]["TARGET_STRUCTURES"]) == {"Dice", "HD95", "MissingLabels"}
    report = {"case": {"SYN:TARGET;BODY:MAE": {"a": 40.0}, "SYN_STRUCTURES:TARGET_STRUCTURES:Dice": {"a": 0.9},
                       "SYN_STRUCTURES:TARGET_STRUCTURES:Dice:5": {"a": 0.95}, "SYN_STRUCTURES:TARGET_STRUCTURES:HD95:5": {"a": 2.5},
                       # structure 7 not found on the synthetic image: the grid's diagonal for KonfAI, no distance here
                       "SYN_STRUCTURES:TARGET_STRUCTURES:HD95:7": {"a": 300.0}, "SYN_STRUCTURES:TARGET_STRUCTURES:HD95": {"a": 151.25},
                       "SYN_STRUCTURES:TARGET_STRUCTURES:MissingLabels": {"a": 1.0}}}
    assert evaluation.rows_synthesis("x", report, {}) == {"a": {"mae": 40.0, "seg_dice": 0.9, "seg_hd95": 2.5}}
    assert "seg_dice" in tables.SHOWN and "seg_dice" not in tables.METRICS  # shown, never ranked


def test_a_synthesis_is_scored_inside_the_body(monkeypatch, tmp_path):
    """A synthesis case holds the source image and, as truth, the real image of the target modality; a method writes
    the synthetic one on the image's grid; the row holds the mean absolute error, the PSNR and the SSIM inside the
    dataset's mask, else the real image's body, as SynthRAD scores them: an error outside them counts for nothing."""
    from fidopt import run
    with contextlib.redirect_stdout(io.StringIO()):
        root = tmp_path
        repository = root / "repository"
        (repository / "datasets" / "SynTest").mkdir(parents=True)
        body, inner = (slice(4, 16), slice(4, 20), slice(4, 24)), (slice(8, 12), slice(8, 16), slice(8, 20))
        source = np.zeros((20, 24, 28), np.float32)  # air around a body
        texture = gaussian_filter(np.random.default_rng(1).standard_normal((20, 24, 28)), 2)[body]
        source[body] = 1000 + 200 * texture / texture.std()  # far from any constant, far above the air
        target = (2 * source - 1000).astype(np.float32)  # the "CT": a function of the source, in HU
        case = root / "data" / "SynTest" / "c1"
        (case / "truth").mkdir(parents=True)
        for array, path in ((source, case / "image.nii.gz"), (target, case / "truth" / "target.nii.gz")):
            sitk.WriteImage(sitk.GetImageFromArray(array), str(path))
        (repository / "datasets" / "SynTest" / "dataset.json").write_text(json.dumps({
            "title": "t", "task": "synthesis", "anatomy": "pelvis", "setting": "x", "modalities": ["mr", "ct"], "aligned": True, "origin": [],
            "cases": ["c1"], "truth": {"target": "the real CT"}, "source": {"layout": {"image": "i.nii.gz", "target": "t.nii.gz"}}}))
        methods = repository / "methods"
        (methods / "plus5").mkdir(parents=True)  # a method that knows the answer: 5 off in the mask, 50 around it, 1000 in the air
        (methods / "plus5" / "app.json").write_text(json.dumps(manifest({"title": "plus5", "task": "synthesis", "device": "cpu",
                                                                         "summary": "", "source": "", "version": "0", "licence": "MIT", "paper": ""})))
        script = methods / "plus5" / "run.sh"
        script.write_text(f"#!/bin/bash\nexec {sys.executable} - \"$@\" <<'PY'\n"
                          "import sys\nimport SimpleITK as sitk\n"
                          "image = sitk.ReadImage(sys.argv[1], sitk.sitkFloat32)\n"
                          "a = sitk.GetArrayFromImage(image)\nout = 2 * a - 1000 + 50\nout[8:12, 8:16, 8:20] -= 45\nout[a == 0] += 950\n"
                          "synthetic = sitk.GetImageFromArray(out)\nsynthetic.CopyInformation(image)\n"
                          "sitk.WriteImage(synthetic, sys.argv[2] + '/SYN.nii.gz')\nPY\n")
        script.chmod(0o755)
        local_hub(monkeypatch, repository)
        methods_in(monkeypatch, methods)
        scripted(monkeypatch, {"plus5": script})
        monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
        monkeypatch.setenv("FIDOPT_RESULTS", str(root / "results"))
        row = json.loads(run.run("plus5", "SynTest", None, "cpu", "test", 120).read_text())[0]
        from fidopt import check
        # the check on the case: its image beats a constant at the median where it is scored, both cases of one run
        assert check.check_on("plus5", "SynTest", row["case"])
        mask = np.zeros(source.shape, np.uint8)
        mask[inner] = 1
        sitk.WriteImage(sitk.GetImageFromArray(mask), str(case / "mask.nii.gz"))
        masked = json.loads(run.run("plus5", "SynTest", None, "cpu", "test", 120, again=True).read_text())[0]
        assert "error" not in row and "error" not in masked, (row, masked)
        inside, around = mask.sum(), np.zeros(source.shape, bool)
        around[body] = True
        expected = (5 * inside + 50 * (around.sum() - inside)) / around.sum()  # the body: the mask's 5, the 50 around it
        assert abs(row["mae"] - expected) < 0.1, (row["mae"], expected)  # Otsu's body, within a voxel of the box: not the air's 1000
        assert abs(masked["mae"] - 5.0) < 1e-3, masked
        assert abs(masked["psnr"] - 20 * np.log10(4095 / 5)) < 1e-3, masked  # an error of 5 everywhere, KonfAI's CT range
        assert row["psnr"] < masked["psnr"] and row["ssim"] < masked["ssim"] < 1, (row, masked)  # the 50 around it count


def test_a_dataset_derived_from_another_takes_its_images_and_keeps_the_partition(monkeypatch):
    """A segmentation dataset takes each image of a registration dataset's pairs as a case, a synthesis dataset each
    pair; both inherit the label names and the licence; a test pair's images are test cases and a development pair's
    development cases, never the reverse."""
    with tempfile.TemporaryDirectory() as folder:
        repository = Path(folder)
        for name, info in {
            "Pairs": {"cases": ["p1", "p2"], "development": ["d1"], "spdx": "CC-BY-4.0", "truth": {"labels": {"1": "liver"}}},
            "Organs": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed", "moving"]}},
            "Tumour": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"], "labels": "tumour"},
                       "truth": {"labels": {"1": "tumour"}}, "unofficial": True},  # brought, not accepted yet
            "Synth": {"task": "synthesis", "from": {"dataset": "Pairs", "source": "moving", "target": "fixed"}, "spdx": "CC-BY-NC-4.0"},
        }.items():
            (repository / "datasets" / name).mkdir(parents=True)
            (repository / "datasets" / name / "dataset.json").write_text(json.dumps(info))
        local_hub(monkeypatch, repository)
        monkeypatch.setenv("FIDOPT_DATA", folder)
        organs, synth = corpus.descriptor("Organs"), corpus.descriptor("Synth")
        assert organs["cases"] == ["p1/fixed", "p1/moving", "p2/fixed", "p2/moving"] and organs["development"] == ["d1/fixed", "d1/moving"]
        assert synth["cases"] == ["p1", "p2"] and synth["development"] == ["d1"]
        assert organs["truth"]["labels"] == {"1": "liver"} and organs["spdx"] == "CC-BY-4.0" and synth["spdx"] == "CC-BY-NC-4.0"
        assert corpus.admitted("Organs") and not corpus.admitted("Synth") and not corpus.admitted("Tumour")
        case = corpus.cases("Organs", ["p2/moving"])[0]
        assert case.folder.name == "p2" and case.image.name == "moving.nii.gz" and case.files["labels"] == "truth/moving_labels.nii.gz"
        assert corpus.descriptor("Tumour")["truth"]["labels"] == {"1": "tumour"}  # its own names, not the source's
        assert corpus.cases("Tumour", ["p1/fixed"])[0].files["labels"] == "truth/fixed_labels_tumour.nii.gz"
        case = corpus.cases("Synth", ["p1"])[0]
        assert case.image.name == "moving.nii.gz" and case.files["target"] == "fixed.nii.gz" and case.files["mask"] == "moving_mask.nii.gz"
        images = lambda dataset, key: {(c.folder, c.files["image"]) for c in corpus.cases(dataset, corpus.descriptor(dataset)[key])}  # noqa: E731
        for dataset in ("Organs", "Synth"):
            assert not images(dataset, "cases") & images(dataset, "development")



def test_every_address_the_sitemap_names_is_a_page_the_site_writes_and_links(monkeypatch, tmp_path):
    """robots.txt names the sitemap; each address of the sitemap and of llms-full.txt is a page the site writes, which the
    homepage links in its own HTML: a reader that runs no script finds every one (fidopt site draws them under node).
    llms.txt lists some of them, and llms-full.txt."""
    from fidopt import site
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])  # none of FidLab's: the hub is never read
    monkeypatch.setattr(site, "previews", lambda methods, out: {})  # nor the apps' pictures
    monkeypatch.setattr(site, "vendor", lambda out: None)  # nor the libraries
    out = tmp_path / "site"
    site.build(out)
    assert f"Sitemap: {site.SITE}sitemap.xml" in (out / "robots.txt").read_text().splitlines()
    sitemap = re.findall(r"<loc>(.*?)</loc>", (out / "sitemap.xml").read_text())
    # the API's files, not pages: both lists name them, in an API section, and the sitemap does not
    apis = {f"{site.SITE}{site.api.ROOT}/index.json", f"{site.SITE}openapi.json", f"{site.SITE}.well-known/api-catalog"}
    listed = lambda name: {u for u in re.findall(r"\]\((\S+?)\)", (out / name).read_text()) if u.startswith(site.SITE)}
    home = (out / "index.html").read_text()
    assert apis <= listed("llms.txt") and apis <= listed("llms-full.txt") and "## API" in (out / "llms.txt").read_text()
    assert sitemap[0] == site.SITE and listed("llms-full.txt") - apis == set(sitemap[1:]) and len(sitemap) > len(datasets())
    # llms.txt: the plain pages and where the rest are, none of the leaderboards, methods and datasets
    assert listed("llms.txt") - apis == {f"{site.SITE}{route}/" for route in site.PLAIN} | {f"{site.SITE}llms-full.txt"}
    for url in sitemap[1:]:
        path = url[len(site.SITE):]
        assert (out / path / "index.html").is_file() and f'href="{path}"' in home, url
        # and in Markdown beside it, for a reader that asks for it (web/worker.mjs), its links whole
        assert (out / path / "index.md").read_text().startswith(("# ", "[")) and "](../" not in (out / path / "index.md").read_text(), url
        plain = (out / path / "index.html").read_text()  # no script there to keep a favorite, a tick to compare, a search by name
        assert '<button class="star"' not in plain and "data-script" not in plain, url


def test_a_synthesis_method_applies_from_its_source_to_its_target_only(monkeypatch):
    """A model of MR to CT makes no MR of an MR: source and target must be the dataset's, in that order."""
    methods = {"mrct": {"task": "synthesis", "modalities": ["mr", "ct"]}, "any": {"task": "synthesis"},
               "seg": {"task": "segmentation", "modalities": ["ct", "mr"]}}
    sets = {"MRCT": {"task": "synthesis", "modalities": ["mr", "ct"], "anatomy": "pelvis"},
            "MRMR": {"task": "synthesis", "modalities": ["mr", "mr"], "anatomy": "brain"},
            "CTMR": {"task": "synthesis", "modalities": ["ct", "mr"], "anatomy": "pelvis"},
            "SegMR": {"task": "segmentation", "modalities": ["mr"], "anatomy": "brain"}}
    monkeypatch.setattr(run, "method_info", methods.__getitem__)
    monkeypatch.setattr(run, "descriptor", sets.__getitem__)
    assert run.applies("mrct", "MRCT") and not run.applies("mrct", "MRMR") and not run.applies("mrct", "CTMR")
    assert run.applies("any", "MRMR") and run.applies("seg", "SegMR")  # no modalities: every dataset; a set for the others


def test_two_neighbours_a_paired_test_cannot_tell_apart_are_tied():
    """A line better on every case is separated from the next; two lines that trade cases are tied, and each could
    hold either of their places. The interval is the t interval of the mean."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 10)
    rows = {"a": 0.9 + noise, "b": 0.7 + noise, "c": 0.7 - noise}
    lines = {(m, "x"): {"cases": 10, "of": 10, "failed": 0, "dice": float(v.mean()), "_cases": {"dice": dict(enumerate(v))}} for m, v in rows.items()}
    board = dict(tables.ranked(lines))
    assert [board[(m, "x")]["places"] for m in "abc"] == [[1, 1], [2, 3], [2, 3]]
    assert sorted(board[(m, "x")]["tied"] for m in "bc") == [False, True]  # the second place is told apart from the first
    assert all("_cases" not in v for v in board.values())


def test_a_result_image_is_the_field_as_rfc5_displacements_and_a_map_with_its_row(monkeypatch, tmp_path):
    """docs/results-format.md: the field on a world-aligned grid over the fixed box, at most 128 a side, float16, its
    components in array order (u_z, u_y, u_x); a label map whole, as a multiscale store; both carry their row."""
    hub(monkeypatch, tmp_path / "hub", {"Pairs": {"anatomy": "brain", "modalities": ["mr", "mr"]}})
    import types
    import zarr
    from fidopt import previews
    fixed = sitk.Image([300, 200, 90], sitk.sitkUInt8)
    fixed.SetSpacing([0.8, 0.8, 2.5]), fixed.SetOrigin([-120.0, 40.0, 7.0])
    fixed.SetDirection(sitk.VersorTransform((0.0, 0.0, 1.0), 0.3).GetMatrix())
    field = sitk.Compose(*[sitk.Image(fixed.GetSize(), sitk.sitkFloat32) + v for v in (1.5, -2.0, 4.0)])
    field.CopyInformation(fixed)
    labels = sitk.Image(fixed.GetSize(), sitk.sitkUInt8)
    labels.CopyInformation(fixed)
    labels[10:200, 20:150, 5:60] = 3
    root = tmp_path
    for name, image in (("DVF.nii.gz", field), ("SEG.nii.gz", labels)):
        sitk.WriteImage(image, str(root / name))
    sitk.WriteImage(fixed, str(root / "fixed.nii.gz"))
    case = types.SimpleNamespace(name="a/b", large=False, fixed=root / "fixed.nii.gz")
    row = {"case": "a/b", "built": "0123abcd", "fidopt": "0.1.0", "date": "2026-10-21"}
    monkeypatch.setenv("FIDOPT_RESULT_IMAGES", str(root / "out"))
    previews.result(row, case, "m", "Pairs", "box", root / "DVF.nii.gz")
    previews.result(row, case, "s", "Pairs", "box", root / "SEG.nii.gz")
    previews.result({**row, "error": "x"}, case, "e", "Pairs", "box", root / "DVF.nii.gz")
    store = zarr.open_group(str(root / "out/box/m/Pairs/a__b/field.ome.zarr"), mode="r")
    u, ome = store["0"][:], store.attrs["ome"]
    assert u.dtype == np.float16 and u.ndim == 4 and u.shape[-1] == 3 and max(u.shape[:3]) == 128, u.shape
    assert np.allclose(u[64, 64, 64], [4.0, -2.0, 1.5]), u[64, 64, 64]  # u_z, u_y, u_x
    assert ome["version"] == "0.6.dev4" and ome["coordinateTransformations"][0]["input"] == "fixed"
    assert store.attrs["fidopt"]["built"] == "0123abcd" and store.attrs["fidopt"]["machine"] == "box"
    seg = zarr.open_group(str(root / "out/box/s/Pairs/a__b/labels.ome.zarr"), mode="r")
    assert seg.attrs["fidopt"]["case"] == "a/b" and seg["0"].shape == (90, 200, 300) and 3 in np.unique(seg["0"][:])  # whole
    assert not (root / "out/box/e").exists()  # a row with an error has no image
    import pytest
    with mock.patch.object(previews.store, "write", side_effect=OSError("disk full")), pytest.raises(OSError):
        previews.result(row, case, "s", "Pairs", "box", root / "SEG.nii.gz")
    assert not (root / "out/box/s/Pairs/a__b").exists()  # a store half written is no image: the case is run again


def test_the_research_board_ranks_every_dataset_of_a_track_the_official_one_the_admitted(monkeypatch, tmp_path):
    """Two boards: the official one on the datasets whose licence admits them, the research one on every dataset."""
    sample_hub(monkeypatch, tmp_path)
    from fidopt import tables
    from fidopt.corpus import admitted
    names = list(tables.tracks())
    for name in names:
        official, research = tables.entered(name), tables.entered(name, research=True)
        assert set(official) <= set(research) and all(map(admitted, official)) and research == tables.tracks()[name]["datasets"]
    assert any(len(tables.entered(name, research=True)) > len(tables.entered(name)) for name in names)


def test_the_documentation_lists_every_command(monkeypatch):
    """The commands page is written from the parser: a command without a group there stops the documentation's build."""
    import runpy
    monkeypatch.setenv("FIDOPT_MACHINE", ""), monkeypatch.setenv("COLUMNS", "")  # the page sets both: given back after
    page = runpy.run_path(str(Path(__file__).parents[1] / "docs" / "conf.py"))["commands"]()
    assert "### fidopt check" in page and "| `--dev` |" in page and "| `DATASET` | a dataset, by its name" in page


def test_a_method_says_what_its_weights_saw_before_it_is_scored_on_test_cases(monkeypatch, tmp_path, capsys):
    import pytest

    from fidopt import check, cli
    hub(monkeypatch, tmp_path, datasets={"Any": {}}, methods={"silent": {"title": "S"}, "clean": {"trained_on": []}, "learnt": {"trained_on": ["Seen"]},
                                        "presets": {"presets": {"said": {"trained_on": []}, "not": {}}}})
    assert [m for m in ("identity", "silent", "clean", "learnt", "presets#said", "presets#not", "elsewhere") if run.undeclared(m)] == ["silent", "presets#not"]
    assert not check.trained_on("silent") and check.trained_on("clean") and check.trained_on("learnt")
    assert "Seen (never run there)" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["fidopt", "run", "silent", "Any", "--machine", "m"])
    with pytest.raises(SystemExit, match="trained_on"):
        cli.main()


def test_a_revision_of_the_corpus_is_listed_once(tmp_path, monkeypatch):
    """The corpus is read at every command: a revision is fetched as far as knowing its datasets takes (its root's files
    and each descriptor), a dataset's other files when it is first used, never its cases; a revision fetched is not
    listed again; one that could not be fetched is, the next time."""
    import huggingface_hub
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile, RepoFolder
    from fidopt import corpus
    snapshot, listed, fetched = tmp_path / "snapshots" / "r1", [], []
    hub = {None: [RepoFile(path="screening.json", size=1, oid="0"), RepoFolder(path="D", oid="0")],
           "D": [RepoFile(path="D/dataset.json", size=1, oid="0"), RepoFile(path="D/prepare.py", size=1, oid="0"),
                 RepoFolder(path="D/alignment", oid="0"), RepoFolder(path="D/development", oid="0")],
           "D/alignment": [RepoFile(path="D/alignment/p.tfm", size=1, oid="0")]}

    def download(repo, path, repo_type, revision=None):
        fetched.append(path)
        (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / path).touch()
        return str(snapshot / path)

    def tree(self, repo, path=None, repo_type=None, revision=None, recursive=False):
        listed.append(path)
        if path == "broken":
            raise OSError("offline")
        return hub.get(path, [])
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(HfApi, "list_repo_tree", tree)
    assert corpus._fetch("me/corpus") == snapshot and listed == [None]
    assert sorted(fetched) == [".gitattributes", "D/dataset.json", "screening.json"]  # nothing else of D yet
    assert corpus._fetch("me/corpus") == snapshot and listed == [None]
    corpus._fetch_dataset(snapshot / "D")
    assert listed == [None, "D", "D/alignment"] and (snapshot / "D" / "alignment" / "p.tfm").exists()
    assert not any(path.startswith("D/development") for path in fetched)
    corpus._fetch_dataset(snapshot / "D")
    assert listed == [None, "D", "D/alignment"]
    (snapshot / ".fetched").unlink()
    monkeypatch.setattr(HfApi, "list_repo_tree", lambda self, repo, path=None, **_: tree(self, repo, "broken"))
    assert corpus._fetch("me/corpus") == snapshot and not (snapshot / ".fetched").exists()


def test_a_licence_links_its_legal_code_and_says_what_its_terms_ask():
    from fidopt import lint
    assert lint.legal("CC-BY-NC-SA-4.0") == "https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode"
    assert lint.legal("CC-BY-3.0") == "https://creativecommons.org/licenses/by/3.0/legalcode"
    assert lint.legal("CC0-1.0").endswith("publicdomain/zero/1.0/legalcode")
    assert lint.legal("MIT") == "https://spdx.org/licenses/MIT.html"
    info = {"title": "t", "spdx": "CC-BY-SA-4.0", "use": "open", "origin": ["https://www.cancerimagingarchive.net/collection/x/"]}
    with mock.patch.object(lint, "descriptor", lambda name: info):
        text = lint.licence("x")
    assert "same licence" in text and "Cancer Imaging Archive" in text


def test_a_refusal_says_its_reason(monkeypatch):
    """A method is refused a dataset with the rule it fails, its training data first among them: the reason a run,
    a tuning and a check give."""
    from fidopt import run
    monkeypatch.setattr(run, "method_info", {"seen": {"task": "segmentation", "trained_on": ["D"]}, "ct": {"task": "segmentation", "modalities": ["ct"]}}.__getitem__)
    monkeypatch.setattr(run, "descriptor", lambda d: {"task": "segmentation", "modalities": ["mr"], "anatomy": "abdomen"})
    assert "trained on D" in run.refusal("seen", "D") and run.refusal("seen", "E") is None
    assert run.refusal("ct", "D") == "it takes ct and D holds mr" and not run.applies("ct", "D")


def test_a_case_not_built_is_refused_before_a_method_runs(monkeypatch, tmp_path):
    """A case asked for that is not under FIDOPT_DATA is refused, saying whether it is no case of the dataset, a
    development case fidopt get builds, or a test case the corpus repository keeps built."""
    import pytest
    from fidopt import corpus
    (tmp_path / "D" / "t1").mkdir(parents=True)
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    monkeypatch.setattr(corpus, "descriptor", lambda d: {"cases": ["t1", "t2"], "development": ["d1"]})
    assert [c.name for c in corpus.present("D", ["t1"])] == ["t1"]
    for names, said in ((["t2"], "corpus repository"), (["d1"], "fidopt get D"), (["nope"], "no such case")):
        with pytest.raises(SystemExit, match=said):
            corpus.present("D", names)


def test_a_build_without_its_source_leaves_the_case_as_it_was(monkeypatch, tmp_path):
    """A --from that lacks a case is refused before any case is touched; a case is replaced only once built whole."""
    import pytest
    from fidopt import build
    case = tmp_path / "data" / "D" / "c1"
    case.mkdir(parents=True)
    (case / "image.nii.gz").write_text("kept")
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(build, "descriptor", lambda d: {"cases": ["c1"], "source": {"layout": {}}, "task": "segmentation"})
    with pytest.raises(SystemExit, match="holds no folder for c1"):
        build.build("D", tmp_path / "missing", None, record=False)
    monkeypatch.setattr(build, "build_case", lambda layout, source, destination: (_ for _ in ()).throw(RuntimeError("stopped")))
    (tmp_path / "source" / "c1").mkdir(parents=True)
    with pytest.raises(RuntimeError):
        build.build("D", tmp_path / "source", None, record=False, nifti=True)
    assert (case / "image.nii.gz").read_text() == "kept"


def test_the_hubs_copy_of_a_dataset_is_never_written(monkeypatch, tmp_path):
    """A dataset read from the hub (the cache) is refused to a command that writes its folder; a local copy is not."""
    import pytest
    from fidopt import corpus
    hub, local = tmp_path / "hub" / "D", tmp_path / "local" / "E"
    for here in (hub, local):
        here.mkdir(parents=True)
    monkeypatch.setattr(corpus, "folder", {"D": hub, "E": local}.__getitem__)
    monkeypatch.setitem(corpus._FETCHED, hub.parent, "rev")
    with pytest.raises(SystemExit, match="read from the hub"):
        corpus.writable("D")
    assert corpus.writable("E") == local


def test_a_failure_is_said_by_its_first_exception(tmp_path):
    """The reason of a run that returned nothing: the log's first exception, the cause a wrapper's own error follows."""
    from fidopt import run
    log = tmp_path / "out.log"
    log.write_text("loading\nModuleNotFoundError: No module named 'fire'\nTraceback\nsubprocess.CalledProcessError: exit 1\n")
    assert run._failed({}, 1, log, 10, "segmentation", "SEG")[0]["error"] == \
        "ModuleNotFoundError: No module named 'fire' | subprocess.CalledProcessError: exit 1"
