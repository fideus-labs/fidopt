"""The contracts a change can break, without the corpus and without a GPU: `python -m pytest tests/test_contracts.py`."""
import argparse
import contextlib
import fcntl
import gzip
import importlib.util
import io
import json
import os
import platform
import re
import runpy
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import tomllib
import types
from pathlib import Path
from unittest import mock

import dask.array as da
import huggingface_hub
import numpy as np
import psutil
import pytest
import SimpleITK as sitk
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile, RepoFolder
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

import reference_scorer as score  # the reference scorer the rows of KonfAI are checked against
from conftest import APP, SAMPLE, boarded, described, hub, local_hub, manifest, methods_in, sample_hub, scripted
from fidopt.corpus import build, fields, large, lint, store, structures
from fidopt.run import check, previews, prompted
from fidopt import cli, corpus, evaluation, run, site
from fidopt.boards import published, tables
from fidopt.corpus import Case, admitted, descriptor, restriction
from fidopt.run import work_folder


def grid(size=(20, 24, 28)) -> sitk.Image:
    """An oblique, anisotropic grid: a convention that only holds on an identity direction fails on it."""
    image = sitk.Image(size, sitk.sitkFloat32)
    image.SetSpacing((0.7, 1.1, 2.5))
    image.SetOrigin((-40.0, 25.0, 10.0))
    image.SetDirection(Rotation.from_rotvec([0.2, -0.3, 0.4]).as_matrix().ravel().tolist())
    return image


@contextlib.contextmanager
def faked(tmp_path, error="x", info=None, built=lambda case: "b"):
    """run.run on dataset X of descriptor ``info``, its cases built as ``built`` says, each produced by a stand-in that
    fails with ``error``: the names of the cases it produced, in order."""
    ran = []
    fake = types.SimpleNamespace(output="DVF.mha", produce=lambda method, case, *rest: ran.append(case.name) or ({"error": error}, None))
    with mock.patch.dict(os.environ, FIDOPT_RESULTS=str(tmp_path), FIDOPT_WORK=str(tmp_path)), \
            mock.patch.object(run, "refusal", lambda *a: None), mock.patch.object(run, "descriptor", lambda d: info or {}), \
            mock.patch.object(run, "of", lambda info: fake), mock.patch.object(run, "built", built), \
            mock.patch.object(run, "present", lambda d, names: [Case("X", name, tmp_path / "X" / name) for name in names]):
        os.environ.pop("FIDOPT_RESULT_IMAGES", None)
        yield ran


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


def test_the_jacobian_is_that_of_the_physical_map():
    fixed = grid()
    gradient = np.array([[0.10, 0.02, 0.0], [0.0, -0.05, 0.03], [0.01, 0.0, 0.20]])  # u(x) = gradient x
    k, j, i = np.indices(fixed.GetSize()[::-1])
    to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
    x = np.stack([i, j, k], -1) @ to_world.T + fixed.GetOrigin()
    field = sitk.GetImageFromArray((x @ gradient.T).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    assert np.allclose(score.jacobian(field)[2:-2, 2:-2, 2:-2], np.linalg.det(np.eye(3) + gradient), atol=1e-3)


def test_a_learn2reg_file_is_read_as_the_same_field(monkeypatch, tmp_path):
    fixed = grid((8, 9, 10))
    rng = np.random.default_rng(0)
    field = sitk.GetImageFromArray(rng.standard_normal((10, 9, 8, 3)).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    store.write(fixed, f"{tmp_path}/fixed.ome.zarr")
    voxels = score.to_voxels(field).astype(np.float32)  # [i, j, k, 3]
    stacked = sitk.JoinSeries([sitk.GetImageFromArray(np.ascontiguousarray(voxels[..., c].transpose(2, 1, 0)))
                               for c in range(3)])  # the 4D file a Learn2Reg submission is
    sitk.WriteImage(stacked, f"{tmp_path}/a.nii.gz")
    monkeypatch.setattr(run, "descriptor", lambda dataset: {})  # a registration dataset
    row, read = run.submitted(Case("x", "a", tmp_path), tmp_path, voxels=True)
    assert not row and np.allclose(sitk.GetArrayFromImage(read), sitk.GetArrayFromImage(field), atol=1e-4)
    assert "error" in run.submitted(Case("x", "missing", tmp_path), tmp_path, voxels=True)[0]
    huge = sitk.GetImageFromArray(sitk.GetArrayFromImage(field).astype(float) * 1e40, isVector=True)  # infinities once in float32
    huge.CopyInformation(fixed)
    sitk.WriteImage(huge, f"{tmp_path}/a.nii.gz")
    assert all("non-finite" in run.submitted(Case("x", "a", tmp_path), tmp_path, voxels=voxels)[0]["error"] for voxels in (True, False))
    flat = sitk.Image(8, 9, sitk.sitkFloat32)  # in 2D, [i, j, 2]
    flat.SetSpacing((0.5, 2.0))
    shutil.rmtree(tmp_path / "fixed.ome.zarr"), store.write(flat, f"{tmp_path}/fixed.ome.zarr")
    sitk.WriteImage(sitk.JoinSeries([sitk.Image(8, 9, sitk.sitkFloat32) + v for v in (1.0, 3.0)]), f"{tmp_path}/a.nii.gz")
    row, read = run.submitted(Case("x", "a", tmp_path), tmp_path, voxels=True)
    assert not row and read[4, 4] == (0.5, 6.0)


def test_a_result_computed_elsewhere_takes_a_name_of_its_own(monkeypatch, tmp_path, capsys):
    hub(monkeypatch, tmp_path, {"Any": {}})
    for name in ("", "identity"):
        monkeypatch.setattr(sys, "argv", ["fidopt", "score", name, "Any", "--outputs", str(tmp_path)])
        with pytest.raises(SystemExit):
            cli.main()
        assert "a name of its own" in capsys.readouterr().err


def test_the_corpus_rigid_moves_image_labels_and_landmarks_together(tmp_path):
    """After the alignment, what was at the landmark y of the moving image is at the new landmark, in the image and
    in the labels, which keep their own grid and every voxel: only their headers moved."""
    fixed = grid((24, 26, 28))
    transform = sitk.Euler3DTransform(fixed.TransformContinuousIndexToPhysicalPoint([12, 13, 14]), 0.1, -0.05, 0.08, (3.0, -2.0, 1.5))
    y = np.array(transform.TransformPoint(fixed.TransformContinuousIndexToPhysicalPoint([11, 12, 13])))  # where the blob is
    spacing, center = np.array([1.0, 0.9, 1.2]), np.array([14, 15, 13])
    array = np.zeros((30, 30, 30), np.float32)
    array[center[2] - 2:center[2] + 3, center[1] - 2:center[1] + 3, center[0] - 2:center[0] + 3] = 100
    blob = sitk.GetImageFromArray(array)
    blob.SetSpacing(spacing.tolist())  # a moving image on its own grid
    blob.SetOrigin((y - center * spacing).tolist())
    (tmp_path / "truth").mkdir()
    store.write(fixed, f"{tmp_path}/fixed.ome.zarr")
    store.write(blob, f"{tmp_path}/moving.ome.zarr")
    store.write(sitk.Cast(blob > 50, sitk.sitkUInt8), f"{tmp_path}/truth/moving_labels.ome.zarr")
    np.savetxt(f"{tmp_path}/truth/moving_landmarks.csv", [y], delimiter=",")
    build.place(tmp_path, transform)
    image, labels = store.read(f"{tmp_path}/moving.ome.zarr"), store.read(f"{tmp_path}/truth/moving_labels.ome.zarr")
    point = np.loadtxt(f"{tmp_path}/truth/moving_landmarks.csv", delimiter=",")
    assert image.GetSize() == blob.GetSize() and np.array_equal(sitk.GetArrayFromImage(image), array)  # nothing resampled
    assert np.allclose(transform.TransformPoint(point.tolist()), y, atol=1e-6)  # T(new landmark) = old landmark
    for volume in (image, labels):  # the blob's center, voxel (14, 15, 13), is at the new landmark: exact, to the header's float32
        assert np.linalg.norm(np.array(volume.TransformContinuousIndexToPhysicalPoint(center.astype(float).tolist())) - point) < 1e-4
    store.write(blob, f"{tmp_path}/moving.ome.zarr")
    shear = sitk.AffineTransform(3)
    shear.SetMatrix((1, 0.2, 0, 0, 1, 0, 0, 0, 1))
    with pytest.raises(SystemExit):  # a header holds a rotation and a translation, no more
        build.place(tmp_path, shear)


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
            {"cases": list(off), "anatomy": ["synthetic"], "alignment": "elastix-translation",
             "modalities": ["mr", "mr"], "source": {"layout": layout}}))
        build.build("Start3D", Path(folder) / "source", None, record=True)
        records = json.loads((corpus.folders()[0] / "Start3D" / "alignment" / "checked.json").read_text())
        assert records["far"]["points"] == "landmarks" and records["far"]["start"] == 40 and records["far"]["truth"] == 0
        assert records["far"]["by"] == "elastix-rigid" and np.allclose(records["far"]["correction"], [1, 0, 0, 0, 1, 0, 0, 0, 1, *-off["far"]], atol=0.3)
        assert "correction" not in records["near"]
        case = Path(folder) / "data" / "Start3D" / "test" / "far"
        assert np.allclose(*(np.loadtxt(case / "truth" / f"{side}_landmarks.csv", delimiter=",") for side in ("fixed", "moving")), atol=0.5)
        assert np.allclose(large.read(case / "moving.ome.zarr").GetOrigin(), fixed.GetOrigin(), atol=0.5)
        assert build.verify("Start3D")
        build.build("Start3D", Path(folder) / "source", None, record=False)
        assert build.verify("Start3D")  # the record read, not computed again: the same files
        labels = np.zeros((20, 20, 20), np.uint8)
        labels[5:15, 5:15, 5:15], labels[0:8, 10:18, 10:18] = 1, 2  # 2 touches a face
        store.write(sitk.GetImageFromArray(labels), f"{folder}/labels.ome.zarr")
        assert list(build._centroids(Path(folder) / "labels.ome.zarr")) == [1]


def test_an_mr_head_open_at_the_neck_is_a_whole_body():
    """A head whose bright scalp is a shell open at the neck, darker inside, with a tiny bright spot elsewhere: the
    body is the whole head, filled, not the shell nor the spot."""
    zz, yy, xx = np.mgrid[:60, :64, :64]
    r = np.sqrt(((xx - 32) / 25) ** 2 + ((yy - 32) / 25) ** 2 + ((zz - 34) / 22) ** 2)
    head = np.where((r < 1) & (zz > 8), np.where(r > 0.85, 800.0, 150.0), 5.0)  # scalp bright, brain gray, air dark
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
    which would pull a start from the images' centers away; its transform is fixed point -> moving point, as the
    corpus stores it."""
    zz, yy, xx = np.mgrid[:48, :52, :56]
    inside = ((xx - 28) / 20) ** 2 + ((yy - 24) / 16) ** 2 + ((zz - 24) / 20) ** 2 < 1
    fixed = sitk.GetImageFromArray(np.where(inside, smooth((48, 52, 56)).astype(np.float32) - 200, -1000.0).astype(np.float32))
    fixed.SetSpacing((1.0, 1.1, 0.9)), fixed.SetOrigin((-20.0, 5.0, 3.0))
    center = fixed.TransformContinuousIndexToPhysicalPoint([28.0, 26.0, 24.0])
    for how, known in (("elastix-translation", sitk.TranslationTransform(3, (4.0, -3.0, 2.5))),
                       ("elastix-rigid", sitk.Euler3DTransform(center, 0.12, -0.08, 0.1, (3.0, 2.0, -2.0)))):
        # moved by T, on a field of view that runs 200 voxels further along y, with the table at its far end
        wide = sitk.Image([56, 252, 48], sitk.sitkFloat32)
        wide.SetSpacing(fixed.GetSpacing()), wide.SetOrigin((-20.0, 5.0 - 200 * 1.1, 3.0))
        moving = sitk.Resample(fixed, wide, known.GetInverse(), sitk.sitkLinear, -1000.0)
        table = sitk.GetArrayFromImage(moving)
        table[:, 4:12, :] = 300.0
        moving = sitk.GetImageFromArray(table)
        moving.CopyInformation(wide)
        found = build._elastix_alignment(fixed, moving, how, ["ct", "ct"])
        points = [fixed.TransformContinuousIndexToPhysicalPoint(p) for p in ([10, 10, 10], [40, 30, 20], [20, 45, 40])]
        assert max(np.linalg.norm(np.subtract(found.TransformPoint(p), known.TransformPoint(p))) for p in points) < 0.5, how


def test_the_oriented_start_finds_a_specimen_turned_by_half_a_turn(tmp_path):
    """Two scans of one specimen in a block that fills both fields of view, the moving one turned 180 degrees about z:
    rigid elastix from the unturned start cannot get there, the oriented start (24 axis-aligned rotations, the run
    kept by its densest parts) does."""
    zz, yy, xx = np.mgrid[:40, :40, :40]
    bone = (((xx - 14) / 6) ** 2 + ((yy - 20) / 9) ** 2 + ((zz - 20) / 7) ** 2 < 1) | ((xx > 22) & (xx < 32) & (abs(yy - 12) < 3) & (abs(zz - 26) < 4))
    fixed = sitk.GetImageFromArray(np.where(bone, 1200.0, 0.0).astype(np.float32) + smooth((40, 40, 40)).astype(np.float32) * 0.2)
    center = fixed.TransformContinuousIndexToPhysicalPoint([19.5, 19.5, 19.5])
    known = sitk.Euler3DTransform(center, 0.0, 0.0, np.pi, (0.0, 0.0, 0.0))
    moving = sitk.Resample(fixed, fixed, known.GetInverse(), sitk.sitkLinear, 0.0)
    found = build._elastix_alignment(fixed, moving, "elastix-rigid-oriented", ["ct", "ct"])
    points = [fixed.TransformContinuousIndexToPhysicalPoint(q) for q in ([10, 10, 10], [30, 25, 15], [20, 32, 30])]
    assert max(np.linalg.norm(np.subtract(found.TransformPoint(q), known.TransformPoint(q))) for q in points) < 1.5

def test_the_correlation_start_finds_a_crop_far_off_in_the_headers():
    """Two crops of one textured body, 30 mm apart and with headers that say nothing of it: the cross-correlation
    start gives the translation between them, moving point - fixed point, within a few grid steps (elastix refines
    it: the correlation is not normalized, so it leans toward more overlap)."""
    whole = sitk.GetImageFromArray(smooth((80, 80, 80)).astype(np.float32))
    fixed, moving = whole[10:50, 10:50, 10:50], whole[25:65, 30:70, 20:60]  # x, y, z
    fixed.SetOrigin((0.0, 0.0, 0.0)), moving.SetOrigin((100.0, -40.0, 7.0))
    images = [sitk.Cast(i, sitk.sitkFloat32) for i in (fixed, moving)]
    found = build._correlated(images, [build.body(i, "ct") for i in images])
    # the fixed point at index 25 sits at moving index 10 (x), 5 (y), 15 (z)
    assert np.allclose(found, np.array([100.0 - 15, -40.0 - 20, 7.0 - 10]), atol=1.5), found


def test_a_known_warp_moves_the_truth_exactly(monkeypatch, tmp_path):
    """A pair aligned by construction, then warped: each moving landmark is where the warp sends its fixed point back
    (T(y) = x), and the new moving image shows there what the fixed image shows at x."""
    zz, yy, xx = np.mgrid[:32, :30, :28].astype(np.float32)
    smooth = sitk.GetImageFromArray(100 * np.exp(-((xx - 14) ** 2 + (yy - 15) ** 2 + (zz - 16) ** 2) / 60) + 5)
    smooth.SetSpacing((1.0, 1.1, 0.9))
    (tmp_path / "truth").mkdir()
    store.write(smooth, f"{tmp_path}/fixed.ome.zarr")
    store.write(smooth, f"{tmp_path}/moving.ome.zarr")
    spec = {"amplitude_mm": 3.0, "spacing_mm": 8.0, "points": 25}
    build.warp("x", "a", tmp_path, spec)
    transform = build.warp_transform("x", "a", smooth, spec)  # drawn again from its seed: the same one
    moving = store.read(f"{tmp_path}/moving.ome.zarr")
    x, y = (np.loadtxt(f"{tmp_path}/truth/{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
    assert len(x) == len(y) == 25
    assert np.allclose([transform.TransformPoint(p.tolist()) for p in y], x, atol=1e-3)
    sample = lambda image, p: sitk.Resample(image, sitk.Image([1, 1, 1], sitk.sitkFloat32), sitk.TranslationTransform(3, p.tolist()),
                                            sitk.sitkLinear, 0.0, sitk.sitkFloat32)[0, 0, 0]
    assert max(abs(sample(moving, q) - sample(smooth, p)) for p, q in zip(x, y)) < 2.0


def test_the_draw_follows_the_seed_the_strata_and_leaves_development_out(monkeypatch):
    pool = [f"a{i}" for i in range(14)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(5)] + ["a14", "a15", "a16"]
    spec = {"draw": {"seed": 1, "count": 10, "strata": {"a": [n for n in pool if n[0] == "a"], "b": [n for n in pool if n[0] == "b"],
                                                       "c": [n for n in pool if n[0] == "c"]}}, "development": ["a14", "a15", "a16"]}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: spec)
    drawn = corpus.draw("x", pool)
    assert len(drawn) == 10 and not set(drawn) & set(spec["development"])
    assert [sum(n[0] == k for n in drawn) for k in "abc"] == [5, 3, 2]  # 14, 8 and 5 of 27: 5.2, 3.0 and 1.9
    assert drawn == corpus.draw("x", pool[::-1])                        # the order the pool comes in does not matter
    assert drawn != corpus.draw("y", pool)                              # each dataset has its own draw
    spec["draw"]["strata"] = {"a": ["a*"], "b": ["b*"], "c": spec["draw"]["strata"]["c"]}
    assert corpus.draw("x", pool) == drawn  # a stratum by the beginning of its names, or one by one
    spec["draw"]["strata"]["c"] = ["c*", "b1"]
    with pytest.raises(SystemExit, match="not in one stratum exactly: b1$"):  # a case of two strata would be drawn twice
        corpus.draw("x", pool)
    spec["draw"]["strata"]["c"] = ["c*"]
    # development cases since taken from another split: held out, the draw replays from the descriptor alone
    spec["draw"]["held_out"], spec["development"] = spec["development"], ["t0", "t1"]
    assert corpus.draw("x", pool) == drawn


def test_a_descriptor_being_written_is_refused_in_words(monkeypatch, tmp_path):
    """Development cases asked for before the test cases are drawn, and a descriptor that is not JSON yet, named."""
    hub(monkeypatch, tmp_path, {"Mine": {"draw": {"seed": 1, "count": 10}}})
    monkeypatch.setattr(sys, "argv", ["fidopt", "draw", "Mine", "--from", str(tmp_path), "--development", "3"])
    with pytest.raises(SystemExit, match="Mine has no test case yet"):
        cli.main()
    (tmp_path / "datasets" / "Mine" / "dataset.json").write_text('{"title": "Mine"')
    with pytest.raises(SystemExit, match=r"Mine/dataset.json is not JSON: .*line 1"):
        corpus.descriptor("Mine")


def test_the_corpus_card_is_not_published_by_asking_for_help():
    """The script that commits the corpus's card does nothing but print its help when asked for it."""
    script = Path(__file__).parents[1] / "skills" / "add-dataset" / "scripts" / "hf_card.py"
    said = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=60, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert said.returncode == 0 and "commits to their main branch" in " ".join(said.stdout.split())


def test_more_development_cases_leave_the_test_cases_as_drawn(monkeypatch):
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
    kept = spec["development"][0]                                    # nor one held out since it was drawn
    spec["draw"]["held_out"] = [other, kept]
    assert kept not in corpus.development("x", training, 3)
    spec["draw"]["held_out"] = [other]
    whole = {"draw": {"seed": 1, "count": 3}, "cases": ["s1", "s2", "s3"], "development": []}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: whole)  # a provider's test split taken whole, no strata
    assert corpus.test_split("w", ["s1", "t1", "s2", "s3", "t2"]) == ["s1", "s2", "s3"]
    assert set(corpus.development("w", ["s1", "s2", "s3", "t1", "t2"], 2)) == {"t1", "t2"}


def test_development_cases_come_from_every_stratum_in_proportion(monkeypatch):
    """As the test draw: a stratum of a quarter of the pool gives a quarter of the development cases, not none."""
    pool = [f"a{i}" for i in range(300)] + [f"b{i}" for i in range(100)]
    spec = {"draw": {"seed": 1, "count": 20, "strata": {k: [n for n in pool if n[0] == k] for k in "ab"}}}
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: spec)
    spec["cases"] = corpus.draw("x", pool)
    more = corpus.development("x", pool, 10)
    assert [sum(n[0] == k for n in more) for k in "ab"] == [8, 2] and corpus.draw("x", pool, more) == spec["cases"]


def test_a_development_run_is_scored_apart_and_boarded_on_its_own(monkeypatch, tmp_path):
    """fidopt run --dev runs the development cases, in $FIDOPT_DATA/<dataset>/development, and writes its rows under $FIDOPT_DATA/results, never
    among the benchmark's, running them again each time, whatever an interrupted run kept; fidopt table --dev ranks
    those rows alone. A dataset without development cases, or a test case asked for, is refused."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        root = tmp_path
        repository, dev = root / "repository", root / "data"
        reg = {"title": "r", "anatomy": ["abdomen"], "setting": "x", "modalities": ["ct", "ct"], "alignment": "provider", "origin": [], "license": "CC-BY-4.0",
               "cases": ["t1"], "development": ["d1", "d2"], "source": {"layout": {}},
               "truth": {"labels": {"1": "liver"}, "quality": {"labels": "expert"}}}
        hub(monkeypatch, repository, {"Reg": reg, "Empty": {**reg, "development": []}},
            {"zero": {"title": "z", "summary": "z", "device": "cpu"}})  # a method that writes the zero field
        script = repository / "apps" / "zero" / "run.sh"
        script.write_text(f"#!/bin/sh\nexec '{sys.executable}' -c 'import sys, SimpleITK as s, numpy as n; from fidopt.corpus import store; f = store.read(sys.argv[1]); "
                          "d = s.GetImageFromArray(n.zeros((*f.GetSize()[::-1], 3), n.float32), isVector=True); "
                          "d.CopyInformation(f); s.WriteImage(d, sys.argv[3] + \"/DVF.mha\")' \"$@\"\n")
        script.chmod(0o755)
        fixed = grid((16, 18, 20))
        labels = sitk.Image(fixed.GetSize(), sitk.sitkUInt8)
        labels.CopyInformation(fixed)
        labels[4:10, 5:11, 6:12] = 1
        for name in ("d1", "d2"):
            case = dev / "Reg" / "development" / name
            (case / "truth").mkdir(parents=True)
            for image, path in ((fixed + 100, case / "fixed.ome.zarr"), (fixed + 100, case / "moving.ome.zarr"),
                                (labels, case / "truth" / "fixed_labels.ome.zarr"), (labels, case / "truth" / "moving_labels.ome.zarr")):
                store.write(image, path)
        scripted(monkeypatch, {"zero": script})
        monkeypatch.setattr(tables.published, "rows", lambda dataset, protocol=None: {})
        monkeypatch.setenv("FIDOPT_DATA", str(dev))
        monkeypatch.setenv("FIDOPT_WORK", str(root / "work"))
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
        sitk.WriteImage(constant(fixed, (9.0, 0.0, 0.0)), str(stale / "DVF.mha"))
        with monkeypatch.context() as patched:  # refused before "no registration" is scored for it
            patched.setattr(run, "refusal", lambda method, dataset: "its images are 2D")
            patched.setattr(cli, "on_development", lambda *given: pytest.fail("the cases were prepared first"))
            with pytest.raises(SystemExit, match="does not apply to Reg: its images are 2D"):
                cli.main()
        cli.main()  # the method may have changed: its development cases run again
        zero = {row["case"]: row["dice"] for row in rows}
        assert {row["case"]: row["dice"] for row in json.loads(own.read_text())} == zero
        kept = dev / "results" / "none" / "identity" / "Reg.json"  # nor is the zero field's own run a score kept from an older scorer
        kept.write_text(json.dumps([{**row, "dice": -1.0} for row in rows]))
        monkeypatch.setattr(sys, "argv", ["fidopt", "run", "identity", "Reg", "--dev", "--gpu", "cpu"])
        cli.main()
        assert {row["case"]: row["dice"] for row in json.loads(kept.read_text())} == zero
        # refused: a dataset with no development case, a test case run as a development one, and settings, which are
        # an app's, on development cases
        for argv in (["zero", "Empty", "--dev", "--machine", "m"], ["zero", "Reg", "--case", "t1", "--dev", "--machine", "m"],
                     ["zero", "Reg", "--set", "a=1"], ["identity", "Reg", "--dev", "--set", "a=1"]):
            sys.argv = ["fidopt", "run", *argv]
            with pytest.raises(SystemExit):
                cli.main()
        assert not (dev / "results" / "m" / "zero" / "Empty.json").exists()
        # more development cases, built on this machine from the prepared data: listed beside them, the repository's
        # descriptor untouched, never a test case, and the next development run takes them in
        prepared, described = root / "prepared", (repository / "datasets" / "Reg" / "dataset.json").read_text()
        layout = {"fixed": "fixed.nii.gz", "moving": "moving.nii.gz", "fixed_labels": "truth/fixed_labels.nii.gz",
                  "moving_labels": "truth/moving_labels.nii.gz"}
        for name in ("t1", "d1", "d2", "e1", "e2", "e3", "f1", "f2"):  # NIfTI, as a prepare.py writes it
            (prepared / name / "truth").mkdir(parents=True)
            for file in layout.values():
                sitk.WriteImage(store.read(dev / "Reg" / "development" / "d1" / file.replace(".nii.gz", ".ome.zarr")), str(prepared / name / file))
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps({**json.loads(described), "source": {"layout": layout}}))
        described = (repository / "datasets" / "Reg" / "dataset.json").read_text()
        sys.argv = ["fidopt", "build", "Reg", "--from", str(prepared), "--dev", "--count", "4"]
        cli.main()
        more = corpus.development_cases("Reg")
        assert more[:2] == ["d1", "d2"] and len(more) == 4 and set(more[2:]) < {"e1", "e2", "e3", "f1", "f2"}
        assert all((dev / "Reg" / "development" / name / "fixed.ome.zarr").exists() for name in more)
        assert (repository / "datasets" / "Reg" / "dataset.json").read_text() == described
        sys.argv = ["fidopt", "run", "zero", "Reg", "--dev", "--machine", "m", "--gpu", "cpu"]
        cli.main()
        assert [row["case"] for row in json.loads(own.read_text())] == more
        computed = root / "computed"  # fields computed elsewhere, scored on the development cases too
        computed.mkdir()
        for name in ("d1", "d2"):
            sitk.WriteImage(fields.zero(fixed), str(computed / f"{name}.nii.gz"))
        sys.argv = ["fidopt", "score", "elsewhere", "Reg", "--outputs", str(computed), "--dev"]
        with pytest.raises(SystemExit, match="2 of 4 cases failed: e1, e2"):  # its rows written all the same
            cli.main()
        scored = json.loads((dev / "results" / "submitted" / "elsewhere" / "Reg.json").read_text())
        assert [row["case"] for row in scored] == more and sum("error" in row for row in scored) == 2  # no field for the added
        sys.argv = ["fidopt", "table", "Reg", "--dev", "--json"]
        cli.main()
        with pytest.raises(SystemExit), mock.patch.object(sys, "argv", [*sys.argv, "--track"]):  # a track is the benchmark's
            cli.main()
        printed = out.getvalue().strip().splitlines()[-1]
        # fidopt get does the same from the provider: the dataset's prepare.py lists the pool and fetches the cases. A link,
        # as in the hub's cache, and it reads its descriptor beside itself
        (repository / "datasets" / "Reg" / "prepare.py").symlink_to(root / "blob")
        (root / "blob").write_text(
            '"""\n    python prepare.py --pool OUT\n    python prepare.py RAW OUT [CASE ...]\n"""\nimport shutil, sys\nfrom pathlib import Path\n'
            f"source = Path({str(prepared)!r})\n(Path(__file__).resolve().parent / 'dataset.json').read_text()\n"
            "if sys.argv[1] == '--pool':\n    [(Path(sys.argv[2]) / c.name).mkdir(parents=True) for c in source.iterdir()]\n"
            "else:\n    [shutil.copytree(source / c, Path(sys.argv[2]) / c) for c in sys.argv[3:]]\n")
        fetched = {**json.loads(described), "source": {"layout": layout, "fetch": "RAW OUT"}}
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps(fetched))
        sys.argv = ["fidopt", "get", "Reg", "--count", "5"]
        cli.main()
        grown = corpus.development_cases("Reg")
        assert grown[:4] == more and len(grown) == 5 and (dev / "Reg" / "development" / grown[4] / "fixed.ome.zarr").exists()
        sys.argv = ["fidopt", "build", "Reg", "--from", str(prepared), "--dev", "--count", "3"]
        cli.main()
        assert corpus.development_cases("Reg") == grown  # brought up, never down
        # the cases a method may train on: neither test, development nor named to avoid, into Reg/train
        left = sorted({"e1", "e2", "e3", "f1", "f2"} - set(grown))
        (root / "avoid.txt").write_text(left[0] + "\n")
        sys.argv = ["fidopt", "get", "Reg", "--train", "--avoid", str(root / "avoid.txt")]
        cli.main()
        assert sorted(p.name for p in (dev / "Reg" / "train").iterdir() if p.is_dir()) == left[1:]
        (root / "avoid.txt").write_text(" ".join(left[:2]))  # one more: the case built for it before goes
        cli.main()
        assert sorted(p.name for p in (dev / "Reg" / "train").iterdir() if p.is_dir()) == left[2:]
        (root / "avoid.txt").write_text(f"{left[0]}, {left[1]}")
        with pytest.raises(SystemExit, match=f"named {left[0]},"):  # a slip, not a case left in
            cli.main()
        sys.argv = ["fidopt", "get", "Reg", "--avoid", str(root / "avoid.txt")]
        with pytest.raises(SystemExit, match="which cases --train or --count leaves out"):
            cli.main()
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
    monkeypatch.setattr(corpus, "development_cases", lambda dataset: ["a", "b"])
    monkeypatch.setattr(corpus, "shared", lambda dataset, names: {n: "T/t" for n in names if n == "b"})
    warned = []
    monkeypatch.setattr(corpus, "warn_shared", lambda dataset, names: warned.append(names))
    assert cli.chosen("x", tmp_path, None, False, None, True) == ["a"] and not warned
    assert cli.chosen("x", tmp_path, None, False, None, False) == ["a", "b"] and warned  # warned of, kept


def test_a_result_computed_elsewhere_is_read_whatever_the_task(monkeypatch, tmp_path):
    """fidopt score reads <case>.nii.gz for every task (a case <pair>/<side> as <pair>__<side>): a label map in the
    dataset's ids, a synthetic image, each on the case image's grid. A missing or unreadable file, a map with
    fractional values or a result off the grid is a failed case."""
    root = tmp_path
    image = grid((8, 9, 10)) + 1
    store.write(image, str(root / "image.ome.zarr"))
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
    whole = (out / "pair__side.nii.gz").read_bytes()  # ITK reads what is left of a file, and 0 for the rest
    for hurt in (whole[:len(whole) // 2], whole[:-8] + bytes([whole[-8] ^ 1]) + whole[-7:]):  # cut short; one bit of its checksum
        (out / "pair__side.nii.gz").write_bytes(hurt)
        assert "cut short or damaged" in run.submitted(case, out, False)[0]["error"]
    sitk.WriteImage(sitk.Compose(labels, labels), str(out / "pair__side.nii.gz"))
    assert "2 channels, a label map has one" in run.submitted(case, out, False)[0]["error"]
    sitk.WriteImage(labels * 0.3, str(out / "pair__side.nii.gz"))
    assert "not a label map" in run.submitted(case, out, False)[0]["error"]
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"task": "synthesis"})
    (target := case.folder / case.files["target"]).parent.mkdir(parents=True, exist_ok=True)
    store.write(image, str(target))
    assert run.submitted(case, out, False)[0] == {}  # a synthetic image may hold any finite value
    sitk.WriteImage(sitk.Compose(image, image), str(out / "pair__side.nii.gz"))
    assert "2 channels for the target's 1" in run.submitted(case, out, False)[0]["error"]
    sitk.WriteImage(grid((8, 9, 11)), str(out / "pair__side.nii.gz"))
    assert "error" in run.submitted(case, out, False)[0]
    moved = image + 0
    moved.SetOrigin([o + 100 for o in image.GetOrigin()])  # the right size and spacing, 100 mm away
    sitk.WriteImage(moved, str(out / "pair__side.nii.gz"))
    assert "origin" in run.submitted(case, out, False)[0]["error"]
    holed = sitk.Cast(image, sitk.sitkFloat32)
    holed[1, 1, 1] = float("nan")  # which ITK reads as 0 in a NIfTI file
    sitk.WriteImage(holed, str(out / "pair__side.nii.gz"))
    for task in ("synthesis", "segmentation"):
        monkeypatch.setattr(run, "descriptor", lambda dataset, task=task: {"task": task})
        assert "non-finite" in run.submitted(case, out, False)[0]["error"]
    huge = sitk.Cast(image, sitk.sitkFloat64)
    huge[1, 1, 1] = 1e40  # an infinity once in float32, the type an image is scored in
    sitk.WriteImage(huge, str(out / "pair__side.nii.gz"))
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"task": "synthesis"})
    assert "non-finite" in run.submitted(case, out, False)[0]["error"]
    header = bytearray(gzip.decompress((out / "pair__side.nii.gz").read_bytes()))
    scaled = header[:112] + struct.pack("<2f", 1e-10, 0.0) + header[120:]  # the same file, its values 1e10 times smaller
    (out / "pair__side.nii.gz").write_bytes(gzip.compress(bytes(scaled)))
    assert run.submitted(case, out, False)[0] == {}
    for start in (float("inf"), 0.0):  # where the voxels start, which ITK takes as after the header
        header[108:112] = struct.pack("<f", start)
        (out / "pair__side.nii.gz").write_bytes(gzip.compress(bytes(header)))
        assert "non-finite" in run.submitted(case, out, False)[0]["error"]
    (out / "pair__side.nii.gz").write_bytes(b"not an image")  # a failed case, not a failed scoring run
    assert "error" in run.submitted(case, out, False)[0]
    # a label map holds whole numbers, 0 or more, within int32's range, whatever its type
    flaw = corpus.label_map_flaw
    assert flaw(np.array([0, 2**31 - 1], np.uint64)) is None and flaw(np.array([2.0, 7.0])) is None
    assert flaw(np.array([3, 2**31], np.uint64)) and flaw(np.array([np.inf], np.float32))
    assert "negative" in flaw(np.array([0, -1, 4], np.int16))  # -1 for "outside" would take the name of the last label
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


def test_a_run_with_no_result_on_any_case_asked_for_records_nothing(tmp_path):
    """Its rows stay as they were and it says why; a development run stops at the same failure on its first three
    cases; results computed elsewhere with no file of any case are refused before anything is scored."""
    with faked(tmp_path, "bad --gpu") as ran:
        rows = tmp_path / "box" / "m" / "X.json"
        rows.parent.mkdir(parents=True)
        good = [{"case": "a", "built": "b", "tre": 1.0}]
        rows.write_text(json.dumps(good))
        with pytest.raises(run.NothingRecorded, match="failed on every case, nothing recorded: bad --gpu"):
            run.run("m", "X", ["a"], "cpu", "box", 1.0, again=True)
        ran.clear()
        with pytest.raises(run.NothingRecorded, match="the same failure on the first three cases"):
            run.run("m", "X", ["b", "c", "d", "e"], "cpu", "box", 1.0, again=True)
        assert json.loads(rows.read_text()) == good and ran == ["b", "c", "d"]
        with pytest.raises(SystemExit, match="no file of X's cases in"):
            run.run("m", "X", ["a"], "cpu", "box", 0, source=tmp_path / "empty", again=True)


def test_a_command_that_leaves_a_case_failed_writes_the_rows_and_exits_with_an_error(tmp_path, monkeypatch):
    with faked(tmp_path) as ran:
        run.of(None).produce = lambda method, case, work, *rest: ran.append(case.name) or (
            {"error": "out of memory"} if case.name == "b" else (work / "DVF.mha").touch() or {}, None)
        run.of(None).evaluate = lambda dataset, outputs, gpu: ({case: {"tre": 1.0} for case in outputs}, "")
        path, lost = run.run("m", "X", ["a", "b"], "cpu", "box", 1.0)
        assert lost == "1 of 2 cases failed: b" and ["error" in row for row in json.loads(path.read_text())] == [False, True]
        assert run.run("m", "X", ["a"], "cpu", "box", 1.0, again=True)[1] == ""  # the cases asked for only
        monkeypatch.setattr(run, "undeclared", lambda method: False)
        monkeypatch.setattr(run, "method_info", lambda method: {})
        monkeypatch.setattr(corpus, "warn_exposed", lambda dataset: None)
        monkeypatch.setattr(cli, "dataset_name", str)
        monkeypatch.setattr(sys, "argv", ["fidopt", "run", "m", "X", "--case", "a", "--case", "b", "--machine", "box", "--gpu", "cpu"])
        ran.clear()
        with pytest.raises(SystemExit, match="1 of 2 cases failed: b"):
            cli.main()
        assert ran == ["b"]  # the failed case is tried again, the other kept
        def stopped(*_, protocol, **__):
            if protocol == "clicks":
                return path, "1 of 2 cases failed: b"
            raise run.NothingRecorded("nothing recorded")
        monkeypatch.setattr(run, "run", stopped)
        monkeypatch.setattr(prompted, "protocols", lambda method: ["clicks", "text"])  # what each protocol lacks is said
        with pytest.raises(SystemExit, match="^clicks: 1 of 2 cases failed: b\ntext: nothing recorded$"):
            cli.main()


def test_a_tuned_run_hands_its_settings_to_the_app_after_those_its_app_json_gives(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path, methods={"me/Apps:A": {"set": ["base=1"]}})
    monkeypatch.setenv("FIDOPT_SET", "a=1\nb=2\n")
    assert run.command("me/Apps:A")[1] == {"FIDOPT_APP": "me/Apps:A", "FIDOPT_APP_SET": "base=1\na=1\nb=2"}
    made = {"case": "c", "built": "b", "app": "r:A", "app_revision": "1", "konfai": "1.9.0"}
    assert run.reusable(made, "b", {}, {"app": "r:A", "app_revision": "1", "konfai": "1.9.0"})
    assert not run.reusable(made, "b", {}, {"app": "r:A", "app_revision": "2", "konfai": "1.9.0"})  # the app republished since
    assert not run.reusable(made, "b", {}, {"app": "r:A", "app_revision": "1", "konfai": "1.9.1"})
    assert not run.reusable(made | {"error": "out of memory"}, "b", {}, {"app": "r:A"})  # a failed case is tried again


def test_a_run_interrupted_under_other_settings_is_not_resumed():
    plain = work_folder("m", "me/Apps:A#b", "d", {})
    assert plain == "m__me--Apps--A--b__d" and "#" not in work_folder("m", "me/Apps:A#b", "d", {"set": ["a=1"]})
    assert work_folder("m", "x", "d", {"set": ["a=1"]}) != work_folder("m", "x", "d", {"set": ["a=2"]})


def test_development_pairs_grow_beside_the_cases_and_the_descriptor_stays(monkeypatch, tmp_path):
    monkeypatch.setattr(corpus, "development", lambda dataset, pool, count, avoid, have: [*have, *sorted(set(pool) - set(have))][:count])
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: {"development": ["a"]})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    source = tmp_path / "source"
    for name in "abc":
        (source / name).mkdir(parents=True)
    assert corpus.development_cases("x") == ["a"]
    names = corpus.grow("x", source, 2)
    assert names == ["a", "b"] and corpus.development_cases("x") == ["a"]  # not listed until they are built
    corpus.keep("x", names)  # on a fresh root, nothing built yet
    assert corpus.development_cases("x") == ["a", "b"]
    corpus.keep("x", ["a", "c"])  # brought up before, the descriptor's order aside: kept, never redrawn nor cut
    assert corpus.grow("x", source, 1) == ["a", "c"] and corpus.grow("x", source, 3) == ["a", "c", "b"]


def test_a_case_kept_to_train_on_never_becomes_a_development_case(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(corpus, "descriptor", lambda dataset: {"cases": ["t"], "development": ["a"]})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    for name in "abc":
        (tmp_path / "source" / name).mkdir(parents=True)
    (tmp_path / "x" / "train" / "b").mkdir(parents=True)
    assert corpus.grow("x", tmp_path / "source", 3) == ["a", "c"]
    assert "2 development cases, the most" in (said := capsys.readouterr().out) and "the 1 in" in said and "left to training" in said


def color_image(size=(64, 48)) -> sitk.Image:
    """A 2D color photograph on an oblique, anisotropic grid: a bright disc on black, three 8-bit components a pixel."""
    yy, xx = np.mgrid[:size[1], :size[0]]
    disc = 200.0 * (((xx - size[0] / 2) / (0.4 * size[0])) ** 2 + ((yy - size[1] / 2) / (0.4 * size[1])) ** 2 < 1)
    image = sitk.GetImageFromArray(np.stack([disc, 0.6 * disc, 0.3 * disc], -1).astype(np.uint8), isVector=True)
    image.SetSpacing((0.5, 0.8))
    image.SetOrigin((3.0, -2.0))
    image.SetDirection(Rotation.from_rotvec([0, 0, 0.3]).as_matrix()[:2, :2].ravel().tolist())
    return image


def test_every_channel_of_an_image_is_read_in_the_type_asked_for(tmp_path):
    sitk.WriteImage(image := color_image(), str(tmp_path / "color.nii.gz"))
    read = store.read(tmp_path / "color.nii.gz", sitk.sitkFloat32)
    assert read.GetPixelID() == sitk.sitkVectorFloat32 and np.array_equal(sitk.GetArrayFromImage(read), sitk.GetArrayFromImage(image))
    assert np.allclose(read.GetSpacing(), image.GetSpacing()) and np.allclose(read.GetDirection(), image.GetDirection())


def test_a_case_is_staged_where_no_link_is_allowed(monkeypatch, tmp_path):
    """Windows refuses a link to who is no administrator: the image is then copied, a store or a MetaImage."""
    def refused(*_): raise OSError("a required privilege is not held by the client")
    monkeypatch.setattr(Path, "symlink_to", refused)
    for name, write in (("image.ome.zarr", store.write), ("image.mha", sitk.WriteImage)):
        write(color_image(), str(tmp_path / name))
        evaluation._stage(tmp_path / name, tmp_path / "Cases" / name / "P000", "FIXED")
    assert np.array_equal(sitk.GetArrayFromImage(store.read(tmp_path / "Cases" / "Stores" / "P000" / "FIXED.ome.zarr")), sitk.GetArrayFromImage(color_image())) \
        and (tmp_path / "Cases" / "image.mha" / "P000" / "FIXED.mha").read_bytes() == (tmp_path / "image.mha").read_bytes()


def test_konfai_scores_a_2d_case_as_the_reference_scorer_does(monkeypatch, tmp_path):
    """A color 2D case with a field that folds: KonfAI's rows equal score.py's on every measure, and the landmark error
    is the one the field was built to leave (an 8 mm sine along the first index axis, landmarks on voxel centers)."""
    folder = tmp_path
    (folder / "truth").mkdir()
    fixed = color_image()
    store.write(fixed, str(folder / "fixed.ome.zarr"))
    labels = np.zeros((48, 64), np.uint8)
    labels[10:30, 12:40], labels[32:44, 20:50] = 1, 2
    shift = np.array([1.5, -2.4])
    fixed_labels = sitk.GetImageFromArray(labels)
    fixed_labels.CopyInformation(fixed)
    store.write(fixed_labels, str(folder / "truth" / "fixed_labels.ome.zarr"))
    store.write(sitk.Resample(fixed_labels, fixed, sitk.TranslationTransform(2, (-shift).tolist()), sitk.sitkNearestNeighbor),
                    str(folder / "truth" / "moving_labels.ome.zarr"))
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
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"labels": {"1": "", "2": "", "9": "in no map: left out"}}})
    row = evaluation.evaluate_registration("x2d", {case: folder / "DVF.nii.gz"})[0]["a"]
    reference = score.score(case, field)
    for key in ("dice", "dice_before", "hd95", "labels_lost", "landmarks", "tre", "tre_before", "tre_p95", "sdlogj",
                "sdlogj_body", "folds", "folds_body"):
        assert np.isclose(row[key], reference[key], rtol=1e-6, atol=1e-5), (key, row[key], reference[key])
    assert row["per_label"] == reference["per_label"] and row["folds"] > 0.05  # the sine folds a quarter of the columns
    assert np.isclose(row["tre"], np.mean([abs(bump[i]) for i, _ in index]), atol=1e-5)
    assert np.isclose(row["tre_before"], np.linalg.norm(shift)) and 0 < row["folds_body"] < 1
    assert np.isclose(row["rtre"], row["tre"] / np.linalg.norm(np.multiply((64, 48), (0.5, 0.8))))


def test_a_case_konfai_leaves_out_is_a_failure_that_says_why(monkeypatch, tmp_path):
    """KonfAI scores the cases it can read and ends well: a case that lacks the landmarks the others have, or whose field
    it cannot read, is a failed row, never one without a measure that passes for a good one."""
    image = sitk.Image([24, 20, 16], sitk.sitkUInt8) + 1
    outputs = {}
    for name in ("whole", "bare", "broken"):
        (tmp_path / name / "truth").mkdir(parents=True)
        store.write(image, tmp_path / name / "fixed.ome.zarr")
        if name != "bare":
            for side in ("fixed", "moving"):
                np.savetxt(tmp_path / name / "truth" / f"{side}_landmarks.csv", [[3.0, 4.0, 5.0]], delimiter=",")
        sitk.WriteImage(fields.zero(image), str(tmp_path / name / "DVF.nii.gz"))
        outputs[Case("x", name, tmp_path / name)] = tmp_path / name / "DVF.nii.gz"
    staged = evaluation.stage

    def stage(case, field, folder):
        staged(case, field, folder)
        if case.name == "broken":
            os.truncate(folder / "DVF.mha", 1000)

    monkeypatch.setattr(evaluation, "stage", stage)
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {})
    rows = evaluation.evaluate_registration("x", outputs)[0]
    assert rows["whole"]["tre"] == 0 and "error" not in rows["whole"]
    assert "lacks a group" in rows["bare"]["error"] and rows["broken"].keys() == {"error"}, rows


def test_the_geometry_of_a_case_stands_for_its_image(tmp_path):
    """A field made from the grid alone is the one made from the image, and the channels are counted without the voxels."""
    image = sitk.GetImageFromArray(np.zeros((6, 7, 8, 3), np.uint8), isVector=True)
    image.SetSpacing((0.7, 1.1, 2.3)), image.SetOrigin((-3.5, 1.25, 40.0)), image.SetDirection(sitk.Euler3DTransform((0, 0, 0), 0.1, -0.2, 0.3).GetMatrix())
    store.write(image, tmp_path / "a.ome.zarr")
    sitk.WriteImage(image, str(tmp_path / "a.mha"))
    for path in (tmp_path / "a.ome.zarr", tmp_path / "a.mha"):
        assert store.same(fields.zero(store.geometry(path)), fields.zero(store.read(path))) and store.channels(path) == 3
    store.write(sitk.VectorIndexSelectionCast(image, 0), tmp_path / "b.ome.zarr")
    assert store.channels(tmp_path / "b.ome.zarr") == 1


def test_a_label_at_the_border_is_carried_as_itk_resamples(monkeypatch, tmp_path):
    """A field that reads less than half a voxel outside the moving map finds its border label there, not background."""
    (tmp_path / "truth").mkdir()
    full = sitk.Image([24, 20, 16], sitk.sitkUInt8) + 1
    for name in ("fixed", "truth/fixed_labels", "truth/moving_labels"):
        store.write(full, str(tmp_path / f"{name}.ome.zarr"))
    field = sitk.GetImageFromArray(np.full((16, 20, 24, 3), 0.4, np.float32), isVector=True)
    sitk.WriteImage(field, str(tmp_path / "DVF.nii.gz"))
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {})
    case = Case("x", "a", tmp_path)
    assert evaluation.evaluate_registration("x", {case: tmp_path / "DVF.nii.gz"})[0]["a"]["dice"] == score.score(case, field)["dice"] == 1


def test_a_mask_goes_to_an_app_that_declares_an_input_for_it(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path, {"Seg": {"task": "segmentation", "cases": ["t"], "modalities": ["ct"]}, "Reg": {"cases": ["t"], "modalities": ["ct", "ct"]}})
    given = []
    (log := tmp_path / "log").write_text("")
    monkeypatch.setattr(run, "_launch", lambda method, inputs, *a: given.append(inputs[-1]) or (1, {}, log))
    monkeypatch.setattr(run, "_manifest", lambda method: tmp_path / f"{method}.json")
    monkeypatch.setattr(run, "method_info", lambda method: {})
    case = types.SimpleNamespace(dataset="Seg", image=tmp_path / "image.ome.zarr", mask=tmp_path / "mask.ome.zarr")
    for name, inputs in (("one", {"Volume": {}}), ("two", {"Volume": {}, "Mask": {}})):
        (tmp_path / f"{name}.json").write_text(json.dumps({"inputs": inputs}))
        run._on_image(name, case, tmp_path / "work", "cpu", 1, ["ct"], "label map", "SEG.nii.gz")
    assert given == ["", str(case.mask)]
    monkeypatch.setattr(run.store, "geometry", lambda path: None)
    pair = types.SimpleNamespace(dataset="Reg", large=False, fixed="f", moving="m", fixed_mask="fm", moving_mask="mm")
    for name, inputs in (("pair", ("Fixed", "Moving")), ("masks", ("Fixed", "Moving", "FixedMask", "MovingMask"))):
        (tmp_path / f"{name}.json").write_text(json.dumps({"inputs": dict.fromkeys(inputs, {})}))
        run.register(name, pair, tmp_path / "work", "cpu", 1)
    assert given[2:] == ["", "mm"]


def test_a_check_and_a_session_need_this_host_s_python_a_contained_run_the_image_s(monkeypatch, tmp_path):
    """FIDOPT_CONTAINER contains a run alone: what runs on this host says fidopt setup when its Python is missing. A
    contained run fetches nothing for an app the folder does not hold, and is given it at the commit its row names."""
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path))
    monkeypatch.setenv("FIDOPT_CONTAINER", "image")
    monkeypatch.setattr(run, "command", lambda method: ([str(tmp_path / "no-python"), "app.py"], {"FIDOPT_APP": method}))
    with pytest.raises(SystemExit, match="fidopt setup"):
        run.started("me/Apps:X", "cpu")
    monkeypatch.setattr(run, "commit", lambda app: "c0")
    assert run.started("me/Apps:X#p", "cpu", "image")[1]["FIDOPT_APP"] == "me/Apps@c0:X#p"


def test_a_case_stored_as_ome_zarr_is_the_same_image_and_scores_the_same(monkeypatch, tmp_path):
    """An oblique volume, a color image and a label map come back from their stores voxel for voxel, with their type
    and geometry; a label map's coarser levels hold labels and sit where the image is; and a case scores from them."""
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
        store.write(image, folder / f"{name}.ome.zarr")
        assert store.same(store.read(folder / f"{name}.ome.zarr"), image)
    points = np.array([fixed.TransformIndexToPhysicalPoint(p) for p in [(20, 15, 10), (100, 60, 40), (140, 80, 65)]])
    np.savetxt(folder / "truth" / "fixed_landmarks.csv", points, delimiter=",")
    np.savetxt(folder / "truth" / "moving_landmarks.csv", points + shift, delimiter=",")
    field = sitk.GetImageFromArray(np.broadcast_to(np.float32(shift) / 2, (70, 90, 150, 3)).copy(), isVector=True)
    field.CopyInformation(fixed)
    sitk.WriteImage(field, f"{tmp_path}/DVF.nii.gz")
    case = Case("x", "a", folder)
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {})
    assert case.labels[1].name == "moving_labels.ome.zarr" and not case.large
    assert store.geometry(case.fixed).GetDirection() == fixed.GetDirection()
    row = evaluation.evaluate_registration("x", {case: tmp_path / "DVF.nii.gz"})[0]["a"]
    assert 0 < row["dice"] < 1 and row["tre"] > 0
    coarse = large.read(case.labels[0], 1)  # the most frequent label of each block, where the image is
    assert set(np.unique(sitk.GetArrayFromImage(coarse))) == {0, 3, 700} and coarse.GetDirection() == fixed.GetDirection()
    assert np.allclose(coarse.GetOrigin(), fixed.TransformContinuousIndexToPhysicalPoint((0.5, 0.5, 0.5)))
    handed, log = [], tmp_path / "log"  # what a run hands an app: the stores as they are, nothing written beside them
    log.write_text("refused")
    monkeypatch.setattr(run, "_launch", lambda method, inputs, *rest: (handed.extend(inputs), (1, {}, log))[1])
    monkeypatch.setattr(run, "descriptor", lambda dataset: {"modalities": ["ct", "ct"]})
    assert run.register("app", case, tmp_path / "work" / "b", "cpu", 1)[0]["error"] == "refused"
    assert handed[:2] == [str(case.fixed), str(case.moving)] and not (tmp_path / "work" / "b_inputs").exists()
    color = color_image((40, 36))
    store.write(color, tmp_path / "photo.ome.zarr")
    assert store.same(store.read(tmp_path / "photo.ome.zarr"), color)


def test_the_corpus_aligns_a_2d_color_pair_and_its_landmarks(tmp_path):
    """Landmarks in pixels become 2D world points, and the color moving image is placed by its header with its
    landmarks, its pixels and colors as they were."""
    fixed = color_image((40, 36))
    (tmp_path / "truth").mkdir()
    store.write(fixed, f"{tmp_path}/fixed.ome.zarr")
    Path(f"{tmp_path}/points.txt").write_text("12 7 99 99\n30.5 20 99 99\n")
    build._landmarks(Path(f"{tmp_path}/points.txt"), Path(f"{tmp_path}/fixed.ome.zarr"), Path(f"{tmp_path}/out.csv"),
                     {"unit": "voxel", "first_index": 0})
    assert np.allclose(np.loadtxt(f"{tmp_path}/out.csv", delimiter=","), [fixed.TransformContinuousIndexToPhysicalPoint(p) for p in ((12, 7), (30.5, 20))])
    known = sitk.Euler2DTransform((4.0, -1.0), 0.2, (3.0, -2.0))
    moving = color_image((50, 44))
    moving.SetOrigin((-1.0, -4.0))  # on its own grid
    landmark = np.array(moving.TransformContinuousIndexToPhysicalPoint((25.0, 22.0)))  # the disc's center
    store.write(moving, f"{tmp_path}/moving.ome.zarr")
    np.savetxt(f"{tmp_path}/truth/moving_landmarks.csv", [landmark], delimiter=",")
    build.place(tmp_path, known)
    image = store.read(f"{tmp_path}/moving.ome.zarr")
    point = np.loadtxt(f"{tmp_path}/truth/moving_landmarks.csv", delimiter=",")
    assert image.GetSize() == moving.GetSize() and np.array_equal(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(moving))
    assert np.allclose(known.TransformPoint(point.tolist()), landmark, atol=1e-6)  # T(new landmark) = old landmark
    assert np.allclose(image.TransformContinuousIndexToPhysicalPoint((25.0, 22.0)), point, atol=1e-4)  # the disc's center is there


def test_a_multi_channel_dataset_goes_to_the_methods_that_name_channels_it_holds(monkeypatch, tmp_path):
    """BraTS' four sequences in one image: a method naming channels it holds runs on it and is given those, in its
    order (one as a scalar image); a method naming one it lacks, or none, does not. A single image goes to a method that
    reads one channel at most."""
    datasets = {"BraTS": {"task": "segmentation", "modalities": ["mr"], "anatomy": ["brain"], "channels": ["t1", "t1c", "t2", "flair"]},
                "T1": {"task": "segmentation", "modalities": ["mr"], "anatomy": ["brain"]}}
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
    hub(monkeypatch, tmp_path, {"Flat": {"dimension": 2, "anatomy": ["retina"], "modalities": ["photo", "photo"]}},
        {"both": {"dimensions": [2, 3]}, "volumes": {}})
    assert run.applies("identity", "Flat") and run.applies("both", "Flat") and not run.applies("volumes", "Flat")


def test_the_source_as_given_is_the_floor_of_every_synthesis(monkeypatch, tmp_path):
    """``identity``, the source as given, is the floor of every synthesis, across modalities too, the first sequence
    of a source of several; it is ranked, unlike the zero field, and stands nowhere for a failed case: no image does."""
    synthesis = {"task": "synthesis", "anatomy": ["brain"], "cases": ["c1", "c2"]}
    hub(monkeypatch, tmp_path / "hub", {"T2": {**synthesis, "modalities": ["mr", "mr"]}, "MRCT": {**synthesis, "modalities": ["mr", "ct"]},
                                        "Sequences": {**synthesis, "modalities": ["mr", "mr"], "channels": ["t1", "t2"]}})
    assert all(run.applies("identity", d) for d in ("T2", "MRCT", "Sequences"))
    sequences = sitk.Compose([sitk.Image(4, 4, 4, sitk.sitkFloat32) + v for v in (1.0, 2.0, 3.0)])
    store.write(sequences, str(Path(tmp_path, "image.ome.zarr")))
    _, out = run.synthesize("identity", types.SimpleNamespace(image=Path(tmp_path, "image.ome.zarr")), tmp_path, "cpu", 1)
    assert out.GetNumberOfComponentsPerPixel() == 1 and sitk.GetArrayFromImage(out).max() == 1.0
    lines = {("identity", "none"): {"cases": 2, "of": 2, "mae": 3.0}, ("m", "x"): {"cases": 2, "of": 2, "mae": 2.0}}
    assert dict(tables.ranked(lines, zero_ranked=True))[("identity", "none")]["rank"] == 2
    cases = descriptor("T2")["cases"]
    monkeypatch.setattr(tables, "reference", lambda dataset, names=None: {c: {"mae": 3.0} for c in cases})
    out = tables.line("T2", "m", {cases[0]: {"mae": 2.0}, cases[1]: {"error": "failed"}}, cases)
    assert (out["cases"], out["failed"], out["mae"]) == (1, 1, 2.0)
    partial = tables.line("T2", "m", {cases[0]: {"mae": 2.0, "psnr": 30.0}, cases[1]: {"mae": 4.0}}, cases)  # a measure one case lacks is no mean of the line
    assert partial["mae"] == 3.0 and "psnr" not in partial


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
    info = {"development": ["p"], "truth": {"quality": {"labels": "automatic", "landmarks": "automatic"}}, "source": {"layout": {}}}
    labels = np.zeros((40, 50, 60), np.uint8)
    labels[5:35, 10:40, 10:50], labels[20:30, 20:30, 20:30] = 1, 2
    points = np.array([[1.5, 2.25, 3.0], [10.0, -4.5, 7.75]])
    local_hub(monkeypatch, tmp_path)
    with mock.patch.dict(os.environ, FIDOPT_DATA=f"{tmp_path}/data"), mock.patch.object(build, "descriptor", lambda dataset: info):
        case = tmp_path / "data" / "D" / "development" / "p"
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
        assert verified() == (False, "D/p/truth/fixed_labels.ome.zarr: differs\nD: of 3 files, 1 differs\nD: fidopt get D brings them back\n")
        made(landmarks=points + [0, 0, 2])
        assert not verified()[0]
        made(values=image)
        assert verified() == (False, "D/p/fixed.ome.zarr: differs\nD: of 3 files, 1 differs\nD: fidopt get D brings them back\n")


def test_a_rigid_registration_goes_to_methods_that_run_their_rigid_stage_alone(monkeypatch, tmp_path):
    """A dataset scored as a rigid registration is run by a method whose app.json says "rigid", and by the zero
    field; its runner is then told so by FIDOPT_REGISTRATION."""
    data = {"modalities": ["ct", "us"], "anatomy": ["spine"], "rigid": True}
    monkeypatch.setattr(run, "descriptor", lambda dataset: data)
    says = {"elastix": {"rigid": True}, "greedy": {"rigid": True, "monomodal": True}, "deeds": {}}
    monkeypatch.setattr(run, "method_info", lambda method: {"title": method, "modalities": ["ct", "us"], **says[method]})
    assert run.applies("elastix", "x") and not run.applies("deeds", "x")
    assert run.applies("greedy", "x")  # its rigid stage takes CT and ultrasound; its deformable one would not
    data.pop("rigid")
    assert run.applies("deeds", "x")
    (tmp_path / "run.sh").write_text('#!/bin/bash\necho "mode=$FIDOPT_REGISTRATION"\n')
    (tmp_path / "run.sh").chmod(0o755)
    scripted(monkeypatch, {"m": tmp_path / "run.sh"})
    code, _, log = run._launch("m", [], tmp_path / "work", "cpu", 30, {"FIDOPT_REGISTRATION": "rigid"})
    assert code == 0 and "mode=rigid" in log.read_text()


def test_a_method_that_compares_intensities_runs_on_one_intensity_space(monkeypatch, tmp_path):
    pair = {"anatomy": ["thorax"]}
    hub(monkeypatch, tmp_path, {"CBCT": {**pair, "modalities": ["ct", "cbct"]}, "MRCT": {**pair, "modalities": ["mr", "ct"]},
                                "T1T2": {**pair, "modalities": ["mr", "mr"], "contrasts": ["t1", "t2"]}},
        {"mono": {"monomodal": True}, "any": {}})
    assert run.applies("mono", "CBCT")  # a CBCT is a CT on another scale
    assert not run.applies("mono", "MRCT")  # two modalities
    assert not run.applies("mono", "T1T2") and run.applies("any", "T1T2")  # two contrasts of one modality


def test_a_method_that_needs_masks_runs_where_the_cases_have_them(monkeypatch, tmp_path):
    pair = {"anatomy": ["lung"], "modalities": ["ct", "ct"]}
    hub(monkeypatch, tmp_path, {"Masked": pair, "Bare": pair}, {"keypoints": {"masks": "required"}, "either": {"masks": "optional"}, "images": {}})
    (tmp_path / "datasets" / "Masked" / "checksums.json").write_text(json.dumps({"c1/fixed_mask.ome.zarr": "x"}))
    (tmp_path / "datasets" / "Bare" / "checksums.json").write_text(json.dumps({"c1/fixed.ome.zarr": "x"}))
    assert run.applies("keypoints", "Masked") and not run.applies("keypoints", "Bare")
    assert run.applies("either", "Masked") and run.applies("either", "Bare")
    assert [run.method_info(m).get("masks") for m in ("keypoints", "either", "images")] == ["required", "optional", None]  # what the page gives an app goes by it


def test_a_contained_run_sees_its_files_alone_and_writes_its_folder_alone(tmp_path):
    folder = tmp_path
    case, work, apps = folder / "case", folder / "work", folder / "apps"
    for path in (case / "truth", work, apps):
        path.mkdir(parents=True)
    image = case / "image.ome.zarr"
    image.write_text("x")
    runner = ["/venv/bin/python", str(run.RUNNER / "app.py"), "segmentation"]
    environment = {"FIDOPT_APPS": str(apps), "FIDOPT_APP": "me/Apps:X", "FIDOPT_APP_SET": "a=1\nb=2", "CUDA_VISIBLE_DEVICES": "1",
                   "FIDOPT_TOKEN": "secret", "HOME": "/home/me"}
    stored = case / "mask.ome.zarr"
    stored.mkdir()
    docker, _ = run.contained("img", "box", [*runner, str(stored), str(work), "ct", ""], environment, work)
    assert f"{stored}:{stored}:ro" in docker  # a store is a folder, mounted as the one image it is
    docker, given = run.contained("img", "box", [*runner, str(image), str(case / "image2.ome.zarr"), str(work), "ct", ""], environment, work)
    mounts = [docker[i + 1] for i, a in enumerate(docker) if a == "-v"]
    assert f"{image}:{image}:ro" in mounts and f"{work}:{work}" in mounts and f"{apps}:{apps}:ro" in mounts
    assert not any(m.startswith(f"{case}:") or m.startswith(f"{case / 'truth'}") or m.startswith(":") for m in mounts)  # no folder of the case
    assert all(m.endswith(":ro") for m in mounts if not m.startswith(f"{work}:")) and f"{run.RUNNER}:{run.RUNNER}:ro" in mounts
    for flag in ("--network", "--read-only", "--cap-drop"):
        assert flag in docker
    assert docker[docker.index("--network") + 1] == "none" and docker[-11:] == ["sh", "-c", 'exec "$FIDOPT_APP_PYTHON" "$@"', "fidopt", *runner[1:], str(image), str(case / "image2.ome.zarr"), str(work), "ct", ""]
    passed = [docker[i + 1] for i, a in enumerate(docker) if a == "-e"]
    assert "FIDOPT_TOKEN" not in passed and "FIDOPT_APP_SET" in passed and given["FIDOPT_APP_SET"] == "a=1\nb=2"
    assert {"HOME=/tmp", "HF_HUB_OFFLINE=1", "CUDA_VISIBLE_DEVICES=0", "NVIDIA_VISIBLE_DEVICES=1"} <= set(passed)
    assert docker[docker.index("--gpus") + 1] == "device=1"


def _app_run(tmp_path, arguments, outputs):
    """runners/app.py over an app whose konfai-apps writes ``outputs``, {path: image} under its -o folder, each in the form
    its path names (KonfAI's own writer); the folder the runner wrote its result in."""
    from konfai.utils.dataset import Dataset
    from konfai.utils.utils import path_format_token, storage_form
    written, out = tmp_path / "written", tmp_path / "out"
    for path, image in outputs.items():
        path = written / path
        Dataset(str(path.parent.parent), path_format_token(path)).write(path.name.removesuffix(storage_form(path)), path.parent.name, image)
    fake = tmp_path / "konfai-apps"
    fake.write_text('#!/bin/sh\ncase "$*" in *" --no-downsample"*) ;; *) echo "may run on a coarser grid" >&2; exit 2;; esac\n'  # PROTOCOL.md, section 4
                    f'while [ "$1" != -o ]; do shift; done\ncp -r {shlex.quote(str(written))} "$2"\n')
    fake.chmod(0o755)
    out.mkdir()
    environment = {**os.environ, "FIDOPT_APP": "me/Apps:X", "FIDOPT_APP_RUNNER": str(fake), "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, str(run.RUNNER / "app.py"), *(str(a) for a in arguments(out))], env=environment,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return out


def test_a_registration_app_holds_its_pair_whole_and_impact_regs_own_presets_run_out_of_core(tmp_path, monkeypatch):
    """PROTOCOL.md, "The command that runs it": the route is the method's, whatever the pair; no other app is given the
    out-of-core one."""
    spec = importlib.util.spec_from_file_location("app_runner", run.RUNNER / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    monkeypatch.setitem(sys.modules, "konfai_reg", types.SimpleNamespace(PRESETS_REPO="us/Presets"))
    monkeypatch.setattr(app.shutil, "which", lambda path: path)
    monkeypatch.delenv("FIDOPT_APP_RUNNER", raising=False)
    volume, slide = str(tmp_path / "volume.nii.gz"), str(tmp_path / "slide.nii.gz")
    sitk.WriteImage(sitk.Image(8, 9, 10, sitk.sitkFloat32), volume), sitk.WriteImage(sitk.Image(8, 9, sitk.sitkFloat32), slide)
    bin = str(Path(sys.executable).parent)
    whole = ["--fields-only", "--out-of-core", "whole"]
    pair = ["--fixed-images", volume, "--moving-images", volume]
    assert app.command("me/Apps:X", [volume] * 2, True) == [f"{bin}/konfai-reg", "register", "me/Apps:X", *pair, *whole]
    assert app.command("me/Apps@1f:X#p", [volume] * 4, True)[3:] == [*pair, "--fixed-mask", volume, "--moving-mask", volume, *whole]
    assert app.command("/apps/us/Presets/X", [volume] * 2, True)[-1] == app.command("me/us/Presets:X", [volume] * 2, True)[-1] == "whole"
    for name in ("us/Presets:X", "us/Presets@1f:X#p"):
        for image in (volume, slide):
            assert app.command(name, [image] * 2, True)[-4:] == ["--out-of-core", "sampled", "--output-format", "mha"]
    for images, two in (([slide] * 2, True), ([volume], False)):  # a pair of 2D images, an image to segment
        assert app.command("me/Apps:X", images, two) == [
            f"{bin}/konfai-apps", "infer", "me/Apps:X", *(x for i in images for x in ("-i", i)), "--no-downsample"]
    monkeypatch.setenv("FIDOPT_APP_RUNNER", "edge --fast")
    assert app.command("me/Apps:X", [volume] * 2, True)[:3] == ["edge", "--fast", "infer"]


def _grid(image):
    return image.GetSize(), image.GetOrigin(), image.GetSpacing(), image.GetDirection()


def test_an_apps_image_is_read_in_the_form_it_was_written(tmp_path):
    """A segmentation app's label map, a MetaImage or an OME-Zarr store, becomes SEG.nii.gz voxel for voxel; the inference
    stack beside it is not the output."""
    labels = sitk.GetImageFromArray(np.random.default_rng(0).integers(0, 3, (6, 7, 8)).astype(np.uint8))
    labels.SetSpacing((0.8, 1.2, 2.5))
    labels.SetOrigin((-3.0, 4.0, 10.0))
    image = tmp_path / "image.nii.gz"
    sitk.WriteImage(labels, str(image))
    for form in (".mha", ".ome.zarr"):
        folder = tmp_path / form
        out = _app_run(folder, lambda out: ["segmentation", image, out, "ct"],
                       {f"Prediction/Dataset/P000/Segmentation{form}": labels, f"Prediction/Dataset/P000/InferenceStack{form}": labels})
        seg = sitk.ReadImage(str(out / "SEG.nii.gz"))
        assert seg.GetPixelID() == sitk.sitkUInt8 and np.allclose(sum(_grid(seg), ()), sum(_grid(labels), ())), form
        assert np.array_equal(sitk.GetArrayFromImage(seg), sitk.GetArrayFromImage(labels)), form


def test_an_apps_field_is_read_in_the_form_it_was_written(tmp_path):
    """A registration app's DisplacementField, a MetaImage or an OME-Zarr store, or its Transform.h5 sampled on the
    fixed grid of a NIfTI or a store, becomes DVF.mha."""
    fixed = sitk.GetImageFromArray(np.zeros((5, 6, 7), np.float32))
    fixed.SetSpacing((1.5, 1.0, 2.0))
    fixed.SetOrigin((1.0, -2.0, 3.0))
    field = sitk.GetImageFromArray(np.random.default_rng(1).standard_normal((5, 6, 7, 3)).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    shift = sitk.TranslationTransform(3, (1.0, -2.0, 0.5))
    stored = tmp_path / "fixed" / "c1" / "fixed.ome.zarr"
    from konfai.utils.dataset import Dataset
    Dataset(str(stored.parent.parent), "omezarr").write("fixed", "c1", fixed)
    nifti = tmp_path / "nifti" / "c1" / "fixed.nii.gz"  # a case's folder, as the corpus lays one out
    nifti.parent.mkdir(parents=True)
    sitk.WriteImage(fixed, str(nifti))
    for name, given, expected in [("a.mha", nifti, field), ("b.ome.zarr", stored, field),
                                  ("c.nii.gz", nifti, shift), ("d.ome.zarr", stored, shift)]:
        folder, form = tmp_path / name, name[1:]
        if isinstance(expected, sitk.Transform):
            (folder / "written" / "Prediction" / "Dataset" / "P000").mkdir(parents=True)
            sitk.WriteTransform(expected, str(folder / "written" / "Prediction" / "Dataset" / "P000" / "Transform.h5"))
            expected = sitk.TransformToDisplacementField(expected, sitk.sitkVectorFloat64, *_grid(fixed))
        out = _app_run(folder, lambda out: ["registration", given, given, out, "ct", "ct"],
                       {} if expected is not field else {f"Prediction/Dataset/P000/DisplacementField{form}": field})
        dvf = sitk.ReadImage(str(out / "DVF.mha"))
        assert np.allclose(sum(_grid(dvf), ()), sum(_grid(fixed), ())), name
        assert np.allclose(sitk.GetArrayFromImage(dvf), sitk.GetArrayFromImage(expected), atol=1e-6), name


def test_a_link_a_contained_app_leaves_is_not_followed(monkeypatch, tmp_path):
    """A contained run is given the app of FIDOPT_APPS as its folder, mounted where it is; a link it leaves goes."""
    folder = tmp_path
    hub(monkeypatch, folder)
    work, apps, bin_ = folder / "work", folder / "local", folder / "bin"
    for path in (work, apps / "X", bin_):
        path.mkdir(parents=True)
    (apps / "X" / "app.json").write_text(json.dumps(manifest({})))
    (bin_ / "docker").write_text("""#!/bin/sh
[ "$1" = run ] || exit 1
for a; do case "$a" in *:*:ro|-*) ;; */work:*/work) w=${a%%:*} ;; esac; done
echo "$FIDOPT_APP $*" > "$w/given"
ln -s /etc/hostname "$w/SEG.nii.gz"
""")
    (bin_ / "docker").chmod(0o755)
    with mock.patch.dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", FIDOPT_CONTAINER="img", FIDOPT_APPS=str(apps)):
        os.environ.pop("FIDOPT_SET", None)
        code, cost, _ = run._launch("me/Apps:X", [str(work)], work, "cpu", 30)
    assert code == 0 and not (work / "SEG.nii.gz").exists() and not (work / "SEG.nii.gz").is_symlink()
    app, *docker = (work / "given").read_text().split()
    assert app == str(apps / "X") and f"{apps}:{apps}:ro" in docker and "FIDOPT_APP" in docker


def test_training_takes_no_test_development_held_out_or_avoided_case(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path / "hub", {"Pairs": {"cases": ["t1", "t2"], "development": ["d1"], "draw": {"held_out": ["h1"]}},
                                        "Images": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"]}}})
    pool = ["t1", "t2", "d1", "h1", "pair_9001_9002", "pair_9003_9004", "pair_9005_9006"]
    with mock.patch.dict(os.environ, FIDOPT_DATA=str(tmp_path)):
        assert corpus.trainable("Pairs", pool, ["pair_9003_9004"]) == ["pair_9001_9002", "pair_9005_9006"]
    with pytest.raises(SystemExit):  # a dataset that takes its cases from another
        corpus.trainable("Images", [], [])


def test_a_run_interrupted_resumes_only_what_this_method_computed(tmp_path):
    """A case an interrupted run computed is taken up again only for the build and the method it was computed for, and a
    failure never: what made it may be repaired."""
    with faked(tmp_path) as ran:
        kept = tmp_path / "fidopt-runs" / run.work_folder("box", "m", "X", {})
        for name, defined, cost in (("same", {}, {}), ("other", {"version": "1"}, {}), ("failed", {}, {"error": "x"}), ("bare", {}, {})):  # "other": of the method before
            (kept / name).mkdir(parents=True)
            if name != "bare":  # its field under the name an earlier fidopt gave it
                (kept / name / "DVF.mha").touch()
            (kept / name / "cost.json").write_text(json.dumps({"seconds": 1, "_built": "b", "_defined": defined, **cost}))
        run.of(None).evaluate = lambda dataset, outputs, gpu: ({case: {"tre": 1.0} for case in outputs}, "")
        run.run("m", "X", ["same", "other", "failed", "bare"], "cpu", "box", 1.0)
    assert ran == ["other", "failed", "bare"]


def test_a_new_truth_runs_the_cases_it_changed_and_carries_the_others(tmp_path):
    """A new version of a truth rebuilds the cases it corrects: those run again and are scored against it; a row of a
    case left as it was holds for it too, and says so."""
    with faked(tmp_path, info={"truth": {"versions": [{"id": "A"}, {"id": "B"}]}}, built=lambda case: f"{case.name}-now") as ran:
        rows = tmp_path / "box" / "m" / "X.json"
        rows.parent.mkdir(parents=True)
        rows.write_text(json.dumps([{"case": "kept", "built": "kept-now", "truth": "A"}, {"case": "corrected", "built": "corrected-before", "truth": "A"}]))
        run.run("m", "X", ["kept", "corrected"], "cpu", "box", 1.0)
        assert ran == ["corrected"]
        assert {r["case"]: r["truth"] for r in json.loads(rows.read_text())} == {"kept": "B", "corrected": "B"}


def test_a_command_stopped_leaves_no_process_of_its_app(tmp_path):
    before = signal.signal(signal.SIGALRM, lambda *_: sys.exit(143))
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        with pytest.raises(SystemExit):
            run.measure(["sleep", "61.7"], dict(os.environ), tmp_path / "log", 60)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert not [p for p in psutil.Process().children() if p.status() != psutil.STATUS_ZOMBIE and "61.7" in p.cmdline()]


@pytest.mark.skipif(not shutil.which("setpriv"), reason="setpriv ties the app to the command")
def test_a_command_killed_takes_its_app_with_it(tmp_path):
    code = f"import os, pathlib; from fidopt import run; run.measure(['sleep', '61.9'], dict(os.environ), pathlib.Path({str(tmp_path / 'log')!r}), 60)"
    command, end = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parents[1]), time.monotonic() + 60
    while not (apps := [p for p in psutil.Process(command.pid).children() if "61.9" in p.cmdline() and p.name() == "sleep"]):
        assert time.monotonic() < end and command.poll() is None
        time.sleep(0.1)
    command.kill(), command.wait()
    assert not psutil.wait_procs(apps, timeout=10)[1]


def test_what_a_launcher_of_the_app_takes_is_not_the_apps(tmp_path):
    """FIDOPT_APP_PYTHON may name a sandbox, which starts the app's Python after a while, stays beside it and ends after it,
    with memory of its own before the app and during it."""
    launcher, app = tmp_path / "python", ["-c", "import time; time.sleep(1.5)", "a b", ""]
    launcher.write_text(f"""#!/bin/sh
{sys.executable} -c 'import time; time.sleep(2.2); held = b"x" * 300_000_000; time.sleep(5)' &
{sys.executable} -c 'import time; held = b"x" * 300_000_000; time.sleep(2)'
{sys.executable} "$@"
sleep 0.7
kill $!
""")
    launcher.chmod(0o755)
    alone, through = (run.measure([python, *app], dict(os.environ), tmp_path / "log", 60) for python in (sys.executable, str(launcher)))
    assert alone[0] == through[0] == 0
    assert 1.4 < alone[1]["seconds"] < 2.4 and 2.1 < through[1]["seconds"] < 3.4
    assert through[1]["ram_mb"] < 150


def test_two_runs_of_a_line_at_once_keep_the_rows_of_both(tmp_path):
    rows = tmp_path / "box" / "m" / "X.json"
    rows.parent.mkdir(parents=True)
    rows.write_text(json.dumps([{"case": "before", "built": "b"}]))

    def built(case):  # called once the file is read: the other run ends then
        rows.write_text(json.dumps([{"case": "before", "built": "b", "again": 1}, {"case": "theirs", "built": "b"}]))
        return "b"
    with faked(tmp_path, built=built):
        run.run("m", "X", ["before", "ours"], "cpu", "box", 1.0)
    kept = {r["case"]: r for r in json.loads(rows.read_text())}
    assert set(kept) == {"before", "ours", "theirs"} and kept["before"]["again"]  # reused here, scored again by the other


def test_a_method_the_gpu_cannot_hold_on_any_case_records_them_all(tmp_path):
    """Its limit, which the boards show: the run neither stops after three cases nor leaves without a row."""
    with faked(tmp_path, f"{published.TOO_LARGE}: it needs 40 GiB") as ran:
        path, lost = run.run("m", "X", ["a", "b", "c", "d"], "cpu", "box", 1.0, again=True)
    assert ran == ["a", "b", "c", "d"] and lost.startswith("4 of 4 cases failed")
    assert all(row["error"].startswith(published.TOO_LARGE) for row in json.loads(path.read_text()))


def test_a_line_waits_for_the_command_that_runs_it_already(tmp_path, capsys):
    """Two runs of a line with one FIDOPT_WORK would each delete the other's work, and record failures that are none."""
    (held := tmp_path / "fidopt-runs").mkdir()
    with open(held / f"{run.work_folder('box', 'm', 'X', {})}.lock", "w") as other, faked(tmp_path) as ran:
        fcntl.flock(other, fcntl.LOCK_EX)
        threading.Timer(0.5, lambda: ran.append("the other ends") or fcntl.flock(other, fcntl.LOCK_UN)).start()
        with pytest.raises(run.NothingRecorded):
            run.run("m", "X", ["a"], "cpu", "box", 1.0)
    assert ran == ["the other ends", "a"] and "another command runs this line" in capsys.readouterr().out


def test_rows_that_could_not_be_kept_stop_a_run_before_its_first_case(tmp_path):
    with faked(tmp_path) as ran, mock.patch.object(os, "access", lambda path, mode: False), pytest.raises(SystemExit, match="closed to writing"):
        run.run("m", "X", ["a"], "cpu", "box", 1.0)
    assert not ran


def test_verify_without_a_name_checks_the_datasets_on_this_machine(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path / "hub", {"Here": {"cases": ["a"]}, "Elsewhere": {"cases": ["a"]}})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    (tmp_path / "Here" / "test" / "a").mkdir(parents=True)
    checked = []
    monkeypatch.setattr(build, "verify", lambda name, dev: checked.append(name) or True)
    monkeypatch.setattr(sys, "argv", ["fidopt", "verify"])
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert checked == ["Here"] and not end.value.code


def test_a_run_is_contained_only_for_an_app_from_a_folder():
    with mock.patch.dict(os.environ, FIDOPT_CONTAINER="img"):
        os.environ.pop("FIDOPT_APPS", None)
        assert run.container() is None
    with mock.patch.dict(os.environ, FIDOPT_CONTAINER="img", FIDOPT_APPS="/apps"):
        assert run.container() == "img"


def test_an_app_runs_as_it_is_unless_it_runs_only_through_its_presets(monkeypatch, tmp_path):
    """The benchmark's methods are its apps and each of their presets; a preset says its own facts over its app's, and
    an app that runs only through its presets is no method by itself."""
    pair = {"anatomy": ["retina"], "modalities": ["photo", "photo"]}
    hub(monkeypatch, tmp_path, {"Pairs": pair, "Lungs": {**pair, "anatomy": ["lung"]}},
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
        "me/Apps:Plain": {"license": "MIT"}, "me/Apps:Bare": {}, "me/Apps:Flipped": {"task": "segmentation", "tta": 3},
        "me/Apps:Mine": {"task": "segmentation", "license": "MIT", "set": ["fast=true"],
                         "presets": {"l2r": {"set": ["code=l2r"]}, "theirs": {"set": ["weights=theirs"], "license": "GPL-3.0", "tuned": True}}}})
    runner = lambda task: [run.python(), str(run.RUNNER / "app.py"), task]
    assert run.command("me/Apps:Plain") == (runner("registration"), {"FIDOPT_APP": "me/Apps:Plain", "FIDOPT_APP_SET": ""})
    assert run.command("me/Apps:Flipped")[1]["FIDOPT_APP_TTA"] == "3"  # the authors' flips, which konfai-apps runs only when told
    # a preset is the app's own: konfai-apps applies its settings, the runner is given the benchmark's alone
    assert run.command("me/Apps:Mine#l2r") == (runner("segmentation"), {"FIDOPT_APP": "me/Apps:Mine#l2r", "FIDOPT_APP_SET": "fast=true"})
    assert corpus.restriction(run.method_info("me/Apps:Bare")) == "no license declared"
    assert corpus.restriction(run.method_info("me/Apps:Plain")) is None
    # a preset says what differs for it in the preset itself, its license included; the settings it runs by are not facts
    assert corpus.restriction(run.method_info("me/Apps:Mine#l2r")) is None and run.method_info("me/Apps:Mine#l2r")["set"] == ["fast=true"]
    assert corpus.restriction(run.method_info("me/Apps:Mine#theirs")) == "GPL 3.0" and run.method_info("me/Apps:Mine#theirs")["tuned"]


def test_an_app_json_is_read_at_the_revision_konfai_apps_runs(monkeypatch, tmp_path):
    """trained_on, set and the presets come from the code that runs: the app.json at the revision after @, else at
    konfai-apps' release tag, as konfai-apps takes it (split_repo_reference)."""
    from konfai_apps import app_repository
    asked = []
    monkeypatch.setattr(app_repository, "split_repo_reference", lambda repo: (repo.partition("@")[0], repo.partition("@")[2] or "v9"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision, allow_patterns: asked.append((repo, revision)) or str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, revision: asked.append((repo, file, revision)) or str(tmp_path / file))
    monkeypatch.delenv("FIDOPT_APPS", raising=False)
    run._apps_of(None), run._fetched("me/Apps:A"), run._manifest("me/Apps@abc:A#p")
    assert asked == [*((repository, "v9") for repository in run.REPOSITORIES.values()),
                     ("me/Apps", "A/app.json", "v9"), ("me/Apps", "A/app.json", "abc")]


def test_weights_learned_from_data_that_is_not_open_are_shown_apart_and_never_scored_on_that_data(monkeypatch, tmp_path):
    assert restriction({"license": "MIT"}) is None and restriction({"license": "GPL-3.0"}) == "GPL 3.0"
    assert restriction({"license": "MIT AND Apache-2.0"}) is None and restriction({"license": "MIT AND GPL-3.0"}) == "GPL 3.0"
    assert restriction({"license": "Apache-2.0", "training_license": "CC-BY-4.0 AND CC0-1.0"}) is None
    assert restriction({"license": "Apache-2.0", "training_license": "CC-BY-NC-4.0"}) == "trained on data under CC BY-NC 4.0"
    assert restriction({"license": "MIT", "training_license": "NONE"}) is None
    assert restriction({"license": "MIT", "training_license": "CC-BY-4.0 AND NOASSERTION"}) is None  # unknown terms mark nothing
    assert restriction({"license": "MIT", "training_license": "CC-BY-NC-4.0 AND NOASSERTION"}) == "trained on data under CC BY-NC 4.0"
    hub(monkeypatch, tmp_path, {"Syn": {"task": "synthesis", "anatomy": ["pelvis"], "modalities": ["mr", "ct"]},
                                "Reg": {"anatomy": ["abdomen"], "modalities": ["ct", "ct"]}},
        {"apps": {"task": "synthesis", "presets_only": True, "presets": {"seen": {"trained_on": ["Syn"]}, "unseen": {}}},
         "learned": {"trained_on": ["Reg"]}})
    assert not run.applies("apps#seen", "Syn")  # its weights learned from the dataset's pairs
    assert run.applies("apps#unseen", "Syn") and not run.applies("learned", "Reg")

def test_a_method_under_a_license_that_is_not_open_is_ranked_and_marked(monkeypatch, tmp_path):
    """A method whose license is not among the open ones is ranked with the others, its license marked on its line."""
    rows = {"a": {"case": "a", "dice": 0.9}, "b": {"case": "b", "dice": 0.8}}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {("open", "m"): rows, ("closed", "m"): rows,
                                                                    ("other", "m"): {"a": {"case": "a", "dice": 0.5}, "b": {"case": "b", "dice": 0.4}}, ("tuned", "m"): rows})
    boarded(monkeypatch, tmp_path, {"cases": ["a", "b"], "task": "registration"}, dict.fromkeys(("open", "closed", "other", "tuned"), {}))
    monkeypatch.setattr(run, "method_info", lambda method: {"license": "MIT" if method in ("open", "other") else "CC-BY-NC-4.0",
                                                            **({"tuned": True} if method == "tuned" else {})})
    monkeypatch.setattr(run, "refusal", lambda method, dataset: None)
    board = tables.board("x")
    assert sorted(k[0] for k, _ in board[:2]) == ["closed", "open"] and board[2][0][0] == "other"
    closed = dict(board)[("closed", "m")]
    assert closed["restriction"] == "CC BY-NC 4.0" and closed["rank"] == 1.5 and "restriction" not in dict(board)[("open", "m")]
    tuned = dict(board)[("tuned", "m")]  # a line of the challenge's settings, never ranked, says its license too
    assert tuned["restriction"] == "CC BY-NC 4.0" and tuned["tuned"] and "rank" not in tuned


def test_a_download_stopped_before_its_end_gives_no_case(monkeypatch, tmp_path):
    here = tmp_path / "hub" / "r1"
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    monkeypatch.setitem(corpus._FETCHED, here, "me/corpus")
    monkeypatch.setattr(corpus, "folder", lambda name: here / name)
    monkeypatch.setattr(corpus, "descriptor", lambda name: {"cases": ["a"]})
    monkeypatch.setattr(corpus, "recorded", lambda name: {"a/image": "1", "a/truth": "2"})
    monkeypatch.setattr(HfApi, "list_repo_tree", lambda *_, **__: [RepoFile(path="D/test/a/image", size=1, oid="0"), RepoFile(path="D/test/a/truth", size=1, oid="0")])

    def got(repo, path, local_dir, **_):
        (Path(local_dir) / path).parent.mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / path).touch()

    def cut(repo, path, **more):
        if path.endswith("truth"):
            raise OSError("cut")
        got(repo, path, **more)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cut)
    with pytest.raises(OSError):
        corpus.download("D", "test")
    with pytest.raises(SystemExit, match="fidopt get D --test ends it"):
        corpus.present("D")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", got)
    assert corpus.download("D", "test") == ["a"] and [c.name for c in corpus.present("D")] == ["a"]
    # a corpus someone else keeps: read when it is what the hub holds, refused to whom may not bring it up to date when not
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cut)
    monkeypatch.setattr(corpus.os, "access", lambda *_: False)
    monkeypatch.setattr(build, "verify", lambda dataset, dev: True)
    assert corpus.download("D", "test") == ["a"]
    monkeypatch.setattr(build, "verify", lambda dataset, dev: False)  # a file missing, or of an earlier version
    with pytest.raises(SystemExit, match="you may not write there: whoever keeps it runs fidopt get D --test"):
        corpus.download("D", "test")


def test_a_killed_run_is_not_said_to_be_out_of_time(tmp_path):
    log = tmp_path / "log"
    why = lambda code: run._failed({}, code, log, 0.2, "field", "DVF.mha")[0]["error"]  # noqa: E731
    assert why(run.measure(["sleep", "5"], {}, log, 0.2)[0]).startswith("no field after")  # not the hour a case has
    assert run._failed({}, run.OVERTIME, log, run.TIMEOUT, "field", "DVF.mha")[0]["error"] == "out of time: no field after 3600 s"
    assert why(run.measure(["sh", "-c", "kill -9 $$"], {}, log, 5)[0]).startswith("killed, most likely for lack of memory")
    (tmp_path / "konfai-apps").write_text("#!/bin/sh\nkill -9 $$\n")  # killed under the runner, which says it as a shell does
    (tmp_path / "konfai-apps").chmod(0o755)
    found = {"FIDOPT_APP_RUNNER": str(tmp_path / "konfai-apps"), "FIDOPT_APP": "me/Apps:Mine"}
    runs = lambda: why(run.measure([sys.executable, str(run.RUNNER / "app.py"), "segmentation", "i", str(tmp_path)], found, log, 30)[0])  # noqa: E731
    assert runs().startswith("killed, most")
    (tmp_path / "konfai-apps").write_text("#!/bin/sh\necho 'ValueError: said on the way'\necho '[KonfAI] out of GPU memory: it needs 40 GiB'\necho 'more of it'\n"
                                          "echo \"[ImpactReg] the preset 'X' ran out of GPU memory.\"\nexit 75\n")
    assert runs() == "out of GPU memory: it needs 40 GiB"
    (tmp_path / "konfai-apps").write_text("#!/bin/sh\necho 'the server is busy'\nexit 75\n")  # the code alone says nothing
    assert published.broken({"error": runs()})
    (tmp_path / "konfai-apps").write_text("#!/bin/sh\necho 'numpy._core._exceptions._ArrayMemoryError: Unable to allocate 144. GiB'\nexit 1\n")
    assert runs().startswith("out of RAM: its processes held 0.0 GiB of the machine's ") and runs().endswith("Unable to allocate 144. GiB")
    for said, limit in (("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 12.00 GiB", published.TOO_LARGE),  # an authors' tool
                        ("[KonfAI] out of GPU memory: out of the host's memory budget: std::bad_alloc", published.NO_RAM),
                        ("ImportError: libgomp.so.1: cannot allocate memory in static TLS block", None)):  # the loader's, no limit of the method
        log.write_text(f"{said}\nsubprocess.CalledProcessError: its command failed\n")
        assert why(1).startswith(limit) if limit else published.broken({"error": why(1)}), said
    kills = iter([14, 15])  # what Linux counts before and after the run
    with mock.patch.object(run, "memory_kills", lambda: next(kills)):
        code = run.measure(["sh", "-c", "kill -9 $$"], {}, log, 5)[0]
    assert why(code).startswith(published.NO_RAM) and not published.broken({"error": why(code)})
    log.write_text("ValueError: the app's own\n[ImpactReg] the preset 'X' failed (exit 1); its own error is printed above.\n→\tIts logs are kept in /gone\n")
    assert why(1) == "ValueError: the app's own"  # not what konfai-reg says after it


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


def test_a_slip_in_a_name_or_a_gpu_is_refused_with_what_was_meant(monkeypatch, tmp_path):
    """A dataset named in another case and a bare app name find what was meant; --gpu takes an index or cpu, refused
    by fidopt before any case runs."""
    import argparse
    hub(monkeypatch, tmp_path, {"FIVES": {"task": "segmentation", "cases": ["t"]}}, {"me/Apps:Demons": {}, "fideus-labs/fidopt-synthesis:Mapper": {}})
    with pytest.raises(argparse.ArgumentTypeError, match="did you mean FIVES"):
        cli.dataset_name("fives")
    with pytest.raises(SystemExit, match="did you mean me/Apps:Demons"):
        run.method_info("demons")
    (tmp_path / "mine" / "Mapper").mkdir(parents=True)
    (tmp_path / "mine" / "Mapper" / "app.json").write_text('{"task": "synthesis"}')
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path / "mine"))
    with pytest.raises(SystemExit, match="did you mean you/apps:Mapper"):  # an app of that folder, not the benchmark's
        run.method_info("you/apps:mapper")
    assert cli.gpu_name("cpu") == "cpu" and cli.gpu_name("1") == "1"
    with pytest.raises(argparse.ArgumentTypeError, match="banana"):
        cli.gpu_name("banana")


def test_an_app_is_fetched_once_a_process_at_the_commit_its_cases_run(monkeypatch, tmp_path):
    """A run's app comes from Hugging Face once, before its first case (runners/app.py fetch: konfai-apps download),
    named at the commit its app.json was read at: every case runs that commit, the one its rows
    name. Offline, the commit of its last fetch into this cache, nothing fetched, and a clear stop for an app never
    fetched; an app of FIDOPT_APPS runs from its folder, neither fetched nor pinned; settings read from another app.json
    stop it."""
    (tmp_path / "c0ffee" / "X").mkdir(parents=True)  # as the Hugging Face cache lays a commit out
    (tmp_path / "c0ffee" / "X" / "app.json").write_text("{}")
    monkeypatch.setattr(run, "_apps", lambda: {"me/Apps:X": tmp_path / "c0ffee" / "X" / "app.json"})
    monkeypatch.setattr(run, "_fetched", lambda app: None)
    calls = tmp_path / "calls"
    (tmp_path / "python").write_text(f'#!/bin/sh\nif [ "$2" = fetch ]; then echo "$FIDOPT_APP" >> {calls}; fi\n')
    (tmp_path / "python").chmod(0o755)
    (tmp_path / "apps" / "Local").mkdir(parents=True)
    (tmp_path / "apps" / "Local" / "app.json").write_text("{}")
    for name, value in (("FIDOPT_APP_PYTHON", str(tmp_path / "python")), ("FIDOPT_APPS", str(tmp_path / "apps")),
                        ("XDG_CACHE_HOME", str(tmp_path / "cache"))):
        monkeypatch.setenv(name, value)

    def fresh(offline):
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", offline)
        for cached in (run.commit, run.fetch):
            cached.cache_clear()

    fresh(False)
    assert [run.fetch(app) for app in ("me/Apps:X#fast", "me/Apps:X#fast")] == ["me/Apps@c0ffee:X#fast"] * 2
    assert run.fetch("me/Apps:Local") == str(tmp_path / "apps" / "Local") and run.fetch("me/Apps:Local#p") == f"{tmp_path / 'apps' / 'Local'}#p"
    assert calls.read_text().splitlines() == ["me/Apps@c0ffee:X#fast"]
    assert run.provenance("me/Apps:X#fast")["app_revision"] == "c0ffee" and run.provenance("me/Apps:Local") == {}
    fresh(True)
    assert run.fetch("me/Apps:X#fast") == "me/Apps@c0ffee:X#fast" and len(calls.read_text().splitlines()) == 1
    with pytest.raises(SystemExit, match="never fetched"):
        run.fetch("me/Apps:Y")
    other = tmp_path / "other.json"
    other.write_text('{"set": ["iterations=9"]}')
    monkeypatch.setattr(run, "_fetched", lambda app: other)
    fresh(True)
    with pytest.raises(SystemExit, match="is not the one of the commit"):
        run.fetch("me/Apps:X#fast")
    fresh(False)


def test_a_gpu_another_process_keeps_stops_the_command(monkeypatch):
    monkeypatch.setattr(run, "_gpu_apps", lambda gpu="": {4242: 900.0})
    monkeypatch.setattr(run, "WAIT", 0)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("FIDOPT_DATA", "corpus")
    monkeypatch.delenv("FIDOPT_RESULTS", raising=False)
    with pytest.raises(SystemExit, match="4242"):
        run.exclusive("0")
    run.exclusive("cpu")  # a run on the CPU waits for no GPU
    monkeypatch.setenv("FIDOPT_RESULTS", str(corpus.development_results()))  # a development run shares its GPU
    run.exclusive("0")
    assert run.foreign({os.getppid(): 900.0}, [os.getpid()]) == []


@pytest.mark.parametrize("corpus_here", [True, False])
def test_a_check_shares_the_gpu_with_or_without_a_case(monkeypatch, corpus_here):
    """Its times are never published (PROTOCOL.md, time and memory): waiting for the GPU cost a campaign half an hour
    an app, and left out the methods the synthetic pair alone can prove."""
    monkeypatch.setenv("FIDOPT_RESULTS", "results")  # what the command writes there is undone with the test
    monkeypatch.setenv("FIDOPT_DATA", "corpus")
    if not corpus_here:
        monkeypatch.delenv("FIDOPT_DATA")
    monkeypatch.setattr(run, "_gpu_apps", lambda gpu="": {4242: 900.0})
    monkeypatch.setattr(run, "WAIT", 0)
    monkeypatch.setattr(check, "declared", lambda method: True)
    monkeypatch.setattr(check, "check", lambda method, gpu: run.exclusive(gpu) is None)
    monkeypatch.setattr(sys, "argv", ["fidopt", "check", "zero", "--gpu", "0"])
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert end.value.code == 0


def test_setup_takes_torch_where_its_version_is(monkeypatch, tmp_path):
    """On a machine with an NVIDIA GPU torch comes from PyPI, which holds every version fidopt can have; without one,
    from PyTorch's CPU index; TORCH_INDEX wins over both, and a failure names it."""
    import venv
    asked, codes = [], []
    monkeypatch.setattr(run, "RUNNER", tmp_path)
    monkeypatch.setattr(venv, "create", lambda *a, **k: None)
    monkeypatch.setattr(run, "sandbox", lambda: None)
    monkeypatch.setattr(run.subprocess, "run", lambda command: asked.append(command) or types.SimpleNamespace(returncode=codes.pop() if codes else 0))
    monkeypatch.delenv("TORCH_INDEX", raising=False)
    for smi, index in (("/usr/bin/nvidia-smi", None), (None, "https://download.pytorch.org/whl/cpu")):
        monkeypatch.setattr(run.shutil, "which", lambda name, smi=smi: smi)
        run.setup()
        assert (asked[-2][-1] if "--index-url" in asked[-2] else None) == index
    pinned = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["tool"]["pixi"]["pypi-dependencies"]["torch"]["version"]
    assert f"torch{pinned}" == f"torch=={run.TORCH}" in asked[-2]  # the version the benchmark's rows are measured with
    monkeypatch.setenv("TORCH_INDEX", "https://mine")
    codes[:] = [1]
    with pytest.raises(SystemExit, match="TORCH_INDEX"):
        run.setup()
    assert asked[-1][-1] == "https://mine"


def test_the_gpu_is_the_default_only_where_there_is_one(monkeypatch):
    """Without an NVIDIA GPU, an app asked to run on one fails; a shell that hid its GPUs keeps them hidden, and one given a
    GPU by its scheduler runs on that one."""
    for smi, visible, default in ((None, None, "cpu"), ("nvidia-smi", None, "0"), ("nvidia-smi", "3,1", "3"), ("nvidia-smi", "", "cpu"), ("nvidia-smi", "-1", "cpu")):
        monkeypatch.setattr(shutil, "which", lambda name, smi=smi: smi)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        if visible is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert runpy.run_module("fidopt.cli")["GPU"] == default
    # a scheduler may name it by its UUID: nvidia-smi gives its index, or nothing of a GPU that is not there
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **how: types.SimpleNamespace(stdout={"GPU-12ab": "2\n"}.get(command[2], "No devices were found\n")))
    assert cli.gpu_name("GPU-12ab") == cli.gpu_name("2") == "2" and cli.gpu_name("cpu") == "cpu"
    with pytest.raises(argparse.ArgumentTypeError, match="GPU-ffff"):
        cli.gpu_name("GPU-ffff")


def test_an_environment_of_the_apps_from_before_an_upgrade_is_refused(monkeypatch, tmp_path):
    """fidopt upgraded without fidopt setup: the apps would run on the former KonfAI. A Python the user names is theirs."""
    from importlib.metadata import version
    monkeypatch.setattr(run, "RUNNER", tmp_path)
    python, site = tmp_path / "venv" / "bin" / "python", tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    for package, held in (("konfai", version("konfai")), ("konfai_apps", "1.0"), ("konfai_reg", version("konfai-apps"))):
        (site / f"{package}-{held}.dist-info").mkdir(parents=True)
        (site / f"{package}-{held}.dist-info" / "METADATA").write_text(f"Name: {package.replace('_', '-')}\nVersion: {held}\n")
    with pytest.raises(SystemExit, match="konfai-apps 1.0, fidopt .*fidopt setup again"):
        run.ready([str(python)])
    (site / "konfai_apps-1.0.dist-info" / "METADATA").write_text(f"Name: konfai-apps\nVersion: {version('konfai-apps')}\n")
    run.ready([str(python)])
    run.ready([sys.executable])


def test_a_child_a_run_started_is_its_own_on_the_gpu_another_process_is_not(monkeypatch):
    monkeypatch.setenv("FIDOPT_DATA", "corpus")  # a benchmark run's, not a check's
    child = subprocess.Popen(["sleep", "5"])
    try:
        assert run.foreign({child.pid: 100.0, 1: 50.0}, [os.getpid()]) == [1]
    finally:
        child.kill()


def test_a_desktop_on_the_gpu_is_not_another_run(monkeypatch):
    """Its programs open a compute context they keep idle: nvidia-smi lists them with those that compute."""
    monkeypatch.setenv("FIDOPT_DATA", "corpus")
    monkeypatch.delenv("FIDOPT_RESULTS", raising=False)
    monkeypatch.setattr(run, "WAIT", 0)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    types = {"0": "C+G", "1": "C"}  # it draws on the first GPU, and only computes on the second
    monkeypatch.setattr(run, "_nvidia_smi", lambda *a: ["# gpu pid type fb ccpm command", *(
        f"    {gpu}          1   {kind}     56      0    launcher" for gpu, kind in types.items() if "-i" not in a or gpu == a[a.index("-i") + 1])]
                        if "pmon" in a else ["1, 56"])
    run.exclusive("0")
    assert not run.sampled([psutil.Process()], "0", {"ram_mb": 0.0, "vram_mb": 0.0})
    with pytest.raises(SystemExit, match="process 1:"):
        run.exclusive("1")
    assert run.sampled([psutil.Process()], "1", {"ram_mb": 0.0, "vram_mb": 0.0})


def test_a_method_writing_part_of_the_structures_is_scored_on_those_its_coverage_shown(monkeypatch, tmp_path):
    """A sub-task that writes the glands of a head and neck set is not scored 0 on the 24 structures it never writes;
    a structure it writes but missed on a case still counts 0."""
    boarded(monkeypatch, tmp_path, {"cases": ["a", "b"], "task": "segmentation", "truth": {"labels": {"1": "spleen", "2": "liver", "3": "stomach"}}},
            {"part": {"structures": ["spleen", "liver"]}, "all": {}})
    rows = {"a": {"case": "a", "per_structure": {"spleen": [0.9, 2.0, 0.8], "liver": [0.7, 4.0, 0.6], "stomach": [0.0, None, 0.0]}},
            "b": {"case": "b", "per_structure": {"spleen": [0.0, None, 0.0], "liver": [0.8, 3.0, 0.7], "stomach": [0.0, None, 0.0]}}}
    for r in rows.values():
        r["dice"] = float(np.mean([v[0] for v in r["per_structure"].values()]))
    part, whole = tables.line("x", "part", rows), tables.line("x", "all", rows)
    assert part["coverage"] == [2, 3] and abs(part["dice"] - (0.8 + 0.4) / 2) < 1e-9  # spleen missed on b: 0, stomach left out
    assert "coverage" not in whole and abs(whole["dice"] - (1.6 / 3 + 0.8 / 3) / 2) < 1e-9
    assert part["structures"] == {"spleen": [0.45, 2.0], "liver": [0.75, 3.5]}
    # maps computed elsewhere (fidopt score) name no structure: those one of them holds are theirs
    maps = tables.line("x", "maps", {c: {**r, "missing": [n for n, v in r["per_structure"].items() if v[1] is None]} for c, r in rows.items()})
    assert maps["coverage"] == [2, 3] and maps["dice"] == part["dice"] and maps["_lacks"] == part["_lacks"]
    # maps of other label ids hold none of them: their line is not ranked, and takes no other line's rank
    wrong = tables.line("x", "wrong", {c: {"case": c, "per_structure": dict.fromkeys(("spleen", "liver", "stomach"), [0.0, None, 0.0]),
                                           "missing": ["spleen", "liver", "stomach"], "dice": 0.0} for c in "ab"})
    order = dict(tables.ranked({("part", "m"): part, ("wrong", "m"): wrong}))
    assert order[("part", "m")]["rank"] == 1 and "rank" not in order[("wrong", "m")]


def test_a_structure_no_case_holds_keeps_no_line_off_a_board(monkeypatch, tmp_path):
    """The dataset names three structures, its cases hold two: a line of these two writes all there is to write, and is
    ranked with those that name the third; its coverage is of what the cases hold."""
    boarded(monkeypatch, tmp_path, {"cases": ["a", "b"], "task": "segmentation", "truth": {"labels": {"1": "liver", "2": "spleen", "3": "brain"}}},
            {"two": {"structures": ["liver", "spleen"]}, "three": {"structures": ["liver", "spleen", "brain"]}, "one": {"structures": ["liver"]}})
    rows = lambda dice: {c: {"case": c, "missing": [], "per_structure": {"liver": [dice, 2.0, dice], "spleen": [dice, 2.0, dice]}} for c in "ab"}
    lines = {(m, "here"): tables.line("x", m, rows(d)) for m, d in (("two", 0.9), ("three", 0.8), ("maps", 0.95), ("one", 0.99))}
    assert lines["two", "here"]["coverage"] == [2, 2] and lines["one", "here"]["coverage"] == [1, 2]
    order = tables.ranked(lines)
    assert [k[0] for k, v in order if "rank" in v] == ["maps", "two", "three"] and not any(k.startswith("_") for _, v in order for k in v)


def test_the_datasets_of_a_structure_are_found_by_its_names(monkeypatch, tmp_path, capsys):
    """``fidopt datasets --structure``: by any name the vocabulary knows it by; one nobody holds says so."""
    of = lambda task, truth: {"task": task, "cases": ["a"], "truth": truth}
    hub(monkeypatch, tmp_path, {"Belly": of("segmentation", {"labels": {"1": "spleen", "2": "kidney_left"}}), "Skin": of("segmentation", {"labels": {"1": "lesion_core"}}),
                                "Pairs": of("registration", {"landmarks": "points"})})
    for name in ("Left Kidney", "kidney", "spleen"):  # a name without its side finds either
        monkeypatch.setattr(sys, "argv", ["fidopt", "datasets", "--structure", name, "--json"])
        cli.main()
        assert [(d["name"], d["structures"]) for d in json.loads(capsys.readouterr().out)] == [("Belly", ["spleen", "kidney_left"])]
    for name, found in (("kidneys", "Belly"), ("lesion", "Skin")):  # a whole by one of its parts, and what is named after it
        monkeypatch.setattr(sys, "argv", ["fidopt", "datasets", "--structure", name, "--json"])
        cli.main()
        assert [d["name"] for d in json.loads(capsys.readouterr().out)] == [found]
    # what a dataset takes on the disk, as its corpus repository says; nothing where no repository holds its cases
    (corpus.folders()[0] / "partitions.json").write_text(json.dumps({"datasets": {"Belly": {"bytes": 1_260_000_000}, "Skin": {"bytes": 1_204_752}, "Pairs": {}}}))
    monkeypatch.setattr(sys, "argv", ["fidopt", "datasets"])
    cli.main()
    assert [re.findall(r" dev +(.*?) {2}", line) for line in capsys.readouterr().out.splitlines()] == [["1.3 GB"], [""], ["1 MB"]]
    for asked, said in ((["tail"], "no dataset names tail among its labels"), (["spleen", "--task", "synthesis"], "no synthesis dataset names spleen")):
        monkeypatch.setattr(sys, "argv", ["fidopt", "datasets", "--structure", *asked])
        with pytest.raises(SystemExit, match=said):
            cli.main()


def test_a_structure_is_looked_for_under_each_of_its_names(monkeypatch, tmp_path, capsys):
    """One list for a name and its synonym, and a word finds what it is a part of the name of: tumor, liver_tumour."""
    monkeypatch.setattr(structures, "vocabulary", lambda: {"aliases": {"liver_tumour": ["liver tumor"], "kidneys": ["kidney"], "esophagus": ["oesophagus"]}, "merges": {}})
    hub(monkeypatch, tmp_path, {name: {"task": "segmentation", "cases": ["a"], "truth": {"labels": {"1": label}}} for name, label in
                                (("Liver", "liver_tumour"), ("Kidney", "kidney_cyst"), ("Gullet", "oesophagus_tumour"), ("Livery", "delivery"))})
    for asked, found in (("tumor", ["Liver"]), ("tumour", ["Gullet", "Liver"]), ("kidneys", ["Kidney"]), ("kidney", ["Kidney"]), ("esophagus", ["Gullet"]), ("liver", ["Liver"])):
        assert [d["name"] for d in cli.listing(None, asked)] == found, asked


def test_the_catalog_is_the_datasets_the_methods_and_the_corpus_built_here(monkeypatch, tmp_path, capsys):
    """``fidopt catalog``: what an agent chooses from, as JSON; with a dataset, its descriptor and its task's methods."""
    sample_hub(monkeypatch, tmp_path)
    for folder in ("Seg/test/c1", "Syn/test", "results/laptop"):  # a case, a split without one, the development rows
        (tmp_path / "corpus" / folder).mkdir(parents=True)
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "corpus"))

    def catalog(*arguments):
        monkeypatch.setattr(sys, "argv", ["fidopt", "catalog", *arguments])
        cli.main()
        return json.loads(capsys.readouterr().out)

    every = catalog()
    assert [d["name"] for d in every["datasets"]] == ["RegClosed", "RegOpen", "Seg", "Syn"]
    assert {m["name"]: m["task"] for m in every["methods"]} == {"me/Apps:Reg": "registration", "me/Apps:Seg": "segmentation", "me/Apps:Syn": "synthesis"}
    assert every["methods"][0] == {"name": "me/Apps:Reg", "task": "registration", "title": "A registration", "summary": "Made up.", "restriction": None,
                                   "license": "MIT", "training_license": None, "version": "1.0", "device": "cpu", "modalities": None}
    assert every["corpus"] == {"path": str(tmp_path / "corpus"), "datasets_present": ["Seg"]}
    of_task = catalog("--task", "synthesis")
    assert [d["name"] for d in of_task["datasets"]] == ["Syn"] and [m["name"] for m in of_task["methods"]] == ["me/Apps:Syn"]
    one = catalog("Seg")
    assert one["dataset"]["cases"] == ["c1", "c2"] and one["dataset"]["task"] == "segmentation" and one["methods"] == ["me/Apps:Seg"]
    monkeypatch.delenv("FIDOPT_DATA")
    assert catalog("Seg")["corpus"] == {"path": None, "datasets_present": []}
    monkeypatch.setattr(run, "UNREAD", {"me/Apps"})  # printed all the same, and never passed for whole
    with pytest.raises(SystemExit, match="1"):
        catalog()
    monkeypatch.setattr(sys, "argv", ["fidopt", "table", "--track"])
    for unread, code in ((set(), 0), ({"me/corpus"}, 1)):  # the tracks of a repository that could not be read are not there
        monkeypatch.setattr(corpus, "UNREAD", unread)
        with pytest.raises(SystemExit) as end:
            cli.main()
        assert end.value.code == code


def test_the_ranking_is_the_mean_rank_over_the_shared_metrics():
    lines = {("a", "m"): {"cases": 2, "of": 2, "dice": 0.8, "sdlogj": 0.3}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.7, "sdlogj": 0.1},
             ("c", "m"): {"cases": 1, "of": 2, "dice": 0.99, "sdlogj": 0.0}}
    order = tables.ranked(lines)
    assert [k[0] for k, _ in order] == ["a", "b", "c"] and order[0][1]["rank"] == order[1][1]["rank"] == 1.5
    assert "rank" not in order[2][1]  # an incomplete line is shown, not ranked
    both = dict(tables.ranked({(m, "m"): {"cases": 2, "of": 2, "dice": d, "dice_organs": o, "sdlogj": s} for m, d, o, s in (("a", .9, .5, .3), ("b", .8, .6, .2), ("c", .7, .7, .1))}))
    assert [both[m, "m"]["rank"] for m in "abc"] == [2.5, 2, 1.5]  # people's labels and a program's organs are one measure between them
    again = {("a", "old"): {"cases": 2, "of": 2, "dice": 0.5, "date": "2026-01-01"}, ("a", "new"): {"cases": 2, "of": 2, "dice": 0.6, "date": "2026-02-01"},
             ("identity", "none"): {"cases": 2, "of": 2, "dice": 0.4}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.55}}
    order = dict(tables.ranked(again))
    assert order[("a", "new")]["rank"] == 1 and order[("b", "m")]["rank"] == 2  # one ranked line a method: the latest
    assert "rank" not in order[("a", "old")] and "rank" not in order[("identity", "none")]  # the reference is not ranked
    nothing = dict(tables.ranked({("a", "m"): {"cases": 2, "of": 2, "failed": 2, "dice": 0.4}, ("b", "m"): {"cases": 2, "of": 2, "failed": 1, "dice": 0.3}}))
    assert "rank" not in nothing[("a", "m")] and nothing[("b", "m")]["rank"] == 1  # a line that failed everywhere is not ranked
    stale = dict(tables.ranked({("a", "m"): {"cases": 2, "of": 2, "sdlogj": 0.01}, ("b", "m"): {"cases": 2, "of": 2, "dice": 0.3, "sdlogj": 0.2}}))
    assert "rank" not in stale[("a", "m")] and stale[("b", "m")]["rank"] == 1  # a line without the main measure is not ranked
    below = dict(tables.ranked({("identity", "none"): {"cases": 2, "of": 2, "dice": 0.6, "sdlogj": 0.0},
                                ("shift", "m"): {"cases": 2, "of": 2, "dice": 0.59, "sdlogj": 0.0},
                                ("demons", "m"): {"cases": 2, "of": 2, "dice": 0.69, "sdlogj": 0.1}}))
    assert below[("shift", "m")]["below_zero"] and "rank" not in below[("shift", "m")]  # no better than the zero field
    assert below[("demons", "m")]["rank"] == 1 and "below_zero" not in below[("demons", "m")]
    tre = dict(tables.ranked({("identity", "none"): {"cases": 2, "of": 2, "tre": 5.0}, ("a", "m"): {"cases": 2, "of": 2, "tre": 5.5}}))
    assert tre[("a", "m")]["below_zero"]  # without labels, the landmark error: lower is better
    undefined = dict(tables.ranked({("identity", "none"): {"cases": 2, "of": 2, "dice": 0.6}, ("a", "m"): {"cases": 2, "of": 2, "dice": 0.7},
                                    ("broken", "m"): {"cases": 2, "of": 2, "dice": float("nan"), "sdlogj": 0.01}}))
    assert undefined[("broken", "m")]["below_zero"] and "rank" not in undefined[("broken", "m")]  # a NaN mean beats nothing
    floor = dict(tables.ranked({("identity", "none"): {"cases": 2, "of": 2, "mae": 300.0}, ("m", "x"): {"cases": 2, "of": 2, "mae": 900.0}}, zero_ranked=True))
    assert floor[("m", "x")]["rank"] == 2 and "below_zero" not in floor[("m", "x")]  # a synthesis's floor is ranked, not a bar


def test_a_synthesis_board_without_its_floor_ranks_nothing(monkeypatch):
    """The source as given is a synthesis's floor: without its line, a method far below it would pass for the best."""
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"task": "synthesis", "cases": ["a", "b"]})
    whole = lambda dataset, method, rows, cases=None, protocol=None: {"cases": 2, "of": 2, "mae": rows["a"]["mae"]}  # noqa: E731
    monkeypatch.setattr(tables, "line", whole)
    lines = {("m", "x"): {"a": {"mae": 900.0}}, ("n", "x"): {"a": {"mae": 950.0}}}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else dict(lines))
    monkeypatch.setattr(run, "refusal", lambda method, dataset: None)
    assert [k[0] for k, v in tables.board("S") if "rank" not in v] == ["m", "n"]
    monkeypatch.setattr(tables, "line", lambda dataset, method, rows, cases=None, protocol=None: {**whole(dataset, method, rows), "cases": 1 if method == "identity" else 2})
    lines[("identity", "none")] = {"a": {"mae": 300.0}}
    assert not any("rank" in v for _, v in tables.board("S"))  # a floor on one case of two is none
    monkeypatch.setattr(tables, "line", whole)
    assert {k[0]: v.get("rank") for k, v in tables.board("S")} == {"identity": 1, "m": 2, "n": 3}
    # the development board, the same way
    monkeypatch.setattr(tables, "development_cases", lambda dataset: ["a", "b"])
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
    part = board({("a", "m"): {"dice": 0.9, "_held": ["liver", "spleen", "tumor"], "_lacks": ["tumor"]}, ("b", "m"): {"dice": 0.7}})
    assert "rank" not in part[("a", "m")] and part[("b", "m")]["rank"] == 1
    # as many structures, but not the same: a tumor's Dice is never ranked among the livers'
    other = board({("a", "m"): {"dice": 0.9, "_held": ["liver", "tumor"], "_lacks": ["tumor"]}, ("b", "m"): {"dice": 0.95, "_lacks": ["tumor"]}, ("c", "m"): {"dice": 0.5, "_lacks": ["liver"]}})
    assert "rank" not in other[("c", "m")] and [other[(m, "m")]["rank"] for m in "ab"] == [2, 1]
    # a structure a method leaves out has no distance: a segmentation's HD95 is shown, never ranked
    hub(monkeypatch, tmp_path, {"Seg": {"task": "segmentation"}, "Reg": {}})
    assert "hd95" in corpus.descriptor("Seg")["unranked"] and "hd95" not in corpus.descriptor("Reg").get("unranked", [])


def test_a_failed_registration_never_helps_its_line(monkeypatch):
    """A failed case is the unregistered pair, its SDlogJ the line's worst (the zero field's 0 would reward the
    failure); without an unregistered row to stand in, the line is incomplete."""
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b", "c"]})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    rows = {"a": {"case": "a", "dice": 0.9, "sdlogj": 0.2, "seconds": 10}, "b": {"case": "b", "dice": 0.8, "sdlogj": 0.4},
            "c": {"case": "c", "error": "out of memory"}}
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {c: {"case": c, "dice": 0.5, "sdlogj": 0.0} for c in "abc"})
    out = tables.line("x", "m", rows)
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {c: {"case": c, "dice": 0.5, "sdlogj": 0.0} for c in "ab"})
    alone = tables.line("x", "m", rows)
    assert out["cases"] == 3 and abs(out["dice"] - 2.2 / 3) < 1e-12 and abs(out["sdlogj"] - 1.0 / 3) < 1e-12
    assert out["failed"] == 1 and out["seconds"] == 10  # the time of the cases that ran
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


def test_an_emptied_label_is_an_infinite_distance_the_organizers_way():
    info = {"challenge_measures": {"sdlogj_in_mask": False, "labels": [1, 2]}}
    row = {"spacing": [2.0, 2.0, 2.0], "labels": [1, 2], "per_label": {"1": [0.8, 4.0], "2": [0.0, None]}}
    out = tables.challenge_case(info, row)
    assert out["DSC"] == 0.4 and out["HD95"] == np.inf


def test_a_value_a_note_says_is_no_result_is_none_with_the_challenges_measures_either(monkeypatch):
    info = {"cases": ["a"], "challenge_measures": {"sdlogj_in_mask": False, "labels": [], "std_ddof": 0}}
    monkeypatch.setattr(tables, "descriptor", lambda dataset: info)
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [{"exclude": ["tre"]}] if method == "made the landmarks" else [])
    rows = {"a": {"tre": 0.004, "sdlogj": 0.1}}
    assert set(tables.challenge_measures("D", "made the landmarks", rows)) == {"SDlogJ"} and set(tables.challenge_measures("D", "another", rows)) == {"TRE", "SDlogJ"}
    assert tables.left_out("made the landmarks", "D") == {"tre", "rtre"} and not tables.left_out("another", "D")  # nor does the site publish them case by case


def test_a_track_ranks_by_the_mean_place_as_the_site_does(monkeypatch):
    boards = {"d1": [(("A", "x"), {"rank": 1.0}), (("B", "x"), {"rank": 2.0, "restriction": "GPL 3.0"}), (("C", "x"), {"rank": 3.0}), (("D", "x"), {"rank": 4.0})],
              "d2": [(("A", "x"), {"rank": 7 / 3}), (("B", "x"), {"rank": 5 / 3}), (("C", "x"), {"rank": 2.0})]}
    monkeypatch.setattr(tables, "board", lambda dataset, protocol=None: [] if protocol else boards[dataset])
    monkeypatch.setattr(tables, "entered", lambda name, research=False: ["d1", "d2"])
    order = tables.track("t")
    assert [(m, v.get("rank")) for m, v in order] == [("B", 1.5), ("A", 2.0), ("C", 2.5), ("D", None)]
    assert order[0][1]["restriction"] == "GPL 3.0" and "restriction" not in order[1][1]
    boards["d2"] = [(("E", "x"), {"rank": 1.0}), (("D", "x"), {"rank": 2.0})]  # none on both but D: then the lower mean place, whatever the names
    boards["d1"] = [(("Z", "x"), {"rank": 1.0}), (("A", "x"), {"rank": 2.0}), (("C", "x"), {"rank": 3.0})]
    assert [m for m, _ in tables.track("t")] == ["E", "Z", "A", "D", "C"]


def test_lint_finds_what_a_dataset_a_method_or_a_note_lacks(monkeypatch, tmp_path):
    """fidopt lint: a whole dataset passes; a descriptor without its fields or its LICENSE.md, a derived one away from its
    source's license, a track defined two ways, subjects shared one way (with a dataset on the hub), a method without a device, a note on no dataset
    fail. --fix writes the LICENSE.md its descriptor gives, and a license changed makes it stale."""
    good = {"title": "t", "description": "A pair.", "task": "registration", "anatomy": ["lung"], "dimension": 3, "unit": "mm", "setting": "same patient",
            "modalities": ["ct", "ct"], "alignment": "provider", "origin": ["https://example.org"], "source": {"layout": {"fixed": "f.mha"}}, "split": "Two.", "notes": ["n"],
            "truth": {"labels": {"1": "lung"}, "quality": {"labels": "expert"}}, "cases": ["c1", "c2"], "license": "CC-BY-4.0",
            "tracks": {"lung": {"title": "Lung CT"}}, "credit": "A. Author et al., A lung set, Sci Data 2020"}
    hub(monkeypatch, tmp_path, {
        "Good": good, "Bare": {"cases": ["c1"], "license": "CC-BY-4.0"},
        "Elsewhere": {"title": "e", "description": "An image.", "task": "segmentation", "from": {"dataset": "Good", "images": ["fixed"]}, "license": "CC-BY-NC-4.0",
                      "modalities": ["ct"], "truth": {"quality": {"labels": "expert"}}, "notes": ["n"], "tracks": {}},
        "Twice": {**good, "tracks": {"lung": {"title": "Lung CT, another title"}}}, "Odd": {**good, "spdx": "CC-BY-4.0", "license": "CC-BY-9.0"},
        "OneWay": {**good, "tracks": {}, "shared_subjects": {"datasets": ["Good", "Unpublished"], "cases": {"x": "Good/c9", "y": "Unpublished/u1"}}}},
        {"whole": APP, "deviceless": {**APP, "device": "tpu"}, "untold": {k: v for k, v in APP.items() if k != "training_license"},
         "unsaid": {**APP, "device": None}, "through": {**APP, "presets_only": True, "presets": {"fast": {"description": "d", "license": "CC-BY-9.0"}}}})
    usage = '"""\n    python prepare.py RAW OUT [CASE ...]\n    python prepare.py --pool OUT\n"""\n'
    for name in ("Good", "Twice", "OneWay"):
        (tmp_path / "datasets" / name / "checksums.json").write_text(json.dumps({"c1/fixed.ome.zarr": "x", "c2/fixed.ome.zarr": "x"}))
        (tmp_path / "datasets" / name / "prepare.py").write_text(usage), (tmp_path / "datasets" / name / "thumb.webp").touch()
    assert corpus.standard_prepare(tmp_path / "datasets" / "Good" / "prepare.py"), "the usage lines changed: write them here"
    assert any("LICENSE.md" in p for p in lint.dataset("Good"))
    lint.lint(["Good"], fix=True)
    with pytest.raises(SystemExit, match="name the datasets"):
        lint.lint([], fix=True)
    text = (tmp_path / "datasets" / "Good" / "LICENSE.md").read_text()
    assert "[CC BY 4.0](https://example.org/CC-BY-4.0)" in text and "any purpose" in text
    assert "Credit: A. Author" in text and "Changes:" in text
    assert lint.dataset("Good") == [] and lint.method("whole") == []
    with mock.patch.object(lint, "descriptor", lambda name: {**descriptor(name), "license": "CC-BY-NC-4.0"}):
        assert any("LICENSE.md" in p for p in lint.dataset("Good"))
    scans, again = "https://doi.org/10.5555/K9.2016.ABC", {"credit": "B. (2016). Scans. <https://doi.org/10.5555/k9.2016.abc>; A. Author"}
    for credited in ({}, again):  # images of an archive with terms of its own: their collection is cited, and its terms told
        with mock.patch.object(lint, "descriptor", lambda name, said=credited: {**descriptor(name), "origin": [scans], **said}):
            assert any("K9.2016.ABC of The Archive" in p for p in lint.dataset("Good")) == (not credited)
            assert "under its policy" in lint.license("Good")
    with mock.patch.object(lint, "descriptor", lambda name: {**descriptor(name), "origin": [scans, *(f"https://www.Archive.example/collection/{x}/" for x in "ab")], **again}):
        assert any("by its page alone" in p for p in lint.dataset("Good"))  # two collections, one DOI
    with mock.patch.object(lint, "descriptor", lambda name: {k: v for k, v in descriptor(name).items() if k != "credit"}):
        assert any("'credit' is a required property" in p for p in lint.dataset("Good"))  # every dataset names its creators
    with mock.patch.object(corpus, "held_by", lambda name: "fideus-labs/fidopt-restrictive"):
        assert any("its license puts it in fideus-labs/fidopt" in p for p in lint.dataset("Good"))  # open: not the restrictive repository's
    (tmp_path / "datasets" / "Good" / "thumb.webp").unlink()
    for name in ("c1", "of_a_former_draw"):
        (tmp_path / "datasets" / "Good" / "test" / name).mkdir(parents=True)
    said = " ".join(lint.dataset("Good"))
    assert "no thumb.webp" in said and "test/ holds of_a_former_draw, no test case" in said
    (tmp_path / "datasets" / "Good" / "test" / "of_a_former_draw").rmdir(), (tmp_path / "datasets" / "Good" / "thumb.webp").touch()
    split = {"cases": ["c1", "c2"], "development": ["c2", "d1"], "draw": {"held_out": ["d1"]}}
    with mock.patch.object(lint, "descriptor", lambda name: {**descriptor(name), **split}):
        said = " ".join(lint.dataset("Good"))
        assert "c2: both a test and a development case" in said and "d1: held out of the draw" in said and "checksums_development.json does not hold" in said
    for left, known in (({"c1": ["spleen"]}, True), ({"c1": ["splene"]}, False), ({"c9": ["spleen"]}, False)):
        with mock.patch.object(lint, "descriptor", lambda name, left=left: {**descriptor(name), "truth": {**descriptor(name)["truth"], "labels": {"1": "spleen"}, "not_annotated": left}}):
            assert any("a structure it does not have" in p for p in lint.dataset("Good")) == (not known)
    odd = " ".join(lint.dataset("Odd"))  # a key outside the contract, and a license licenses.json does not list
    assert "'spdx' was unexpected" in odd and "CC-BY-9.0 is not in licenses.json" in odd
    assert any("'origin' is a required property" in p for p in lint.dataset("Bare"))
    assert any("device" in p for p in lint.method("deviceless")) and any("training_license" in p for p in lint.method("untold"))
    with mock.patch.object(lint, "descriptor", lambda name: {**{k: v for k, v in descriptor(name).items() if k != "alignment"}, "task": "synthesis"}):
        assert any("is a registration track" in p for p in lint.dataset("Twice"))  # a track without a task is a registration's
    assert any("beside its source" in p for p in lint.dataset("Elsewhere"))
    assert any("track lung" in p for p in lint.dataset("Twice"))
    with mock.patch.object(lint, "descriptor", lambda name: {**descriptor(name), "tracks": {"lung": 1}, "source": {**good["source"], "fetch": "RAW OTU"}}):
        said = " ".join(lint.dataset("Good"))
        assert "tracks.lung: 1 is not of type 'object'" in said and "source.fetch: 'RAW OUT' was expected" in said
    assert len([p for p in lint.dataset("OneWay") if "Good" in p]) == 2  # not named back, and c9 is no test case
    assert not [p for p in lint.dataset("OneWay") if "Unpublished" in p]  # a dataset not on the hub is named, never checked
    for reader, found in (("Good", False), ("Missing", True)):  # another dataset's prepare.py: only one on the hub runs
        (tmp_path / "datasets" / "Twice" / "prepare.py").write_text(usage + f'READER = folder("{reader}") / "prepare.py"\n')
        assert any("Missing, which is no dataset" in p for p in lint.dataset("Twice")) == found
    assert lint.method("deviceless")
    with contextlib.redirect_stdout(io.StringIO()):
        assert lint.lint(["Odd"], fix=True) == 1  # a descriptor that says it wrong is told, its LICENSE.md not written
    assert any("xr" in p for p in corpus.flaws("app", {"modalities": ["xr"]}))
    assert corpus.flaws("leaderboard", None)  # what is not an object is refused, not an error
    assert any(p.startswith("alignment") for p in corpus.flaws("dataset", {"task": "segmentation", "alignment": "provider"}))  # a pair's start, of a registration alone
    assert any(p.startswith("url") for p in corpus.flaws("license", {"name": "x", "use": "open", "url": "javascript:alert(1)"}))  # a link is a web address
    assert [any(p.startswith("related") for p in corpus.flaws("app", {"related": said})) for said in (
        [{"title": "A", "url": "https://doi.org/1"}], [{"title": "A", "url": "javascript:alert(1)"}], [{"title": "A"}], [])] == [False, True, True, True]
    assert not [p for p in corpus.flaws("dataset", {"source": {"layout": {"fixed_ignore": "i.mha"}}}) if "fixed_ignore" in p]
    assert "unsaid" not in run.methods()  # an app that does not say what it is run on is not a method
    assert descriptor("Elsewhere")["credit"] == good["credit"]  # a derived dataset owes its source's creators the same
    none = [p for said in ({"license": "NONE"}, {"training_license": "NONE AND CC-BY-4.0"}, {"training_license": "NONE"}) for p in corpus.flaws("app", said) if "NONE is not in" in p]
    assert len(none) == 2  # NONE says it learned from no data: of the training data alone, and alone
    monkeypatch.setattr(published, "notes", lambda: [{"method": "whole", "dataset": "Nowhere", "note": "n"}])
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert lint.lint([]) == 1 and lint.lint(["Good"]) == 0
    with mock.patch.object(corpus, "licenses", lambda: {"CC-BY-4.0": {"name": "CC BY 4.0", "use": "opne"}}), contextlib.redirect_stdout(io.StringIO()) as bad:
        assert lint.lint(["Good"], fix=True) == 1  # a license whose use is none of the three is told before a check reads it
    assert "license CC-BY-4.0: use: 'opne' is not one of" in bad.getvalue()
    assert "note whole on Nowhere" in out.getvalue() and "deviceless" in out.getvalue()
    assert "through: CC-BY-9.0 is not in" in out.getvalue()  # an app run only through its presets is read, its presets' licenses too


def test_the_geometry_segmenter_imports():
    """segmentation_models_pytorch imports torchvision, whose operators load only on the torch they were built for."""
    import segmentation_models_pytorch  # noqa: F401


def test_the_evaluation_takes_the_blocks_a_truth_allows_and_names_the_rows(monkeypatch, tmp_path):
    folder = tmp_path
    hub(monkeypatch, tmp_path / "hub", {"Brains": {"anatomy": ["brain"], "modalities": ["mr", "mr"], "truth": {"labels": {"1": "hippocampus_left"}}}})
    (folder / "truth").mkdir()
    for name in ("fixed_labels.ome.zarr", "moving_labels.ome.zarr", "fixed_labels_tumour.ome.zarr", "moving_labels_tumour.ome.zarr"):
        store.write(sitk.Image(4, 4, 4, sitk.sitkUInt8) + 1, folder / "truth" / name)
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
    # the labels the dataset declares, every one of another set
    assert [small[f"WARPED_LABELS{s}"][f"FIXED_LABELS{s}"]["HD95"]["labels"] for s in ("", "_tumour")] == [[1], "None"]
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
    (corpus.folders()[0] / dataset).mkdir(parents=True, exist_ok=True)
    (corpus.folders()[0] / dataset / "dataset.json").write_text(json.dumps({"cases": ["a"], "large": True, "anatomy": ["synthetic"], **info}))
    build.build(dataset, folder / "source", None, record=True)
    assert build.verify(dataset)
    return Case(dataset, "a", folder / "data" / dataset / "test" / "a")


def smooth(shape, seed=0, top=1000) -> np.ndarray:
    volume = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), max(shape) / 25)
    return ((volume - volume.min()) / np.ptp(volume) * top).astype(np.int16 if top > 255 else np.uint8)


def pair_3d(folder: Path) -> tuple[Case, sitk.Image, sitk.Transform]:
    """A 3D large case: a moving image on its own grid, rigidly moved, its landmarks in voxels of each image and its
    starting alignment known; the provider's moving image and that transform, to compare with."""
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
    known = corpus.folders()[0] / "Large3D" / "alignment" / "a.tfm"
    known.parent.mkdir(parents=True)
    sitk.WriteTransform(inverse, str(known))
    case = built(folder, "Large3D", files, {"alignment": "elastix-rigid", "modalities": ["mr", "mr"], "source": {"layout": layout}})
    return case, moving, inverse


@contextlib.contextmanager
def large_corpus(monkeypatch, folder: Path, chunks=None, label_voxels=None):
    """A repository and a corpus of their own in ``folder``, and large.py's sizes made small enough for a test to
    cross many blocks and levels."""
    local_hub(monkeypatch, folder / "repository")
    monkeypatch.setenv("FIDOPT_DATA", str(folder / "data"))
    monkeypatch.setattr(large, "CHUNKS", chunks or {2: (64, 256), 3: (16, 32)})
    monkeypatch.setattr(large, "LABEL_VOXELS", label_voxels or large.LABEL_VOXELS)
    yield folder


def test_a_large_image_is_stored_as_levels_that_cover_it(monkeypatch, tmp_path):
    """Level 0 is the provider's pixels and channels; each level halves the axes, rounded up, and covers the image;
    a label map keeps its labels; the checksum of a store is one entry that follows its content."""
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
        assert large.grid(path, 2).origin == (-3.0 + 1.5 * 0.5, 10.0 + 1.5 * 0.25)  # the center of 4 x 4 voxels of level 0
        once = build.digest(path)
        large.write(da.from_array(rgb, chunks=(3, 500, 500)), path, (0.5, 0.25), (-3.0, 10.0))
        assert build.digest(path) == once  # whatever the blocks it was computed in
        rgb[1, 500, 400] += 1
        large.write(da.from_array(rgb, chunks=(3, 300, 300)), path, (0.5, 0.25), (-3.0, 10.0))
        assert build.digest(path) != once
        monkeypatch.chdir(folder)  # a store of the working folder: read again, it is the one written last
        for value in (1, 2):
            large.write(da.full((8, 8), value, np.uint8), Path("here.ome.zarr"), (1.0, 1.0), (0.0, 0.0))
            assert sitk.GetArrayFromImage(large.read(Path("here.ome.zarr"))).max() == value
        path = Path(folder) / "labels.ome.zarr"
        large.write(da.from_array(labels, chunks=16), path, (1.0, 1.1, 1.2), (0.0, 0.0, 0.0), labels=True)
        assert all(set(np.unique(sitk.GetArrayFromImage(large.read(path, k)))) == {0, 3, 7} for k in range(3))


def test_a_large_pair_is_aligned_block_by_block_as_in_memory(monkeypatch, tmp_path):
    """The out-of-core alignment places the moving store by its header, as build.place places an image: its voxels
    kept, what it showed at T(x) now at x, in 3D and on an RGB slide; the corpus keeps one checksum a store."""
    with large_corpus(monkeypatch, tmp_path):
        case, moving, transform = pair_3d(tmp_path)
        assert case.large and case.fixed.name == "fixed.ome.zarr" and case.labels[1].name == "moving_labels.ome.zarr"
        fixed = sitk.ReadImage(f"{tmp_path}/source/a/fixed.mha")
        placed = large.read(case.moving)
        assert np.array_equal(sitk.GetArrayFromImage(placed), sitk.GetArrayFromImage(moving))  # nothing resampled
        before, after = (sitk.Resample(image, fixed, t, sitk.sitkLinear, 0.0) for image, t in ((moving, transform), (placed, sitk.Transform())))
        assert np.abs(sitk.GetArrayFromImage(before) - sitk.GetArrayFromImage(after)).max() < 1e-3  # at x, what it showed at T(x)
        y = [moving.TransformContinuousIndexToPhysicalPoint(p) for p in np.loadtxt(f"{tmp_path}/source/a/moving.csv", delimiter=",").tolist()]
        assert np.allclose([transform.TransformPoint(p) for p in np.loadtxt(case.landmarks[1], delimiter=",").tolist()], y, atol=1e-6)
        sums = json.loads((corpus.folders()[0] / "Large3D" / "checksums.json").read_text())
        assert sorted(sums) == ["a/fixed.ome.zarr", "a/moving.ome.zarr", "a/truth/fixed_labels.ome.zarr", "a/truth/fixed_landmarks.csv",
                                "a/truth/moving_labels.ome.zarr", "a/truth/moving_landmarks.csv"]
    rgb = smooth((900, 1100, 3), top=255)
    slide = sitk.GetImageFromArray(rgb, isVector=True)
    slide.SetSpacing((0.5, 0.5)), slide.SetOrigin((3.0, -7.0))
    grid = sitk.Image([1000, 800], sitk.sitkUInt8)
    grid.SetSpacing((0.45, 0.55))
    turn = sitk.Euler2DTransform((200.0, 220.0), 0.2, (12.0, -9.0))
    with large_corpus(monkeypatch, tmp_path):
        (tmp_path / "truth").mkdir()
        large.write(da.from_array(np.moveaxis(rgb, -1, 0), chunks=256), tmp_path / "moving.ome.zarr", slide.GetSpacing(), slide.GetOrigin())
        large.write(da.zeros((800, 1000), np.uint8, chunks=256), tmp_path / "fixed.ome.zarr", grid.GetSpacing(), grid.GetOrigin())
        build.place(tmp_path, turn)
        placed = large.read(tmp_path / "moving.ome.zarr")
        assert np.array_equal(sitk.GetArrayFromImage(placed), rgb)  # every pixel and color kept
        assert np.allclose(turn.TransformPoint(placed.TransformContinuousIndexToPhysicalPoint((400.0, 300.0))),
                           slide.TransformContinuousIndexToPhysicalPoint((400.0, 300.0)), atol=1e-6)


def test_a_known_warp_on_a_large_case_gives_the_voxels_and_points_of_the_whole_image(monkeypatch, tmp_path):
    """A known warp drawn on a large case's geometry moves its moving image and labels shard by shard to the voxels
    sitk.Resample gives on the whole image, its displacement crossing many shards; its landmarks land where the warp
    sends them, and its new points are pairs of the warp."""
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


def test_a_dataset_read_from_the_hub_writes_its_starts_beside_its_cases(monkeypatch, tmp_path):
    """The hub's copy of a dataset is the cache's: a start computed here, or the check's record, goes beside the cases;
    the starts the hub publishes are read from its copy. A local copy keeps its starts beside its descriptor."""
    here = tmp_path / "revision" / "D"
    (here / "alignment").mkdir(parents=True)
    (here / "alignment" / "checked.json").write_text("{}")
    monkeypatch.setattr(build, "folder", lambda dataset: here)
    monkeypatch.setitem(corpus._FETCHED, here.parent, "fideus-labs/fidopt")
    case = tmp_path / "data" / "D" / "development" / ".c.building"
    assert build._kept("D", case) == case.parent / ".alignment"
    assert build._known("D", case, "checked.json") == here / "alignment" / "checked.json"
    assert build._known("D", case, "c.tfm") == case.parent / ".alignment" / "c.tfm"
    monkeypatch.delitem(corpus._FETCHED, here.parent)
    assert build._kept("D", case) == here / "alignment"


def test_a_case_built_again_is_built_afresh(monkeypatch, tmp_path, capsys):
    """Building a case over its former build gives the same files: the warp's points are drawn once, not added to
    those of the former build, and a file the former build left is gone; its test cases are built by who holds the
    secret their warp is drawn with, and refused, the former build untouched, without it."""
    image = sitk.GetImageFromArray(smooth((40, 44, 48)))
    monkeypatch.setenv(build.SECRET, "the maintainers'")
    with large_corpus(monkeypatch, tmp_path) as folder:
        case = built(Path(folder), "Warped", {"fixed.mha": image, "moving.mha": image},
                     {"alignment": "provider", "modalities": ["mr", "mr"], "warp": {"amplitude_mm": 3, "spacing_mm": 12, "points": 30},
                      "source": {"layout": {"fixed": "fixed.mha", "moving": "moving.mha"}}})
        assert "look:" not in capsys.readouterr().out  # its truth is the warp's points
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
    with large_corpus(monkeypatch, tmp_path) as folder:
        path = Path(folder) / "fixed.ome.zarr"
        large.write(da.zeros((61, 52, 43), np.int16, chunks=16), path, (1.0, 1.1, 1.2), (5.0, -3.0, 2.0))
        fixed = large.grid(path)

        def checked(field):
            sitk.WriteImage(field, f"{folder}/field.nii.gz")
            try:
                return fields.read(f"{folder}/field.nii.gz", fixed, coarse=True)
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
        with pytest.raises(ValueError):  # off the large path, the fixed grid is required
            fields.read(f"{folder}/field.nii.gz", large.read(path))


def scored_twice(case: Case, field: sitk.Image, folder: Path) -> tuple[dict, dict]:
    """KonfAI's row for ``field`` on a large case, and score.py's numbers on the same level and points: the labels at
    the case's label level through the field as ITK reads it there, the landmarks at full resolution, the regularity
    on the field's own grid."""
    path = folder / "field.mha"
    sitk.WriteImage(field, str(path))
    row = evaluation.evaluate_registration(case.dataset, {case: path})[0][case.name]
    truth, moving = (large.read(p, large.labels_level(case)) for p in case.labels)
    sitk.WriteImage(truth, str(folder / "f.nii.gz")), sitk.WriteImage(moving, str(folder / "m.nii.gz"))
    on_labels = sitk.Resample(field, truth, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat32)
    expected = score.label_metrics(folder / "f.nii.gz", folder / "m.nii.gz", truth, on_labels, fields.zero(truth))
    if case.landmarks:
        expected.update(score.target_registration_error(field, *map(score.landmarks, case.landmarks)))
    fixed = large.read(case.fixed, large.level(case.fixed, np.prod(field.GetSize())))
    expected.update(score.regularity(field, sitk.Resample(fixed, field, sitk.Transform(), sitk.sitkLinear, 0.0)))
    return row, expected


def test_a_large_case_is_scored_like_score_py_at_its_levels(monkeypatch, tmp_path):
    """A coarse field on a large case, in 3D and in 2D: KonfAI's row equals score.py's numbers at the level the
    labels are scored at, and at full resolution for the landmarks; a run records the level, and the zero field, on
    the coarsest level, is the unregistered pair."""
    tolerance = {"dice": 1e-6, "dice_before": 1e-6, "hd95": 1e-3, "tre": 1e-5, "tre_before": 1e-5, "tre_p95": 1e-5,
                 "sdlogj": 1e-6, "sdlogj_body": 1e-4, "folds": 1e-9, "folds_body": 1e-9}
    with large_corpus(monkeypatch, tmp_path / "3d", label_voxels=2**16):
        case, _, _ = pair_3d(tmp_path / "3d")
        level = large.read(case.fixed, 1)
        u = gaussian_filter(np.random.default_rng(2).standard_normal((*level.GetSize()[::-1], 3)), (4, 4, 4, 0)) * 30
        field = sitk.GetImageFromArray(u.astype(np.float32), isVector=True)
        field.CopyInformation(level)
        row, expected = scored_twice(case, field, tmp_path / "3d")
        assert large.labels_level(case) == 1 and row["landmarks"] == 20
        assert all(abs(row[k] - expected[k]) < t for k, t in tolerance.items()), {k: (row[k], expected[k]) for k in tolerance}
        row = json.loads(run.run("identity", "Large3D", None, "cpu", "none", 60)[0].read_text())[0]
        assert row["labels_level"] == 1 and row["spacing"] == list(large.grid(case.fixed, -1).spacing)
        assert row["dice"] == row["dice_before"] and abs(row["tre"] - row["tre_before"]) < 1e-9 and row["sdlogj"] < 1e-7  # KonfAI's rounding of a constant
        check.check_on("identity", "Large3D", "a")  # its field is in no file
    with large_corpus(monkeypatch, tmp_path / "2d", label_voxels=2**18):
        labels = np.zeros((1800, 2400), np.uint8)
        labels[300:1200, 400:1500], labels[900:1600, 1300:2200] = 1, 2
        fixed, fixed_labels = sitk.GetImageFromArray(smooth((1800, 2400), top=255)), sitk.GetImageFromArray(labels)
        fixed.SetSpacing((0.5, 0.5)), fixed_labels.CopyInformation(fixed)
        shift = sitk.TranslationTransform(2, (-6.0, 4.0))  # the moving image at x + (6, -4) shows the fixed one at x
        files = {"fixed.mha": fixed, "moving.mha": sitk.Resample(fixed, fixed, shift, sitk.sitkLinear, 0.0), "fixed_labels.mha": fixed_labels,
                 "moving_labels.mha": sitk.Resample(fixed_labels, fixed_labels, shift, sitk.sitkNearestNeighbor, 0)}
        layout = {"fixed": "fixed.mha", "moving": "moving.mha", "fixed_labels": "fixed_labels.mha", "moving_labels": "moving_labels.mha"}
        case = built(tmp_path / "2d", "Large2D", files, {"alignment": "provider", "modalities": ["mr", "mr"], "source": {"layout": layout}})
        level = large.read(case.fixed, 4)
        field = sitk.GetImageFromArray(np.broadcast_to(np.float32([6.0, -4.0]), (*level.GetSize()[::-1], 2)).copy(), isVector=True)
        field.CopyInformation(level)
        row, expected = scored_twice(case, field, tmp_path / "2d")
        assert large.labels_level(case) == 3 and row["dice"] > row["dice_before"]
        assert all(abs(row[k] - expected[k]) < t for k, t in tolerance.items() if k in expected), {k: (row.get(k), expected[k]) for k in expected if k in tolerance}


def test_a_method_is_given_a_large_pair_at_full_resolution(monkeypatch, tmp_path):
    """The stores themselves, as on any other dataset; the field it returns on their grid is scored like score.py."""
    with large_corpus(monkeypatch, tmp_path) as folder:
        case, _, _ = pair_3d(folder)
        whole, given = large.read(case.fixed), []
        field = sitk.GetImageFromArray((gaussian_filter(np.random.default_rng(3).standard_normal((*whole.GetSize()[::-1], 3)), (5, 5, 5, 0)) * 30).astype(np.float32), isVector=True)
        field.CopyInformation(whole)

        def launch(method, inputs, work, *rest):
            given.extend(inputs)
            sitk.WriteImage(field, str(work / "DVF.mha"))
            return 0, {"seconds": 1.0}, work / "log"
        monkeypatch.setattr(run, "_launch", launch)
        (folder / "work").mkdir()
        cost, at = run.register("m", case, folder / "work", "cpu", 1)
        assert given[:2] == [str(case.fixed), str(case.moving)] and at.GetSize() == whole.GetSize() and "error" not in cost
        row, expected = scored_twice(case, field, folder)
        for key, tolerance in {"dice": 1e-6, "hd95": 1e-3, "tre": 1e-5, "sdlogj": 1e-6, "sdlogj_body": 1e-4, "folds": 1e-9, "folds_body": 1e-9}.items():
            assert abs(row[key] - expected[key]) < tolerance, key
        field[3, 4, 5] = (float("inf"), 0.0, 0.0)
        assert run.register("m", case, folder / "work", "cpu", 1)[0]["error"] == "the field holds non-finite values"
        field[3, 4, 5] = (0.0, 0.0, 0.0)
        sitk.WriteImage(field, str(folder / "work" / "DVF.mha"))
        assert "error" not in run.register("m", case, folder / "work", "cpu", 1)[0]
        monkeypatch.setattr(run, "_launch", lambda *given: (0, {"seconds": 1.0}, folder / "work" / "log"))
        os.truncate(folder / "work" / "DVF.mha", 1000)
        assert "error" in run.register("m", case, folder / "work", "cpu", 1)[0]


def test_a_method_is_admitted_by_its_license_alone(monkeypatch, tmp_path):
    """The admitted licenses are an exact list, read in the app.json the method is run from; nothing else is read."""
    hub(monkeypatch, tmp_path, methods={"mit": {"license": "MIT"}, "gpl": {"license": "GPL-3.0"}, "none": {},
                                        "modified": {"license": "FireANTs License 1.0 (modified Apache-2.0)"},
                                        "me/Apps:Open": {"license": "GPL-3.0-only"}})
    assert check.license("mit") and not check.license("gpl") and not check.license("none") and not check.license("modified")
    # an app run from a folder (FIDOPT_APPS) is admitted by what that folder's app.json declares
    (tmp_path / "local" / "Open").mkdir(parents=True)
    (tmp_path / "local" / "Open" / "app.json").write_text(json.dumps({"license": "BSD-3-Clause"}))
    assert not check.license("me/Apps:Open")
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path / "local"))
    assert check.license("me/Apps:Open")


def test_structures_meet_by_name_through_aliases_and_merges():
    """A dataset's labels and a method's terminology meet by name: spelling, side and aliases aside, a merge gathers
    several of the method's ids, and a structure the method lacks matches nothing."""
    assert structures.normalize("Right Kidney") == structures.normalize("kidney_right") == structures.normalize("Kidney (R)") == "kidney_right"
    assert structures.canonical("Oesophagus", structures.vocabulary()) == "esophagus"
    dataset = {"1": "spleen", "2": "right kidney", "3": "kidneys", "4": "oesophagus", "5": "left lung", "6": "pancreas"}
    method = {"1": "spleen", "2": "kidney_right", "3": "kidney_left", "4": "esophagus", "5": "lung_upper_lobe_left", "6": "lung_lower_lobe_left"}
    assert structures.match(dataset, method) == {1: [1], 2: [2], 3: [2, 3], 4: [4], 5: [5, 6], 6: []}
    prediction = np.array([[0, 1, 2], [3, 4, 5], [6, 0, 1]])
    remapped = structures.remap(prediction, structures.match(dataset, method))
    # the right kidney keeps the label that names it alone, the left one goes to the kidneys', the left lobes to 5
    assert remapped.tolist() == [[0, 1, 2], [3, 4, 5], [5, 0, 1]]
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


def test_a_segmentation_is_scored_by_named_structure_with_the_missing_ones_at_zero(monkeypatch, tmp_path, capsys):
    """A segmentation case holds one image and a label map named in the descriptor; a method writes its own labels
    and names; the row scores every structure by name through the merges, a structure the method lacks at 0, and
    says how many it produced of how many the dataset names."""
    root = tmp_path
    image, truth = np.zeros((20, 24, 28), np.float32), np.zeros((20, 24, 28), np.float32)  # labels as floats, as some datasets deliver them
    image[4:10, 4:12, 4:14], truth[4:10, 4:12, 4:14] = 100, 1  # the spleen
    image[12:18, 12:20, 14:24], truth[12:18, 12:20, 14:24] = 200, 2  # the kidneys, one label
    pair = root / "data" / "Pairs" / "test" / "p1"  # a registration pair; the segmentation case is its fixed image, "p1/fixed"
    (pair / "truth").mkdir(parents=True)
    ignore = np.zeros((20, 24, 28), np.uint8)
    ignore[12:15] = 1  # a protocol's region, over part of the kidneys: taken out of both maps, so the Dice stays 1
    for array, path in ((image, pair / "fixed.ome.zarr"), (image, pair / "moving.ome.zarr"), (truth, pair / "truth" / "fixed_labels.ome.zarr"), (ignore, pair / "truth" / "fixed_ignore.ome.zarr")):
        volume = sitk.GetImageFromArray(array)
        volume.SetSpacing((1.5, 1.5, 2.0))
        store.write(volume, path)
    hub(monkeypatch, root, {
        "Pairs": {"title": "p", "anatomy": ["abdomen"], "setting": "x", "modalities": ["ct", "ct"], "alignment": "provider", "origin": [], "cases": ["p1"],
                  "truth": {"labels": {"1": "spleen", "2": "kidneys", "3": "liver"}, "quality": {"labels": "expert"}}, "source": {"layout": {}}},
        "SegTest": {"title": "t", "task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"]}, "anatomy": ["abdomen"], "modalities": ["ct"], "origin": [],
                    "truth": {"tolerance_mm": {"kidneys": 3.0}, "not_annotated": {"p1/fixed": ["liver"]}}}})  # a tolerance for the kidneys, 1 mm for the others: two surface Dice
    # a method that finds the kidney blob and calls it its left kidney (7), and names a spleen (6) it never writes
    methods = root / "methods"
    info = {"title": "blobs", "task": "segmentation", "device": "cpu", "summary": "", "source": "", "version": "0", "license": "MIT", "paper": ""}
    for name, terminology in (("blobs", {"6": "spleen", "7": "kidney_left", "8": "kidney_right", "10": "liver"}), ("unnamed", {})):
        (methods / name).mkdir(parents=True)
        (methods / name / "app.json").write_text(json.dumps({**manifest(info), "terminology": {k: {"name": v} for k, v in terminology.items()}}))
    script = methods / "blobs" / "run.sh"
    script.write_text(f"#!/bin/bash\nexec '{sys.executable}' - \"$@\" <<'PY'\n"
                      "import json, sys\nimport numpy as np, SimpleITK as sitk\n"
                      "from fidopt.corpus import store; image = store.read(sys.argv[1]); a = sitk.GetArrayFromImage(image)\n"
                      "out = np.zeros(a.shape, np.int32); out[a == 200] = 7; out[0, 0, 0] = 10; out[0, 0, 1] = 9\n"  # one voxel of liver where there is none, one of an id app.json does not name
                      "seg = sitk.GetImageFromArray(out); seg.CopyInformation(image); sitk.WriteImage(seg, sys.argv[2] + '/SEG.nii.gz')\nPY\n")
    script.chmod(0o755)
    methods_in(monkeypatch, methods)
    scripted(monkeypatch, {"blobs": script, "unnamed": script})
    monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
    monkeypatch.setenv("FIDOPT_RESULTS", str(root / "results"))
    # an app whose app.json does not name the ids it writes is not run: its map could not be read
    (root / "unnamed").mkdir()
    cost, _ = run.segment("unnamed", corpus.present("SegTest")[0], root / "unnamed", "cpu", 120)
    assert "names no terminology" in cost["error"] and not (root / "unnamed" / "SEG.nii.gz").exists()
    row = json.loads(run.run("blobs", "SegTest", None, "cpu", "test", 120)[0].read_text())[0]
    said = capsys.readouterr()
    assert "blobs: its map holds 9, which its terminology does not name: not scored" in said.err and "dice 0.5" in said.out  # as its board says it, the file keeping the liver
    board = tables.line("SegTest", "blobs", {row["case"]: row})
    assert "error" not in row, row
    assert row["case"] == "p1/fixed"  # a case taken from a pair's side keeps its name, staged and logged without the slash
    assert row["per_structure"]["kidneys"] == [1.0, 0.0, 1.0]  # the merge gathers the left kidney
    assert row["per_structure"]["spleen"] == [0.0, None, 0.0] and row["missing"] == ["spleen"]
    assert row["structures"] == 1 and row["of"] == 2 and row["hd95"] == 0.0
    assert row["spurious"] == ["liver"] and row["per_structure"]["liver"][0] == 0.0 and row["absent"] == ["liver"]  # written where the truth has none
    assert abs(row["dice"] - 1 / 3) < 1e-6 and abs(row["sdice"] - 1 / 3) < 1e-6  # spleen 0, kidneys 1, the spurious liver 0
    assert abs(board["dice"] - 1 / 3) < 1e-6 and board["cases"] == 1
    # the liver the case shows and its truth does not annotate: no false positive; the spleen it holds is scored whatever the list says
    shown = tables.annotated(row, {"truth": {"not_annotated": {"p1/fixed": ["liver", "spleen"]}}})
    assert shown["dice"] == shown["sdice"] == 0.5 and shown["spurious"] == [] and set(shown["per_structure"]) == {"kidneys", "spleen"}
    assert "liver" in tables.covered("maps", "SegTest", {"p1/fixed": shown})  # maps computed elsewhere: it writes the liver, and answers for it on the other cases
    assert tables.annotated(row, {"truth": {}}) is row
    assert tables.load("SegTest")[("blobs", "test")]["p1/fixed"] == tables.annotated(row, {"truth": {"not_annotated": {"p1/fixed": ["liver"]}}})  # where the boards and the pages read every row
    # the check on that case: every structure it writes is where the reference has it; one that is elsewhere is said; none, refused
    written = script.read_text()
    for drawn, passed, said in (("out[a == 200] = 7", True, "OK"), ("out[0, 1, 1] = 7", True, "UNDECIDED: nowhere on the reference's kidneys"),
                                ("pass", False, "FAILED: it writes no structure")):
        script.write_text(written.replace("out[a == 200] = 7", drawn))
        capsys.readouterr()
        assert check.check_on("blobs", "SegTest", "p1/fixed") == passed and f"\n{said}" in capsys.readouterr().out


def test_a_tolerance_a_structure_is_one_surface_dice_each(monkeypatch):
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"labels": {"1": "lung_left", "2": "lung_right", "3": "lung_covid_infiltrate"},
                                                                             "tolerance_mm": {"lung_covid_infiltrate": 3.0}}})
    whole = evaluation.blocks_segmentation("x")["whole"][0]["PRED"]["TRUTH"]
    assert whole == {"HD95": {"labels": [1, 2, 3]},
                     "SurfaceDice": {"tolerance": 1.0, "labels": [1, 2]}, "SurfaceDice#2": {"tolerance": 3.0, "labels": [3]}}


def test_a_synthesis_asks_for_its_geometry_and_shows_it_unranked(monkeypatch):
    """With truth.geometry, the anatomy is segmented on both images by a KonfAI app (KonfAIInference) and compared;
    the row carries it as seg_dice and seg_hd95, which the boards show and never rank."""
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"geometry": True}})
    (_, groups), (whole, _) = evaluation.blocks_synthesis("x", [Case("x", "a", Path("."))], Path("kept")).values()
    assert groups["TARGET"]["TARGET_STRUCTURES"]["Save"] == {"dataset": "kept:mha", "group": "TARGET_STRUCTURES"}
    assert set(groups) == {"TARGET", "SYN"} and "konfai_apps.transforms:KonfAIInference" in groups["SYN"]["SYN_STRUCTURES"]
    assert set(whole) == {"SYN", "SYN_STRUCTURES"} and set(whole["SYN_STRUCTURES"]["TARGET_STRUCTURES"]) == {"Dice", "HD95", "MissingLabels"}
    report = {"case": {"SYN:TARGET;BODY:MAE": {"a": 40.0}, "SYN_STRUCTURES:TARGET_STRUCTURES:Dice": {"a": 0.9},
                       "SYN_STRUCTURES:TARGET_STRUCTURES:Dice:5": {"a": 0.95}, "SYN_STRUCTURES:TARGET_STRUCTURES:HD95:5": {"a": 2.5},
                       # structure 7 not found on the synthetic image: the grid's diagonal for KonfAI, no distance here
                       "SYN_STRUCTURES:TARGET_STRUCTURES:HD95:7": {"a": 300.0}, "SYN_STRUCTURES:TARGET_STRUCTURES:HD95": {"a": 151.25},
                       "SYN_STRUCTURES:TARGET_STRUCTURES:MissingLabels": {"a": 1.0}}}
    assert evaluation.rows_synthesis("x", report, {}) == {"a": {"mae": 40.0, "seg_dice": 0.9, "seg_hd95": 2.5}}
    assert "seg_dice" in tables.SHOWN and "seg_dice" not in tables.METRICS  # shown, never ranked


def test_a_real_image_is_segmented_once_until_its_case_or_the_app_changes(monkeypatch, tmp_path):
    """The organs of a case's real image are kept under $FIDOPT_DATA/organs and staged where KonfAI would save them;
    another image or another commit of the app segments them again, and the old ones go. A check, which
    reads no organ, segments nothing."""
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    monkeypatch.setattr(evaluation, "descriptor", lambda dataset: {"truth": {"geometry": True}})
    case, app, segmented = Case("x", "p/a", tmp_path / "case"), ["c1"], []
    (tmp_path / "case" / "truth" / "target.ome.zarr").mkdir(parents=True)
    (case.target / "c").write_text("one")
    monkeypatch.setattr(run, "_fetched", lambda name: Path(app[0]) / "total-3mm" / "app.json")

    def evaluate(dataset, outputs, gpu, stage, runs, rows):
        if "SYN_STRUCTURES" not in runs["whole"][0]:
            return {}, "no organ"
        kept = Path(runs["whole"][1]["TARGET"]["TARGET_STRUCTURES"]["Save"]["dataset"].removesuffix(":mha"))
        if not (path := kept / "p__a" / "TARGET_STRUCTURES.mha").exists():  # as KonfAI's Save: made, then read
            path.parent.mkdir(parents=True)
            path.write_text("organs")
            segmented.append(((case.target / "c").read_text(), app[0]))
        return {}, f"saved in {kept}"

    monkeypatch.setattr(evaluation, "_evaluate", evaluate)
    score = lambda **more: evaluation.evaluate_synthesis("x", {case: Path("a.nii.gz")}, **more)  # noqa: E731
    assert score(geometry=False)[1] == "no organ" and not (tmp_path / "organs").exists()
    assert score()[1] == score()[1] == "saved in $ORGANS" and segmented == [("one", "c1")]
    (case.target / "c").write_text("another")
    score()
    app[0] = "c2"
    score()
    score()
    assert segmented == [("one", "c1"), ("another", "c1"), ("another", "c2")] and len(list((tmp_path / "organs" / "x").iterdir())) == 1
    app[0] = "c3"
    monkeypatch.setattr(evaluation.shutil, "copy", lambda *a: (_ for _ in ()).throw(PermissionError("read-only")))
    assert score()[1] == "saved in $ORGANS"  # a corpus this account only reads costs no row


def test_a_scoring_a_gpu_fails_is_done_on_the_cpu_and_one_no_device_does_is_said(monkeypatch, tmp_path, capsys):
    devices, codes = [], []

    def konfai(arguments, env):
        devices.append(arguments[-2:])
        if not (code := codes.pop(0)):
            (tmp_path / "Evaluations" / "whole").mkdir(parents=True)
            (tmp_path / "Evaluations" / "whole" / "Metric_TRAIN.json").write_text('{"case": {}}')
        return types.SimpleNamespace(returncode=code)

    monkeypatch.setattr(evaluation, "subprocess", types.SimpleNamespace(run=konfai))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True)))
    runs = {"whole": ({"SYN": {"TARGET": {"MAE": {}}}}, {})}
    codes[:] = [1, 0]
    evaluation._konfai(runs, {}, "0", tmp_path)
    assert devices == [["--gpu", "0"], ["--cpu", "1"]] and "again on the CPU" in capsys.readouterr().err
    codes[:] = [1]
    with pytest.raises(SystemExit, match="could not be scored"):
        evaluation._konfai(runs, {}, "cpu", tmp_path)


def test_a_synthesis_is_scored_inside_the_body(monkeypatch, tmp_path, capsys):
    """A synthesis case holds the source image and, as truth, the real image of the target modality; a method writes
    the synthetic one on the image's grid; the row holds the mean absolute error, the PSNR and the SSIM inside the
    dataset's mask, else the real image's body: an error outside them counts for nothing."""
    root = tmp_path
    body, inner = (slice(4, 16), slice(4, 20), slice(4, 24)), (slice(8, 12), slice(8, 16), slice(8, 20))
    source = np.zeros((20, 24, 28), np.float32)  # air around a body
    texture = gaussian_filter(np.random.default_rng(1).standard_normal((20, 24, 28)), 2)[body]
    source[body] = 1000 + 200 * texture / texture.std()  # far from any constant, far above the air
    target = (2 * source - 1000).astype(np.float32)  # the "CT": a function of the source, in HU
    case = root / "data" / "SynTest" / "test" / "c1"
    (case / "truth").mkdir(parents=True)
    for array, path in ((source, case / "image.ome.zarr"), (target, case / "truth" / "target.ome.zarr")):
        store.write(sitk.GetImageFromArray(array), path)
    hub(monkeypatch, root, {"SynTest": {
        "title": "t", "task": "synthesis", "anatomy": ["pelvis"], "setting": "x", "modalities": ["mr", "ct"], "origin": [],
        "cases": ["c1"], "truth": {"target": "the real CT"}, "source": {"layout": {"image": "i.nii.gz", "target": "t.nii.gz"}}}},
        # a method that knows the answer: 5 off in the mask, 50 around it, 1000 in the air
        {"plus5": {"title": "plus5", "task": "synthesis", "device": "cpu", "summary": "", "source": "", "version": "0", "license": "MIT", "paper": ""}})
    script = root / "apps" / "plus5" / "run.sh"
    script.write_text(f"#!/bin/bash\nexec '{sys.executable}' - \"$@\" <<'PY'\n"
                      "import sys\nimport SimpleITK as sitk\n"
                      "from fidopt.corpus import store; image = store.read(sys.argv[1], sitk.sitkFloat32)\n"
                      "a = sitk.GetArrayFromImage(image)\nout = 2 * a - 1000 + 50\nout[8:12, 8:16, 8:20] -= 45\nout[a == 0] += 950\n"
                      "synthetic = sitk.GetImageFromArray(out)\nsynthetic.CopyInformation(image)\n"
                      "sitk.WriteImage(synthetic, sys.argv[2] + '/SYN.nii.gz')\nPY\n")
    script.chmod(0o755)
    scripted(monkeypatch, {"plus5": script})
    monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
    monkeypatch.setenv("FIDOPT_RESULTS", str(root / "results"))
    row = json.loads(run.run("plus5", "SynTest", None, "cpu", "test", 120)[0].read_text())[0]
    # the check on the case: its image beats a constant at the median where it is scored, both cases of one run
    assert check.check_on("plus5", "SynTest", row["case"])
    assert capsys.readouterr().out.endswith("\nOK\n")
    written = script.read_text()
    script.write_text(written.replace("- 1000 + 50", "+ 4000"))  # its units, or a weak method: this case cannot say which
    assert check.check_on("plus5", "SynTest", row["case"]) and "UNDECIDED: no better than a constant" in capsys.readouterr().out
    script.write_text(written)
    mask = np.zeros(source.shape, np.uint8)
    mask[inner] = 1
    store.write(sitk.GetImageFromArray(mask), str(case / "mask.ome.zarr"))
    masked = json.loads(run.run("plus5", "SynTest", None, "cpu", "test", 120, again=True)[0].read_text())[0]
    assert "error" not in row and "error" not in masked, (row, masked)
    inside, around = mask.sum(), np.zeros(source.shape, bool)
    around[body] = True
    expected = (5 * inside + 50 * (around.sum() - inside)) / around.sum()  # the body: the mask's 5, the 50 around it
    assert abs(row["mae"] - expected) < 0.1, (row["mae"], expected)  # Otsu's body, within a voxel of the box: not the air's 1000
    assert abs(masked["mae"] - 5.0) < 1e-3, masked
    assert abs(masked["psnr"] - 20 * np.log10(4095 / 5)) < 1e-3, masked  # an error of 5 everywhere, KonfAI's CT range
    assert row["psnr"] < masked["psnr"] and row["ssim"] < masked["ssim"] < 1, (row, masked)  # the 50 around it count


def test_a_dataset_derived_from_another_takes_its_images_and_keeps_the_partition(monkeypatch, tmp_path):
    """A segmentation dataset takes each image of a registration dataset's pairs as a case, a synthesis dataset each
    pair; both inherit the label names and the license; a test pair's images are test cases and a development pair's
    development cases, never the reverse."""
    hub(monkeypatch, tmp_path, {
        "Pairs": {"cases": ["p1", "p2"], "development": ["d1"], "license": "CC-BY-4.0", 
                  "truth": {"labels": {"1": "liver"}}},
        "Organs": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed", "moving"]}},
        "Tumor": {"task": "segmentation", "from": {"dataset": "Pairs", "images": ["fixed"], "labels": "tumour"},  # the set's name, as the hub writes it
                   "truth": {"labels": {"1": "tumor"}}, "unofficial": True},  # brought, not accepted yet
        "Synth": {"task": "synthesis", "from": {"dataset": "Pairs", "source": "moving", "target": "fixed"}, "license": "CC-BY-NC-4.0"}})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    organs, synth = corpus.descriptor("Organs"), corpus.descriptor("Synth")
    assert organs["cases"] == ["p1/fixed", "p1/moving", "p2/fixed", "p2/moving"] and organs["development"] == ["d1/fixed", "d1/moving"]
    assert synth["cases"] == ["p1", "p2"] and synth["development"] == ["d1"]
    assert organs["truth"]["labels"] == {"1": "liver"} and organs["license"] == "CC-BY-4.0"
    assert synth["license"] == "CC-BY-NC-4.0"
    assert corpus.admitted("Organs") and not corpus.admitted("Synth") and not corpus.admitted("Tumor")
    case = corpus.cases("Organs", ["p2/moving"])[0]
    assert case.folder.name == "p2" and case.image.name == "moving.ome.zarr" and case.files["labels"] == "truth/moving_labels.ome.zarr"
    assert corpus.descriptor("Tumor")["truth"]["labels"] == {"1": "tumor"}  # its own names, not the source's
    assert corpus.cases("Tumor", ["p1/fixed"])[0].files["labels"] == "truth/fixed_labels_tumour.ome.zarr"
    case = corpus.cases("Synth", ["p1"])[0]
    assert case.image.name == "moving.ome.zarr" and case.files["target"] == "fixed.ome.zarr" and case.files["mask"] == "moving_mask.ome.zarr"
    images = lambda dataset, key: {(c.folder, c.files["image"]) for c in corpus.cases(dataset, corpus.descriptor(dataset)[key])}  # noqa: E731
    for dataset in ("Organs", "Synth"):
        assert not images(dataset, "cases") & images(dataset, "development")



def test_every_address_the_sitemap_names_is_a_page_the_site_writes_and_links(sample_site):
    """robots.txt names the sitemap; each address of the sitemap and of llms-full.txt is a page the site writes, which the
    homepage links in its own HTML: a reader that runs no script finds every one (fidopt site draws them under node).
    llms.txt lists some of them, and llms-full.txt."""
    out = sample_site
    assert f"Sitemap: {site.SITE}sitemap.xml" in (out / "robots.txt").read_text().splitlines()
    sitemap = re.findall(r"<loc>(.*?)</loc>", (out / "sitemap.xml").read_text())
    # the API's files, not pages: both lists name them, in an API section, and the sitemap does not
    apis = {f"{site.SITE}{site.api.ROOT}/index.json", f"{site.SITE}openapi.json", f"{site.SITE}.well-known/api-catalog"}
    listed = lambda name: {u for u in re.findall(r"\]\((\S+?)\)", (out / name).read_text()) if u.startswith(site.SITE)}
    home = (out / "index.html").read_text()
    assert apis <= listed("llms.txt") and apis <= listed("llms-full.txt") and "## API" in (out / "llms.txt").read_text()
    assert "## Run a method" in (out / "llms.txt").read_text()  # the apps and the command, after the API
    assert sitemap[0] == site.SITE and listed("llms-full.txt") - apis == set(sitemap[1:]) and len(sitemap) > len(SAMPLE["datasets"])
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
    sets = {"MRCT": {"task": "synthesis", "modalities": ["mr", "ct"], "anatomy": ["pelvis"]},
            "MRMR": {"task": "synthesis", "modalities": ["mr", "mr"], "anatomy": ["brain"]},
            "CTMR": {"task": "synthesis", "modalities": ["ct", "mr"], "anatomy": ["pelvis"]},
            "SegMR": {"task": "segmentation", "modalities": ["mr"], "anatomy": ["brain"]}}
    monkeypatch.setattr(run, "method_info", methods.__getitem__)
    monkeypatch.setattr(run, "descriptor", sets.__getitem__)
    assert run.applies("mrct", "MRCT") and not run.applies("mrct", "MRMR") and not run.applies("mrct", "CTMR")
    assert run.applies("any", "MRMR") and run.applies("seg", "SegMR")  # no modalities: every dataset; a set for the others
    sets["Bytes"] = sets["MRCT"] | {"truth": {"dynamic_range": 255}}  # a CT on 0 to 255: one in Hounsfield units is nothing there
    methods["bytes"] = methods["mrct"] | {"datasets": ["Bytes"]}
    assert "not in Hounsfield units" in run.refusal("mrct", "Bytes") and run.applies("bytes", "Bytes")


def test_lines_a_paired_test_cannot_tell_apart_are_tied():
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
    # a tie is no chain: a is told apart from c, b from neither; b could hold any place, a and c not each other's
    steps = np.arange(10)
    rows = {"a": 0.80 + 0.001 * steps, "b": 0.79 + np.where(steps < 5, 0.03, -0.03), "c": 0.78 + 0.001 * steps}
    lines = {(m, "x"): {"cases": 10, "of": 10, "failed": 0, "dice": float(v.mean()), "_cases": {"dice": dict(enumerate(v))}} for m, v in rows.items()}
    assert [(k[0], v["places"]) for k, v in tables.ranked(lines)] == [("a", [1, 2]), ("b", [1, 3]), ("c", [2, 3])]
    # the test is on what ranks: a, worse on Dice but better on the two other measures of every case, is told apart from b
    lines = {(m, "x"): {"cases": 6, "of": 6, "failed": 0, **{k: v + gap for k, v in values.items()},
                        "_cases": {k: {c: v + gap + c / 100 for c in range(6)} for k, v in values.items()}}
             for m, gap, values in (("a", 0, {"dice": .8, "hd95": 4., "sdlogj": .1}), ("b", .01, {"dice": .8, "hd95": 4., "sdlogj": .1}))}
    board = dict(tables.ranked(lines))
    assert [board[(m, "x")]["places"] for m in "ab"] == [[1, 1], [2, 2]]
    assert board[("a", "x")]["case_ranks"] == dict.fromkeys(range(6), pytest.approx(4 / 3))
    # equal mean ranks share a place, the better on the main measure first
    lines = {(m, "x"): {"cases": 1, "of": 1, "failed": 0, "dice": d, "sdlogj": s} for m, d, s in (("a", 0.6, 0.1), ("b", 0.9, 0.2))}
    assert [k[0] for k, _ in tables.ranked(lines)] == ["b", "a"]


def test_a_result_image_is_the_field_as_konfai_writes_one_and_a_map_with_its_row(monkeypatch, tmp_path):
    """docs/results-format.md: the field as KonfAI writes one, on a world-aligned grid over the fixed box, at most 128 a
    side, float16, its components first in the axes' order (u_z, u_y, u_x); a label map whole, as a multiscale store;
    both carry their row."""
    hub(monkeypatch, tmp_path / "hub", {"Pairs": {"anatomy": ["brain"], "modalities": ["mr", "mr"]}})
    import zarr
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
    store.write(fixed, str(root / "fixed.ome.zarr"))
    case = types.SimpleNamespace(dataset="Pairs", name="a/b", large=False, fixed=root / "fixed.ome.zarr")
    row = {"case": "a/b", "built": "0123abcd", "fidopt": "0.1.0", "date": "2026-10-21"}
    monkeypatch.setenv("FIDOPT_RESULT_IMAGES", str(root / "out"))
    previews.result(row, case, "m", "Pairs", "box", root / "DVF.nii.gz")
    previews.result(row, case, "s", "Pairs", "box", root / "SEG.nii.gz")
    previews.result({**row, "error": "x"}, case, "e", "Pairs", "box", root / "DVF.nii.gz")
    from konfai.utils.ome_zarr import is_displacement_field
    path = str(root / "out/box/m/Pairs/a__b/field.ome.zarr")
    group = zarr.open_group(path, mode="r")
    ome = group.attrs["ome"]
    u = group[ome["multiscales"][0]["datasets"][0]["path"]][:]
    assert u.dtype == np.float16 and u.ndim == 4 and u.shape[0] == 3 and max(u.shape[1:]) == 128, u.shape
    assert np.allclose(u[:, 64, 64, 64], [4.0, -2.0, 1.5]), u[:, 64, 64, 64]  # u_z, u_y, u_x: the axes' order (RFC-5)
    assert group[ome["multiscales"][0]["datasets"][0]["path"]].chunks == u.shape  # read whole, in one request
    assert ome["version"] == "0.6" and is_displacement_field(path) and "konfai" not in group.attrs  # KonfAI reads it as a field
    assert group.attrs["fidopt"]["built"] == "0123abcd" and group.attrs["fidopt"]["machine"] == "box"
    seg = zarr.open_group(str(root / "out/box/s/Pairs/a__b/labels.ome.zarr"), mode="r")
    assert seg.attrs["fidopt"]["case"] == "a/b" and seg["0"].shape == (90, 200, 300) and 3 in np.unique(seg["0"][:])  # whole
    assert not (root / "out/box/e").exists()  # a row with an error has no image
    with mock.patch.object(previews.store, "write", side_effect=OSError("disk full")), pytest.raises(OSError):
        previews.result(row, case, "s", "Pairs", "box", root / "SEG.nii.gz")
    assert not (root / "out/box/s/Pairs/a__b").exists()  # a store half written is no image: the case is run again


def test_a_provider_s_file_is_never_built_wrong_in_silence(monkeypatch, tmp_path, capsys):
    """A file cut short, a landmark missing from one file alone, a 4D image: refused, the case left out. A mask its header
    turns the other way, an empty one, a NaN, a 2D image in a 3D dataset: said. And a case is recorded when it is built, not when another is."""
    layout = {"image": "i.nii.gz", "mask": "m.nii.gz", "labels": "l.nii.gz"}
    info = {"cases": ["a", "b"], "task": "segmentation", "modalities": ["ct"], "truth": {"labels": {"1": "liver"}}, "source": {"layout": layout}}
    hub(monkeypatch, tmp_path, {"Seg": info})
    monkeypatch.setattr(build, "writable", lambda dataset: tmp_path / "datasets" / dataset)
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    values = np.random.default_rng(0).integers(1, 1000, (10, 9, 8)).astype(np.int16)
    part = np.zeros_like(values)
    part[2:6, 2:7, 1:3] = 1

    def given(name: str, array) -> Path:
        for case in ("a", "b"):
            (tmp_path / "raw" / case).mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(array if isinstance(array, sitk.Image) else sitk.GetImageFromArray(array), str(tmp_path / "raw" / case / name))
        return tmp_path / "raw" / "a" / name

    def built(names=None, record=False) -> str:
        build.build("Seg", tmp_path / "raw", names, record)
        return capsys.readouterr().out

    image, mask = given("i.nii.gz", values), given("m.nii.gz", part)
    given("l.nii.gz", part.astype(np.uint8))
    assert "look:" not in built(record=True)
    recorded = json.loads((tmp_path / "datasets" / "Seg" / "checksums.json").read_text())
    shutil.rmtree(tmp_path / "data" / "Seg" / "test" / "b" / "mask.ome.zarr")  # damaged since
    built(["a"], record=True)
    assert json.loads((tmp_path / "datasets" / "Seg" / "checksums.json").read_text()) == recorded
    turned = sitk.DICOMOrient(sitk.GetImageFromArray(part), "RPS")  # the same place, its rows the other way
    given("m.nii.gz", turned)
    assert "m.nii.gz is 7 off its image by its own header" in built(["a"])
    given("m.nii.gz", part * 0)
    assert "m.nii.gz is empty on its image" in built(["a"])
    given("m.nii.gz", part), given("i.nii.gz", np.where(part, np.nan, 1).astype(np.float32))
    assert "i.nii.gz holds values that are no number" in built(["a"])
    given("i.nii.gz", sitk.GetImageFromArray(np.stack([values] * 2), isVector=False))
    with pytest.raises(SystemExit, match="4D"):
        built(["a"])
    given("i.nii.gz", values)
    whole = image.read_bytes()
    for file, cut in ((image, whole[:len(whole) // 2]), (image, gzip.compress(gzip.decompress(whole)[:-9])), (mask, mask.read_bytes()[:-20])):
        file.write_bytes(cut)
        with pytest.raises(SystemExit, match="cut short"):
            built(["a"])
        given("i.nii.gz", values), given("m.nii.gz", part)
    (tmp_path / "raw" / "p.csv").write_text("x,y,z\n1,1,1\nNA,NA,NA\n3,3,3\n")
    store.write(sitk.GetImageFromArray(values), tmp_path / "grid.ome.zarr")
    with pytest.raises(RuntimeError, match="line 3 is no point"):
        build._landmarks(tmp_path / "raw" / "p.csv", tmp_path / "grid.ome.zarr", tmp_path / "out.csv", {"unit": "mm"})
    for text, line in (("1,1,1\n\n3,3,3\n", "line 2 is no point"), ("1,1,1,1\n2,3,3,3\n\n", None)):  # an empty row between two points; a number before each point
        (tmp_path / "raw" / "p.csv").write_text(text)
        with pytest.raises(RuntimeError, match=line) if line else contextlib.nullcontext():
            assert "has 4 columns" in build._landmarks(tmp_path / "raw" / "p.csv", tmp_path / "grid.ome.zarr", tmp_path / "out.csv", {"unit": "mm"})[0]
    layout.pop("mask"), layout.pop("labels")
    (tmp_path / "datasets" / "Seg" / "dataset.json").write_text(json.dumps(info))
    given("i.nii.gz", values[0])
    assert "the image image is 2D, and the descriptor says 3D" in built(["a"])


def test_the_research_board_ranks_every_dataset_of_a_track_the_official_one_the_admitted(monkeypatch, tmp_path):
    """Two boards: the official one on the datasets whose license admits them, the research one on every dataset."""
    sample_hub(monkeypatch, tmp_path)
    names = list(tables.tracks())
    for name in names:
        official, research = tables.entered(name), tables.entered(name, research=True)
        assert set(official) <= set(research) and all(map(admitted, official)) and research == tables.tracks()[name]["datasets"]
    assert any(len(tables.entered(name, research=True)) > len(tables.entered(name)) for name in names)


def test_a_build_says_what_a_person_must_look_at(monkeypatch, tmp_path, capsys):
    """Landmarks outside their image, a label map with values the descriptor does not name, a start kept from before: the
    build says so; landmarks that are no pairs, or whose unit is not said, are refused, as lint says."""
    layout = {"fixed": "f.mha", "moving": "m.mha", "fixed_labels": "l.mha", "fixed_landmarks": "f.csv", "moving_landmarks": "m.csv"}
    info = {"cases": ["c"], "modalities": ["ct", "ct"], "alignment": "provider", "truth": {"labels": {"1": "liver"}}, "source": {"layout": layout}}
    hub(monkeypatch, tmp_path, {"Pairs": info})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    source = tmp_path / "raw" / "c"
    source.mkdir(parents=True)
    for name in ("f.mha", "m.mha", "l.mha"):
        sitk.WriteImage(sitk.Image(8, 9, 10, sitk.sitkUInt8) + (name == "l.mha") * 4, str(source / name))
    (source / "f.csv").write_text("1,2,3\n4,5,6\n"), (source / "m.csv").write_text("1,2,3\n-4,-5,6\n")
    with pytest.raises(SystemExit, match="landmarks"):
        build.build("Pairs", tmp_path / "raw", None, False)
    layout["landmarks"] = {"unit": "mm"}
    (tmp_path / "datasets" / "Pairs" / "dataset.json").write_text(json.dumps(info))
    build.build("Pairs", tmp_path / "raw", None, False)
    said = capsys.readouterr().out
    assert "1 of its 2 moving landmarks are outside" in said and "fixed landmarks are outside" not in said and "holds 4, which truth.labels does not name" in said
    (source / "m.csv").write_text("1,2,3\n")
    with pytest.raises(SystemExit, match="each row is a pair"):
        build.build("Pairs", tmp_path / "raw", None, False)
    (source / "f.csv").write_text("")
    with pytest.raises(SystemExit, match="no fixed landmark was read"):
        build.build("Pairs", tmp_path / "raw", None, False)
    (source / "f.csv").unlink()
    with pytest.raises(SystemExit, match="the landmarks of one image alone"):
        build.build("Pairs", tmp_path / "raw", None, False)
    truth = tmp_path / "data" / "Pairs" / "test" / "c" / "truth"
    shutil.rmtree(truth), truth.mkdir()
    store.write(sitk.Image(8, 9, 11, sitk.sitkFloat32), truth / "target.ome.zarr")
    assert "target.ome.zarr is not on the image's grid" in " ".join(build.doubts(truth.parent, info))
    shutil.rmtree(truth), truth.mkdir()
    assert "it holds no ground truth" in build.doubts(truth.parent, info)[0]
    for wrong in ({"alignment": "elastix-rigd"}, {"development_source": {"layout": {"fixed_landmarks": "f.csv"}}}):  # the development cases' own layout
        (tmp_path / "datasets" / "Pairs" / "dataset.json").write_text(json.dumps({**info, **wrong}))
        with pytest.raises(SystemExit, match=next(iter(wrong))):
            build.build("Pairs", tmp_path / "raw", None, False)
    (tmp_path / "datasets" / "Pairs" / "dataset.json").write_text(json.dumps({k: v for k, v in info.items() if k != "alignment"}))
    with pytest.raises(SystemExit, match="'alignment' is a required property"):  # a registration that does not say how its pairs start
        build.build("Pairs", tmp_path / "raw", None, False)


def test_an_accepted_correction_is_the_case_s_truth_as_it_was_sent(monkeypatch, tmp_path):
    """A correction is made on the case as built, moved by its start, its landmarks in the world: it replaces the case's
    own files, no start nor unit of the provider's applied to it again, and the checksums follow. One that cannot replace them changes nothing."""
    from fidopt.corpus import corrections
    layout = {"fixed": "f.mha", "moving": "m.mha", "fixed_labels": "f.mha", "moving_labels": "m.mha", "fixed_landmarks": "p.csv",
              "moving_landmarks": "p.csv", "landmarks": {"unit": "voxel", "first_index": 0}}
    info = {"cases": ["c"], "modalities": ["ct", "ct"], "alignment": "image-centres", "truth": {"labels": {"1": "liver"}}, "source": {"layout": layout}}
    hub(monkeypatch, tmp_path, {"Pairs": info})
    monkeypatch.setattr(corrections, "writable", lambda dataset: tmp_path / "datasets" / dataset), monkeypatch.setattr(build, "writable", corrections.writable)
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    (tmp_path / "raw" / "c").mkdir(parents=True)
    for name, origin in (("f.mha", (0, 0, 0)), ("m.mha", (60, -40, 7))):
        image = sitk.Image(8, 9, 10, sitk.sitkUInt8)
        image[2:6, 2:6, 2:6] = 1
        image.SetOrigin(origin), image.SetSpacing((2, 1, 3))
        sitk.WriteImage(image, str(tmp_path / "raw" / "c" / name))
    (tmp_path / "raw" / "c" / "p.csv").write_text("1,2,3\n4,5,6\n")
    build.build("Pairs", tmp_path / "raw", None, True)
    truth, sums = tmp_path / "data/Pairs/test/c/truth", tmp_path / "datasets/Pairs/checksums.json"
    before, sent = json.loads(sums.read_text()), tmp_path / "sent"
    sent.mkdir()

    def accepted(what: str, *files: str) -> str:
        said = {"dataset": "Pairs", "case": "c", "what": what, "files": files}
        monkeypatch.setattr(corrections, "_sent", lambda address: [(said, lambda name: sent / name)])
        return corrections.accept("the pull request")[0]

    points = np.loadtxt(truth / "moving_landmarks.csv", delimiter=",")
    assert np.allclose(points, np.loadtxt(truth / "fixed_landmarks.csv", delimiter=","))  # the start brought the two images together
    np.savetxt(sent / "moving_landmarks.csv", points + [[0, 0, 0], [1, 0, 0]], delimiter=","), shutil.copy(truth / "fixed_landmarks.csv", sent)
    assert "look:" not in accepted("landmarks", "moving_landmarks.csv", "fixed_landmarks.csv")
    assert np.allclose(np.loadtxt(truth / "moving_landmarks.csv", delimiter=","), points + [[0, 0, 0], [1, 0, 0]])
    after = json.loads(sums.read_text())
    assert {key for key in before if before[key] != after[key]} == {"c/truth/moving_landmarks.csv"} and build.verify("Pairs")
    held = store.read(truth / "moving_labels.ome.zarr")
    corrected = sitk.Image(held)
    corrected[0, 0, 0] = 1
    sitk.WriteImage(sitk.DICOMOrient(corrected, "RAS"), str(sent / "labels.nii.gz"))  # its tool turned the axes
    accepted("moving_labels", "labels.nii.gz")
    assert store.same(store.read(truth / "moving_labels.ome.zarr"), corrected) and build.verify("Pairs")
    corrected = sitk.Cast(corrected, sitk.sitkInt16)
    corrected[1, 0, 0] = 300  # more than the reference's type holds
    sitk.WriteImage(corrected, str(sent / "labels.nii.gz")), accepted("moving_labels", "labels.nii.gz")
    assert store.read(truth / "moving_labels.ome.zarr")[1, 0, 0] == 300 and build.verify("Pairs")
    sitk.WriteImage(sitk.Compose([corrected] * 3), str(sent / "color.nii.gz"))
    assert "3 values a pixel" in corrections.against(sent / "color.nii.gz", "Pairs", "c", "moving_labels")[0]
    for what, files in (("moving_labels", ["color.nii.gz"]), ("landmarks", ["moving_landmarks.csv"]), ("mask", ["labels.nii.gz"])):
        with pytest.raises(SystemExit, match="left as it was|by hand"):
            accepted(what, *files)
        assert build.verify("Pairs") and len(list(truth.parent.parent.iterdir())) == 1


def test_a_method_says_what_its_weights_saw_before_it_is_scored_on_test_cases(monkeypatch, tmp_path, capsys):

    organs = {"task": "segmentation", "modalities": ["ct"], "truth": {"labels": {"1": "liver", "2": "spleen"}}}
    hub(monkeypatch, tmp_path, datasets={"Any": described("Any", **organs), "Syn": SAMPLE["datasets"]["Syn"]}, methods={"syn": {**APP, "task": "synthesis", "modalities": ["mr", "ct"], "structures": ["bone"]}, "liver": {**APP, "task": "segmentation", "modalities": ["ct"], "structures": ["liver"]}, "silent": {k: v for k, v in APP.items() if k != "trained_on"}, "clean": APP, "learned": {**APP, "trained_on": ["Any", "Typo"]},
                                        "unlicensed": {k: v for k, v in APP.items() if k != "license"}, "word": {**APP, "trained_on": "Any"},
                                        "prompt": {**APP, "protocols": ["clicks", "box"]}, "app": {k: v for k, v in APP.items() if k not in ("device", "trained_on")},
                                        "presets": {"presets": {"said": {"trained_on": []}, "not": {}}}})
    assert [m for m in ("identity", "silent", "clean", "learned", "presets#said", "presets#not", "elsewhere") if run.undeclared(m)] == ["silent", "presets#not"]
    assert [m for m in ("silent", "clean", "learned", "unlicensed", "word", "prompt", "app") if check.declared(m)] == ["clean", "learned"]
    said = capsys.readouterr().out
    assert "prompt: FAILED, its app.json (docs/files.md): protocols.0: 'clicks' is not one of ['box', 'click']" in said
    assert "Any, Typo (never run there); not a dataset of the corpus, check the spelling: Typo" in said and "'license' is a required property" in said
    assert "clean, runs on 0 of the corpus's 2 datasets" in said  # a registration
    assert check.declared("liver") and "liver, runs on 1 of the corpus's 2 datasets: Any (1 of 2 structures)" in capsys.readouterr().out
    assert check.declared("syn") and "syn, runs on 1 of the corpus's 2 datasets: Syn\n" in capsys.readouterr().out  # its truth names no structure
    monkeypatch.setattr(sys, "argv", ["fidopt", "run", "silent", "Any", "--machine", "m"])
    with pytest.raises(SystemExit, match="trained_on"):
        cli.main()
    with pytest.raises(SystemExit, match="no method nobody"):  # a name that is no method's, said as such
        check.declared("nobody")


def test_an_app_that_publishes_weights_or_code_holds_their_license(monkeypatch, tmp_path):
    hub(monkeypatch, tmp_path, methods={"Ported": APP, "Settings": APP})
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path / "apps"))
    (tmp_path / "apps" / "Ported" / "model.safetensors").touch(), (tmp_path / "apps" / "Settings" / "Prediction.yml").touch()
    assert "holds no LICENSE" in " ".join(lint.method("Ported")) and not check.declared("Ported") and check.declared("Settings")
    for place in (tmp_path / "apps" / "LICENSE", tmp_path / "apps" / "Ported" / "LICENSE"):
        place.touch()
        assert check.declared("Ported")
        place.unlink()


def test_an_app_holds_nothing_that_can_run_unread(monkeypatch, tmp_path):
    """Weights in a pickle, which runs code when it is read, and another repository's app without its commit."""
    needs = {"Mine": "Settings#fast", "Read": f"me/Apps@{'a' * 40}:A#fast"}
    (tmp_path / "app.json").write_text("{}")
    hub(monkeypatch, tmp_path, methods={"Settings": APP, "Ported": {**APP, "needs": needs}, "Loose": {**APP, "needs": {"Body": "me/Apps@main:A"}}})
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path / "apps"))
    (tmp_path / "apps" / "LICENSE").touch()
    monkeypatch.setattr(run, "_fetched", lambda app: tmp_path / "app.json" if app.endswith(":A") else None)
    assert not lint.method("Ported") and "without its commit" in " ".join(lint.method("Loose"))
    (tmp_path / "needing.json").write_text('{"needs": {"Body": "you/Apps:B"}}')  # what the app it needs needs
    monkeypatch.setattr(run, "_fetched", lambda app: tmp_path / "needing.json")
    assert "you/Apps:B, without its commit" in " ".join(lint.method("Ported"))
    monkeypatch.setattr(run, "_fetched", lambda app: None)
    assert f"me/Apps@{'a' * 40}:A, which could not be read" in " ".join(lint.method("Ported"))
    (tmp_path / "apps" / "Settings" / "app.json").write_text(json.dumps({**APP, "needs": {"Body": "you/Apps:C"}}))  # through an app of its own repository
    assert "you/Apps:C, without its commit" in " ".join(lint.method("Ported"))
    elsewhere = [{"repo_id": "VBoussot/impact-torchscript-models", "filename": "MIND/R1D2_3D.pt"}, {"repo_id": "me/Weights", "filename": "net.ckpt"}]
    (tmp_path / "apps" / "Settings" / "app.json").write_text(json.dumps({**APP, "model_files": elsewhere}))
    said = lint.method("Settings")
    elsewhere[0]["revision"] = "main"  # no longer where KonfAI reads them
    (tmp_path / "apps" / "Settings" / "app.json").write_text(json.dumps({**APP, "model_files": elsewhere}))
    assert "R1D2_3D.pt, without its commit" in " ".join(lint.method("Settings"))
    assert said[-2:] == ["model_files: me/Weights:net.ckpt, without its commit (its 'revision')",
                                       "net.ckpt: a format that can run code when it is read; weights are .safetensors"]
    (tmp_path / "apps" / "Settings" / "app.json").write_text(json.dumps(APP))
    (tmp_path / "apps" / "Ported" / "MODEL.PTH.tar").touch(), (tmp_path / "apps" / "Settings" / "body.pkl").touch()
    said = " ".join(lint.method("Ported"))
    assert "Ported/MODEL.PTH.tar: a format that can run code" in said and "Settings/body.pkl: a format" in said and not check.declared("Ported")
    (tmp_path / "apps" / "Ported" / "MODEL.PTH.tar").unlink()
    snapshot = "models--me--Apps/snapshots/" + "b" * 40  # fetched before, and offline: what the caches hold of it
    held, sandboxed = tmp_path / snapshot, tmp_path / "fidopt/apps/.cache/huggingface/hub" / snapshot / "Ported"
    shutil.copytree(tmp_path / "apps", held), sandboxed.mkdir(parents=True), (sandboxed / "model.ckpt").touch()
    monkeypatch.setattr(run, "_manifest", lambda method: held / "Ported" / "app.json"), monkeypatch.setattr(run, "_local", lambda method: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    said = " ".join(lint.method("me/Apps:Ported"))
    assert "Ported/model.ckpt: a format" in said and "Settings/body.pkl: a format" in said and "LICENSE" not in said


def test_an_app_of_another_repository_runs_at_the_commit_apps_json_gives(monkeypatch, tmp_path, capsys):
    """Not at its author's last one; an app named without its commit is left out, and said so."""
    from konfai_apps import app_repository
    sha = "a" * 40
    (tmp_path / "apps.json").write_text(json.dumps({"me/Apps:A": sha, "me/Apps:B": "main"}))
    monkeypatch.setattr(app_repository, "split_repo_reference", lambda repo: (repo.partition("@")[0], repo.partition("@")[2] or "v9"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision, allow_patterns: str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, revision: f"/hub/{revision}/{file}")
    run._fetched.cache_clear()
    assert run._apps_of.__wrapped__(None) == {"me/Apps:A": Path(f"/hub/{sha}/A/app.json")}
    assert "no commit for me/Apps:B" in capsys.readouterr().err


@pytest.mark.skipif((sys.platform, platform.machine()) != ("linux", "x86_64"), reason="the sandbox runs on Linux, on x86-64")
def test_the_sandbox_gives_an_app_its_images_its_folder_and_no_credential(monkeypatch, tmp_path):
    """What runners/sandbox hands to Fence, here a script that prints it."""
    runners, corpus, work = tmp_path / "runners", tmp_path / "corpus" / "case", tmp_path / "work"
    for folder in (runners / "fence" / "python", runners / "venv", corpus, work, tmp_path / "bin"):
        folder.mkdir(parents=True)
    shutil.copy(run.RUNNER / "sandbox", runners)
    (corpus / "image").touch(), (corpus / "truth").touch()
    for tool in (runners / "fence" / "fence", tmp_path / "bin" / "bwrap", tmp_path / "bin" / "socat"):
        tool.write_text('#!/bin/sh\ncat "$2"\nenv\necho "asked $@"\n')
        tool.chmod(0o755)
    for name, value in (("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}"), ("HF_TOKEN", "hf_x"), ("FIDOPT_APP_SET", "max_tokens=512"), ("PIP_INDEX_URL", "https://me:pw@host"), ("FIDOPT_WORK", str(work)),
                        ("FIDOPT_DATA", str(tmp_path / "corpus")), ("XDG_CACHE_HOME", str(tmp_path / "cache"))):
        monkeypatch.setenv(name, value)
    said = lambda *arguments: subprocess.run([runners / "sandbox", *arguments], capture_output=True, text=True, check=True).stdout
    (quoted := corpus / 'a"b\\c').touch()
    assert json.dumps(str(quoted)) in said("app.py", str(quoted))
    alone = said("app.py", "segmentation", str(corpus / "image"), str(work))
    assert f'"{corpus / "image"}"' in alone and str(corpus / "truth") not in alone and "hf_x" not in alone and "me:pw" not in alone and "max_tokens=512" in alone
    assert f'"{tmp_path / "corpus"}",' not in alone + said("serve.py", "--serve")
    assert alone.rstrip().endswith(f"venv/bin/python app.py segmentation {corpus / 'image'} {work}")


def test_a_revision_of_the_corpus_is_listed_once(tmp_path, monkeypatch):
    """The corpus is read at every command: a revision is fetched as far as knowing its datasets takes (its root's files
    and each descriptor), a dataset's other files when it is first used, never its cases; a revision fetched is not
    listed again; one that could not be fetched is, the next time."""
    import httpx2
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
            raise httpx2.ConnectError("offline")  # what huggingface_hub raises, no OSError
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
    assert corpus._fetch("me/corpus") == snapshot and not (snapshot / ".fetched").exists() and corpus.UNREAD == {"me/corpus"}
    (before := tmp_path / "snapshots" / "r0").mkdir()  # the revision before, fetched whole: read rather than a part of this one
    (before / ".fetched").touch()
    corpus.UNREAD.clear()
    assert corpus._fetch("me/corpus") == before and not corpus.UNREAD


def test_a_license_links_its_legal_code_and_says_what_its_terms_ask():
    info = {"title": "t", "license": "CC-BY-SA-4.0", "origin": ["https://www.Archive.example/collection/x/"]}
    with mock.patch.object(lint, "descriptor", lambda name: info):
        text = lint.license("x")
    assert "same license" in text and "The Archive" in text


def test_a_refusal_says_its_reason(monkeypatch):
    """A method is refused a dataset with the rule it fails, its training data first among them: the reason a run,
    a tuning and a check give."""
    monkeypatch.setattr(run, "method_info", {"seen": {"task": "segmentation", "trained_on": ["D"]}, "ct": {"task": "segmentation", "modalities": ["ct"]}}.__getitem__)
    monkeypatch.setattr(run, "descriptor", lambda d: {"task": "segmentation", "modalities": ["mr"], "anatomy": ["abdomen"]})
    assert "trained on D" in run.refusal("seen", "D") and run.refusal("seen", "E") is None
    assert run.refusal("ct", "D") == "it takes ct and D holds mr" and not run.applies("ct", "D")


def test_a_case_not_built_is_refused_before_a_method_runs(monkeypatch, tmp_path):
    """A case asked for that is not under FIDOPT_DATA is refused, saying whether it is no case of the dataset, a
    development case or a test case fidopt get brings."""
    (tmp_path / "D" / "test" / "t1").mkdir(parents=True)
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path))
    monkeypatch.setattr(corpus, "descriptor", lambda d: {"cases": ["t1", "t2"], "development": ["d1"]})
    files = {"t2/fixed.ome.zarr": "3"}
    monkeypatch.setattr(corpus, "recorded", lambda d: files)
    assert [c.name for c in corpus.present("D", ["t1"])] == ["t1"]
    for names, said in ((["t2"], "--test brings the test cases"), (["d1"], "fidopt get D"), (["nope"], "no such case")):
        with pytest.raises(SystemExit, match=said):
            corpus.present("D", names)
    # a file the repository records that is not there: a reference's would only leave its measure out of the row
    files["t1/truth/fixed_labels.ome.zarr"] = "2"
    with pytest.raises(SystemExit, match=r"t1/truth/fixed_labels.ome.zarr is missing: fidopt get D --test"):
        corpus.present("D", ["t1"])


def test_a_build_without_its_source_leaves_the_case_as_it_was(monkeypatch, tmp_path):
    """A --from that lacks a case is refused before any case is touched; a case is replaced only once built whole."""
    case = tmp_path / "data" / "D" / "test" / "c1"
    case.mkdir(parents=True)
    (case / "image.ome.zarr").write_text("kept")
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(build, "descriptor", lambda d: {"cases": ["c1"], "source": {"layout": {}}, "task": "segmentation"})
    with pytest.raises(SystemExit, match="holds no folder for c1"):
        build.build("D", tmp_path / "missing", None, record=False)
    monkeypatch.setattr(build, "build_case", lambda layout, source, destination: (_ for _ in ()).throw(RuntimeError("stopped")))
    (tmp_path / "source" / "c1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="D/c1 not built, the case left as it was: RuntimeError: stopped"):
        build.build("D", tmp_path / "source", None, record=False)
    assert (case / "image.ome.zarr").read_text() == "kept" and not (case.parent / ".c1.building").exists()


def test_the_hubs_copy_of_a_dataset_is_never_written(monkeypatch, tmp_path):
    """A dataset read from the hub (the cache) is refused to a command that writes its folder; a local copy is not."""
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
    log = tmp_path / "out.log"
    log.write_text("loading\nModuleNotFoundError: No module named 'fire'\nTraceback\nsubprocess.CalledProcessError: exit 1\n")
    assert run._failed({}, 1, log, 10, "segmentation", "SEG")[0]["error"] == \
        "ModuleNotFoundError: No module named 'fire' | subprocess.CalledProcessError: exit 1"
    log.write_text("[App repository] Cannot apply --set 'bogus=1': parameter 'bogus' does not exist in the config.\n" + "hint " * 80)
    assert run._failed({}, 1, log, 10, "field", "DVF")[0]["error"].startswith("[App repository] Cannot apply")  # the cause kept


def test_each_set_of_settings_is_a_development_line_of_its_own(monkeypatch, tmp_path):
    """Two tries of an app with other settings keep their rows side by side, and each is ranked on its own."""
    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path))
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"]})
    monkeypatch.setattr(tables, "builds", lambda dataset, cases: dict.fromkeys(cases))
    monkeypatch.setattr(tables.published, "rows", lambda dataset, protocol=None: {})
    (tmp_path / "host" / "me--Apps--Reg").mkdir(parents=True)
    rows = [{"case": c, "dice": 0.5} for c in "ab"] + [{"case": c, "dice": 0.6, "set": ["iterations=5"]} for c in "ab"]
    (tmp_path / "host" / "me--Apps--Reg" / "S.json").write_text(json.dumps(rows))
    lines = tables.load("S")
    assert sorted(lines) == [("me/Apps:Reg", "host"), ("me/Apps:Reg iterations=5", "host")]
    assert lines[("me/Apps:Reg iterations=5", "host")]["a"]["dice"] == 0.6
    ranked = dict(tables.ranked({key: {"cases": 2, "of": 2, "dice": rows["a"]["dice"]} for key, rows in lines.items()}))
    assert ranked[("me/Apps:Reg iterations=5", "host")]["rank"] == 1 and ranked[("me/Apps:Reg", "host")]["rank"] == 2


def test_a_warp_that_erases_every_label_scores_the_grid_diagonal():
    """KonfAI gives an erased label the grid's diagonal: left out while another label remains, the case's HD95 when none
    does. Each erased label keeps no distance of its own: the organizers' rule (tables.official_case) counts it infinite."""
    def scored(lost, distances):
        report = {"MOVING_LABELS:FIXED_LABELS:Dice": {"c": 0.0}, "MOVING_LABELS:FIXED_LABELS:MissingLabels": {"c": lost},
                  **{f"MOVING_LABELS:FIXED_LABELS:HD95:{k}": {"c": v} for k, v in distances.items()},
                  **{f"MOVING_LABELS:FIXED_LABELS:Dice:{k}": {"c": 0.0} for k in distances}}
        return evaluation.rows({"case": report})["c"]
    assert scored(1, {"1": 3.0, "2": 90.0})["hd95"] == 3.0
    row = scored(2, {"1": 90.0, "2": 90.0})
    assert row["hd95"] == 90.0 and row["per_label"] == {"1": [0.0, None], "2": [0.0, None]}


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_check_names_the_mistake_a_method_made(dimension):
    """A perfect registration written with each usual mistake: that reading finds the translation. Written in any other
    order or sign of its components, it fails; a loose one, 1 mm off, is never OK so written, and OK as it should be."""
    fixed, _, D = check.pair(dimension)
    t, s = check.SHIFT[:dimension], np.array(fixed.GetSpacing())
    along = np.linalg.inv(D) @ t
    wrote = {"as written": t, "negated": -t, "components reversed": t[::-1], "RAS axes": t * [-1, -1, 1][:dimension], "in voxels": along / s,
             "direction forgotten": along, "spacing forgotten": D @ (along / s), "spacing reversed": D @ (along / s * s[::-1])}
    far = lambda read: {k: float(np.linalg.norm(r - t)) for k, r in read.items()}
    verdict = lambda u: check.told(far(check.readings(u, s, D)), far(check.orders(u)), float(np.linalg.norm(t)))[0]
    for mistake, u in wrote.items():
        errors = far(check.readings(u, s, D))
        assert errors[mistake] < 1e-6 and verdict(u) == ("OK" if mistake == "as written" else "FAILED"), (mistake, errors)
    assert len(check.orders(t)) == (47 if dimension == 3 else 7) and len(check.orders(t, one=True)) == (6 if dimension == 3 else 3)
    assert {verdict(u) for u in check.orders(t).values()} == {"FAILED"}
    for off in np.random.default_rng(0).standard_normal((20, dimension)):
        loose = t + off / np.linalg.norm(off)
        assert verdict(loose) == "OK" and all(verdict(u) != "OK" for u in check.orders(loose).values())


def test_the_nearest_reading_of_a_field_tells_its_convention():
    """The reading that lands twice as close to the shift is the right one, for a method that registers loosely too;
    undecided when none does (a method that barely registers the pair)."""
    told = lambda errors, orders={"as x, y, -z": 9.0}: check.told(errors, orders, 6.02)[0]
    assert told({"as written": 0.3, "negated": 9.0, "components reversed": 6.0}) == "OK"
    assert told({"as written": 1.28, "negated": 11.0, "components reversed": 3.9}) == "OK"  # as loose as XFeat
    assert told({"as written": 9.0, "negated": 0.3, "components reversed": 6.0}) == "FAILED"
    assert told({"as written": 11.0, "negated": 1.28, "components reversed": 9.0}) == "FAILED"
    assert [told({"as written": w, "negated": n}) for w, n in ((1.0, 2.0), (2.0, 1.0))] == ["OK", "FAILED"]  # exactly twice
    assert told({"as written": 4.25, "negated": 9.0, "components reversed": 4.88}) == "UNDECIDED"
    assert told({"as written": 5.6, "negated": 6.5, "components reversed": 4.9}) == "UNDECIDED"  # hardly registered: no reading is near
    assert told({"as written": 3.07, "negated": 9.3, "spacing forgotten": 1.79}) == "UNDECIDED"  # a right field that recovers half of t
    assert told({"as written": 3.2, "negated": 9.0}, {"as x, y, -z": 1.2}) == "FAILED" and told({"as written": 3.2, "negated": 9.0}, {"as x, y, -z": 1.7}) == "UNDECIDED"
    assert told({"as written": 9.8, "negated": 5.5}) == told({"as written": 9.8, "negated": 4.8}) == "UNDECIDED"  # farther than no field, and no reading near
    assert check.led({"as written": 0.70, "negated": 0.40, "zero field": 0.56}, 0.01) == "OK"
    unsaid = check.led({"as written": 0.70, "negated": 0.40, "in voxels": 0.70, "zero field": 0.56}, 0.01)
    assert unsaid.startswith("OK; ") and "read in voxels" in unsaid  # on voxels of 1 mm: the verdict says what it cannot tell
    assert "read negated or in voxels" in check.led({"as written": 0.5, "negated": 0.7, "in voxels": 0.7, "zero field": 0.56}, 0.01)
    assert check.led({"as written": 0.72, "negated": 0.40, "in voxels": 0.78, "zero field": 0.56}, 0.01).startswith("FAILED: read in voxels")
    assert check.led({"as written": 0.40, "negated": 0.70, "zero field": 0.56}, 0.01).startswith("FAILED")
    assert check.led({"as written": 0.559, "components reversed": 0.559, "zero field": 0.558}, 0.01).startswith("UNDECIDED")


def test_only_an_app_keeps_settings_and_one_from_a_folder_its_digest(monkeypatch, tmp_path):
    """The zero field of a run with settings stays the one reference; an app from a folder is marked, by its files, so
    that its rows are never published under the published app's name and run again when it changes."""
    (tmp_path / "Reg").mkdir()
    (tmp_path / "Reg" / "app.json").write_text("{}")
    monkeypatch.setenv("FIDOPT_APPS", str(tmp_path))
    monkeypatch.setenv("FIDOPT_SET", "iterations=5")
    assert run.configured("identity") == {}
    given = run.configured("me/Apps:Reg")
    assert given["set"] == ["iterations=5"] and given["apps"]
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["t"], "development": ["a"]})
    monkeypatch.setattr(tables, "development_cases", lambda dataset: ["a"])
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {
        ("me/Apps:Reg iterations=5", "host"): {"a": {"case": "a", "dice": 0.5, **given}}, ("mine", "submitted"): {"a": {"case": "a", "dice": 0.4}}})
    assert not any("changed" in line for _, line in tables.development_board("S"))
    (tmp_path / "Reg" / "app.json").write_text('{"changed": true}')
    assert run.configured("me/Apps:Reg")["apps"] != given["apps"]
    assert [key[0] for key, line in tables.development_board("S") if "changed" in line] == ["me/Apps:Reg iterations=5"]  # the board says it
    monkeypatch.delenv("FIDOPT_APPS")  # its folder not named: nothing to compare, nothing said
    assert not any("changed" in line for _, line in tables.development_board("S"))


def test_a_surface_dice_a_row_has_not_is_not_made_from_its_structures():
    row = {"case": "a", "dice": 0.9, "per_structure": {"liver": [0.9, None, 0.8]}}
    assert tables.on_own(row, {"liver"})["sdice"] is None and tables.on_own(row | {"sdice": 0.8}, {"liver"})["sdice"] == 0.8


def test_a_full_disk_is_said_in_a_line(capsys):
    cli.stopped(OSError, OSError(28, "No space left on device", "/data/x"), None)
    assert capsys.readouterr().err == "fidopt stopped: [Errno 28] No space left on device: '/data/x'\n"
    import httpx2
    cli.stopped(httpx2.ConnectError, httpx2.ConnectError("no route"), None)
    said = capsys.readouterr().err
    assert "ConnectError: no route" in said and "Run the same command again" in said and "Traceback" not in said


def test_a_stop_ends_a_command_that_waits_in_a_thread():
    """What Hugging Face makes wait sleeps in a thread no exception reaches: one Ctrl-C ends the command all the same."""
    code = ("import signal, time\nfrom concurrent.futures import ThreadPoolExecutor\nfrom fidopt import cli\n"
            "signal.signal(signal.SIGINT, lambda *_: cli.leave(130))\n"
            "with ThreadPoolExecutor() as pool:\n    list(pool.map(lambda s: print('up', flush=True) or time.sleep(s), [60]))")
    command = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parents[1], stdout=subprocess.PIPE, text=True)
    assert command.stdout.readline() == "up\n"
    command.send_signal(signal.SIGINT)
    assert command.wait(timeout=30) == 130
