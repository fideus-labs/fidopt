"""The contracts a change can break, without the corpus and without a GPU: `python tests/test_contracts.py` or pytest."""
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from imbench import build, corpus, evaluation, fields, large, run, score, tables
from imbench.corpus import REPOSITORY, Case, datasets, descriptor, tracks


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
    assert np.allclose(fields.to_voxels(field), d, atol=1e-5)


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
    warped = fields.warp_labels(labels, fixed, constant(fixed, outside))
    assert (warped[:, :, 0] == 0).all() and (warped[:, :, 1:] == 1).all()


def test_the_jacobian_is_that_of_the_physical_map():
    fixed = grid()
    gradient = np.array([[0.10, 0.02, 0.0], [0.0, -0.05, 0.03], [0.01, 0.0, 0.20]])  # u(x) = gradient x
    k, j, i = np.indices(fixed.GetSize()[::-1])
    to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
    x = np.stack([i, j, k], -1) @ to_world.T + fixed.GetOrigin()
    field = sitk.GetImageFromArray((x @ gradient.T).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    assert np.allclose(fields.jacobian(field)[2:-2, 2:-2, 2:-2], np.linalg.det(np.eye(3) + gradient), atol=1e-3)


def test_a_label_the_warp_emptied_counts_zero():
    truth = np.array([1, 1, 2, 2])
    assert score.overlap(truth, np.array([1, 1, 0, 0]), [1, 2]) == 0.5


def test_a_learn2reg_file_is_read_as_the_same_field():
    fixed = grid((8, 9, 10))
    rng = np.random.default_rng(0)
    field = sitk.GetImageFromArray(rng.standard_normal((10, 9, 8, 3)).astype(np.float32), isVector=True)
    field.CopyInformation(fixed)
    with tempfile.TemporaryDirectory() as folder:
        sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
        voxels = fields.to_voxels(field).astype(np.float32)  # [i, j, k, 3]
        stacked = sitk.JoinSeries([sitk.GetImageFromArray(np.ascontiguousarray(voxels[..., c].transpose(2, 1, 0)))
                                   for c in range(3)])  # the 4D file a Learn2Reg submission is
        sitk.WriteImage(stacked, f"{folder}/a.nii.gz")
        row, read = run.submitted(Case("x", "a", Path(folder)), Path(folder), voxels=True)
        assert not row and np.allclose(sitk.GetArrayFromImage(read), sitk.GetArrayFromImage(field), atol=1e-4)
        assert "error" in run.submitted(Case("x", "missing", Path(folder)), Path(folder), voxels=True)[0]


def test_the_corpus_rigid_moves_image_labels_and_landmarks_together():
    """After the alignment, what was at the landmark y of the moving image is at the new landmark, in the image and
    in the labels, and both sit on the fixed grid."""
    fixed = grid((24, 26, 28))
    transform = sitk.Euler3DTransform(fixed.TransformContinuousIndexToPhysicalPoint([12, 13, 14]), 0.1, -0.05, 0.08, (3.0, -2.0, 1.5))
    y = np.array(transform.TransformPoint(fixed.TransformContinuousIndexToPhysicalPoint([11, 12, 13])))  # where the blob is
    spacing, centre = np.array([1.0, 0.9, 1.2]), np.array([14, 15, 13])
    array = np.zeros((30, 30, 30), np.float32)
    array[centre[2] - 2:centre[2] + 3, centre[1] - 2:centre[1] + 3, centre[0] - 2:centre[0] + 3] = 100
    blob = sitk.GetImageFromArray(array)
    blob.SetSpacing(spacing.tolist())  # a moving image on its own grid
    blob.SetOrigin((y - centre * spacing).tolist())
    saved = build.alignment
    build.alignment = lambda dataset, name, folder, how: transform
    try:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "truth").mkdir()
            sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
            sitk.WriteImage(blob, f"{folder}/moving.nii.gz")
            sitk.WriteImage(sitk.Cast(blob > 50, sitk.sitkUInt8), f"{folder}/truth/moving_labels.nii.gz")
            np.savetxt(f"{folder}/truth/moving_landmarks.csv", [y], delimiter=",")
            build.align("x", "a", Path(folder), "ants")
            image, labels = sitk.ReadImage(f"{folder}/moving.nii.gz"), sitk.ReadImage(f"{folder}/truth/moving_labels.nii.gz")
            point = np.loadtxt(f"{folder}/truth/moving_landmarks.csv", delimiter=",")
    finally:
        build.alignment = saved
    assert image.GetSize() == fixed.GetSize() and np.allclose(image.GetDirection(), fixed.GetDirection())
    assert np.allclose(transform.TransformPoint(point.tolist()), y, atol=1e-6)  # T(new landmark) = old landmark
    for volume in (image, labels):
        index = np.argwhere(sitk.GetArrayFromImage(volume) > (50 if volume is image else 0)).mean(0)[::-1]
        assert np.linalg.norm(np.array(volume.TransformContinuousIndexToPhysicalPoint(index.tolist())) - point) < 1.0


def test_a_known_warp_moves_the_truth_exactly():
    """A pair aligned by construction, then warped: each moving landmark is where the warp sends its fixed point back
    (T(y) = x), and the new moving image shows there what the fixed image shows at x."""
    zz, yy, xx = np.mgrid[:32, :30, :28].astype(np.float32)
    smooth = sitk.GetImageFromArray(100 * np.exp(-((xx - 14) ** 2 + (yy - 15) ** 2 + (zz - 16) ** 2) / 60) + 5)
    smooth.SetSpacing((1.0, 1.1, 0.9))
    saved = build.REPOSITORY
    with tempfile.TemporaryDirectory() as repository, tempfile.TemporaryDirectory() as folder:
        build.REPOSITORY = Path(repository)
        try:
            (Path(folder) / "truth").mkdir()
            sitk.WriteImage(smooth, f"{folder}/fixed.nii.gz")
            sitk.WriteImage(smooth, f"{folder}/moving.nii.gz")
            build.warp("x", "a", Path(folder), {"amplitude_mm": 3.0, "spacing_mm": 8.0, "points": 25})
            transform = sitk.ReadTransform(f"{repository}/datasets/x/warp/a.tfm")
            moving = sitk.ReadImage(f"{folder}/moving.nii.gz")
            x, y = (np.loadtxt(f"{folder}/truth/{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
        finally:
            build.REPOSITORY = saved
    assert len(x) == len(y) == 25
    assert np.allclose([transform.TransformPoint(p.tolist()) for p in y], x, atol=1e-3)
    sample = lambda image, p: sitk.Resample(image, sitk.Image([1, 1, 1], sitk.sitkFloat32), sitk.TranslationTransform(3, p.tolist()),
                                            sitk.sitkLinear, 0.0, sitk.sitkFloat32)[0, 0, 0]
    assert max(abs(sample(moving, q) - sample(smooth, p)) for p, q in zip(x, y)) < 2.0


def test_other_label_sets_are_scored_and_never_ranked():
    """A second label map (tumours that shrink, a network's organs) is scored like the labels, under its own keys, and
    the ranking never reads it."""
    fixed = grid((12, 12, 12))
    labels = sitk.Image([12, 12, 12], sitk.sitkUInt8)
    labels.CopyInformation(fixed)
    labels[3:8, 3:8, 3:8] = 1
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "truth").mkdir()
        sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
        sitk.WriteImage(fixed, f"{folder}/moving.nii.gz")
        for side in ("fixed", "moving"):
            sitk.WriteImage(labels, f"{folder}/truth/{side}_labels_tumour.nii.gz")
        row = score.score(Case("x", "a", Path(folder)), fields.zero(fixed))
    assert row["dice_tumour"] == 1.0 and "dice" not in row
    assert "dice_tumour" not in tables.METRICS


def test_the_least_squares_rigid_finds_a_known_one():
    known = sitk.Euler3DTransform((10.0, -5.0, 30.0), 0.2, -0.1, 0.15, (12.0, -7.0, 4.0))
    x = np.random.default_rng(1).uniform(-50, 50, (40, 3))
    y = np.array([known.TransformPoint(p) for p in x.tolist()])
    found = build.least_squares(x, y)
    assert np.allclose([found.TransformPoint(p) for p in x.tolist()], y, atol=1e-9)
    assert abs(np.linalg.det(np.array(found.GetMatrix()).reshape(3, 3)) - 1) < 1e-12
    sheared = sitk.AffineTransform(3)
    sheared.SetMatrix((1.1, 0.05, 0.0, -0.03, 0.9, 0.02, 0.01, 0.0, 1.05))
    sheared.SetTranslation((3.0, -2.0, 8.0))
    z = np.array([sheared.TransformPoint(p) for p in x.tolist()])
    assert np.allclose([build.least_squares(x, z, affine=True).TransformPoint(p) for p in x.tolist()], z, atol=1e-9)


def test_the_draw_follows_the_seed_the_strata_and_leaves_development_out():
    from imbench import corpus
    saved = corpus.descriptor
    pool = [f"a{i}" for i in range(14)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(5)] + ["a14", "a15", "a16"]
    spec = {"draw": {"seed": 1, "count": 10, "strata": {"a": [n for n in pool if n[0] == "a"], "b": [n for n in pool if n[0] == "b"],
                                                       "c": [n for n in pool if n[0] == "c"]}}, "development": ["a14", "a15", "a16"]}
    corpus.descriptor = lambda dataset: spec
    try:
        drawn = corpus.draw("x", pool)
        assert len(drawn) == 10 and not set(drawn) & set(spec["development"])
        assert [sum(n[0] == k for n in drawn) for k in "abc"] == [5, 3, 2]  # 14, 8 and 5 of 27: 5.2, 3.0 and 1.9
        assert drawn == corpus.draw("x", pool[::-1])                        # the order the pool comes in does not matter
        assert drawn != corpus.draw("y", pool)                              # each dataset has its own draw
    finally:
        corpus.descriptor = saved


def test_more_development_cases_leave_the_test_cases_as_drawn():
    from imbench import corpus
    saved = corpus.descriptor
    pool = [f"a{i}" for i in range(14)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(5)] + ["a14", "a15", "a16"]
    spec = {"draw": {"seed": 1, "count": 10, "strata": {k: [n for n in pool if n[0] == k] for k in "abc"}},
            "development": ["a14", "a15", "a16"]}
    corpus.descriptor = lambda dataset: spec
    try:
        spec["cases"] = corpus.draw("x", pool)
        more = corpus.development("x", pool, 10)
        assert len(more) == 10 and more[:3] == ["a14", "a15", "a16"] and not set(more) & set(spec["cases"])
        assert corpus.draw("x", pool, more) == spec["cases"]           # the test cases stay those drawn
        assert len(corpus.development("x", pool, 99)) < 99              # never more than the pool can give
        other = next(n for n in pool if n not in spec["cases"] + spec["development"])
        assert other not in corpus.development("x", pool, 99, avoid=[other])  # a test patient's other scan never enters
    finally:
        corpus.descriptor = saved


def test_tuning_ranks_settings_on_development_pairs_only():
    from imbench import tune
    saved = tune.descriptor, tune.tables.load, tables.descriptor
    pairs = {"d1": {"dice": 0.5}, "d2": {"dice": 0.7}}
    rows = {("identity", "none"): {c: {"case": c, "dice": 0.1} for c in pairs},
            ("m", "good"): {c: {"case": c, **v} for c, v in pairs.items()},
            ("m", "bad"): {c: {"case": c, "dice": 0.2} for c in pairs},
            ("other", "good"): {c: {"case": c, "dice": 0.99} for c in pairs}}
    spec = {"development": list(pairs), "cases": ["t1"]}
    tune.descriptor = tables.descriptor = lambda dataset: spec
    tune.tables.load = lambda dataset, cases=None: {k: {c: r for c, r in v.items() if c in (cases or spec["cases"])} for k, v in rows.items()}
    try:
        board = tune.board("x", "m", ["good", "bad"])
        assert set(board) == {"good", "bad"}                       # another method's rows under the same label stay out
        assert board["good"]["rank"] < board["bad"]["rank"] and abs(board["good"]["dice"] - 0.6) < 1e-9
    finally:
        tune.descriptor, tune.tables.load, tables.descriptor = saved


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
    warped = fields.warp_labels(moving_labels, fixed, field)
    assert score.overlap(labels, warped, [1]) > 0.9 > score.overlap(labels, fields.warp_labels(moving_labels, fixed, fields.zero(fixed)), [1])
    assert np.allclose(fields.jacobian(field), 1) and np.allclose(fields.to_voxels(fields.from_voxels(fields.to_voxels(field), fixed)), fields.to_voxels(field))


def colour_image(size=(64, 48)) -> sitk.Image:
    """A 2D colour photograph on an oblique, anisotropic grid: a bright disc on black, three 8-bit components a pixel."""
    yy, xx = np.mgrid[:size[1], :size[0]]
    disc = 200.0 * (((xx - size[0] / 2) / (0.4 * size[0])) ** 2 + ((yy - size[1] / 2) / (0.4 * size[1])) ** 2 < 1)
    image = sitk.GetImageFromArray(np.stack([disc, 0.6 * disc, 0.3 * disc], -1).astype(np.uint8), isVector=True)
    image.SetSpacing((0.5, 0.8))
    image.SetOrigin((3.0, -2.0))
    image.SetDirection(Rotation.from_rotvec([0, 0, 0.3]).as_matrix()[:2, :2].ravel().tolist())
    return image


def test_konfai_scores_a_2d_case_as_the_reference_scorer_does():
    """A colour 2D case with a field that folds: KonfAI's rows equal score.py's on every measure, and the landmark error
    is the one the field was built to leave (an 8 mm sine along the first index axis, landmarks on voxel centres)."""
    from imbench import evaluation
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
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
        saved = evaluation.descriptor
        evaluation.descriptor = lambda dataset: {}
        try:
            row = evaluation.evaluate("x2d", {case: folder / "DVF.nii.gz"})[0]["a"]
        finally:
            evaluation.descriptor = saved
        reference = score.score(case, field)
    for key in ("dice", "dice_before", "hd95", "labels_lost", "landmarks", "tre", "tre_before", "tre_p95", "sdlogj",
                "sdlogj_body", "folds", "folds_body"):
        assert np.isclose(row[key], reference[key], rtol=1e-6, atol=1e-5), (key, row[key], reference[key])
    assert row["per_label"] == reference["per_label"] and row["folds"] > 0.05  # the sine folds a quarter of the columns
    assert np.isclose(row["tre"], np.mean([abs(bump[i]) for i, _ in index]), atol=1e-5)
    assert np.isclose(row["tre_before"], np.linalg.norm(shift)) and 0 < row["folds_body"] < 1
    assert np.isclose(row["rtre"], row["tre"] / np.linalg.norm(np.multiply((64, 48), (0.5, 0.8))))


def test_the_corpus_aligns_a_2d_colour_pair_and_its_landmarks():
    """Landmarks in pixels become 2D world points, the least squares fits are 2D, and the colour moving image comes onto
    the fixed grid with its landmarks, still in colour."""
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
    assert np.allclose([build.least_squares(x, 1.1 * y, affine=True).TransformPoint(p) for p in x.tolist()], 1.1 * y, atol=1e-9)
    moving = colour_image((50, 44))
    moving.SetOrigin((-1.0, -4.0))  # on its own grid
    landmark = np.array(moving.TransformContinuousIndexToPhysicalPoint((25.0, 22.0)))  # the disc's centre
    saved = build.alignment
    build.alignment = lambda dataset, name, folder, how: known
    try:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "truth").mkdir()
            sitk.WriteImage(fixed, f"{folder}/fixed.nii.gz")
            sitk.WriteImage(moving, f"{folder}/moving.nii.gz")
            np.savetxt(f"{folder}/truth/moving_landmarks.csv", [landmark], delimiter=",")
            build.align("x", "a", Path(folder), "ants")
            image = sitk.ReadImage(f"{folder}/moving.nii.gz")
            point = np.loadtxt(f"{folder}/truth/moving_landmarks.csv", delimiter=",")
    finally:
        build.alignment = saved
    assert image.GetSize() == fixed.GetSize() and image.GetNumberOfComponentsPerPixel() == 3
    assert np.allclose(known.TransformPoint(point.tolist()), landmark, atol=1e-6)  # T(new landmark) = old landmark


def test_a_2d_colour_case_is_previewed_whole_in_grey():
    from imbench import previews
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "case" / "truth").mkdir(parents=True)
        image = colour_image((400, 300))
        for side in ("fixed", "moving"):
            sitk.WriteImage(image, f"{folder}/case/{side}.nii.gz")
            np.savetxt(f"{folder}/case/truth/{side}_landmarks.csv", [image.TransformContinuousIndexToPhysicalPoint((200.0, 150.0))], delimiter=",")
        saved = previews.descriptor, previews.folder
        previews.descriptor, previews.folder = (lambda dataset: {}), (lambda case: Path(folder) / "previews")
        try:
            previews.write(Case("x", "case", Path(folder) / "case"), "identity", None)
            shown, points = (sitk.ReadImage(f"{folder}/previews/{name}.nii.gz") for name in ("fixed", "points_fixed"))
        finally:
            previews.descriptor, previews.folder = saved
    assert shown.GetDimension() == 2 and shown.GetNumberOfComponentsPerPixel() == 1 and shown.GetPixelID() == sitk.sitkUInt8
    assert max(shown.GetSize()) <= 4 * previews.SIDE and sitk.GetArrayViewFromImage(points).sum() == 13  # one disc of radius 2


def test_a_3d_only_method_stays_off_a_2d_dataset():
    assert descriptor("FIRE")["dimension"] == 2 and run.applies("identity", "FIRE")
    assert run.applies("ants", "FIRE") and not run.applies("deeds", "FIRE") and not run.applies("convexadam_mind", "FIRE")


def test_a_method_that_compares_intensities_runs_on_one_intensity_space():
    assert run.applies("greedy", "L2R_ThoraxCBCT")  # a CBCT is a CT on another scale
    assert not run.applies("greedy", "L2R_AbdomenMRCT")  # two modalities
    assert not run.applies("greedy", "CHAOS_MR") and run.applies("ants", "CHAOS_MR")  # two contrasts of one modality


def test_a_failed_case_counts_as_no_registration(monkeypatch=None):
    saved = tables.descriptor, tables.reference, tables.notes
    tables.descriptor = lambda dataset: {"cases": ["a", "b"]}
    tables.reference = lambda dataset, cases=None: {"a": {"dice": 0.2}, "b": {"dice": 0.4}}
    tables.notes = lambda method, dataset: []
    try:
        out = tables.line("x", "m", {"a": {"case": "a", "dice": 0.9, "seconds": 10}, "b": {"case": "b", "error": "out of memory"}})
    finally:
        tables.descriptor, tables.reference, tables.notes = saved
    assert out["failed"] == 1 and abs(out["dice"] - (0.9 + 0.4) / 2) < 1e-12 and out["seconds"] == 10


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


def test_the_repository_is_consistent():
    for name in datasets():
        info = descriptor(name)
        assert {"title", "anatomy", "setting", "modalities", "aligned", "truth", "cases", "origin"} <= info.keys(), name
        sums = json.loads((REPOSITORY / "datasets" / name / "checksums.json").read_text())
        assert {key.split("/")[0] for key in sums} == set(info["cases"]), name
        if "official" in info:
            official = json.loads((REPOSITORY / "datasets" / name / "official_zero.json").read_text())["cases"]
            assert set(official) == set(info["cases"]), name
        assert info.get("dimension", 3) in (2, 3) and isinstance(info.get("unit", "mm"), str), name
    methods = [p.parent.name for p in (REPOSITORY / "methods").glob("*/run.sh")]
    for name in methods:
        info = run.method_info(name)
        assert info["device"] in ("cpu", "gpu") and info["title"] and set(info.get("dimensions", [3])) <= {2, 3}, name
    for name, track in tracks().items():
        assert set(track["datasets"]) <= set(datasets()), name
    for note in json.loads((REPOSITORY / "results" / "notes.json").read_text()):
        assert note["method"].partition("@")[0] in methods and note["dataset"] in datasets() and note["note"], note
    for machine in (REPOSITORY / "results").iterdir():
        assert not machine.is_dir() or machine.name in ("none", "submitted") or (machine / "machine.json").exists(), machine


def test_the_evaluation_takes_the_blocks_a_truth_allows_and_names_the_rows():
    from imbench import evaluation
    folder = Path(tempfile.mkdtemp())
    (folder / "truth").mkdir()
    for name in ("fixed_labels.nii.gz", "moving_labels.nii.gz", "fixed_labels_tumour.nii.gz", "moving_labels_tumour.nii.gz"):
        sitk.WriteImage(sitk.Image(4, 4, 4, sitk.sitkUInt8) + 1, str(folder / "truth" / name))
    case = Case("L2R_OASIS", "x", folder)
    (metrics, transforms), (small, _) = evaluation.blocks("L2R_OASIS", [case], folder / "Warped")
    assert set(metrics) == {"DVF", "MOVING_LABELS", "UNWARPED_LABELS", "MOVING_LABELS_tumour", "UNWARPED_LABELS_tumour"}
    assert list(metrics["DVF"]) == ["ONES;BODY"] and set(transforms) == {"MOVING_LABELS", "MOVING_LABELS_tumour", "UNWARPED_LABELS", "UNWARPED_LABELS_tumour"}
    assert set(small) == {"WARPED_LABELS", "WARPED_LABELS_tumour"}  # HD95 on the saved warped maps, apart
    # a dataset without landmarks or masks asks for none: a group no case holds is refused by the evaluator
    assert "MOVED_LANDMARKS" not in small
    report = {"case": {
        "DVF:ONES;BODY:Jacobian:sdlogj": {"x": 0.1}, "DVF:ONES;BODY:Jacobian:folds_body": {"x": 0.0},
        "MOVING_LABELS:FIXED_LABELS:Dice": {"x": 0.5}, "MOVING_LABELS:FIXED_LABELS:Dice:1": {"x": 0.5},
        "WARPED_LABELS:FIXED_LABELS:HausdorffDistance:1": {"x": 2.0}, "WARPED_LABELS:FIXED_LABELS:HausdorffDistance:2": {"x": None},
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
    assert row["hd95"] == 2.0 and row["labels_lost"] == 1 and row["labels"] == [1, 2]  # label 2 erased: infinite, left out
    assert row["per_label"] == {"1": [0.5, 2.0], "2": [0.0, None]}
    assert row["tre"] == 1.5 and row["tre_before"] == 3.0 and row["landmarks"] == 2 and row["tre_p95"] == 1.95
    assert np.isnan(row["dice_empty"]) and row["labels_empty"] == [] and np.isnan(row["hd95_empty"]) and row["labels_lost_empty"] == 0


def test_the_mcp_server_offers_the_tools_and_resources_an_agent_needs():
    import asyncio
    from imbench import mcp
    tools = {t.name for t in asyncio.run(mcp.server.list_tools())}
    assert tools == {"list_problems", "fetch_cases", "evaluate", "leaderboard"}
    templates = {str(t.uri_template) for t in asyncio.run(mcp.server.list_resource_templates())}
    assert "imbench://contract/{task}" in templates
    assert "imbench://protocol" in {str(r.uri) for r in asyncio.run(mcp.server.list_resources())}
    assert mcp._line({"a": {"dice": 0.5, "tre": 1.0}, "b": {"error": "no output"}, "c": {"dice": 0.7}}) == {
        "cases": 3, "failed": 1, "dice": 0.6, "tre": 1.0}


@contextlib.contextmanager
def large_corpus(folder: Path, chunks=None, label_voxels=None):
    """A repository and a corpus of their own in ``folder``, and large.py's sizes made small enough for a test to
    cross many blocks and levels."""
    saved = build.REPOSITORY, corpus.REPOSITORY, os.environ.get("IMBENCH_DATA"), large.CHUNKS, large.LABEL_VOXELS
    build.REPOSITORY = corpus.REPOSITORY = folder / "repository"
    os.environ["IMBENCH_DATA"] = str(folder / "data")
    large.CHUNKS, large.LABEL_VOXELS = chunks or {2: (64, 256), 3: (16, 32)}, label_voxels or large.LABEL_VOXELS
    evaluation._LABELS.clear()
    try:
        yield folder
    finally:
        build.REPOSITORY, corpus.REPOSITORY, environment, large.CHUNKS, large.LABEL_VOXELS = saved
        os.environ.pop("IMBENCH_DATA") if environment is None else os.environ.update(IMBENCH_DATA=environment)
        evaluation._LABELS.clear()


def built(folder: Path, dataset: str, files: dict, info: dict) -> Case:
    """``files`` (images, or rows of points) as a provider's case, MetaImage and CSV, built as the one case of a large
    dataset described by ``info``, and verified."""
    source = folder / "source" / "a"
    source.mkdir(parents=True)
    for name, content in files.items():
        sitk.WriteImage(content, str(source / name), False) if isinstance(content, sitk.Image) else np.savetxt(source / name, content, delimiter=",")
    (build.REPOSITORY / "datasets" / dataset).mkdir(parents=True)
    (build.REPOSITORY / "datasets" / dataset / "dataset.json").write_text(json.dumps({"cases": ["a"], "large": True, "anatomy": "synthetic", **info}))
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
    return case, moving, sitk.ReadTransform(str(build.REPOSITORY / "datasets" / "Large3D" / "alignment" / "a.tfm"))


def test_a_large_image_is_stored_as_levels_that_cover_it():
    """Level 0 is the provider's pixels and channels; each level halves the axes, rounded up, and covers the image;
    a label map keeps its labels; the checksum of a store is one entry that follows its content."""
    import dask.array as da
    rgb = np.random.default_rng(0).integers(0, 255, (3, 1001, 777), dtype=np.uint8)
    labels = np.zeros((60, 50, 40), np.uint8)
    labels[10:30, 5:40, 3:20], labels[35:59, 20:49, 25:39] = 3, 7
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder)):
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


def test_a_large_pair_is_aligned_block_by_block_as_in_memory():
    """The out-of-core alignment gives the voxels sitk.Resample gives on the whole image, in 3D and on an RGB slide,
    and the corpus keeps one checksum a store."""
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder)):
        case, moving, transform = pair_3d(Path(folder))
        assert case.large and case.fixed.name == "fixed.ome.zarr" and case.labels[1].name == "moving_labels.ome.zarr"
        fixed = sitk.ReadImage(f"{folder}/source/a/fixed.mha")
        whole = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, float(sitk.GetArrayViewFromImage(moving).min()), moving.GetPixelID())
        assert np.array_equal(sitk.GetArrayFromImage(large.read(case.moving)), sitk.GetArrayFromImage(whole))
        y = [moving.TransformContinuousIndexToPhysicalPoint(p) for p in np.loadtxt(f"{folder}/source/a/moving.csv", delimiter=",").tolist()]
        assert np.allclose([transform.TransformPoint(p) for p in np.loadtxt(case.landmarks[1], delimiter=",").tolist()], y, atol=1e-6)
        sums = json.loads((build.REPOSITORY / "datasets" / "Large3D" / "checksums.json").read_text())
        assert sorted(sums) == ["a/fixed.ome.zarr", "a/moving.ome.zarr", "a/truth/fixed_labels.ome.zarr", "a/truth/fixed_landmarks.csv",
                                "a/truth/moving_labels.ome.zarr", "a/truth/moving_landmarks.csv"]
    import dask.array as da
    rgb = smooth((900, 1100, 3), top=255)
    slide = sitk.GetImageFromArray(rgb, isVector=True)
    slide.SetSpacing((0.5, 0.5)), slide.SetOrigin((3.0, -7.0))
    grid = sitk.Image([1000, 800], sitk.sitkUInt8)
    grid.SetSpacing((0.45, 0.55))
    turn = sitk.Euler2DTransform((200.0, 220.0), 0.2, (12.0, -9.0))
    saved = build.alignment
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder)):
        (Path(folder) / "truth").mkdir()
        large.write(da.from_array(np.moveaxis(rgb, -1, 0), chunks=256), Path(folder) / "moving.ome.zarr", slide.GetSpacing(), slide.GetOrigin())
        large.write(da.zeros((800, 1000), np.uint8, chunks=256), Path(folder) / "fixed.ome.zarr", grid.GetSpacing(), grid.GetOrigin())
        build.alignment = lambda *arguments: turn
        try:
            large.align("x", "a", Path(folder), "landmarks")
        finally:
            build.alignment = saved
        whole = sitk.Resample(slide, grid, turn, sitk.sitkLinear, float(rgb.min()), slide.GetPixelID())
        assert np.array_equal(sitk.GetArrayFromImage(large.read(Path(folder) / "moving.ome.zarr")), sitk.GetArrayFromImage(whole))


def test_a_coarse_field_is_checked_against_the_fixed_image_it_covers():
    import dask.array as da
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder)):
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


def test_a_large_case_is_scored_like_score_py_at_its_levels():
    """A coarse field on a large case, in 3D and in 2D: KonfAI's row equals score.py's numbers at the level the
    labels are scored at, and at full resolution for the landmarks; a run records the level, and the zero field, on
    the coarsest level, is the unregistered pair."""
    tolerance = {"dice": 1e-6, "dice_before": 1e-6, "hd95": 1e-3, "tre": 1e-5, "tre_before": 1e-5, "tre_p95": 1e-5,
                 "sdlogj": 1e-6, "sdlogj_body": 1e-4, "folds": 1e-9, "folds_body": 1e-9}
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder), label_voxels=2**16):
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
        assert row["dice"] == row["dice_before"] and abs(row["tre"] - row["tre_before"]) < 1e-9 and row["sdlogj"] == 0
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder), label_voxels=2**18):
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


def test_an_adapter_is_given_the_levels_it_can_hold():
    """A method that reads no OME-Zarr gets each image and its mask at the finest level within its memory, as NIfTI;
    one that reads OME-Zarr gets the stores."""
    import dask.array as da
    with tempfile.TemporaryDirectory() as folder, large_corpus(Path(folder)):
        case = Case("x", "a", Path(folder) / "a")
        for name in ("fixed", "moving", "fixed_mask"):
            large.write(da.zeros((61, 52, 43), np.uint8, chunks=16), case.folder / f"{name}.ome.zarr", (1.0, 1.1, 1.2), (0.0, 0.0, 0.0), labels="mask" in name)
        given = large.inputs(case, Path(folder) / "inputs", {"max_voxels": 20000})
        assert given[1:] == [f"{folder}/inputs/moving.nii.gz", f"{folder}/inputs/fixed_mask.nii.gz", ""]
        assert [sitk.ReadImage(p).GetSize() for p in given[:3]] == [(22, 26, 31)] * 3  # level 1, 17732 voxels; level 0, 136396
        assert sitk.ReadImage(large.inputs(case, Path(folder) / "inputs", {"max_side": 30})[0]).GetSize() == (11, 13, 16)  # NiftyReg's kind of limit
        assert large.inputs(case, Path(folder) / "inputs", {"ome_zarr": True, "max_voxels": 20000})[:2] == [str(case.fixed), str(case.moving)]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
