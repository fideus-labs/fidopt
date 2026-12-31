"""Build a dataset's cases of the corpus from a prepared folder, and record or verify their checksums.

A prepared folder holds one folder per case with the dataset's own file names; ``source.layout`` in the dataset's
descriptor says which is which. Building normalizes them once, so that nothing downstream knows a dataset from another:
uniform names, CT in Hounsfield units, each mask binary on its image's grid, landmarks in mm, and every image an
OME-Zarr store (store.py), written straight from the provider's file and read back before the case is kept.

No intensity is touched beyond the Hounsfield offset, and a pair its provider delivers aligned is not resampled: each
voxel is kept as delivered, with its type. A 2D image (``"dimension": 2``) stays as delivered too, its
colors or bands one vector a pixel, its spacing the provider's pixel size or 1 (``"unit"``): a method that needs one
value a pixel makes it itself.

A pair that is not delivered aligned (``alignment`` in the descriptor, but ``provider``) is given one starting alignment here, so
that every method starts from the same one: the transform <name>/alignment/<case>.tfm beside the descriptor, applied in the headers
alone. The moving image, its mask, label maps and ignore region keep their own grid and every voxel, their origin and
direction moved so that what they showed at T(x) sits at x; the landmarks follow, y to T^-1(y). A header holds a
rotation and a translation, so the transform is a translation or a rigid one, never affine. The descriptor's
``"alignment"`` says where it comes from; from the intensities alone:

    "elastix-translation"  elastix on Mattes mutual information inside each image's body (made from its intensities),
                           a translation, run from a few starts (``starts``), the best kept
    "elastix-rigid"        the same, rigid, where a rotation is needed
    "elastix-rigid-oriented"  the same, from each of the 24 axis-aligned turns of the moving image: a specimen
                           scanned turned by 90 or 180 degrees (see _elastix_alignment)
    "image-centres"        the images' geometric centers together, nothing optimized: an ultrasound centered on its
                           organ by its acquisition, which mutual information against an MR pulls away
    "...-centred"          either, from the centers alone: where one image is a part taken out of the other (an
                           extracted brain in a head) or two specimens are cut differently, whose ends and
                           correlation say nothing of where it sits

An affine form is refused. A transform is computed once and is then kept beside the descriptor (beside the cases, in
.alignment, for a dataset read from the hub, whose copy is never written): building again gives the same files.

The start is then held against the truth once (check), on the case as kept: where it leaves the points the truth pairs
far apart from where their own translation leaves them (FAR), it is redone, elastix rigid from that translation, in
the headers. <name>/alignment/checked.json records every pair's verdict and correction, which every later
build reads instead of checking again.

A pair aligned by construction (two contrasts of one session, restained sections) can be given a known deformation
(``"warp"`` in the descriptor): the moving side goes through a smooth, invertible B-spline transform drawn from the
case's seed, the same at every build and never stored, and the truth follows it exactly. Its grade is "synthetic":
exact, on a deformation no body made. A test case's draw also takes the maintainers' secret ($FIDOPT_WARP_SECRET), so
that nobody can draw its deformation again: its test cases come built from Hugging Face, and only the maintainers build
them. A development case's draw is public.
"""
import collections
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from konfai.utils.ome_zarr import clear_ome_zarr_cache

from . import fields, store, SPLITS, descriptor, flaws, folder, label_map_flaw, root, task, writable


def _write(image: sitk.Image, destination: Path) -> None:
    """``image`` as the store ``destination``, refused unless it reads back as the same image."""
    store.write(image, destination)
    if not store.same(image, store.read(destination)):
        raise SystemExit(f"{destination}: the store does not read back as the image it was written from (axes a .mha gives with a "
                         "few digits are no exact rotation: let prepare.py write that image as .nii.gz)")


def _image(source: Path, destination: Path, offset: float = 0.0) -> list[str]:
    """The provider's image as a store, and what a person must look at in it."""
    finite = not str(source).endswith((".nii", ".nii.gz")) or store.finite(source)
    image = sitk.ReadImage(str(source))
    if image.GetDimension() > 3:
        raise RuntimeError(f"{source.name} is {image.GetDimension()}D: a case takes a 2D or 3D image, its channels as one vector a voxel")
    finite = finite and np.isfinite(sitk.GetArrayViewFromImage(image)).all()
    if offset:
        shifted = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)
        shifted.CopyInformation(image)
        image = shifted
    _write(image, destination)
    return [] if finite else [f"{source.name} holds values that are no number (NaN, or infinite)"]


def _mask(source: Path, image_path: Path, destination: Path) -> list[str]:
    """A 0/1 mask on its image's grid: the image's geometry when the two arrays have one size (some masks carry a
    header a fraction of a millimeter off their image's, which tools that multiply the two refuse), nearest neighbor
    otherwise. And what a person must look at in it."""
    mask, reader, told = store.read(source), store.geometry(image_path), []
    if mask.GetSize() == reader.GetSize():
        corners = lambda: np.array([mask.TransformIndexToPhysicalPoint(c) for c in itertools.product(*((0, n - 1) for n in mask.GetSize()))])
        own = corners()
        mask.SetOrigin(reader.GetOrigin()), mask.SetSpacing(reader.GetSpacing()), mask.SetDirection(reader.GetDirection())
        if (off := np.linalg.norm(corners() - own, axis=1).max()) > max(reader.GetSpacing()):
            told.append(f"{source.name} is {off:.4g} off its image by its own header, and was laid on it voxel for voxel: is it the right way round?")
    else:
        mask = sitk.Resample(mask, reader.GetSize(), sitk.Transform(), sitk.sitkNearestNeighbor, reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection(), 0)
    mask = sitk.Cast(mask != 0, sitk.sitkUInt8)
    _write(mask, destination)
    return told if sitk.GetArrayViewFromImage(mask).any() else [*told, f"{source.name} is empty on its image"]


def _landmarks(source: Path, image_path: Path, destination: Path, spec: dict) -> list[str]:
    """What a person must look at in the landmark file, written as one x,y,z row a point (x,y on a 2D image), in mm along
    the world (LPS) axes. Voxel coordinates go through their own image's geometry, read without its voxels;
    ``skip_columns`` drops leading columns (a rank), since a rank read as a coordinate raises nothing. A row that is no
    point is a header above the points, and is refused below, an empty one too: dropped from one file, it would pair each
    point after it with another's."""
    geometry = store.geometry(image_path)
    n, points, wide = geometry.GetDimension(), [], 0
    for number, line in enumerate(source.read_text().rstrip().splitlines(), 1):
        parts = line.strip().replace(",", " ").replace(";", " ").split()[spec.get("skip_columns", 0):]
        try:
            point = [float(v) for v in parts[:n]]
        except ValueError:
            point = []
        if len(point) == n and np.isfinite(point).all():
            points.append(point)
            wide = max(wide, len(parts))
        elif points or point and len(point) == n:
            raise RuntimeError(f"{source.name}, line {number} is no point: leave a landmark that is missing out of both files")
    points = np.array(points)
    if spec["unit"] == "voxel":
        image = sitk.Image([1] * n, sitk.sitkUInt8)  # one voxel, with the image's geometry
        image.SetSpacing(geometry.GetSpacing()), image.SetOrigin(geometry.GetOrigin()), image.SetDirection(geometry.GetDirection())
        points = np.array([image.TransformContinuousIndexToPhysicalPoint((p - spec["first_index"]).tolist()) for p in points])
    np.savetxt(destination, points, fmt="%.17g", delimiter=",")
    return [f"{source.name} has {wide} columns, and its first {n} were taken: is one of them a number of its own (skip_columns)?"] if wide > n else []


def build_case(layout: dict, source: Path, destination: Path) -> list[str]:
    """The case's files, written, and what a person must look at in the provider's."""
    (destination / "truth").mkdir(parents=True, exist_ok=True)
    told = []
    if "image" in layout:  # a segmentation or synthesis case: the image, its mask, its label map or its target
        told += _image(source / layout["image"], destination / f"image{store.SUFFIX}", layout.get("hu_offset", 0))
        if layout.get("mask"):
            told += _mask(source / layout["mask"], destination / f"image{store.SUFFIX}", destination / f"mask{store.SUFFIX}")
        for truth in ("labels", "ignore", "target"):
            if layout.get(truth):
                told += _image(source / layout[truth], destination / "truth" / f"{truth}{store.SUFFIX}")
        return told
    for side in ("fixed", "moving"):
        image = destination / f"{side}{store.SUFFIX}"
        told += _image(source / layout[side], image, layout.get("hu_offset", 0))
        mask = layout.get(f"{side}_mask")
        if mask:
            told += _mask(source / mask, image, destination / f"{side}_mask{store.SUFFIX}")
        for truth in ("labels", "ignore"):  # the label map; a region the derived segmentation cases score without
            if layout.get(f"{side}_{truth}"):
                told += _image(source / layout[f"{side}_{truth}"], destination / "truth" / f"{side}_{truth}{store.SUFFIX}")
        for name, files in layout.get("other_labels", {}).items():  # {set: [fixed file, moving file]}
            told += _image(source / files[side == "moving"], destination / "truth" / f"{side}_labels_{name}{store.SUFFIX}")
        points = layout.get(f"{side}_landmarks")
        if points and (source / points).exists():
            told += _landmarks(source / points, image, destination / "truth" / f"{side}_landmarks.csv", layout["landmarks"])
        elif points:  # the checksums record what the case holds, so a source that loses a file later fails verify
            told.append(f"no {side} landmarks in the source")
    return told


def _centroids(path: Path) -> dict[int, np.ndarray]:
    """The centroid, in mm, of every label of at least 200 voxels (a few stray voxels are no organ) that touches no face
    of the image, since the centroid of a label the field of view cuts is that of its visible part. The store is read
    at its finest level within large.MAX_VOXELS."""
    from . import large
    image = large.read(path, large.level(path, large.MAX_VOXELS))
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.Cast(image, sitk.sitkUInt32))
    size, n = image.GetSize(), image.GetDimension()
    inside = lambda box: all(0 < box[i] and box[i] + box[n + i] < size[i] for i in range(n))
    return {k: np.array(shapes.GetCentroid(k)) for k in shapes.GetLabels()
            if shapes.GetNumberOfPixels(k) >= 200 and inside(shapes.GetBoundingBox(k))}


def _kept(dataset: str, case: Path) -> Path:
    """Where a dataset's starts are written: beside its descriptor for the corpus's test and development cases, beside
    the cases (``case``'s split, .alignment) for one built to train on or for a dataset read from the hub, whose copy is
    the cache's and is never written (corpus.writable)."""
    from . import _FETCHED
    here = folder(dataset)
    return case.parent / ".alignment" if case.parent.name == "train" or here.parent in _FETCHED else here / "alignment"


def _known(dataset: str, case: Path, file: str) -> Path:
    """A file of the starts: the one written beside the cases (_kept), else the descriptor's folder's, as published."""
    written = _kept(dataset, case) / file
    return written if written.exists() or not (published := folder(dataset) / "alignment" / file).exists() else published


def alignment(dataset: str, name: str, folder: Path, how: str) -> sitk.Transform:
    """The case's transform, fixed point -> moving point; computed from the case as built on its own grids (a large
    dataset's images at their level within large.MAX_VOXELS), and written when it is not there yet (_kept)."""
    from . import large
    info = descriptor(dataset)
    path = _known(dataset, folder, f"{name}.tfm")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        stores = [folder / f"{side}{store.SUFFIX}" for side in ("fixed", "moving")]
        images = [large.read(p, large.level(p, large.MAX_VOXELS) if info.get("large") else 0) for p in stores]
        if how == "image-centres":  # the two images' geometric centers together, nothing optimized
            sitk.WriteTransform(sitk.TranslationTransform(images[0].GetDimension(), (_center(images[1]) - _center(images[0])).tolist()), str(path))
        else:
            sitk.WriteTransform(_elastix_alignment(*images, how, info["modalities"]), str(path))
    return sitk.ReadTransform(str(path))  # always the file's own digits, also right after computing it


#: elastix's release binaries (SuperElastix/elastix, Apache-2.0), for the corpus's starting alignment
ELASTIX = ("5.3.1", "3ca363cc4fb69a2c27c7639263f72a3cc383573fea1c04dc57b9ab72e8648876")


def _elastix() -> Path:
    """elastix's release, fetched once into the user's cache and checked by SHA-256: the folder holding bin/ and lib/."""
    version, sha256 = ELASTIX
    home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fidopt" / f"elastix-{version}"
    if not (home / "bin" / "elastix").exists():
        import urllib.request
        import zipfile
        with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
            archive = Path(tmp) / "elastix.zip"
            urllib.request.urlretrieve(f"https://github.com/SuperElastix/elastix/releases/download/{version}/elastix-{version}-ubuntu.zip", archive)
            if digest(archive) != sha256:
                raise SystemExit(f"elastix {version}: the archive is not the one pinned")
            zipfile.ZipFile(archive).extractall(Path(tmp) / "elastix")
            for tool in ("elastix", "transformix"):
                (Path(tmp) / "elastix" / "bin" / tool).chmod(0o755)
            home.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(Path(tmp) / "elastix"), home)
    return home


def body(image: sitk.Image, modality: str, side: int = 256) -> sitk.Image:
    """The body in an image, from its intensities alone: above -500 HU for a CT or a CBCT, above half of Otsu's
    threshold otherwise (an MR's dark tissue is above its background, not always above Otsu's). Shaped on the mask
    shrunk to at most ``side`` voxels an axis, whatever the spacing (a micrometer grid as a CT's): closed by 3 voxels,
    its holes filled in 3D and slice by slice along each axis (a head's scalp is a shell open at the neck), opened by
    one voxel, its largest connected part; then brought back to the image's grid. The scanner's table and a field of
    view cut differently fall outside it. A largest part under 2% of the image falls back to all the filled body, and
    that to the whole image."""
    from scipy.ndimage import binary_fill_holes
    gray = fields.gray(image)
    if modality in ("ct", "cbct"):
        mask = gray > -500
    else:
        otsu = sitk.OtsuThresholdImageFilter()
        otsu.Execute(gray)
        mask = gray > 0.5 * otsu.GetThreshold()
    n = image.GetDimension()
    coarse = sitk.BinShrink(sitk.Cast(mask, sitk.sitkFloat32), [max(1, int(np.ceil(k / side))) for k in image.GetSize()]) > 0
    coarse = sitk.BinaryMorphologicalClosing(sitk.Cast(coarse, sitk.sitkUInt8), [3] * n)
    array = binary_fill_holes(sitk.GetArrayFromImage(coarse) > 0)
    for axis in range(n if n == 3 else 0):  # each slice's holes: a shell open at one end is closed in its slices
        array = np.stack([binary_fill_holes(plane) for plane in np.moveaxis(array, axis, 0)], axis)
    filled = sitk.GetImageFromArray(array.astype(np.uint8))
    filled.CopyInformation(coarse)
    opened = sitk.BinaryMorphologicalOpening(filled, [1] * n)
    largest = sitk.Cast(sitk.RelabelComponent(sitk.ConnectedComponent(opened), sortByObjectSize=True) == 1, sitk.sitkUInt8)
    for candidate in (largest, filled):
        if sitk.GetArrayViewFromImage(candidate).mean() >= 0.02:
            return sitk.Resample(candidate, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.Cast(gray * 0 + 1, sitk.sitkUInt8)


def _extent(mask: sitk.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A body's center of mass, and the low and high corners of its bounding box in the world."""
    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.Execute(mask)
    box = shape.GetBoundingBox(1)
    n = mask.GetDimension()
    corners = np.array([mask.TransformIndexToPhysicalPoint([box[a] + (box[n + a] - 1) * c for a, c in enumerate(corner)])
                        for corner in np.ndindex(*[2] * n)])
    return np.array(shape.GetCentroid(1)), corners.min(0), corners.max(0)


def starts(fixed: sitk.Image, moving: sitk.Image, masks: list[sitk.Image], ends: bool = True) -> list[np.ndarray]:
    """The translations elastix starts from, moving point - fixed point, from the intensities alone: the bodies'
    centers of mass together; the images' centers together; and, unless ``ends`` is false, the peak of their
    cross-correlation (``_correlated``) and, along the axis where the two bodies' extents differ most (fields of view
    of different coverage), their low ends together and their high ends together."""
    (cf, lf, hf), (cm, lm, hm) = (_extent(mask) for mask in masks)
    out = [cm - cf, _center(moving) - _center(fixed)] + ([_correlated([fixed, moving], masks)] if ends else [])
    axis = int(np.argmax(np.abs((hm - lm) - (hf - lf))))
    for end_m, end_f in ((lm, lf), (hm, hf)) if ends else ():
        shifted = cm - cf
        shifted[axis] = end_m[axis] - end_f[axis]
        out.append(shifted)
    return [t for i, t in enumerate(out) if all(np.linalg.norm(t - u) > 1.0 for u in out[:i])]  # one run a distinct start


def _correlated(images: list[sitk.Image], masks: list[sitk.Image], voxels: int = 128) -> np.ndarray:
    """The translation, moving point - fixed point, at the peak of the cross-correlation of the two bodies'
    intensities: each image smoothed onto a grid along the fixed image's axes, about ``voxels`` an axis over the larger
    image, standardized inside its body and zero outside, correlated by FFT. A start found anywhere in the field of view
    (two crops of a bone a few centimeters apart), whatever the headers say."""
    n = images[0].GetDimension()
    axes = np.array(images[0].GetDirection()).reshape(n, n)
    side = max(max(k * s for k, s in zip(i.GetSize(), i.GetSpacing())) for i in images) / voxels
    grids = []
    for image, mask in zip(images, masks):
        corners = np.array([image.TransformContinuousIndexToPhysicalPoint([(k - 1) * c for k, c in zip(image.GetSize(), corner)])
                            for corner in np.ndindex(*[2] * n)]) @ axes  # along the fixed axes
        low = corners.min(0)
        size = [int(k) + 1 for k in np.ceil((corners.max(0) - low) / side)]
        place = lambda i, how, pad: sitk.GetArrayFromImage(sitk.Resample(i, size, sitk.Transform(), how, (axes @ low).tolist(), [side] * n, axes.ravel().tolist(), pad))
        values = place(sitk.SmoothingRecursiveGaussian(image, side / 2), sitk.sitkLinear, 0.0)
        inside = place(mask, sitk.sitkNearestNeighbor, 0) > 0
        values = np.where(inside, (values - values[inside].mean()) / max(values[inside].std(), 1e-6), 0.0) if inside.any() else values * 0
        grids.append((values, low))
    (a, low_f), (b, low_m) = grids
    shape = [p + q for p, q in zip(a.shape, b.shape)]
    peak = np.array(np.unravel_index(np.argmax(np.fft.irfftn(np.fft.rfftn(b, shape, range(n)) * np.conj(np.fft.rfftn(a, shape, range(n))), shape, range(n))), shape))
    peak = np.where(peak > np.array(shape) // 2, peak - np.array(shape), peak)[::-1]  # array axes are z, y, x
    return axes @ (low_m - low_f + peak * side)


#: the 24 rotations that take the axes onto the axes, a cube's: the orientations a specimen scanned in a holder may lie in
ROTATIONS = [r for r in (np.array(p) * s for p in itertools.permutations(np.eye(3)) for s in itertools.product((1, -1), repeat=3))
             if np.linalg.det(r) > 0]


def _elastix_alignment(fixed: sitk.Image, moving: sitk.Image, how: str, modalities: list[str], given: np.ndarray | None = None) -> sitk.Transform:
    """The starting alignment from the intensities alone: elastix, Mattes mutual information inside each image's body
    (``body``), a translation ("elastix-translation") or a rigid transform ("elastix-rigid") over four resolutions,
    run from each of the ``starts``; the run kept has the highest product of its bodies' overlap and the excess over 1
    of the normalized mutual information over their common part (``agreement``); fixed point -> moving point. For each
    start the moving image is shifted by its header, and the shift is added back to elastix's translation. A sample
    the moving body does not hold is left out, down to 5% of the samples (two fields of view of different coverage).
    When elastix loses the moving body from every start, the starts themselves are compared the same way.
    "elastix-rigid-oriented" starts instead from each of the 24 axis-aligned rotations of the moving image about its
    body's center, the bodies' centers together (two specimens in holders, turned by 90 or 180 degrees, which mutual
    information alone turns 15 to 20 degrees at most), and keeps the run whose densest parts overlap most (``_dense``):
    when a block of resin fills both fields of view, the bodies' overlap tells no orientation from another.
    ``given`` (moving point - fixed point) is then the only start (check: the truth's translation).
    A color image is registered as the mean of its components."""
    home, rigid, oriented = _elastix(), how.startswith("elastix-rigid"), how.endswith("-oriented")
    images = [sitk.Cast(fields.gray(image), sitk.sitkFloat32) for image in (fixed, moving)]
    masks = [body(image, modality) for image, modality in zip(images, modalities)]
    n = images[0].GetDimension()
    # an image of over 512 voxels an axis (a whole slide, a long CT) is averaged down to at most that, so that
    # elastix's coarsest resolution still sees its shape rather than its cells
    shrink = [max(1, int(np.ceil(max(i.GetSize()) / 512))) for i in images]
    images = [sitk.BinShrink(i, [k] * i.GetDimension()) if k > 1 else i for i, k in zip(images, shrink)]
    masks = [sitk.Cast(sitk.BinShrink(sitk.Cast(m, sitk.sitkFloat32), [k] * m.GetDimension()) > 0.5, sitk.sitkUInt8) if k > 1 else m
             for m, k in zip(masks, shrink)]
    settings = {"FixedImageDimension": n, "MovingImageDimension": n, "FixedInternalImagePixelType": '"float"',
                "MovingInternalImagePixelType": '"float"', "Registration": '"MultiResolutionRegistration"',
                "Transform": '"EulerTransform"' if rigid else '"TranslationTransform"', "AutomaticScalesEstimation": '"true"',
                "AutomaticTransformInitialization": '"false"', "ErodeMask": '"false"', "RequiredRatioOfValidSamples": 0.05,
                "Metric": '"AdvancedMattesMutualInformation"', "NumberOfHistogramBins": 32,
                "Optimizer": '"AdaptiveStochasticGradientDescent"', "MaximumNumberOfIterations": 500,
                "NumberOfResolutions": 4, "FixedImagePyramid": '"FixedSmoothingImagePyramid"',
                "MovingImagePyramid": '"MovingSmoothingImagePyramid"', "ImageSampler": '"RandomSparseMask"',
                "NumberOfSpatialSamples": 4096, "NewSamplesEveryIteration": '"true"', "RandomSeed": 2026,
                "Interpolator": '"LinearInterpolator"', "Resampler": '"DefaultResampler"',
                "ResampleInterpolator": '"FinalLinearInterpolator"', "HowToCombineTransforms": '"Compose"',
                "WriteResultImage": '"false"'}
    if rigid:  # the rotation turns about the fixed body's center
        settings["CenterOfRotationPoint"] = " ".join(map(str, _extent(masks[0])[0]))
    if oriented and n != 3:
        raise SystemExit("elastix-rigid-oriented turns 3D images only")
    (center_f, _, _), (center_m, _, _) = _extent(masks[0]), _extent(masks[1])
    turns = [sitk.Euler3DTransform(center_m.tolist()) for _ in ROTATIONS] if oriented else []
    for turn, r in zip(turns, ROTATIONS):
        turn.SetMatrix(r.ravel().tolist())  # x -> c + R (x - c), about the moving body's center
    plans = ([(turn, center_m - center_f) for turn in turns] if oriented else [(None, given)] if given is not None
             else [(None, start) for start in starts(images[0], images[1], masks, not how.endswith("-centred"))])
    runs = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        sitk.WriteImage(images[0], f"{tmp}/fixed.nii.gz"), sitk.WriteImage(masks[0], f"{tmp}/fixed_body.nii.gz")
        Path(f"{tmp}/parameters.txt").write_text("".join(f"({key} {value})\n" for key, value in settings.items()))
        for k, (turn, start) in enumerate(plans):
            out = Path(tmp) / f"start{k}"
            out.mkdir()
            for image, name in ((images[1], "moving"), (masks[1], "moving_body")):
                shifted = sitk.Image(image)
                if turn is not None:  # the turned image at x shows the moving one at turn(x)
                    origin, direction = placed(image.GetOrigin(), image.GetDirection(), turn, _rotation(turn, n))
                    shifted.SetOrigin(origin), shifted.SetDirection(direction)
                shifted.SetOrigin((np.array(shifted.GetOrigin()) - start).tolist())
                sitk.WriteImage(shifted, str(out / f"{name}.nii.gz"))
            done = subprocess.run([str(home / "bin" / "elastix"), "-f", f"{tmp}/fixed.nii.gz", "-fMask", f"{tmp}/fixed_body.nii.gz",
                                   "-m", str(out / "moving.nii.gz"), "-mMask", str(out / "moving_body.nii.gz"), "-p", f"{tmp}/parameters.txt",
                                   "-out", str(out), "-threads", os.environ.get("OMP_NUM_THREADS", "8")],
                                  stdout=subprocess.DEVNULL, env={**os.environ, "LD_LIBRARY_PATH": str(home / "lib")})
            if done.returncode:  # a start from which elastix finds too little of the moving body
                continue
            result = {line[1:-1].split()[0]: line[1:-1].split()[1:] for line in (out / "TransformParameters.0.txt").read_text().splitlines()
                      if line.startswith("(")}
            found = _found(result, start, rigid, n)
            if turn is not None:  # x -> turn(found(x)), one rigid transform
                found = _as_rigid(sitk.CompositeTransform([turn, found]), n)
            runs.append((*agreement(images, masks, found), _dense(images, masks, found) if oriented else 0.0, found))
    if not runs:  # elastix lost the moving body from every start (two small boxes of data in large grids): the starts themselves
        runs = [(*agreement(images, masks, found), _dense(images, masks, found) if oriented else 0.0, found) for found in (
            _as_rigid(sitk.CompositeTransform([turn, sitk.TranslationTransform(n, start.tolist())]), n) if turn is not None
            else sitk.TranslationTransform(n, start.tolist()) for turn, start in plans)]
    if oriented:  # the orientation whose densest parts overlap most, the mutual information telling ties apart
        return max(runs, key=lambda r: (round(r[2], 3), r[1]))[3]
    # the run whose bodies overlap most while their intensities agree: mutual information over a smaller common part
    # rises by chance, so its excess over 1 is weighed by the overlap
    return max(runs, key=lambda r: r[0] * (r[1] - 1))[3]


def _center(image: sitk.Image) -> np.ndarray:
    """The image's geometric center, in world coordinates."""
    return np.array(image.TransformContinuousIndexToPhysicalPoint([(k - 1) / 2 for k in image.GetSize()]))


def _axes(transform: sitk.Transform, n: int) -> tuple[np.ndarray, np.ndarray]:
    """What a transform does to the axes: where it takes the origin, and the matrix whose columns are where it takes
    each axis, less that."""
    origin = np.array(transform.TransformPoint([0.0] * n))
    return origin, np.column_stack([np.array(transform.TransformPoint(e.tolist())) - origin for e in np.eye(n)])


def _as_rigid(transform: sitk.Transform, n: int) -> sitk.Transform:
    """A transform that is a rotation and a translation, as one Euler transform: read off what it does to the axes."""
    origin, matrix = _axes(transform, n)
    rigid = sitk.Euler3DTransform() if n == 3 else sitk.Euler2DTransform()
    rigid.SetMatrix(matrix.ravel().tolist())
    rigid.SetTranslation(origin.tolist())
    return rigid


def _on_grid(fixed: sitk.Image, side: float):
    """How to read an image onto a grid of ``side`` over the fixed image (its origin and direction), through a transform."""
    grid = sitk.Image([max(1, int(k * s / side)) for k, s in zip(fixed.GetSize(), fixed.GetSpacing())], sitk.sitkFloat32)
    grid.SetSpacing([side] * fixed.GetDimension()), grid.SetOrigin(fixed.GetOrigin()), grid.SetDirection(fixed.GetDirection())
    return lambda image, t, how: sitk.GetArrayFromImage(sitk.Resample(image, grid, t, how, 0.0))


def _dense(images: list[sitk.Image], masks: list[sitk.Image], transform: sitk.Transform, points: int = 96) -> float:
    """How well the two bodies' densest parts (their brightest tenth: bone in a CT) overlap under a transform, as a
    Dice on a grid of about ``points`` along the fixed image's longest side; each body's threshold from its own image."""
    fixed, moving = images
    read = _on_grid(fixed, max(k * s for k, s in zip(fixed.GetSize(), fixed.GetSpacing())) / points)
    identity = sitk.Transform(fixed.GetDimension(), sitk.sitkIdentity)
    dense = []
    for image, mask, t in ((fixed, masks[0], identity), (moving, masks[1], transform)):
        values, inside = sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(mask) > 0
        if not inside.any():
            return 0.0
        dense.append((read(image, t, sitk.sitkLinear) > np.percentile(values[inside], 90)) & (read(mask, t, sitk.sitkNearestNeighbor) > 0))
    a, b = dense
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def _found(result: dict, start: np.ndarray, rigid: bool, n: int) -> sitk.Transform:
    """elastix's transform, fixed point -> moving point, with the start's shift of the moving header added back:
    T(x) = R(x - c) + c + t' + start."""
    values = [float(v) for v in result["TransformParameters"]]
    if not rigid:
        return sitk.TranslationTransform(n, (np.array(values) + start).tolist())
    center = [float(v) for v in result["CenterOfRotationPoint"]]
    angles, shift = (values[:1], values[1:]) if n == 2 else (values[:3], values[3:])
    translation = (np.array(shift) + start).tolist()
    return sitk.Euler2DTransform(center, angles[0], translation) if n == 2 else sitk.Euler3DTransform(center, *angles, translation)


def agreement(images: list[sitk.Image], masks: list[sitk.Image], transform: sitk.Transform, side: float = 4.0,
              bins: int = 32) -> tuple[float, float]:
    """How well a transform lines the moving image up with the fixed one, measured the same way for every start, on a
    grid of ``side`` mm over the fixed image (coarser when that would exceed 512 points an axis, an image in micrometers): the overlap of the two bodies (the part of the smaller one inside the
    other), and the normalized mutual information (H(F) + H(M)) / H(F, M) over the voxels inside both. Over the
    bodies' common part only, a background matched to a background (a skull-stripped brain's zeros) earns nothing."""
    fixed, moving = images
    read = _on_grid(fixed, max(side, max(k * s for k, s in zip(fixed.GetSize(), fixed.GetSpacing())) / 512))  # at most 512 an axis
    identity = sitk.Transform(fixed.GetDimension(), sitk.sitkIdentity)
    inside_f, inside_m = read(masks[0], identity, sitk.sitkNearestNeighbor) > 0, read(masks[1], transform, sitk.sitkNearestNeighbor) > 0
    both = inside_f & inside_m
    overlap = both.sum() / max(min(inside_f.sum(), inside_m.sum()), 1)
    if both.sum() < 2:
        return float(overlap), 0.0
    f, m = read(fixed, identity, sitk.sitkLinear)[both], read(moving, transform, sitk.sitkLinear)[both]
    joint = np.histogram2d(f, m, bins)[0] / both.sum()
    entropy = lambda p: -np.sum(p[p > 0] * np.log(p[p > 0]))
    return float(overlap), float((entropy(joint.sum(1)) + entropy(joint.sum(0))) / max(entropy(joint), 1e-12))


def _rotation(transform: sitk.Transform, n: int) -> np.ndarray:
    """The rotation of a rigid transform (fixed point -> moving point), read off what it does to the axes; a
    transform that is not a rotation and a translation is refused: a header holds no more."""
    rotation = _axes(transform, n)[1]
    if not np.allclose(rotation.T @ rotation, np.eye(n), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise SystemExit("the starting alignment must be a translation or a rigid transform: a header holds no more")
    return rotation


def placed(origin, direction, transform: sitk.Transform, rotation: np.ndarray) -> tuple[list, list]:
    """An image's origin and direction once its voxels sit where a rigid ``transform`` T (fixed point -> moving point)
    says: the voxel the old header put at p now sits at T^-1(p), every voxel and value left as it is."""
    n = len(origin)
    return list(transform.GetInverse().TransformPoint(list(origin))), (rotation.T @ np.array(direction).reshape(n, n)).ravel().tolist()


def _moving_maps(folder: Path) -> list[Path]:
    """The moving side's mask, label maps and ignore region, which follow every transform of the moving image."""
    suffix = store.SUFFIX
    return [p for p in (folder / f"moving_mask{suffix}", folder / "truth" / f"moving_labels{suffix}",
                        folder / "truth" / f"moving_ignore{suffix}") if p.exists()] + sorted((folder / "truth").glob(f"moving_labels_*{suffix}"))


def place(folder: Path, transform: sitk.Transform) -> None:
    """The moving side of a case moved by a rigid transform T (fixed point -> moving point) in the headers alone: the
    moving image, its mask, label maps and ignore region keep their voxels and their own grid, their origin and
    direction moved so that what sat at y sits at T^-1(y); a landmark y of the old one sits at T^-1(y). Nothing is
    resampled: a store has only its stated geometry rewritten (large.place)."""
    from . import large
    # ponytail: headers then landmarks, not one atomic step; an interruption between them leaves the case half placed:
    # rebuild the case if a placement ever stops midway
    for path in [folder / f"moving{store.SUFFIX}", *_moving_maps(folder)]:
        geometry = large.grid(path)
        large.place(path, *placed(geometry.origin, geometry.GetDirection(), transform, _rotation(transform, len(geometry.size))))
    points = folder / "truth" / "moving_landmarks.csv"
    if points.exists():
        inverse = transform.GetInverse()
        np.savetxt(points, [inverse.TransformPoint(p) for p in np.loadtxt(points, delimiter=",", ndmin=2).tolist()], fmt="%.17g", delimiter=",")


#: A start gives way to the truth's when it leaves the truth's points farther apart than the truth's by more than this
#: (in the dataset's unit) and by more than this factor
FAR = (10.0, 1.5)


def _points(folder: Path) -> tuple[str, np.ndarray, np.ndarray] | None:
    """Points the truth puts together, fixed and moving, in the case as it stands: its landmarks when it has ten or
    more, else the centroids of the labels both images hold whole (_centroids) when there are three or more; None
    otherwise: one or two points cannot tell a failed start from the deformation itself."""
    truth = folder / "truth"
    if all((truth / f"{side}_landmarks.csv").exists() and (truth / f"{side}_landmarks.csv").stat().st_size for side in ("fixed", "moving")):
        x, y = (np.loadtxt(truth / f"{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
        known = np.isfinite(x).all(1) & np.isfinite(y).all(1) if x.shape == y.shape else np.zeros(0, bool)
        if known.sum() >= 10:
            return "landmarks", x[known], y[known]
    labels = [next(truth.glob(f"{side}_labels.*"), None) for side in ("fixed", "moving")]
    if all(labels):
        x, y = (_centroids(path) for path in labels)
        if len(both := sorted(x.keys() & y.keys())) >= 3:
            return "labels", np.array([x[k] for k in both]), np.array([y[k] for k in both])
    return None


def _apart(x: np.ndarray, y: np.ndarray, transform: sitk.Transform | None = None) -> float:
    """How far apart, on average, a transform (fixed point -> moving point; none: the case as it stands) leaves the
    points x and y."""
    moved = x if transform is None else np.array([transform.TransformPoint(p) for p in x.tolist()])
    return float(np.linalg.norm(moved - y, axis=1).mean())


def _rigid(folder: Path, modalities: list[str], given: np.ndarray) -> sitk.Transform:
    """elastix's rigid transform (_elastix_alignment) on the case as it stands, from the translation ``given`` alone,
    as an affine transform (its matrix then its translation); a store is read at its finest level within
    large.MAX_VOXELS."""
    from . import large
    paths = [folder / f"{side}{store.SUFFIX}" for side in ("fixed", "moving")]
    images = [large.read(path, large.level(path, large.MAX_VOXELS)) for path in paths]
    found = _as_rigid(_elastix_alignment(*images, "elastix-rigid", modalities, given), len(given))
    rigid = sitk.AffineTransform(len(given))
    rigid.SetMatrix(found.GetMatrix()), rigid.SetTranslation(found.GetTranslation())
    return rigid


def checked(folder: Path, modalities: list[str]) -> dict:
    """The case's start, as it stands, held against the one its truth gives: how far apart it leaves the truth's points
    on average ("start"), and how far once their least-squares translation brings them together ("truth"). Far from it
    (FAR), the start is redone: elastix's rigid transform from that translation alone (_rigid), the rotation from the
    intensities, since a rotation fitted to the points takes in their deformation (breathing) or the differences
    between two bodies; that translation where elastix drifts far from it again. The record holds the one kept as the
    "correction" (fixed point -> moving point, after the start), and how far it leaves the points ("corrected")."""
    found = _points(folder)
    if found is None:
        return {"points": None}
    points, x, y = found
    shift = sitk.TranslationTransform(x.shape[1], (y - x).mean(0).tolist())
    start, best = _apart(x, y), _apart(x, y, shift)
    record = {"points": points, "count": len(x), "start": round(start, 3), "truth": round(best, 3)}
    far = max(best + FAR[0], FAR[1] * best)
    if start > far:
        rigid = _rigid(folder, modalities, (y - x).mean(0))
        kept = rigid if _apart(x, y, rigid) <= far else shift
        record |= {"correction": list(kept.GetParameters()), "corrected": round(_apart(x, y, kept), 3),
                   "by": "elastix-rigid" if kept is rigid else "translation"}
    return record


def check(dataset: str, name: str, folder: Path) -> dict:
    """The case's start, as just built, held against its truth (checked) once, the record kept beside the starts in
    alignment/checked.json, and its correction placed as the start was (place)."""
    known = _known(dataset, folder, "checked.json")
    records = json.loads(known.read_text()) if known.exists() else {}
    if name not in records:
        records[name] = checked(folder, descriptor(dataset)["modalities"])
        path = _kept(dataset, folder) / "checked.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
    record = records[name]
    if not (correction := record.get("correction")):
        return record
    n = {2: 2, 3: 3, 6: 2, 12: 3}[len(correction)]  # a translation, or a rigid transform's matrix then translation
    transform = sitk.TranslationTransform(n) if len(correction) == n else sitk.AffineTransform(n)
    transform.SetParameters(correction)
    place(folder, transform)
    return record


SECRET = "FIDOPT_WARP_SECRET"  # the maintainers' secret a test case's known warp is drawn with


def _seed(*parts) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little"))


def _preimage(transform: sitk.Transform, y: np.ndarray) -> list[float]:
    """The point p with T(p) = y, by Newton's method on the transform itself, from p = y - D(y)."""
    at = lambda q: np.array(transform.TransformPoint(q.tolist()))
    p = 2 * y - at(y)
    for _ in range(50):
        residual = at(p) - y
        if np.linalg.norm(residual) < 1e-6:
            break
        jacobian = np.column_stack([(at(p + 1e-3 * e) - at(p - 1e-3 * e)) / 2e-3 for e in np.eye(len(p))])
        p = p - np.linalg.solve(jacobian, residual)
    assert np.linalg.norm(at(p) - y) < 1e-3, "the warp is not invertible here"
    return p.tolist()


def warp_transform(dataset: str, name: str, fixed, spec: dict, secret: str | None = None) -> sitk.BSplineTransform:
    """The case's known transform, drawn from its seed on the fixed image's geometry (``fixed``: an image, or a large
    store's Grid, never read) each time it is needed, never stored (the draw gives the same one): a cubic B-spline whose
    coefficients stay under min(amplitude, 0.4 knot spacing), so that it is one to one and moves no point further than
    that. A test case's is drawn with the maintainers' ``secret`` too."""
    # the transform's domain runs one knot spacing past the image, so that it is smooth over all of it
    spacing, direction = np.array(fixed.GetSpacing()), np.array(fixed.GetDirection()).reshape(len(fixed.GetSize()), -1)
    margin = [int(np.ceil(spec["spacing_mm"] / s)) for s in spacing]
    domain = sitk.Image([n + 2 * m for n, m in zip(fixed.GetSize(), margin)], sitk.sitkUInt8)
    domain.SetSpacing(fixed.GetSpacing()), domain.SetDirection(fixed.GetDirection())
    domain.SetOrigin((np.array(fixed.GetOrigin()) - direction @ (spacing * margin)).tolist())
    mesh = [max(1, round(n * s / spec["spacing_mm"])) for n, s in zip(domain.GetSize(), domain.GetSpacing())]
    transform = sitk.BSplineTransformInitializer(domain, mesh, 3)
    transform.SetParameters(_seed(*([secret] if secret else []), spec.get("seed", 2026), dataset, name, "warp").uniform(
        -reach(spec), reach(spec), transform.GetNumberOfParameters()).tolist())
    return transform


def reach(spec: dict) -> float:
    """The largest displacement of a known warp: its coefficients' bound (cubic B-spline weights are non-negative and
    sum to one)."""
    return min(spec["amplitude_mm"], 0.4 * spec["spacing_mm"])


def warp_points(dataset: str, name: str, folder: Path, transform: sitk.Transform, spec: dict, fixed: sitk.Image, grid=None) -> None:
    """The landmarks after a known warp T: the moving ones at T^-1(y); then ``points`` fixed points drawn in the
    foreground of ``fixed`` (the fixed image, or a coarser level of it) with their pairs T^-1(x), each pair inside the
    moving image, which lies on the fixed grid (``grid``, the full-resolution one; ``fixed``'s by default): a point
    whose pair the warp puts outside it is drawn again, after the others."""
    pairs = [[], []]
    for side, rows in zip(("fixed", "moving"), pairs):
        points = folder / "truth" / f"{side}_landmarks.csv"
        if points.exists():
            rows.extend(np.loadtxt(points, delimiter=",", ndmin=2).tolist())
    pairs[1] = [_preimage(transform, np.array(y)) for y in pairs[1]]
    if spec.get("points"):
        body = sitk.GetArrayFromImage(sitk.OtsuThreshold(fields.gray(fixed), 0, 1)) > 0  # numpy order: z, y, x
        voxels = np.argwhere(body)[:, ::-1]
        rng = _seed(spec.get("seed", 2026), dataset, name, "points")
        grid = grid or fixed
        inverse = np.linalg.inv(np.array(grid.GetDirection()).reshape(len(voxels[0]), -1) * grid.GetSpacing())
        inside = lambda p: np.all(np.abs(inverse @ (np.array(p) - grid.GetOrigin()) - (np.array(grid.GetSize()) - 1) / 2)
                                  <= np.array(grid.GetSize()) / 2)
        def pair(index) -> bool:  # the point at a voxel, jittered, and its pair, kept when the pair is inside
            x = np.array(fixed.TransformContinuousIndexToPhysicalPoint((index + rng.uniform(-0.5, 0.5, len(index))).tolist()))
            p = _preimage(transform, x)
            if inside(p):
                pairs[0].append(x.tolist()), pairs[1].append(p)
                return True
            return False
        # the first draw as it always was, then a new point for each pair that fell outside
        missing = sum(not pair(index) for index in voxels[rng.choice(len(voxels), spec["points"], replace=False)])
        while missing:
            missing -= pair(voxels[rng.integers(len(voxels))])
    for side, rows in zip(("fixed", "moving"), pairs):
        if rows:
            np.savetxt(folder / "truth" / f"{side}_landmarks.csv", rows, fmt="%.17g", delimiter=",")


def warp(dataset: str, name: str, folder: Path, spec: dict, secret: str | None = None) -> None:
    """Deform the moving side of a built case by its known transform T: the new moving image at x is the old one at
    T(x), so the point the old one showed at y sits at T^-1(y). ``points`` fixed points drawn in the fixed image's
    foreground, where the old moving image showed the same anatomy, get their pairs the same way."""
    fixed = store.read(folder / f"fixed{store.SUFFIX}")
    transform = warp_transform(dataset, name, fixed, spec, secret)
    moving = store.read(folder / f"moving{store.SUFFIX}")
    outside = float(sitk.GetArrayViewFromImage(moving).min())  # air, for a CT
    store.write(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, outside, moving.GetPixelID()), folder / f"moving{store.SUFFIX}")
    for path in _moving_maps(folder):
        labels = store.read(path)
        store.write(sitk.Resample(labels, fixed, transform, sitk.sitkNearestNeighbor, 0, labels.GetPixelID()), path)
    warp_points(dataset, name, folder, transform, spec, fixed)


def digest(path: Path) -> str:
    """sha256 of a file, or of an OME-Zarr store (large.py): one entry for its many files, over the relative path and
    sha256 of each, in order."""
    out = hashlib.sha256()
    if path.is_dir():
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            out.update(f"{file.relative_to(path).as_posix()} {digest(file)}\n".encode())
        return out.hexdigest()
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(dataset: str, names: list[str], split: str):
    """<case>/<file> of the corpus files of these cases of the split, an OME-Zarr store counted as one file."""
    for name in names:
        folder = root() / dataset / split / name
        for path in sorted(folder.rglob("*")):
            if (path.is_file() or path.name.endswith(".ome.zarr")) and ".ome.zarr" not in str(path.parent.relative_to(folder)):
                yield str(path.relative_to(root() / dataset / split))


def checksums(dataset: str, names: list[str], split: str = "test") -> dict[str, str]:
    """{<case>/<file>: sha256} of the corpus files of these cases of the split, an OME-Zarr store counted as one file."""
    return {key: digest(root() / dataset / split / key) for key in _files(dataset, names, split)}


# A network's labels differ by a few voxels from one machine to another: a label's count may differ from the recorded one
# by RELATIVE of it or FLOOR voxels, whichever is larger, and a landmark's coordinate by LANDMARK_MM.
RELATIVE, FLOOR, LANDMARK_MM = 0.02, 50, 0.5


def automatic(info: dict, key: str) -> bool:
    """Whether a development case file (<case>/<file>) holds truth its descriptor grades "automatic" (``truth.quality``,
    or ``development_source.quality`` where the development cases' truth is graded apart), or is made from it: a label
    map of that set, the landmarks, a mask graded so."""
    quality = {**info.get("truth", {}).get("quality", {}), **info.get("development_source", {}).get("quality", {})}
    graded = {k for k, v in quality.items() if v == "automatic"}
    name = Path(key).name.split(".")[0]
    what = name.removeprefix("fixed_").removeprefix("moving_")
    if what == "mask":
        return "mask" in graded
    if what == "landmarks":
        return "landmarks" in graded
    return what.startswith("labels") and (what.partition("_")[2] or "labels") in graded


def fingerprint(path: Path) -> dict:
    """What verify compares of an automatic file whose bytes differ: a label map's voxel count of each label, or a
    landmark file's rows."""
    if path.suffix == ".csv":
        return {"rows": np.loadtxt(path, delimiter=",", ndmin=2).tolist()}
    # ponytail: level 0 read whole, as store.read reads it; count shard by shard if a large dataset's labels need it
    ids, counts = np.unique(sitk.GetArrayFromImage(store.read(path)), return_counts=True)
    return {"labels": {str(i): int(n) for i, n in zip(ids, counts)}}


def within(recorded: dict, found: dict) -> bool:
    """Whether a file's fingerprint is the recorded one within the tolerance above."""
    if "rows" in recorded:
        a, b = np.array(recorded["rows"]), np.array(found["rows"])
        return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=LANDMARK_MM)
    a, b = recorded["labels"], found["labels"]
    return all(abs(a.get(k, 0) - b.get(k, 0)) <= max(RELATIVE * max(a.get(k, 0), b.get(k, 0)), FLOOR) for k in a.keys() | b.keys())


def _kept_records(path: Path, listed: list[str], names: list[str]) -> dict:
    """What a file of records says of the listed cases but these: a case is recorded when it is built, never read again from
    a corpus where it may have been damaged since."""
    return {k: v for k, v in (json.loads(path.read_text()) if path.exists() else {}).items() if (case := k.split("/")[0]) in listed and case not in names}


def record_fingerprints(dataset: str, names: list[str] | None = None) -> None:
    """The fingerprints of the development cases' automatic files as they are in the corpus, all or those of ``names``, written
    into the descriptor's folder beside their checksums: fingerprints_development.json, none for a dataset without automatic truth."""
    info, path = descriptor(dataset), writable(dataset) / "fingerprints_development.json"
    names = info["development"] if names is None else names
    found = _kept_records(path, info["development"], names) | {
        key: fingerprint(root() / dataset / "development" / key) for key in _files(dataset, names, "development") if automatic(info, key)}
    if found:
        path.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    else:
        path.unlink(missing_ok=True)


def doubts(folder: Path, info: dict) -> list[str]:
    """What a person must look at in a case just built: no ground truth at all, landmarks outside their image (left in
    voxels, or on RAS axes), a label map or a target off its image's grid, a map empty or holding what the descriptor does
    not name, a target with a value that is no number (a large store's voxels are not read). Landmarks that are not pairs
    are refused."""
    truth, points = folder / "truth", []
    # a known warp writes its points after this
    found = [] if any(truth.iterdir()) or info.get("warp", {}).get("points") else [
        "it holds no ground truth: the layout names none, or by a key that is not one of docs/add-dataset.md"]
    names = info.get("truth", {}).get("labels")
    for side in ("image", "fixed", "moving"):
        if not (image := folder / f"{side}{store.SUFFIX}").exists():
            continue
        grid, labels = store.geometry(image), truth / f"{'' if side == 'image' else side + '_'}labels{store.SUFFIX}"
        if len(grid.GetSize()) != info.get("dimension", 3):
            found.append(f"the {side} image is {len(grid.GetSize())}D, and the descriptor says {info.get('dimension', 3)}D")
        if (count := store.channels(image)) != len(info.get("channels", [0])) and ("channels" in info or len(grid.GetSize()) == 3):
            found.append(f"the {side} image holds {count} values a voxel, and the descriptor names {len(info['channels']) if 'channels' in info else 'no'} channels")
        if labels.exists() and not info.get("large"):
            given = store.read(labels)
            values = np.unique(sitk.GetArrayViewFromImage(given))
            if why := fields.off_grid(given, grid, labels.name) or label_map_flaw(values):
                found.append(why if labels.name in why else f"{labels.name}: {why}")
            elif not values.any():
                found.append(f"{labels.name} is empty")
            elif isinstance(names, dict) and (more := sorted({int(v) for v in values} - {0, *map(int, names)})):
                found.append(f"{labels.name} holds {', '.join(map(str, more[:5]))}{' …' if len(more) > 5 else ''}, which truth.labels does not name: never scored")
        if (target := truth / f"target{store.SUFFIX}").exists():
            given = store.read(target)
            if why := fields.off_grid(given, grid, target.name):
                found.append(why)
        if (rows := truth / f"{side}_landmarks.csv").exists() and not rows.stat().st_size:
            raise RuntimeError(f"no {side} landmark was read in its file")
        if rows.exists():
            points.append(np.loadtxt(rows, delimiter=",", ndmin=2))
            size, spacing, origin, direction = (np.array(getattr(grid, "Get" + name)(), float) for name in ("Size", "Spacing", "Origin", "Direction"))
            index = np.linalg.solve(direction.reshape(len(size), -1), (points[-1] - origin).T).T / spacing
            if out := int(((index < -0.5) | (index > size - 0.5)).any(1).sum()):
                found.append(f"{out} of its {len(index)} {side} landmarks are outside the {side} image: their unit, or their axes (LPS is expected)")
    if len(points) == 1:
        raise RuntimeError("the landmarks of one image alone: each is one end of a pair")
    if len(points) == 2 and len(points[0]) != len(points[1]):
        raise RuntimeError(f"{len(points[0])} fixed landmarks and {len(points[1])} moving: each row is a pair")
    return found


def record_checksums(dataset: str, dev: bool = False, names: list[str] | None = None) -> None:
    """The checksums of the dataset's cases as they are in the corpus, all or those of ``names``, written beside its
    descriptor: checksums.json, or checksums_development.json and the fingerprints for ``dev``."""
    key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
    path, listed = writable(dataset) / file, descriptor(dataset)[key]
    names = listed if names is None else names
    path.write_text(json.dumps(_kept_records(path, listed, names) | checksums(dataset, names, key if dev else "test"), indent=1, sort_keys=True) + "\n")
    if dev:
        record_fingerprints(dataset, names)


def build(dataset: str, source: Path, names: list[str] | None, record: bool, layout: dict | None = None,
          split: str = "test") -> None:
    """The cases (the test cases by default) from ``source``, one folder each, into $FIDOPT_DATA/<dataset>/<split>/,
    named as the descriptor's layout says, or ``layout`` (the development pairs of a Learn2Reg task come from its
    training set, laid out otherwise), each image as its OME-Zarr store. With
    ``record``, their checksums go beside the descriptor: checksums.json, or checksums_development.json."""
    info = descriptor(dataset)
    build_one, warp_one = build_case, warp
    if info.get("large"):  # images too large for memory: OME-Zarr, written block by block
        from . import large
        build_one, warp_one = large.build_case, large.warp
    if "from" in info:
        print(f"{dataset} takes its cases from {info['from']['dataset']}: nothing to build")
        return
    if split not in SPLITS or (record and split == "train"):
        raise SystemExit(f"a case is built into one of {', '.join(SPLITS)}, and only the test and development cases have checksums")
    if why := [flaw for flaw in flaws("dataset", info) if re.match(r"(the file: ')?(development_source|source|alignment)\b", flaw)]:  # what a build reads, wrong or missing
        raise SystemExit(f"{dataset}'s descriptor (docs/files.md): {'; '.join(why)}")
    if record:  # the checksums go beside a local copy's descriptor: refused before the build, not after it
        writable(dataset)
    secret = os.environ.get(SECRET) if split == "test" else None
    if info.get("warp") and split == "test" and not secret:  # refused before any case is touched
        raise SystemExit(f"{dataset}'s test cases are warped by a draw only the maintainers can make again ({SECRET}): "
                         f"they come built from Hugging Face (fidopt verify {dataset} checks them)")
    names = info["cases"] if names is None else names  # an empty list builds nothing: a dataset may have no development case
    if missing := [n for n in names if not (source / n).is_dir()]:  # refused before any case is touched, as above
        raise SystemExit(f"{source} holds no folder for {', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}: "
                         f"--from names the folder prepare.py writes, a case's files in a folder of its name")
    for name in names:
        # a case is built afresh beside its folder, which it replaces once whole: a folder there is a case built to its
        # end, and a stopped build leaves the former case as it was
        here = root() / dataset / split / f".{name}.building"
        shutil.rmtree(here, ignore_errors=True)
        try:
            told = build_one(layout or info["source"]["layout"], source / name, here)
            told += doubts(here, info)
            if info.get("alignment", "provider") != "provider":  # a pair alone is aligned here
                if record and (kept := _known(dataset, here, f"{name}.tfm")).exists():
                    told.append(f"its start is the one kept in {kept}: delete the folder if an image changed")
                place(here, alignment(dataset, name, here, info["alignment"]))
            if info.get("warp"):
                warp_one(dataset, name, here, info["warp"], secret)
            if info.get("alignment", "provider") != "provider":  # on the case as kept, as on one built before the check
                start = check(dataset, name, here)
                if "corrected" in start:
                    told.append(f"its start left the truth's points {start['start']} apart, for {start['truth']} at best, and was redone from the "
                                "truth: is one image turned, or another patient's?")
        except (OSError, RuntimeError, ValueError) as error:  # a file the source lacks or cannot be read: nothing half built is left
            shutil.rmtree(here, ignore_errors=True)
            raise SystemExit(f"{dataset}/{name} not built, the case left as it was: {type(error).__name__}: {error}") from None
        shutil.rmtree(root() / dataset / split / name, ignore_errors=True)
        here.rename(root() / dataset / split / name)
        clear_ome_zarr_cache()  # what was read of the former case
        print("\n  look: ".join([f"{dataset}/{name}", *told]), flush=True)
    if record:
        record_checksums(dataset, split == "development", names)


def verify(dataset: str, dev: bool = False) -> bool:
    """The corpus files of the dataset's test cases, or of its development cases, against the recorded checksums;
    a development file of automatic truth whose bytes differ, against its fingerprint."""
    if "from" in descriptor(dataset):
        return verify(descriptor(dataset)["from"]["dataset"], dev)
    key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
    if dev and not descriptor(dataset).get("development"):
        print(f"{dataset}: no development case")
        return True
    if not (folder(dataset) / file).exists():
        raise SystemExit(f"{dataset}: no {file} to verify against: fidopt build {dataset} --from OUT --record{' --dev' if dev else ''} writes it")
    expected = json.loads((folder(dataset) / file).read_text())
    recorded = folder(dataset) / "fingerprints_development.json"
    marks = json.loads(recorded.read_text()) if dev and recorded.exists() else {}
    split = "development" if dev else "test"
    found = checksums(dataset, descriptor(dataset)[key], split)
    if expected and not found:  # none built here: one line, not one a missing file
        print(f"{dataset}: no {split} case here: fidopt get {dataset}{'' if dev else ' --test'} brings them", flush=True)
        return False
    wrong = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    close = {k for k in wrong if k in expected and k in found and k in marks and within(marks[k], fingerprint(root() / dataset / split / k))}
    said = {k: "missing" if k not in found else "not in the checksums" if k not in expected
            else "within tolerance (automatic labels)" if k in close else "differs" for k in wrong}
    missing = [k for k in wrong if said[k] == "missing"]
    for key in wrong if len(missing) <= 10 else [k for k in wrong if said[k] != "missing"] + missing[:10]:
        print(f"{dataset}/{key}: {said[key]}")
    if not set(wrong) - close:
        print(f"{dataset}: {len(expected)} files as recorded", flush=True)
    else:  # how many, and of which kind: the cases not built yet show as missing
        counts = collections.Counter(said.values())
        print(f"{dataset}: of {len(expected)} files, " + ", ".join(f"{n} {kind}" for kind, n in counts.items()), flush=True)
        if counts["missing"] or counts["differs"]:
            from . import _FETCHED
            print(f"{dataset}: " + (f"fidopt build {dataset} --from OUT makes them again" if not dev and folder(dataset).parent not in _FETCHED
                                    else f"fidopt get {dataset}{'' if dev else ' --test'} brings them back"), flush=True)
    return not set(wrong) - close
