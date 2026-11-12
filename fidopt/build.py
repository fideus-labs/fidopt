"""Build a dataset's cases of the corpus from a prepared folder, and record or verify their checksums.

A prepared folder holds one folder per case with the dataset's own file names; ``source.layout`` in the dataset's
descriptor says which is which. Building normalises them once, so that nothing downstream knows a dataset from another:
uniform names, CT in Hounsfield units, each mask binary on its image's grid, landmarks in mm, and every image an
OME-Zarr store (store.py): a case is built as NIfTI, then each image is written as its store and checked.

No intensity is touched beyond the Hounsfield offset, and a pair its provider delivers aligned is not resampled: a
.nii.gz is copied, a .nii is compressed byte for byte. A 2D image (``"dimension": 2``) stays as delivered too, its
colours or bands one vector a pixel, its spacing the provider's pixel size or 1 (``"unit"``): a method that needs one
value a pixel makes it in its own adapter.

A pair that is not delivered aligned (``"aligned": false`` in the descriptor) is given one starting alignment here, so
that every method starts from the same one: the transform datasets/<name>/alignment/<case>.tfm, applied in the headers
alone. The moving image, its mask, label maps and ignore region keep their own grid and every voxel, their origin and
direction moved so that what they showed at T(x) sits at x; the landmarks follow, y to T^-1(y). A header holds a
rotation and a translation, so the transform is a translation or a rigid one, never affine. The descriptor's
``"alignment"`` says where it comes from; from the intensities alone:

    "elastix-translation"  elastix on Mattes mutual information inside each image's body (made from its intensities),
                           a translation, run from a few starts (``starts``), the best kept
    "elastix-rigid"        the same, rigid, where a rotation is needed
    "elastix-rigid-oriented"  the same, from each of the 24 axis-aligned turns of the moving image: a specimen
                           scanned turned by 90 or 180 degrees (see _elastix_alignment)
    "image-centres"        the images' geometric centres together, nothing optimised: an ultrasound centred on its
                           organ by its acquisition, which mutual information against an MR pulls away
    "...-centred"          either, from the centres alone: where one image is a part taken out of the other (an
                           extracted brain in a head) or two specimens are cut differently, whose ends and
                           correlation say nothing of where it sits

The modes some builds still hold until their datasets move to elastix: "ants" (ANTs' rigid stage on mutual
information), "landmarks" and "landmarks-translation" (least squares on the landmark pairs), "labels" (least squares on
the centroids of the labels both images hold), "centre" (the centres of label 1 together); their affine forms are
refused. A transform is computed once and is then part of the repository: building again gives the same files.

The start is then held against the truth once (check), on the case as kept: where it leaves the points the truth pairs
far apart from where their own translation leaves them (FAR), it is redone, elastix rigid from that translation, in
the headers. datasets/<name>/alignment/checked.json records every pair's verdict and correction, which every later
build reads instead of checking again.

A pair aligned by construction (two contrasts of one session, restained sections) can be given a known deformation
(``"warp"`` in the descriptor): the moving side goes through a smooth, invertible B-spline transform drawn once from the
case's seed and kept in datasets/<name>/warp/<case>.tfm, and the truth follows it exactly. Its grade is "synthetic":
exact, on a deformation no body made.
"""
import gzip
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import fields, store
from .corpus import REPOSITORY, descriptor, root, task

LOBES = (10, 14)  # TotalSegmentator's five lung lobes


def _image(source: Path, destination: Path, offset: float = 0.0) -> None:
    if offset:
        image = sitk.ReadImage(str(source))
        shifted = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)
        shifted.CopyInformation(image)
        sitk.WriteImage(shifted, str(destination), True)
    elif source.name.endswith(".nii.gz"):
        shutil.copyfile(source, destination)
    elif source.name.endswith(".nii"):
        with open(source, "rb") as raw, open(destination, "wb") as out, gzip.GzipFile("", "wb", 6, out, mtime=0) as packed:
            shutil.copyfileobj(raw, packed, 1 << 24)
    else:
        sitk.WriteImage(sitk.ReadImage(str(source)), str(destination), True)


def _mask(mask: sitk.Image, image_path: Path, destination: Path) -> None:
    """A 0/1 mask on its image's grid: the image's geometry when the two arrays have one size (some masks carry a
    header a fraction of a millimetre off their image's, which tools that multiply the two refuse), nearest neighbour
    otherwise."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(image_path))
    reader.ReadImageInformation()
    if mask.GetSize() == reader.GetSize():
        mask.SetOrigin(reader.GetOrigin()), mask.SetSpacing(reader.GetSpacing()), mask.SetDirection(reader.GetDirection())
    else:
        mask = sitk.Resample(mask, sitk.ReadImage(str(image_path)), sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(sitk.Cast(mask != 0, sitk.sitkUInt8), str(destination), True)


def _landmarks(source: Path, image_path: Path, destination: Path, spec: dict) -> None:
    """One x,y,z row a point (x,y on a 2D image), in mm along the world (LPS) axes. Voxel coordinates go through their
    own image's geometry; ``skip_columns`` drops leading columns (a rank), since a rank read as a coordinate raises
    nothing."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(image_path))
    reader.ReadImageInformation()
    n, points = reader.GetDimension(), []
    for line in source.read_text().splitlines():
        parts = line.strip().replace(",", " ").replace(";", " ").split()[spec.get("skip_columns", 0):]
        try:
            points.append([float(v) for v in parts[:n]])
        except ValueError:
            continue  # a header
    points = np.array([p for p in points if len(p) == n])
    if spec["unit"] == "voxel":
        image = sitk.ReadImage(str(image_path))
        points = np.array([image.TransformContinuousIndexToPhysicalPoint((p - spec["first_index"]).tolist()) for p in points])
    np.savetxt(destination, points, fmt="%.17g", delimiter=",")


def build_case(layout: dict, source: Path, destination: Path) -> None:
    (destination / "truth").mkdir(parents=True, exist_ok=True)
    if "image" in layout:  # a segmentation or synthesis case: the image, its mask, its label map or its target
        _image(source / layout["image"], destination / "image.nii.gz", layout.get("hu_offset", 0))
        if layout.get("mask"):
            _mask(sitk.ReadImage(str(source / layout["mask"])), destination / "image.nii.gz", destination / "mask.nii.gz")
        for truth in ("labels", "ignore", "target"):
            if layout.get(truth):
                _image(source / layout[truth], destination / "truth" / f"{truth}.nii.gz")
        return
    for side in ("fixed", "moving"):
        image = destination / f"{side}.nii.gz"
        _image(source / layout[side], image, layout.get("hu_offset", 0))
        mask = layout.get(f"{side}_mask")
        if isinstance(mask, dict):  # the lung lobes of this image's own TotalSegmentator labels
            lobes = sitk.BinaryThreshold(sitk.ReadImage(str(source / mask["lobes_of"])), *LOBES)
            _mask(lobes, image, destination / f"{side}_mask.nii.gz")
        elif mask:
            _mask(sitk.ReadImage(str(source / mask)), image, destination / f"{side}_mask.nii.gz")
        for truth in ("labels", "ignore"):  # the label map; a region the derived segmentation cases score without
            if layout.get(f"{side}_{truth}"):
                _image(source / layout[f"{side}_{truth}"], destination / "truth" / f"{side}_{truth}.nii.gz")
        for name, files in layout.get("other_labels", {}).items():  # {set: [fixed file, moving file]}
            _image(source / files[side == "moving"], destination / "truth" / f"{side}_labels_{name}.nii.gz")
        points = layout.get(f"{side}_landmarks")
        if points and (source / points).exists():
            _landmarks(source / points, image, destination / "truth" / f"{side}_landmarks.csv", layout["landmarks"])
        elif points:  # the checksums record what the case holds, so a source that loses a file later fails verify
            print(f"{destination.name}: no {side} landmarks in the source")


def least_squares(x: np.ndarray, y: np.ndarray, affine: bool = False) -> sitk.Transform:
    """The rigid transform T that brings the points x closest to the points y (Kabsch), or the affine one: y ~ T(x)."""
    centre_x, centre_y, n = x.mean(0), y.mean(0), x.shape[1]
    if affine:
        matrix = np.linalg.lstsq(x - centre_x, y - centre_y, rcond=None)[0].T
    else:
        u, _, vt = np.linalg.svd((x - centre_x).T @ (y - centre_y))
        matrix = vt.T @ np.diag([1] * (n - 1) + [np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T  # a rotation, never a reflection
    transform = sitk.AffineTransform(n)
    transform.SetMatrix(matrix.ravel().tolist())
    transform.SetTranslation((centre_y - matrix @ centre_x).tolist())
    return transform


def _centroids(path: Path, whole: bool = False) -> dict[int, np.ndarray]:
    """The centroid, in mm, of every label of at least 200 voxels (a few stray voxels are no organ); with ``whole``,
    only of those that touch no face of the image, since the centroid of a label the field of view cuts is that of its
    visible part. A store is read at its finest level within large.MAX_VOXELS."""
    if store.stored(path):
        from . import large
        image = large.read(path, large.level(path, large.MAX_VOXELS))
    else:
        image = sitk.ReadImage(str(path))
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.Cast(image, sitk.sitkUInt32))
    size, n = image.GetSize(), image.GetDimension()
    inside = lambda box: all(0 < box[i] and box[i] + box[n + i] < size[i] for i in range(n))
    return {k: np.array(shapes.GetCentroid(k)) for k in shapes.GetLabels()
            if shapes.GetNumberOfPixels(k) >= 200 and (not whole or inside(shapes.GetBoundingBox(k)))}


def _kept(dataset: str) -> Path:
    """Where a dataset's starts are kept: in the repository for the corpus's test and development cases, beside the
    training cases for one built to train on."""
    training = os.environ.get("FIDOPT_TRAIN") and root() == Path(os.environ["FIDOPT_TRAIN"])
    return root() / dataset / ".alignment" if training else REPOSITORY / "datasets" / dataset / "alignment"


def alignment(dataset: str, name: str, folder: Path, how: str) -> sitk.Transform:
    """The case's transform, fixed point -> moving point; computed from the case as built on its own grids and
    written when it is not there yet (_kept)."""
    info = descriptor(dataset)
    kept = _kept(dataset)
    path = kept / f"{name}.tfm"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        if how.startswith("ants"):
            ants = next((REPOSITORY / "methods" / "ants").glob("ants-*"))  # installed by methods/ants/setup.sh
            environment = {**os.environ, "PATH": f"{ants}/bin:{os.environ['PATH']}", "LD_LIBRARY_PATH": f"{ants}/lib"}
            with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
                pair = {side: folder / f"{side}.nii.gz" for side in ("fixed", "moving")}
                images = {side: sitk.ReadImage(str(path)) for side, path in pair.items()}
                image = images["fixed"]
                if any(i.GetNumberOfComponentsPerPixel() > 1 for i in images.values()):  # ANTs takes one value a pixel: the mean of the components, on both sides
                    for side in pair:
                        sitk.WriteImage(fields.grey(images[side]), f"{tmp}/{side}.nii.gz")
                        pair[side] = Path(f"{tmp}/{side}.nii.gz")
                subprocess.run(["antsRegistrationSyN.sh", "-d", str(image.GetDimension()), "-f", str(pair["fixed"]), "-m", str(pair["moving"]),
                                "-o", f"{tmp}/rigid", "-t", "a" if how == "ants-affine" else "r", "-n", os.environ.get("OMP_NUM_THREADS", "8"), "-e", "1"],
                               check=True, env=environment, stdout=subprocess.DEVNULL)
                sitk.WriteTransform(sitk.ReadTransform(f"{tmp}/rigid0GenericAffine.mat"), str(path))
        elif how == "image-centres":  # the two images' geometric centres together, nothing optimised
            images = [sitk.ReadImage(str(folder / f"{side}.nii.gz")) for side in ("fixed", "moving")]
            centre = lambda image: np.array(image.TransformContinuousIndexToPhysicalPoint([(k - 1) / 2 for k in image.GetSize()]))
            sitk.WriteTransform(sitk.TranslationTransform(images[0].GetDimension(), (centre(images[1]) - centre(images[0])).tolist()), str(path))
        elif how.startswith("elastix"):
            sitk.WriteTransform(_elastix_alignment(folder / "fixed.nii.gz", folder / "moving.nii.gz", how, info["modalities"]), str(path))
        elif how.startswith("landmarks"):
            x, y = (np.loadtxt(folder / "truth" / f"{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
            sitk.WriteTransform(sitk.TranslationTransform(x.shape[1], (y.mean(0) - x.mean(0)).tolist()) if how == "landmarks-translation" else
                                least_squares(x, y, how.endswith("-affine")), str(path))
        else:  # "labels", "centre"
            x, y = (_centroids(folder / "truth" / f"{side}_labels.nii.gz") for side in ("fixed", "moving"))
            both = sorted(x.keys() & y.keys())
            sitk.WriteTransform(sitk.TranslationTransform(len(x[1]), (y[1] - x[1]).tolist()) if how == "centre" else
                                least_squares(np.array([x[k] for k in both]), np.array([y[k] for k in both]), how.endswith("-affine")), str(path))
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
    shrunk to at most ``side`` voxels an axis, whatever the spacing (a micrometre grid as a CT's): closed by 3 voxels,
    its holes filled in 3D and slice by slice along each axis (a head's scalp is a shell open at the neck), opened by
    one voxel, its largest connected part; then brought back to the image's grid. The scanner's table and a field of
    view cut differently fall outside it. A largest part under 2% of the image falls back to all the filled body, and
    that to the whole image."""
    from scipy.ndimage import binary_fill_holes
    grey = fields.grey(image)
    if modality in ("ct", "cbct"):
        mask = grey > -500
    else:
        otsu = sitk.OtsuThresholdImageFilter()
        otsu.Execute(grey)
        mask = grey > 0.5 * otsu.GetThreshold()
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
    return sitk.Cast(grey * 0 + 1, sitk.sitkUInt8)


def _extent(mask: sitk.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A body's centre of mass, and the low and high corners of its bounding box in the world."""
    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.Execute(mask)
    box = shape.GetBoundingBox(1)
    n = mask.GetDimension()
    corners = np.array([mask.TransformIndexToPhysicalPoint([box[a] + (box[n + a] - 1) * c for a, c in enumerate(corner)])
                        for corner in np.ndindex(*[2] * n)])
    return np.array(shape.GetCentroid(1)), corners.min(0), corners.max(0)


def starts(fixed: sitk.Image, moving: sitk.Image, masks: list[sitk.Image], ends: bool = True) -> list[np.ndarray]:
    """The translations elastix starts from, moving point - fixed point, from the intensities alone: the bodies'
    centres of mass together; the images' centres together; and, unless ``ends`` is false, the peak of their
    cross-correlation (``_correlated``) and, along the axis where the two bodies' extents differ most (fields of view
    of different coverage), their low ends together and their high ends together."""
    (cf, lf, hf), (cm, lm, hm) = (_extent(mask) for mask in masks)
    centre = lambda image: np.array(image.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in image.GetSize()]))
    out = [cm - cf, centre(moving) - centre(fixed)] + ([_correlated([fixed, moving], masks)] if ends else [])
    axis = int(np.argmax(np.abs((hm - lm) - (hf - lf))))
    for end_m, end_f in ((lm, lf), (hm, hf)) if ends else ():
        shifted = cm - cf
        shifted[axis] = end_m[axis] - end_f[axis]
        out.append(shifted)
    return [t for i, t in enumerate(out) if all(np.linalg.norm(t - u) > 1.0 for u in out[:i])]  # one run a distinct start


def _correlated(images: list[sitk.Image], masks: list[sitk.Image], voxels: int = 128) -> np.ndarray:
    """The translation, moving point - fixed point, at the peak of the cross-correlation of the two bodies'
    intensities: each image smoothed onto a grid along the fixed image's axes, about ``voxels`` an axis over the larger
    image, standardised inside its body and zero outside, correlated by FFT. A start found anywhere in the field of view
    (two crops of a bone a few centimetres apart), whatever the headers say."""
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
    peak = np.array(np.unravel_index(np.argmax(np.fft.irfftn(np.fft.rfftn(b, shape) * np.conj(np.fft.rfftn(a, shape)), shape)), shape))
    peak = np.where(peak > np.array(shape) // 2, peak - np.array(shape), peak)[::-1]  # array axes are z, y, x
    return axes @ (low_m - low_f + peak * side)


#: the 24 rotations that take the axes onto the axes, a cube's: the orientations a specimen scanned in a holder may lie in
ROTATIONS = [r for r in (np.array(p) * s for p in itertools.permutations(np.eye(3)) for s in itertools.product((1, -1), repeat=3))
             if np.linalg.det(r) > 0]


def _elastix_alignment(fixed: Path, moving: Path, how: str, modalities: list[str], given: np.ndarray | None = None) -> sitk.Transform:
    """The starting alignment from the intensities alone: elastix, Mattes mutual information inside each image's body
    (``body``), a translation ("elastix-translation") or a rigid transform ("elastix-rigid") over four resolutions,
    run from each of the ``starts``; the run kept has the highest product of its bodies' overlap and the excess over 1
    of the normalised mutual information over their common part (``agreement``); fixed point -> moving point. For each
    start the moving image is shifted by its header, and the shift is added back to elastix's translation. A sample
    the moving body does not hold is left out, down to 5% of the samples (two fields of view of different coverage).
    When elastix loses the moving body from every start, the starts themselves are compared the same way.
    "elastix-rigid-oriented" starts instead from each of the 24 axis-aligned rotations of the moving image about its
    body's centre, the bodies' centres together (two specimens in holders, turned by 90 or 180 degrees, which mutual
    information alone turns 15 to 20 degrees at most), and keeps the run whose densest parts overlap most (``_dense``):
    when a block of resin fills both fields of view, the bodies' overlap tells no orientation from another.
    ``given`` (moving point - fixed point) is then the only start (check: the truth's translation).
    A colour image is registered as the mean of its components."""
    home, rigid, oriented = _elastix(), how.startswith("elastix-rigid"), how.endswith("-oriented")
    images = [sitk.Cast(fields.grey(sitk.ReadImage(str(path))), sitk.sitkFloat32) for path in (fixed, moving)]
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
    if rigid:  # the rotation turns about the fixed body's centre
        settings["CenterOfRotationPoint"] = " ".join(map(str, _extent(masks[0])[0]))
    if oriented and n != 3:
        raise SystemExit("elastix-rigid-oriented turns 3D images only")
    (centre_f, _, _), (centre_m, _, _) = _extent(masks[0]), _extent(masks[1])
    turns = [sitk.Euler3DTransform(centre_m.tolist()) for _ in ROTATIONS] if oriented else []
    for turn, r in zip(turns, ROTATIONS):
        turn.SetMatrix(r.ravel().tolist())  # x -> c + R (x - c), about the moving body's centre
    plans = ([(turn, centre_m - centre_f) for turn in turns] if oriented else [(None, given)] if given is not None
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


def _as_rigid(transform: sitk.Transform, n: int) -> sitk.Transform:
    """A transform that is a rotation and a translation, as one Euler transform: read off what it does to the axes."""
    origin = np.array(transform.TransformPoint([0.0] * n))
    rigid = sitk.Euler3DTransform() if n == 3 else sitk.Euler2DTransform()
    rigid.SetMatrix(np.column_stack([np.array(transform.TransformPoint(e.tolist())) - origin for e in np.eye(n)]).ravel().tolist())
    rigid.SetTranslation(origin.tolist())
    return rigid


def _dense(images: list[sitk.Image], masks: list[sitk.Image], transform: sitk.Transform, points: int = 96) -> float:
    """How well the two bodies' densest parts (their brightest tenth: bone in a CT) overlap under a transform, as a
    Dice on a grid of about ``points`` along the fixed image's longest side; each body's threshold from its own image."""
    fixed, moving = images
    side = max(k * s for k, s in zip(fixed.GetSize(), fixed.GetSpacing())) / points
    grid = sitk.Image([max(1, int(k * s / side)) for k, s in zip(fixed.GetSize(), fixed.GetSpacing())], sitk.sitkFloat32)
    grid.SetSpacing([side] * fixed.GetDimension()), grid.SetOrigin(fixed.GetOrigin()), grid.SetDirection(fixed.GetDirection())
    identity = sitk.Transform(fixed.GetDimension(), sitk.sitkIdentity)
    read = lambda image, t, how: sitk.GetArrayFromImage(sitk.Resample(image, grid, t, how, 0.0))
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
    centre = [float(v) for v in result["CenterOfRotationPoint"]]
    angles, shift = (values[:1], values[1:]) if n == 2 else (values[:3], values[3:])
    translation = (np.array(shift) + start).tolist()
    return sitk.Euler2DTransform(centre, angles[0], translation) if n == 2 else sitk.Euler3DTransform(centre, *angles, translation)


def agreement(images: list[sitk.Image], masks: list[sitk.Image], transform: sitk.Transform, side: float = 4.0,
              bins: int = 32) -> tuple[float, float]:
    """How well a transform lines the moving image up with the fixed one, measured the same way for every start, on a
    grid of ``side`` mm over the fixed image (coarser when that would exceed 512 points an axis, an image in micrometres): the overlap of the two bodies (the part of the smaller one inside the
    other), and the normalised mutual information (H(F) + H(M)) / H(F, M) over the voxels inside both. Over the
    bodies' common part only, a background matched to a background (a skull-stripped brain's zeros) earns nothing."""
    fixed, moving = images
    side = max(side, max(k * s for k, s in zip(fixed.GetSize(), fixed.GetSpacing())) / 512)  # at most 512 an axis (micrometres)
    grid = sitk.Image([max(1, int(n * s / side)) for n, s in zip(fixed.GetSize(), fixed.GetSpacing())], sitk.sitkFloat32)
    grid.SetSpacing([side] * fixed.GetDimension()), grid.SetOrigin(fixed.GetOrigin()), grid.SetDirection(fixed.GetDirection())
    read = lambda image, t, how: sitk.GetArrayFromImage(sitk.Resample(image, grid, t, how, 0.0))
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
    origin = np.array(transform.TransformPoint([0.0] * n))
    rotation = np.column_stack([np.array(transform.TransformPoint(e.tolist())) - origin for e in np.eye(n)])
    if not np.allclose(rotation.T @ rotation, np.eye(n), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise SystemExit("the starting alignment must be a translation or a rigid transform: a header holds no more")
    return rotation


def placed(origin, direction, transform: sitk.Transform, rotation: np.ndarray) -> tuple[list, list]:
    """An image's origin and direction once its voxels sit where a rigid ``transform`` T (fixed point -> moving point)
    says: the voxel the old header put at p now sits at T^-1(p), every voxel and value left as it is."""
    n = len(origin)
    return list(transform.GetInverse().TransformPoint(list(origin))), (rotation.T @ np.array(direction).reshape(n, n)).ravel().tolist()


def _moving_maps(folder: Path, suffix: str = ".nii.gz") -> list[Path]:
    """The moving side's mask, label maps and ignore region, which follow every transform of the moving image."""
    return [p for p in (folder / f"moving_mask{suffix}", folder / "truth" / f"moving_labels{suffix}",
                        folder / "truth" / f"moving_ignore{suffix}") if p.exists()] + sorted((folder / "truth").glob(f"moving_labels_*{suffix}"))


def _move(folder: Path, fixed: sitk.Image, transform: sitk.Transform) -> None:
    """The moving image (linear, air outside) and its maps (nearest neighbour) onto the fixed grid: at x, what the old
    ones showed at T(x)."""
    moving = sitk.ReadImage(str(folder / "moving.nii.gz"))
    outside = float(sitk.GetArrayViewFromImage(moving).min())  # air, for a CT
    sitk.WriteImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, outside, moving.GetPixelID()), str(folder / "moving.nii.gz"), True)
    for path in _moving_maps(folder):
        labels = sitk.ReadImage(str(path))
        sitk.WriteImage(sitk.Resample(labels, fixed, transform, sitk.sitkNearestNeighbor, 0, labels.GetPixelID()), str(path), True)


def align(dataset: str, name: str, folder: Path, how: str) -> None:
    """Align the moving side of a built case through its transform (place)."""
    place(folder, alignment(dataset, name, folder, how))


def place(folder: Path, transform: sitk.Transform) -> None:
    """The moving side of a case moved by a rigid transform T (fixed point -> moving point) in the headers alone: the
    moving image, its mask, label maps and ignore region keep their voxels and their own grid, their origin and
    direction moved so that what sat at y sits at T^-1(y); a landmark y of the old one sits at T^-1(y). Nothing is
    resampled: a store has only its stated geometry rewritten (large.place)."""
    stored = (folder / f"moving{store.SUFFIX}").exists()
    # ponytail: headers then landmarks, not one atomic step; an interruption between them leaves the case half placed
    # (check-start would then place its images again): rebuild the case if a placement ever stops midway
    for path in [folder / f"moving{store.SUFFIX if stored else '.nii.gz'}", *_moving_maps(folder, store.SUFFIX if stored else ".nii.gz")]:
        if stored:
            from . import large
            geometry = large.grid(path)
            large.place(path, *placed(geometry.origin, geometry.GetDirection(), transform, _rotation(transform, len(geometry.size))))
            continue
        image = sitk.ReadImage(str(path))
        origin, direction = placed(image.GetOrigin(), image.GetDirection(), transform, _rotation(transform, image.GetDimension()))
        image.SetOrigin(origin), image.SetDirection(direction)
        sitk.WriteImage(image, str(path), True)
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
        x, y = (_centroids(path, whole=True) for path in labels)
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
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        paths = []
        for side in ("fixed", "moving"):
            path = folder / f"{side}{store.SUFFIX}"
            if path.exists():
                from . import large
                sitk.WriteImage(large.read(path, large.level(path, large.MAX_VOXELS)), f"{tmp}/{side}.nii.gz")
                path = Path(f"{tmp}/{side}.nii.gz")
            paths.append(path if path.exists() else folder / f"{side}.nii.gz")
        found = _as_rigid(_elastix_alignment(*paths, "elastix-rigid", modalities, given), len(given))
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


def check(dataset: str, name: str, folder: Path, fresh: bool = True) -> dict:
    """The case's start held against its truth (checked) once, the record kept beside the starts in
    alignment/checked.json, and its correction placed as the start was (place). A case built before its check
    (``fresh`` false) is corrected only while its points still sit where the recorded start left them: never twice,
    and also on a copy built before a record made elsewhere."""
    path = _kept(dataset) / "checked.json"
    records = json.loads(path.read_text()) if path.exists() else {}
    if new := name not in records:
        records[name] = checked(folder, descriptor(dataset)["modalities"])
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
    record = records[name]
    if not (correction := record.get("correction")):
        return record
    if not (fresh or new):
        found = _points(folder)
        if found is None or found[0] != record["points"] or len(found[1]) != record["count"]:
            raise SystemExit(f"{dataset}/{name}: its truth no longer gives the points its record was made from")
        now = _apart(*found[1:])
        if min(abs(now - record["start"]), abs(now - record["corrected"])) > 0.1:
            raise SystemExit(f"{dataset}/{name}: its points sit neither at its recorded start nor at its correction")
        if abs(now - record["start"]) > abs(now - record["corrected"]):
            return record  # already corrected
    n = {2: 2, 3: 3, 6: 2, 12: 3}[len(correction)]  # a translation, or a rigid transform's matrix then translation
    transform = sitk.TranslationTransform(n) if len(correction) == n else sitk.AffineTransform(n)
    transform.SetParameters(correction)
    place(folder, transform)
    return record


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


def warp_transform(dataset: str, name: str, fixed, spec: dict) -> sitk.BSplineTransform:
    """The case's known transform, drawn once from its seed on the fixed image's geometry (``fixed``: an image, or a
    large store's Grid, never read) and kept in datasets/<name>/warp/<case>.tfm: a cubic B-spline whose coefficients
    stay under min(amplitude, 0.4 knot spacing), so that it is one to one and moves no point further than that."""
    path = REPOSITORY / "datasets" / dataset / "warp" / f"{name}.tfm"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # the transform's domain runs one knot spacing past the image, so that it is smooth over all of it
        spacing, direction = np.array(fixed.GetSpacing()), np.array(fixed.GetDirection()).reshape(len(fixed.GetSize()), -1)
        margin = [int(np.ceil(spec["spacing_mm"] / s)) for s in spacing]
        domain = sitk.Image([n + 2 * m for n, m in zip(fixed.GetSize(), margin)], sitk.sitkUInt8)
        domain.SetSpacing(fixed.GetSpacing()), domain.SetDirection(fixed.GetDirection())
        domain.SetOrigin((np.array(fixed.GetOrigin()) - direction @ (spacing * margin)).tolist())
        mesh = [max(1, round(n * s / spec["spacing_mm"])) for n, s in zip(domain.GetSize(), domain.GetSpacing())]
        transform = sitk.BSplineTransformInitializer(domain, mesh, 3)
        transform.SetParameters(_seed(spec.get("seed", 2026), dataset, name, "warp").uniform(
            -reach(spec), reach(spec), transform.GetNumberOfParameters()).tolist())
        sitk.WriteTransform(transform, str(path))
    return sitk.ReadTransform(str(path))


def reach(spec: dict) -> float:
    """The largest displacement of a known warp: its coefficients' bound (cubic B-spline weights are non-negative and
    sum to one)."""
    return min(spec["amplitude_mm"], 0.4 * spec["spacing_mm"])


def warp_points(dataset: str, name: str, folder: Path, transform: sitk.Transform, spec: dict, fixed: sitk.Image, grid=None) -> None:
    """The landmarks after a known warp T: the moving ones at T^-1(y); then ``points`` fixed points drawn in the
    foreground of ``fixed`` (the fixed image, or a coarser level of it) with their pairs T^-1(x), each pair inside the
    moving image, which lies on the fixed grid (``grid``, the full-resolution one; ``fixed``'s by default): a point
    whose pair the warp puts outside it is drawn again, after the others. A dataset built before this rule keeps its
    pairs as they were drawn with ``"keep_outside": true`` in its warp."""
    pairs = [[], []]
    for side, rows in zip(("fixed", "moving"), pairs):
        points = folder / "truth" / f"{side}_landmarks.csv"
        if points.exists():
            rows.extend(np.loadtxt(points, delimiter=",", ndmin=2).tolist())
    pairs[1] = [_preimage(transform, np.array(y)) for y in pairs[1]]
    if spec.get("points"):
        body = sitk.GetArrayFromImage(sitk.OtsuThreshold(fields.grey(fixed), 0, 1)) > 0  # numpy order: z, y, x
        voxels = np.argwhere(body)[:, ::-1]
        rng = _seed(spec.get("seed", 2026), dataset, name, "points")
        grid = grid or fixed
        inverse = np.linalg.inv(np.array(grid.GetDirection()).reshape(len(voxels[0]), -1) * grid.GetSpacing())
        inside = lambda p: np.all(np.abs(inverse @ (np.array(p) - grid.GetOrigin()) - (np.array(grid.GetSize()) - 1) / 2)
                                  <= np.array(grid.GetSize()) / 2)
        def pair(index) -> bool:  # the point at a voxel, jittered, and its pair, kept when the pair is inside
            x = np.array(fixed.TransformContinuousIndexToPhysicalPoint((index + rng.uniform(-0.5, 0.5, len(index))).tolist()))
            p = _preimage(transform, x)
            kept = spec.get("keep_outside", False) or inside(p)
            if kept:
                pairs[0].append(x.tolist()), pairs[1].append(p)
            return kept
        # the first draw as it always was, then a new point for each pair that fell outside
        missing = sum(not pair(index) for index in voxels[rng.choice(len(voxels), spec["points"], replace=False)])
        while missing:
            missing -= pair(voxels[rng.integers(len(voxels))])
    for side, rows in zip(("fixed", "moving"), pairs):
        if rows:
            np.savetxt(folder / "truth" / f"{side}_landmarks.csv", rows, fmt="%.17g", delimiter=",")


def warp(dataset: str, name: str, folder: Path, spec: dict) -> None:
    """Deform the moving side of a built case by its known transform T: the new moving image at x is the old one at
    T(x), so the point the old one showed at y sits at T^-1(y). ``points`` fixed points drawn in the fixed image's
    foreground, where the old moving image showed the same anatomy, get their pairs the same way."""
    fixed = sitk.ReadImage(str(folder / "fixed.nii.gz"))
    transform = warp_transform(dataset, name, fixed, spec)
    _move(folder, fixed, transform)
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


def _files(dataset: str, names: list[str]):
    """<case>/<file> of the corpus files of these cases, an OME-Zarr store counted as one file."""
    for name in names:
        folder = root() / dataset / name
        for path in sorted(folder.rglob("*")):
            if (path.is_file() or path.name.endswith(".ome.zarr")) and ".ome.zarr" not in str(path.parent.relative_to(folder)):
                yield str(path.relative_to(root() / dataset))


def checksums(dataset: str, names: list[str]) -> dict[str, str]:
    """{<case>/<file>: sha256} of the corpus files of these cases, an OME-Zarr store counted as one file."""
    return {key: digest(root() / dataset / key) for key in _files(dataset, names)}


# A network's labels differ by a few voxels from one machine to another. TotalSegmentator's KonfAI app, CPU against
# GPU (an RTX 3080), on five images (POPI bh, a PROMISE12 pair, a SynthRAD2023 brain CT and MR): 0.001% to 0.005% of
# the voxels differ; a label's count by at most 0.11% of it from 5000 voxels up, by at most 6 voxels below; no label on
# one side only; a label's centre moves at most 0.06 mm. Its task total_mr on a PROMISE12 MR moved one label by 1.05%
# (66 of 6303 voxels). So a count may differ from the recorded one by RELATIVE of it or FLOOR voxels, whichever is larger
# (a label of at most FLOOR voxels may be on one side only), and a landmark coordinate by LANDMARK_MM.
RELATIVE, FLOOR, LANDMARK_MM = 0.02, 50, 0.5


def automatic(info: dict, key: str) -> bool:
    """Whether a development case file (<case>/<file>) holds truth its descriptor grades "automatic" (``truth.quality``,
    or ``development_source.quality`` where the development cases' truth is graded apart), or is made from it: a label
    map of that set, the landmarks, a mask graded so or made of the labels (``lobes_of``)."""
    quality = {**info.get("truth", {}).get("quality", {}), **info.get("development_source", {}).get("quality", {})}
    graded = {k for k, v in quality.items() if v == "automatic"}
    name = Path(key).name.split(".")[0]
    what = name.removeprefix("fixed_").removeprefix("moving_")
    if what == "mask":  # laid out as the development cases are
        layout = info.get("development_source", {}).get("layout") or info.get("source", {}).get("layout", {})
        return "mask" in graded or "labels" in graded and isinstance(layout.get(name), dict)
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


def record_fingerprints(dataset: str) -> None:
    """The fingerprints of the development cases' automatic files as they are in the corpus, written into the
    repository beside their checksums: fingerprints_development.json, none for a dataset without automatic truth."""
    info, path = descriptor(dataset), REPOSITORY / "datasets" / dataset / "fingerprints_development.json"
    found = {key: fingerprint(root() / dataset / key) for key in _files(dataset, info["development"]) if automatic(info, key)}
    if found:
        path.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    else:
        path.unlink(missing_ok=True)


def record_checksums(dataset: str, dev: bool = False) -> None:
    """The checksums of the dataset's cases as they are in the corpus, written into the repository: checksums.json, or
    checksums_development.json and the fingerprints for ``dev``."""
    key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
    path = REPOSITORY / "datasets" / dataset / file
    path.write_text(json.dumps(checksums(dataset, descriptor(dataset)[key]), indent=1, sort_keys=True) + "\n")
    if dev:
        record_fingerprints(dataset)


def convert(dataset: str, dev: bool = False) -> None:
    """The dataset's cases (the test cases, or the development cases) of a corpus built as NIfTI rewritten as
    OME-Zarr in place: each image as its store, removed once the store reads back as the same image, voxel for
    voxel. The results scored on the NIfTI copy stand: nothing a method reads or is scored against has changed."""
    info = descriptor(dataset)
    if "from" in info:
        print(f"{dataset} takes its cases from {info['from']['dataset']}: nothing to convert")
        return
    for name in info["development" if dev else "cases"]:
        written = store.convert(root() / dataset / name)
        print(f"{dataset}/{name}: {len(written)} image{'s' if len(written) != 1 else ''} converted", flush=True)


def build(dataset: str, source: Path, names: list[str] | None, record: bool, layout: dict | None = None,
          dev: bool = False, nifti: bool = False) -> None:
    """The cases (the test cases by default) from ``source``, one folder each, named as the descriptor's layout says,
    or ``layout`` (the development pairs of a Learn2Reg task come from its training set, laid out otherwise), each
    image as its OME-Zarr store, or left as NIfTI with ``nifti``. With ``record``, their checksums go into the
    repository: checksums.json, or checksums_development.json for ``dev``."""
    info = descriptor(dataset)
    build_one, align_one, warp_one = build_case, align, warp
    if info.get("large"):  # images too large for memory: OME-Zarr, written block by block
        from . import large
        build_one, align_one, warp_one = large.build_case, large.align, large.warp
    if "from" in info:
        print(f"{dataset} takes its cases from {info['from']['dataset']}: nothing to build")
        return
    for name in info["cases"] if names is None else names:  # an empty list builds nothing: a dataset may have no development case
        shutil.rmtree(root() / dataset / name, ignore_errors=True)  # a case is built afresh: nothing of a former build is read or kept
        build_one(layout or info["source"]["layout"], source / name, root() / dataset / name)
        if task(info) == "registration" and not info["aligned"]:  # a pair alone is aligned here
            align_one(dataset, name, root() / dataset / name, info["alignment"])
        if info.get("warp"):
            warp_one(dataset, name, root() / dataset / name, info["warp"])
        if not nifti:  # the corpus keeps OME-Zarr: each image written as its store, once it reads back the same
            store.convert(root() / dataset / name)
        if task(info) == "registration" and not info["aligned"]:  # on the case as kept, as on one built before the check
            check(dataset, name, root() / dataset / name)
        print(f"{dataset}/{name}", flush=True)
    if record:
        record_checksums(dataset, dev)


def verify(dataset: str, dev: bool = False) -> bool:
    """The corpus files of the dataset's test cases, or of its development cases, against the repository's checksums;
    a development file of automatic truth whose bytes differ, against its fingerprint."""
    if "from" in descriptor(dataset):
        return verify(descriptor(dataset)["from"]["dataset"], dev)
    key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
    expected = json.loads((REPOSITORY / "datasets" / dataset / file).read_text())
    recorded = REPOSITORY / "datasets" / dataset / "fingerprints_development.json"
    marks = json.loads(recorded.read_text()) if dev and recorded.exists() else {}
    found = checksums(dataset, descriptor(dataset)[key])
    wrong = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    close = {k for k in wrong if k in expected and k in found and k in marks and within(marks[k], fingerprint(root() / dataset / k))}
    for key in wrong:
        print(f"{dataset}/{key}: " + ("missing" if key not in found else "not in the checksums" if key not in expected
                                      else "within tolerance (automatic labels)" if key in close else "differs"))
    return not set(wrong) - close
