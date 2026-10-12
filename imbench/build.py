"""Build a dataset's cases of the corpus from a prepared folder, and record or verify their checksums.

A prepared folder holds one folder per case with the dataset's own file names; ``source.layout`` in the dataset's
descriptor says which is which. Building normalises them once, so that nothing downstream knows a dataset from another:
uniform names, images as .nii.gz, CT in Hounsfield units, each mask binary on its image's grid, landmarks in mm.

No intensity is touched beyond the Hounsfield offset, and a pair its provider delivers aligned is not resampled: a
.nii.gz is copied, a .nii is compressed byte for byte. A 2D image (``"dimension": 2``) stays as delivered too, its
colours or bands one vector a pixel, its spacing the provider's pixel size or 1 (``"unit"``): a method that needs one
value a pixel makes it in its own adapter.

A pair that is not delivered aligned (``"aligned": false`` in the descriptor) is given one alignment here, so that
every method starts from the same correct one: the moving image, its mask, its labels and its landmarks are brought
onto the fixed image's grid through the transform datasets/<name>/alignment/<case>.tfm. It is rigid for two images of
one patient, and affine between two subjects, as the providers of inter-subject datasets deliver them. The
descriptor's ``"alignment"`` says where the transform comes from, the choice that is right on every pair:

    "ants"               ANTs' rigid stage on mutual information (no annotation used)
    "ants-affine"        ANTs' affine stage on mutual information, between two subjects
    "landmarks"          the least-squares rigid on the case's landmark pairs
    "landmarks-affine"   the least-squares affine on the case's landmark pairs
    "landmarks-translation"  the translation that matches the means of the landmark pairs (points on one curve, such
                         as the discs of a spine, leave a rotation undetermined)
    "labels"             the least-squares rigid on the centroids of the labels both images hold
    "labels-affine"      the least-squares affine on those centroids
    "centre"             the translation that puts the centres of label 1 together

It is computed once and is then part of the repository (ANTs does not give the same bits twice): building again gives
the same files. Where the annotations define it, the ground truth prepares the pair, the same way for every method.

A pair aligned by construction (two contrasts of one session, restained sections) can be given a known deformation
(``"warp"`` in the descriptor): the moving side goes through a smooth, invertible B-spline transform drawn once from the
case's seed and kept in datasets/<name>/warp/<case>.tfm, and the truth follows it exactly. Its grade is "synthetic":
exact, on a deformation no body made.
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import fields
from .corpus import REPOSITORY, descriptor, root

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
    for side in ("fixed", "moving"):
        image = destination / f"{side}.nii.gz"
        _image(source / layout[side], image, layout.get("hu_offset", 0))
        mask = layout.get(f"{side}_mask")
        if isinstance(mask, dict):  # the lung lobes of this image's own TotalSegmentator labels
            lobes = sitk.BinaryThreshold(sitk.ReadImage(str(source / mask["lobes_of"])), *LOBES)
            _mask(lobes, image, destination / f"{side}_mask.nii.gz")
        elif mask:
            _mask(sitk.ReadImage(str(source / mask)), image, destination / f"{side}_mask.nii.gz")
        if layout.get(f"{side}_labels"):
            _image(source / layout[f"{side}_labels"], destination / "truth" / f"{side}_labels.nii.gz")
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


def _centroids(path: Path) -> dict[int, np.ndarray]:
    """The centroid, in mm, of every label of at least 200 voxels: a few stray voxels are no organ."""
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path)))
    return {k: np.array(shapes.GetCentroid(k)) for k in shapes.GetLabels() if shapes.GetNumberOfPixels(k) >= 200}


def alignment(dataset: str, name: str, folder: Path, how: str) -> sitk.Transform:
    """The case's transform, fixed point -> moving point; computed from the case as built on its own grids and
    written when it is not in the repository."""
    path = REPOSITORY / "datasets" / dataset / "alignment" / f"{name}.tfm"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        if how.startswith("ants"):
            ants = next((REPOSITORY / "methods" / "ants").glob("ants-*"))  # installed by methods/ants/setup.sh
            environment = {**os.environ, "PATH": f"{ants}/bin:{os.environ['PATH']}", "LD_LIBRARY_PATH": f"{ants}/lib"}
            with tempfile.TemporaryDirectory(dir=os.environ.get("IMBENCH_WORK")) as tmp:
                pair = {side: folder / f"{side}.nii.gz" for side in ("fixed", "moving")}
                image = sitk.ReadImage(str(pair["fixed"]))
                if image.GetNumberOfComponentsPerPixel() > 1:  # ANTs takes one value a pixel: the mean of the components
                    for side in pair:
                        sitk.WriteImage(fields.grey(sitk.ReadImage(str(pair[side]))), f"{tmp}/{side}.nii.gz")
                        pair[side] = Path(f"{tmp}/{side}.nii.gz")
                subprocess.run(["antsRegistrationSyN.sh", "-d", str(image.GetDimension()), "-f", str(pair["fixed"]), "-m", str(pair["moving"]),
                                "-o", f"{tmp}/rigid", "-t", "a" if how == "ants-affine" else "r", "-n", os.environ.get("OMP_NUM_THREADS", "8"), "-e", "1"],
                               check=True, env=environment, stdout=subprocess.DEVNULL)
                sitk.WriteTransform(sitk.ReadTransform(f"{tmp}/rigid0GenericAffine.mat"), str(path))
        elif how.startswith("landmarks"):
            x, y = (np.loadtxt(folder / "truth" / f"{side}_landmarks.csv", delimiter=",", ndmin=2) for side in ("fixed", "moving"))
            sitk.WriteTransform(sitk.TranslationTransform(x.shape[1], (y.mean(0) - x.mean(0)).tolist()) if how == "landmarks-translation" else
                                least_squares(x, y, how.endswith("-affine")), str(path))
        else:  # "labels", "labels-affine", "centre"
            x, y = (_centroids(folder / "truth" / f"{side}_labels.nii.gz") for side in ("fixed", "moving"))
            both = sorted(x.keys() & y.keys())
            sitk.WriteTransform(sitk.TranslationTransform(len(x[1]), (y[1] - x[1]).tolist()) if how == "centre" else
                                least_squares(np.array([x[k] for k in both]), np.array([y[k] for k in both]), how.endswith("-affine")), str(path))
    return sitk.ReadTransform(str(path))  # always the file's own digits, also right after computing it


def _moving_maps(folder: Path) -> list[Path]:
    """The moving side's mask and label maps, which follow every transform of the moving image."""
    return [p for p in (folder / "moving_mask.nii.gz", folder / "truth" / "moving_labels.nii.gz") if p.exists()] + \
        sorted((folder / "truth").glob("moving_labels_*.nii.gz"))


def align(dataset: str, name: str, folder: Path, how: str) -> None:
    """Bring the moving side of a built case onto the fixed grid through its transform T: the new moving image at x
    is the old one at T(x), so a landmark y of the old one sits at T^-1(y)."""
    fixed, transform = sitk.ReadImage(str(folder / "fixed.nii.gz")), alignment(dataset, name, folder, how)
    moving = sitk.ReadImage(str(folder / "moving.nii.gz"))
    outside = float(sitk.GetArrayViewFromImage(moving).min())  # air, for a CT
    sitk.WriteImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, outside, moving.GetPixelID()), str(folder / "moving.nii.gz"), True)
    for path in _moving_maps(folder):
        labels = sitk.ReadImage(str(path))
        sitk.WriteImage(sitk.Resample(labels, fixed, transform, sitk.sitkNearestNeighbor, 0, labels.GetPixelID()), str(path), True)
    points = folder / "truth" / "moving_landmarks.csv"
    if points.exists():
        inverse = transform.GetInverse()
        np.savetxt(points, [inverse.TransformPoint(p) for p in np.loadtxt(points, delimiter=",", ndmin=2).tolist()], fmt="%.17g", delimiter=",")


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


def warp(dataset: str, name: str, folder: Path, spec: dict) -> None:
    """Deform the moving side of a built case by its known transform T: the new moving image at x is the old one at
    T(x), so the point the old one showed at y sits at T^-1(y). ``points`` fixed points drawn in the fixed image's
    foreground, where the old moving image showed the same anatomy, get their pairs the same way."""
    path = REPOSITORY / "datasets" / dataset / "warp" / f"{name}.tfm"
    fixed = sitk.ReadImage(str(folder / "fixed.nii.gz"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # the transform's domain runs one knot spacing past the image, so that it is smooth over all of it
        margin = [int(np.ceil(spec["spacing_mm"] / s)) for s in fixed.GetSpacing()]
        domain = sitk.Image([n + 2 * m for n, m in zip(fixed.GetSize(), margin)], sitk.sitkUInt8)
        domain.SetSpacing(fixed.GetSpacing()), domain.SetDirection(fixed.GetDirection())
        domain.SetOrigin(fixed.TransformIndexToPhysicalPoint([-m for m in margin]))
        mesh = [max(1, round(n * s / spec["spacing_mm"])) for n, s in zip(domain.GetSize(), domain.GetSpacing())]
        transform = sitk.BSplineTransformInitializer(domain, mesh, 3)
        bound = min(spec["amplitude_mm"], 0.4 * spec["spacing_mm"])  # cubic B-spline coefficients under 0.4 of the knot spacing: one to one
        transform.SetParameters(_seed(spec.get("seed", 2026), dataset, name, "warp").uniform(-bound, bound, transform.GetNumberOfParameters()).tolist())
        sitk.WriteTransform(transform, str(path))
    transform = sitk.ReadTransform(str(path))
    moving = sitk.ReadImage(str(folder / "moving.nii.gz"))
    outside = float(sitk.GetArrayViewFromImage(moving).min())
    sitk.WriteImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, outside, moving.GetPixelID()), str(folder / "moving.nii.gz"), True)
    for path in _moving_maps(folder):
        labels = sitk.ReadImage(str(path))
        sitk.WriteImage(sitk.Resample(labels, fixed, transform, sitk.sitkNearestNeighbor, 0, labels.GetPixelID()), str(path), True)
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
        for index in voxels[rng.choice(len(voxels), spec["points"], replace=False)]:
            x = np.array(fixed.TransformContinuousIndexToPhysicalPoint((index + rng.uniform(-0.5, 0.5, len(index))).tolist()))
            pairs[0].append(x.tolist()), pairs[1].append(_preimage(transform, x))
    for side, rows in zip(("fixed", "moving"), pairs):
        if rows:
            np.savetxt(folder / "truth" / f"{side}_landmarks.csv", rows, fmt="%.17g", delimiter=",")


def digest(path: Path) -> str:
    """sha256 of a file, or of an OME-Zarr store (large.py): one entry for its many files, over the relative path and
    sha256 of each, in order."""
    out = hashlib.sha256()
    if path.is_dir():
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            out.update(f"{file.relative_to(path).as_posix()} {digest(file)}\n".encode())
        return out.hexdigest()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            out.update(block)
    return out.hexdigest()


def checksums(dataset: str, names: list[str]) -> dict[str, str]:
    """{<case>/<file>: sha256} of the corpus files of these cases, an OME-Zarr store counted as one file."""
    out = {}
    for name in names:
        folder = root() / dataset / name
        for path in sorted(folder.rglob("*")):
            if (path.is_file() or path.name.endswith(".ome.zarr")) and ".ome.zarr" not in str(path.parent.relative_to(folder)):
                out[str(path.relative_to(root() / dataset))] = digest(path)
    return out


def build(dataset: str, source: Path, names: list[str] | None, record: bool, layout: dict | None = None,
          dev: bool = False) -> None:
    """The cases (the test cases by default) from ``source``, one folder each, named as the descriptor's layout says,
    or ``layout`` (the development pairs of a Learn2Reg task come from its training set, laid out otherwise). With
    ``record``, their checksums go into the repository: checksums.json, or checksums_development.json for ``dev``."""
    info = descriptor(dataset)
    build_one, align_one = build_case, align
    if info.get("large"):  # images too large for memory: OME-Zarr, written block by block
        from . import large
        if info.get("warp"):
            raise SystemExit(f"{dataset}: a known warp is not drawn on a large dataset yet")
        build_one, align_one = large.build_case, large.align
    for name in names or info["cases"]:
        build_one(layout or info["source"]["layout"], source / name, root() / dataset / name)
        if not info["aligned"]:
            align_one(dataset, name, root() / dataset / name, info["alignment"])
        if info.get("warp"):
            warp(dataset, name, root() / dataset / name, info["warp"])
        print(f"{dataset}/{name}", flush=True)
    if record:
        key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
        path = REPOSITORY / "datasets" / dataset / file
        path.write_text(json.dumps(checksums(dataset, info[key]), indent=1, sort_keys=True) + "\n")


def verify(dataset: str, dev: bool = False) -> bool:
    """The corpus files of the dataset's test cases, or of its development cases, against the repository's checksums."""
    key, file = ("development", "checksums_development.json") if dev else ("cases", "checksums.json")
    expected = json.loads((REPOSITORY / "datasets" / dataset / file).read_text())
    found = checksums(dataset, descriptor(dataset)[key])
    wrong = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    for key in wrong:
        print(f"{dataset}/{key}: " + ("missing" if key not in found else "not in the checksums" if key not in expected
                                      else "differs"))
    return not wrong
