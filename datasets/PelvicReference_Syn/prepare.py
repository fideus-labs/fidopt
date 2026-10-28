"""Pelvic-Reference-Data, CBCT to CT: one folder a patient, from the TCIA collection (doi.org/10.7937/TCIA.2019.WOSKQ5OO).

    python prepare.py DICOM OUT      (SimpleITK, numpy)

DICOM holds the patients' series, each in its own folder at any depth: the TCIA Data Retriever's tree, or the zips of
services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID=... unpacked one a folder (no
account). A patient has two series, both of modality CT: the planning CT (Philips) and the treatment CBCT (Elekta),
told apart by the manufacturer (patient 016's CT is named "New_CBCT").

The cases are the patients with a transform in transforms/ (the test and development cases); 036 and 048 were drawn
and left out, their registrations having failed (the descriptor's notes give the numbers). Each transform was made
once by the corpus, the CT fixed and the CBCT moving, and is applied here, never computed again: transforms/<case>.npz
holds the box of the CT's grid the CBCT's field of view reaches (start and size, in voxels) and the transform as the
registration composed it, a CT point x going to the CBCT point outer(bspline(inner(x))): inner, the registration's
rigid stage, and outer, the rigid start it began from (each a matrix and a translation), and the cubic B-spline
between them (its grid, and its coefficients in mm, kept as float32). Each case folder gets:

- CT.nii.gz, the target: the planning CT cut to the box, its voxels untouched (16-bit, Hounsfield units);
- CBCT.nii.gz, the image: the CBCT resampled onto that box through the transform, linearly, -1024 outside it;
- mask.nii.gz: the CT's body (above -500 HU, opened by 2 mm in the slice so that the couch comes apart, its largest
  component, each slice's holes filled) inside the CBCT's field of view carried by the same transform (nearest
  neighbour). The field of view is read from the CBCT itself: on each slice, the disc about the image centre that
  reaches its farthest voxel not at -1024, a cylinder 41 cm across whose end slices narrow to a few centimetres.
"""
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PAD = -1024  # the CBCT's value outside its reconstruction (air inside it can read the same)


def series(folder: Path) -> dict[str, dict[str, list[str]]]:
    """{patient: {"CT": files, "CBCT": files}} of every series under the folder."""
    found = {}
    for directory, _, files in os.walk(folder):
        if any(f.endswith(".dcm") for f in files):
            names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(directory)
            header = sitk.ImageFileReader()
            header.SetFileName(names[0])
            header.ReadImageInformation()
            kind = "CBCT" if header.GetMetaData("0008|0070").upper().startswith("ELEKTA") else "CT"
            found.setdefault(header.GetMetaData("0010|0020").strip(), {})[kind] = names
    return found


def field_of_view(cbct: sitk.Image) -> sitk.Image:
    """The CBCT's reconstructed region, slice by slice."""
    values = sitk.GetArrayViewFromImage(cbct)  # z, y, x
    y, x = np.mgrid[:values.shape[1], :values.shape[2]]
    radius = np.hypot(x - (values.shape[2] - 1) / 2, y - (values.shape[1] - 1) / 2)
    disc = np.zeros(values.shape, np.uint8)
    for k, plane in enumerate(values):
        if (plane != PAD).any():
            disc[k] = radius <= radius[plane != PAD].max()
    out = sitk.GetImageFromArray(disc)
    out.CopyInformation(cbct)
    return out


def body(ct: sitk.Image) -> sitk.Image:
    """The CT's body."""
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [2, 2, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def affine(values: np.ndarray) -> sitk.AffineTransform:
    out = sitk.AffineTransform(3)
    out.SetMatrix(values[:9].tolist())
    out.SetTranslation(values[9:].tolist())
    return out


def transform(saved: dict) -> sitk.Transform:
    """The saved transform, a CT point x to its CBCT point outer(bspline(inner(x)))."""
    bspline = sitk.BSplineTransform(3, 3)
    bspline.SetFixedParameters(saved["grid"].tolist())
    bspline.SetParameters(saved["coefficients"].astype(float).tolist())
    return sitk.CompositeTransform([affine(saved["outer"]), bspline, affine(saved["inner"])])  # the last one first


def case(files: dict[str, list[str]], saved: Path, out: Path) -> None:
    ct, cbct = (sitk.ReadImage(files[kind], sitk.sitkInt16) for kind in ("CT", "CBCT"))
    keep = np.load(saved)
    box = keep["box"].tolist()
    target = sitk.RegionOfInterest(ct, box[3:], box[:3])
    to_cbct = transform(keep)
    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(target, str(out / "CT.nii.gz"), True)
    sitk.WriteImage(sitk.Resample(cbct, target, to_cbct, sitk.sitkLinear, PAD, sitk.sitkInt16), str(out / "CBCT.nii.gz"), True)
    reach = sitk.Resample(field_of_view(cbct), target, to_cbct, sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(body(target) & reach, str(out / "mask.nii.gz"), True)


if __name__ == "__main__":
    dicom, out = Path(sys.argv[1]), Path(sys.argv[2])
    found = series(dicom)
    for saved in sorted((Path(__file__).resolve().parent / "transforms").glob("*.npz")):
        if saved.stem in found:
            case(found[saved.stem], saved, out / saved.stem)
            print(saved.stem, flush=True)
        else:
            print(f"{saved.stem}: not in {dicom}", flush=True)
