"""Vestibular-Schwannoma-MC-RC: one folder a patient, from TCIA (doi.org/10.7937/hrzh-2n82).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The collection holds up to three MR examinations of each of 160 patients with a vestibular schwannoma (the first, the
central and the last of their follow-up), each with a contrast-enhanced T1, a T2 or both, and one mask of the tumour an
examination, drawn on the T2 wherever the examination has one. A case is a patient: the T2 of the first examination
whose T2 mask the archive holds, and that mask.

The collection's segmentation archive, VS-MC-RC-Segmentations_with_pathname_spreadsheet-Release2023.zip (3.4 MB, read
from RAW when it is there, else from its URL by HTTP ranges), has a spreadsheet that names the series each mask was
drawn on; RAW receives the series from the NBIA API, which needs no account (version 2, CC BY 4.0), one folder a series.
The pool is the 71 patients whose ID begins with VS-MC-RC- and who have a T2 mask in the archive. Left out:

- the 58 patients whose ID begins with VS-SEG-: they are patients of Vestibular-Schwannoma-SEG (the corpus's
  VestibularSchwannoma), and 8 of their series are in both collections;
- the patients without a T2 mask in the archive: the archive holds the masks of 301 of the 427 examinations, none of
  the 126 examinations the collection released in its version 2 (36 patients have none), and a patient whose
  examinations have a T1 only has no T2.

In each patient folder of OUT:

- T2.nii.gz: the series as read by SimpleITK (GDCM), its values unchanged. Slices of two orientations or unevenly
  spaced stop the script.
- labels.nii.gz: the mask, 1 the tumour, 0 elsewhere, as 8-bit integers (the archive's NIfTI holds 0 and 1 as 64-bit
  floats or 16-bit integers). The archive stores a mask's axes in another order than its series' (LAS on the 20
  cases built: the order of the rows reversed, and on a coronal series the slice axis second): the mask is brought to
  the image's order of axes, must then lie on the image's grid voxel for voxel, and is written with the image's
  header.

Needs pydicom, SimpleITK, numpy and requests.
"""
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

ARCHIVE = "VS-MC-RC-Segmentations_with_pathname_spreadsheet-Release2023"
URL = f"https://www.cancerimagingarchive.net/wp-content/uploads/{ARCHIVE}.zip"
MASKS = f"{ARCHIVE}/VS-MC-RC segmentations-NIfTI-Release 2023/"


def t2(folder: Path, uid: str) -> sitk.Image:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    axes = {tuple(np.round(np.array(h.ImageOrientationPatient, float), 4)) for h in headers}
    assert len(axes) == 1, f"{uid}: slices of {len(axes)} orientations"
    row, column = np.array(next(iter(axes))).reshape(2, 3)
    steps = np.diff(sorted(np.dot(np.array(h.ImagePositionPatient, float), np.cross(row, column)) for h in headers))
    assert len(files) == 1 or ((steps > 0).all() and np.ptp(steps) < 1e-2), f"{uid}: slices unevenly spaced, {steps}"
    return sitk.ReadImage(files)


def mask(path: Path, image: sitk.Image) -> sitk.Image:
    """The mask in the image's order of axes, on its grid voxel for voxel, as 0 and 1 in 8-bit integers."""
    found = sitk.DICOMOrient(sitk.ReadImage(str(path)), sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(image.GetDirection()))
    spacing = np.array(image.GetSpacing())
    assert found.GetSize() == image.GetSize() and np.allclose(found.GetSpacing(), spacing, rtol=1e-3) \
        and np.allclose(found.GetDirection(), image.GetDirection(), atol=1e-3) \
        and np.allclose(found.GetOrigin(), image.GetOrigin(), atol=0.05 * spacing.min()), \
        f"{path}: not on the image's grid, {found.GetSize()} {found.GetSpacing()} {found.GetOrigin()} {found.GetDirection()}"
    values = sitk.GetArrayFromImage(found)
    assert set(np.unique(values)) == {0, 1}, f"{path}: values {np.unique(values)}"
    out = sitk.GetImageFromArray(values.astype(np.uint8))
    out.CopyInformation(image)
    return out


def main() -> None:
    local = Path(sys.argv[1]) / f"{ARCHIVE}.zip"
    archive = open_zip(local if local.exists() else URL)
    held = {n[len(MASKS):] for n in archive.namelist() if n.startswith(MASKS) and n.endswith(".nii.gz")}
    sheet = csv.DictReader(io.StringIO(archive.read(f"{ARCHIVE}/Vestibular-Schwannoma-MC-RC_NIfTI-segmentation-info3.csv").decode("utf-8-sig")))
    first = {}  # patient -> the row of the T2 of its first examination with a T2 mask; the mask's path holds its date
    for row in sheet:
        path = row["SegmentationPath"]
        if row["patient_id"].startswith("VS-MC-RC-") and path in held and path.endswith("/seg_T2.nii.gz"):
            if row["patient_id"] not in first or path < first[row["patient_id"]]["SegmentationPath"]:
                first[row["patient_id"]] = row
    if sys.argv[1] == "--pool":
        for name in first:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    with tempfile.TemporaryDirectory() as work:
        for name in sys.argv[3:] or info["cases"] + info["development"]:
            if name not in first:
                raise SystemExit(f"{name}: not a case of this dataset (--pool)")
            row, folder = first[name], out / name
            image = t2(tcia_series(raw, row["series_instance_uid"]), row["series_instance_uid"])
            path = Path(work) / "mask.nii.gz"
            path.write_bytes(archive.read(MASKS + row["SegmentationPath"]))
            tumour = mask(path, image)  # the checks first: a case that fails them leaves no folder
            folder.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(image, str(folder / "T2.nii.gz"), True)
            sitk.WriteImage(tumour, str(folder / "labels.nii.gz"), True)
            ml = int(sitk.GetArrayViewFromImage(tumour).sum()) * np.prod(image.GetSpacing()) / 1000
            print(name, row["SegmentationPath"].split("/")[1], row["series_description"].strip(), image.GetSize(),
                  np.round(image.GetSpacing(), 3).tolist(), image.GetPixelIDTypeAsString(), f"{ml:.3f} ml", flush=True)


if __name__ == "__main__":
    main()
