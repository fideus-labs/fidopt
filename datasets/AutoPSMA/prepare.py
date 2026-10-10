"""PSMA-PET-CT-Lesions (autoPET III and IV): one folder a study, from TCIA (doi.org/10.7937/r7ep-3x37).

    python prepare.py RAW OUT [CASE ...]                         the images and the lesions
    TOTALSEG/venv/bin/python prepare.py --labels OUT CASE ...    then the organs on the CT, and the two label maps

Each study is one whole-body PSMA-PET/CT session on one of three scanners (Siemens Biograph mCT Flow 20, Siemens
Biograph 64-4R TruePoint, GE Discovery 690): a CT, the attenuation-corrected PET and the lesions drawn on the PET (a
DICOM SEG on the PET's grid, holding only the slices with a lesion). The CT is the fixed image, the PET the moving one.
A case is named after the patient and the study date, since some patients have several studies. Every study of the
collection holds the three series, so none is left out.

RAW receives the series from the NBIA API, which needs no account (the collection's version 2, CC BY 4.0), one folder a
series; the cases are all the studies, or the ones named. In each case folder of OUT:

- fixed_CT.nii.gz: the CT as read, in Hounsfield units, with one change: the GE scanner's files fill the voxels around
  the reconstructed circle with -3024, which become air (-1024), as on the Siemens files. Left as they were, the
  corpus's foreground (the CT's Otsu threshold) would take that circle for the body, and more than half the points
  drawn in it would sit in air.
- moving_PET.nii.gz: the PET as read, in Bq/mL (each slice's rescale slope applied by the reader), stored as float32.
  The files do not give SUV; the tags it needs (weight, dose, injection time) stay in the DICOM headers.
- lesions.nii.gz: the SEG's one segment, 1 inside, on the PET's grid; each frame goes to the PET slice at its position.
  A study without a lesion gives an empty map.

The second step runs TotalSegmentator (task total, through ../segment.py, on the GPU) on each CT, written as
organs_labels.nii.gz, and writes on the CT's grid:

- labels.nii.gz: TotalSegmentator's 24 organ classes (its "organs" part, numbered as TotalSegmentator numbers them,
  1 to 24), the other classes set to 0.
- lesions_CT.nii.gz: lesions.nii.gz carried onto the CT's grid by nearest neighbour through the scanner's frame.

The corpus gives each map to both images, and the known deformation carries the moving ones. TotalSegmentator took up to
15 GB of memory on the 13 CTs built (a 10 GB cap stopped it on the first). Needs pydicom, SimpleITK and numpy (the
TotalSegmentator environment has them).
"""
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
ORGANS = range(1, 25)  # TotalSegmentator's class_map_part_organs, spleen to kidney_cyst_right
PADDING = -3024  # the GE CTs' value around the reconstructed circle (stored 0 under their rescale intercept)


def series(raw: Path, uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        archive = raw / f"{uid}.zip"
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 24)
        part = raw / f"{uid}.part"  # not with_suffix: a UID's last dotted group is no suffix
        zipfile.ZipFile(archive).extractall(part)
        part.rename(folder)
        archive.unlink()
    return folder


def read(folder: Path, uid: str) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid))


def lesions(seg_folder: Path, pet: sitk.Image, pet_uid: str) -> sitk.Image:
    """Each frame of the SEG onto the PET slice at its position, flipped wherever its axes run against the PET's, so
    that it lands where its position says."""
    import pydicom
    seg = pydicom.dcmread(next(seg_folder.glob("*.dcm")))
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == pet_uid and len(seg.SegmentSequence) == 1
    shared = seg.SharedFunctionalGroupsSequence[0]
    iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float).reshape(2, 3)  # along a row, down a column
    between_rows, between_columns = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    sign = np.einsum("ij,ji->i", iop, np.array(pet.GetDirection()).reshape(3, 3)[:, :2])
    assert np.allclose(np.abs(sign), 1, atol=1e-4) and np.allclose((between_columns, between_rows), pet.GetSpacing()[:2], atol=1e-4)
    sx, sy = (int(round(v)) for v in sign)
    mask = np.zeros(pet.GetSize()[::-1], np.uint8)
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        first = np.array(item.PlanePositionSequence[0].ImagePositionPatient, float)
        first += (seg.Columns - 1) * between_columns * iop[0] * (sx < 0) + (seg.Rows - 1) * between_rows * iop[1] * (sy < 0)
        index = pet.TransformPhysicalPointToContinuousIndex(first.tolist())
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and frame.shape == mask.shape[1:], index
        mask[k] |= frame[::sy, ::sx].astype(np.uint8)
    image = sitk.GetImageFromArray(mask)
    image.CopyInformation(pet)
    return image


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    with urllib.request.urlopen(f"{API}getSeries?Collection=PSMA-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    studies = {}
    for item in listing:
        studies.setdefault(f"{item['PatientID']}_{item['StudyDate'][:10]}", {})[item["Modality"]] = item["SeriesInstanceUID"]
    for name in names or sorted(studies):
        uids, folder = studies[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        ct = read(series(raw, uids["CT"]), uids["CT"])
        ct = sitk.Mask(ct, ct != PADDING, -1024)  # outside the GE scanner's reconstructed circle: air
        sitk.WriteImage(ct, str(folder / "fixed_CT.nii.gz"), True)
        pet = sitk.Cast(read(series(raw, uids["PT"]), uids["PT"]), sitk.sitkFloat32)
        sitk.WriteImage(pet, str(folder / "moving_PET.nii.gz"), True)
        mask = lesions(series(raw, uids["SEG"]), pet, uids["PT"])
        sitk.WriteImage(mask, str(folder / "lesions.nii.gz"), True)
        print(name, ct.GetSize(), ct.GetSpacing(), pet.GetSize(), pet.GetSpacing(), int(sitk.GetArrayViewFromImage(mask).sum()), "lesion voxels", flush=True)


def labels(out: Path, names: list[str]) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from segment import main as segment
    segment("total", out, {"organs": "fixed_CT.nii.gz"}, names)
    for name in names:
        organs = sitk.ReadImage(str(out / name / "organs_labels.nii.gz"))
        array = sitk.GetArrayFromImage(organs)
        array[~np.isin(array, ORGANS)] = 0
        image = sitk.GetImageFromArray(array.astype(np.uint8))
        image.CopyInformation(organs)
        sitk.WriteImage(image, str(out / name / "labels.nii.gz"), True)
        lesion = sitk.Resample(sitk.ReadImage(str(out / name / "lesions.nii.gz")), organs, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        sitk.WriteImage(sitk.Cast(lesion, sitk.sitkUInt8), str(out / name / "lesions_CT.nii.gz"), True)
        print(name, sorted(np.unique(array).tolist()), int(sitk.GetArrayViewFromImage(lesion).sum()), "lesion voxels on the CT", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    if sys.argv[1] == "--labels":
        labels(Path(sys.argv[2]), sys.argv[3:])
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
