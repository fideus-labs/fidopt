"""FDG-PET-CT-Lesions (autoPET): one folder a study, from TCIA (doi.org/10.7937/gkr0-xv29).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the organs on the CT, and the label map

Each study is one whole-body FDG-PET/CT session on one Siemens Biograph mCT: a CT, the attenuation-corrected PET and
the lesions drawn on the PET (a DICOM SEG on the PET's grid). The CT is the fixed image, the PET the moving one. A case
is named after the patient and the study date, since some patients have two studies. Every study of the collection
holds the three series, so none is left out.

RAW receives the series from the NBIA API, which needs no account (the defaced images, CC BY 4.0), one folder a series.
The pool is the collection's 1,014 studies, as the API lists them. In each case folder of OUT:

- fixed_CT.nii.gz: the CT as read, in Hounsfield units.
- moving_PET.nii.gz: the PET as read, in Bq/mL (each slice's rescale slope applied by the reader), stored as float32.
  The files do not give SUV; the tags it needs (weight, dose, injection time) stay in the DICOM headers.
- lesions.nii.gz: the SEG's lesion segment, 1 inside, on the PET's grid; each frame goes to the PET slice at its
  position. A negative study's SEG is empty.

The second step runs TotalSegmentator (task total, through ../segment.py, its KonfAI app) on each CT, written as
organs_labels.nii.gz, and writes labels.nii.gz on the CT's grid: TotalSegmentator's 24 organ classes (its "organs"
part, numbered as TotalSegmentator numbers them, 1 to 24), and over them the lesions as label 100, carried onto the CT's
grid by nearest neighbour through the scanner's frame. The corpus gives that one map to both images, and the known
deformation carries the moving one. Needs pydicom, SimpleITK, numpy and requests, and konfai-apps for the second step.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
ORGANS = range(1, 25)  # TotalSegmentator's class_map_part_organs, spleen to kidney_cyst_right
LESION = 100


def read(folder: Path, uid: str) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid))


def lesions(seg_folder: Path, pet: sitk.Image, pet_uid: str) -> sitk.Image:
    """Each frame of the SEG onto the PET slice at its position. Some SEGs store their rows bottom up (column direction
    -y): a frame is flipped wherever its axes run against the PET's, so that it lands where its position says."""
    import pydicom
    seg = pydicom.dcmread(next(seg_folder.glob("*.dcm")))
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == pet_uid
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


def studies() -> dict[str, dict[str, str]]:
    """Each study of the collection, {modality: series UID}, as the NBIA API lists them."""
    with urllib.request.urlopen(f"{API}getSeries?Collection=FDG-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    found = {}
    for item in listing:
        found.setdefault(f"{item['PatientID']}_{item['StudyDate'][:10]}", {})[item["Modality"]] = item["SeriesInstanceUID"]
    return found


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    listed = studies()
    for name in names:
        uids, folder = listed[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        ct = read(tcia_series(raw, uids["CT"]), uids["CT"])
        sitk.WriteImage(ct, str(folder / "fixed_CT.nii.gz"), True)
        pet = sitk.Cast(read(tcia_series(raw, uids["PT"]), uids["PT"]), sitk.sitkFloat32)
        sitk.WriteImage(pet, str(folder / "moving_PET.nii.gz"), True)
        mask = lesions(tcia_series(raw, uids["SEG"]), pet, uids["PT"])
        sitk.WriteImage(mask, str(folder / "lesions.nii.gz"), True)
        print(name, ct.GetSize(), ct.GetSpacing(), pet.GetSize(), pet.GetSpacing(), int(sitk.GetArrayViewFromImage(mask).sum()), "lesion voxels", flush=True)


def labels(out: Path, names: list[str]) -> None:
    """The label maps of the cases from TotalSegmentator's organs on their CT, organs_labels.nii.gz."""
    for name in names:
        organs = sitk.ReadImage(str(out / name / "organs_labels.nii.gz"))
        array = sitk.GetArrayFromImage(organs)
        array[~np.isin(array, ORGANS)] = 0
        lesion = sitk.Resample(sitk.ReadImage(str(out / name / "lesions.nii.gz")), organs, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        array[sitk.GetArrayViewFromImage(lesion) > 0] = LESION
        image = sitk.GetImageFromArray(array.astype(np.uint8))
        image.CopyInformation(organs)
        sitk.WriteImage(image, str(out / name / "labels.nii.gz"), True)
        print(name, sorted(np.unique(array).tolist()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        from segment import labels as organs
        labels(*organs(Path(__file__).resolve().parent, "total", {"organs": "fixed_CT.nii.gz"}))
    elif sys.argv[1] == "--pool":
        for name in studies():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
