"""Spinal-Multiple-Myeloma-SEG (TCIA collection, doi.org/10.7937/k4qv-hh78, version 1): one folder a patient, the
conventional CT of a dual-layer low-dose scan cropped to the spine, with its vertebrae and its lytic lesions.

    python prepare.py --pool OUT              one empty folder a patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named (TCIA patient IDs), by default the descriptor's test and
                                              development cases

The series come from TCIA's NBIA API, without an account: its listing of the collection (getSeries) and each series
as a zip (fetch.tcia_series), one folder a series in RAW. A study holds eight image series reconstructed from one
acquisition (the conventional CT, monoenergetic images at 40, 80 and 120 keV, calcium-suppressed images at four
indices) and two DICOM SEG objects, the vertebrae and the lesions; this reads the conventional CT (270 to 580 MB) and
the two SEGs. Five patients (012, 018, 023, 043, 052) have two studies: the earlier one is the patient's case, the
later one is not used. For each case:

- ct.nii.gz: the conventional CT as read, in Hounsfield units, 16 bits. Before it is written the series is checked
  to be axial, its slices evenly spaced, its values whole numbers.
- labels.nii.gz: the two SEGs on the CT's grid. 1 to 25 are the vertebrae C1 to L6 in the provider's numbering (its
  segments vertebrae_C1 ... vertebrae_L6; an L6 in three patients of the collection, none of the cases built), 26
  every lytic lesion (its segments Lesion_<n>, one a lesion, put under one label). A lesion voxel takes 26 whichever
  vertebra holds it, so a vertebra's label is the vertebra without its lesions. The SEGs name a series the collection does not list (see series_of): each frame goes to the CT slice at its
  own position, which must fall on a slice, and the SEG's rows and columns must be the CT's. A segment of another
  name, or vertebrae that skip a level, stop the script; the two patients whose table entry says a thoracic vertebra
  is missing (NO_T12: eleven thoracic vertebrae, the provider's label 19 removed) have no T12.

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

COLLECTION = "Spinal-Multiple-Myeloma-SEG"
LEVELS = [f"C{n}" for n in range(1, 8)] + [f"T{n}" for n in range(1, 13)] + [f"L{n}" for n in range(1, 7)]  # label = position + 1
LESION = len(LEVELS) + 1
NO_T12 = {"Myel_030", "Myel_077"}  # eleven thoracic vertebrae: "one Th vertebra missing - removed label 19" in the provider's table


def studies() -> dict:
    """{patient: {kind: series}} of each patient's first study: "konv" the conventional CT, "MonoE 40keV[HU]" and the
    other reconstructions under their series description, "SEG" the two segmentation objects."""
    with urllib.request.urlopen(f"{fetch.TCIA}getSeries?Collection={COLLECTION}", timeout=600) as reply:
        listing = json.load(reply)
    found = defaultdict(lambda: defaultdict(dict))
    for item in listing:
        kind = "konv" if item["SeriesDescription"].endswith("_konv") else item["SeriesDescription"]
        study = found[item["PatientID"]][item["StudyDate"], item["StudyInstanceUID"]]
        if item["Modality"] == "SEG":
            study.setdefault("SEG", []).append(item)
        else:
            assert kind not in study, (item["PatientID"], kind)
            study[kind] = item
    return {patient: by_date[min(by_date)] for patient, by_date in sorted(found.items())}


def read(folder: Path, item: dict) -> sitk.Image:
    """The series as one volume of 16-bit integers (Hounsfield units), after the checks its own headers allow."""
    uid = item["SeriesInstanceUID"]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    assert len(files) == item["ImageCount"], (uid, len(files))
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4), (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient])[2]
                  for f in files])
    assert np.allclose(z, np.arange(len(files)), atol=0.02), f"{uid}: slices unevenly spaced"
    values = sitk.GetArrayViewFromImage(image)
    assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
    return sitk.Cast(image, sitk.sitkInt16)


def segments(path: Path, image: sitk.Image, array: np.ndarray, value) -> list[str]:
    """Write the SEG's segments into ``array`` (the CT's grid), each with the label ``value`` gives its name, and
    return the names. Each frame goes to the CT slice at its position, flipped wherever its axes run against the CT's."""
    seg = pydicom.dcmread(path)
    assert seg.SegmentationType == "BINARY" and (seg.Rows, seg.Columns) == array.shape[1:], path
    names = {s.SegmentNumber: s.SegmentLabel for s in seg.SegmentSequence}
    shared = seg.SharedFunctionalGroupsSequence[0]
    iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float).reshape(2, 3)  # along a row, down a column
    between_rows, between_columns = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    sign = np.einsum("ij,ji->i", iop, np.array(image.GetDirection()).reshape(3, 3)[:, :2])
    assert np.allclose(np.abs(sign), 1, atol=1e-4) and np.allclose((between_columns, between_rows), image.GetSpacing()[:2], atol=1e-4), path
    sx, sy = (int(round(v)) for v in sign)
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        first = np.array(item.PlanePositionSequence[0].ImagePositionPatient, float)
        first += (seg.Columns - 1) * between_columns * iop[0] * (sx < 0) + (seg.Rows - 1) * between_rows * iop[1] * (sy < 0)
        index = image.TransformPhysicalPointToContinuousIndex(first.tolist())
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.02), (path, index)
        array[k][frame[::sy, ::sx] > 0] = value(names[item.SegmentIdentificationSequence[0].ReferencedSegmentNumber])
    return list(names.values())


def series_of(study: dict) -> str:
    """The series the study's SEGs name as their source. It is none of the collection's (TCIA gave the images new
    UIDs and left the SEGs' reference as it was), so the SEGs are placed by position."""
    return study["SEG"][0]["SeriesInstanceUID"]


def labels(raw: Path, patient: str, study: dict, image: sitk.Image) -> tuple[sitk.Image, list[str], int]:
    """The label map, the vertebrae it holds, and its number of lesions (the provider's segments)."""
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    files = [next(fetch.tcia_series(raw, item["SeriesInstanceUID"]).glob("*.dcm")) for item in study["SEG"]]
    kinds = {pydicom.dcmread(f, stop_before_pixels=True).SegmentSequence[0].SegmentLabel.startswith("Lesion_"): f for f in files}
    assert set(kinds) == {False, True}, files
    segments(kinds[False], image, array, lambda name: LEVELS.index(name.removeprefix("vertebrae_")) + 1)  # the vertebrae first
    lesions = segments(kinds[True], image, array, lambda name: LESION if name.startswith("Lesion_") else None)
    held = np.unique(array[(array > 0) & (array < LESION)])
    skipped = set(range(held[0], held[-1] + 1)) - set(held.tolist())
    assert skipped == ({LEVELS.index("T12") + 1} if patient in NO_T12 else set()), f"the levels skip {[LEVELS[v - 1] for v in sorted(skipped)]}"
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, [LEVELS[v - 1] for v in held], len(lesions)


def main() -> None:
    found = studies()
    if sys.argv[1] == "--pool":
        for patient in found:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        print(len(found), "patients")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    for patient in sys.argv[3:] or info["cases"] + info["development"]:
        study = found[patient]
        image = read(fetch.tcia_series(raw, study["konv"]["SeriesInstanceUID"]), study["konv"])
        label, held, lesions = labels(raw, patient, study, image)  # the checks first: a case that fails them leaves no folder
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "ct.nii.gz"), True)
        sitk.WriteImage(label, str(folder / "labels.nii.gz"), True)
        values = sitk.GetArrayViewFromImage(label)
        print(patient, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), held[0], "to", held[-1], len(held), "vertebrae,", lesions,
              "lesions,", f"{(values == LESION).sum() * np.prod(image.GetSpacing()) / 1000:.1f} mL of lesion", flush=True)


if __name__ == "__main__":
    main()
