"""Mediastinal-Lymph-Node-SEG: one folder a patient, from TCIA (doi.org/10.7937/QVAZ-JA09, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 513 patients has one contrast-enhanced chest CT, from the baseline of an oncology clinical trial, and one
DICOM SEG on it (dcmqi's conversion of the 3D Slicer segmentation) with one segment, "Mediastinal lymph node". The
SEG's series description says how far the annotation goes: "Fully Annotated" on 120 patients, the validation and test
cases of the LNQ2023 challenge, where every abnormal mediastinal node was drawn, and "Partially Annotated" on 393, its
training cases, where only the nodes a trial followed were. Only the 120 are cases here: --pool lists them from the
NBIA API.

The series come from the NBIA API, which needs no account, one folder a series in RAW: the SEG, then the CT it
refers to. In each patient folder of OUT:

- image.nii.gz: the CT as read, in Hounsfield units, 16 bits. A series that is not axial or whose slices are unevenly
  spaced stops the script.
- labels.nii.gz: the SEG's segment on the CT's grid, 1 in a node and 0 elsewhere. The SEG's frames share the CT's
  axes and pixel size, and each goes to the CT slice at its position: a frame off the CT's slices stops the script.

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
AXIAL = [1, 0, 0, 0, 1, 0]

with urllib.request.urlopen(f"{API}getSeries?Collection=Mediastinal-Lymph-Node-SEG&format=json", timeout=600) as response:
    series = {(item["PatientID"], item["Modality"]): item for item in json.load(response)}
pool = sorted(p for (p, modality), item in series.items() if modality == "SEG" and item.get("SeriesDescription") == "Fully Annotated")
assert len(pool) == 120, f"{len(pool)} fully annotated SEGs, not 120: the collection changed"
if sys.argv[1] == "--pool":
    for name in pool:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def ct(uid: str) -> sitk.Image:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert all(np.allclose(h.ImageOrientationPatient, AXIAL, atol=1e-4) for h in headers), f"{uid}: not axial"
    steps = np.diff([float(h.ImagePositionPatient[2]) for h in headers])
    assert (steps > 0).all() and np.ptp(steps) < 1e-3, f"{uid}: slices not evenly spaced"
    image = sitk.ReadImage(files)
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image


def labels(seg: pydicom.Dataset, image: sitk.Image) -> tuple[sitk.Image, int]:
    """The nodes on the CT's grid, and the number of SEG frames."""
    assert seg.SegmentationType == "BINARY" and [s.SegmentLabel for s in seg.SegmentSequence] == ["Mediastinal lymph node"]
    shared = seg.SharedFunctionalGroupsSequence[0]
    assert np.allclose(shared.PlaneOrientationSequence[0].ImageOrientationPatient, AXIAL, atol=1e-4)
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing][::-1], image.GetSpacing()[:2], atol=1e-4)
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        index = image.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < len(array) and frame.shape == array.shape[1:], index
        array[k][frame > 0] = 1
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, len(frames)


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pool:
        raise SystemExit(f"{name}: not a case, its SEG is not fully annotated (--pool)")
    seg = pydicom.dcmread(next(tcia_series(raw, series[name, "SEG"]["SeriesInstanceUID"]).glob("*.dcm")))
    (reference,) = seg.ReferencedSeriesSequence
    assert reference.SeriesInstanceUID == series[name, "CT"]["SeriesInstanceUID"], name
    image = ct(reference.SeriesInstanceUID)
    nodes, frames = labels(seg, image)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(nodes, str(folder / "labels.nii.gz"), True)
    pieces = sitk.ConnectedComponentImageFilter()
    pieces.Execute(nodes)
    voxels = int(sitk.GetArrayViewFromImage(nodes).sum())
    print(name, image.GetSize(), [round(s, 4) for s in image.GetSpacing()], frames, "frames,", voxels, "voxels,",
          round(voxels * np.prod(image.GetSpacing()) / 1000, 1), "ml,", pieces.GetObjectCount(), "pieces", flush=True)
