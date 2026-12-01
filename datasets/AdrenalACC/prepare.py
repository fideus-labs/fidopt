"""Adrenal-ACC-Ki67-Seg: one folder a patient, from TCIA (doi.org/10.7937/1FPG-VM46, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the collection's 53 patients, listed by the NBIA API. Each of them has one DICOM SEG (dcmqi) with one
segment, "Mass", the adrenocortical carcinoma, on one of the CT series of the examination before the resection: the
contrast-enhanced one the tumour was outlined on. The other series of the patient (the phases without contrast and the
delayed ones, 124 CT series in all) carry no outline and are not read.

The series come from the NBIA API, which needs no account, one folder a series in RAW: the SEG, then the CT it
refers to. In each patient folder of OUT:

- image.nii.gz: the CT as read, in Hounsfield units, 16 bits. A series that is not axial or whose slices are unevenly
  spaced stops the script, but for one known series (UNEVEN).
- labels.nii.gz: the SEG's segment on the CT's grid, 1 in the tumour and 0 elsewhere. The SEG's frames share the CT's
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
from fetch import TCIA, tcia_series

AXIAL = [1, 0, 0, 0, 1, 0]
UNEVEN = "1.3.6.1.4.1.14519.5.2.1.103310515724002770549446417056585795100"  # the CT of Adrenal_Ki67_Seg_014

with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Adrenal-ACC-Ki67-Seg&format=json", timeout=600) as response:
    series = {item["SeriesInstanceUID"]: item for item in json.load(response)}
segs = {item["PatientID"]: uid for uid, item in series.items() if item["Modality"] == "SEG"}
pool = sorted(segs)
assert len(pool) == 53 == sum(item["Modality"] == "SEG" for item in series.values()), "not one SEG a patient: the collection changed"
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
    # Adrenal_Ki67_Seg_014 joins two acquisitions that overlap by one slice (-490.5 and -490 mm, about 100 mm
    # under the tumour): ITK stacks the 58 slices at the 5 mm of the first two, as the provider's tools did for the
    # outline, so the image holds that level twice and the slices above it are written about 5 mm from their own position
    assert (steps > 0).all() and (uid == UNEVEN or np.ptp(steps) < 1e-2), f"{uid}: slices not evenly spaced {np.unique(steps.round(3))}"
    image = sitk.ReadImage(files)
    image.SetSpacing((*image.GetSpacing()[:2], float(steps[0])))  # ITK gives the uneven series its mean step
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image


def labels(seg: pydicom.Dataset, image: sitk.Image) -> tuple[sitk.Image, int]:
    """The tumour on the CT's grid, and the number of SEG frames."""
    assert seg.SegmentationType == "BINARY" and [s.SegmentLabel for s in seg.SegmentSequence] == ["Mass"]
    shared = seg.SharedFunctionalGroupsSequence[0]
    assert np.allclose(shared.PlaneOrientationSequence[0].ImageOrientationPatient, AXIAL, atol=1e-4)
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing][::-1], image.GetSpacing()[:2], atol=1e-4)
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        index = image.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.02) and 0 <= k < len(array) and frame.shape == array.shape[1:], index
        array[k][frame > 0] = 1
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, len(frames)


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pool:
        raise SystemExit(f"{name}: not a patient of the collection (--pool)")
    seg = pydicom.dcmread(next(tcia_series(raw, segs[name]).glob("*.dcm")))
    (reference,) = seg.ReferencedSeriesSequence
    about = series[reference.SeriesInstanceUID]
    assert about["PatientID"] == name and about["Modality"] == "CT", name
    image = ct(reference.SeriesInstanceUID)
    tumour, frames = labels(seg, image)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(tumour, str(folder / "labels.nii.gz"), True)
    pieces = sitk.ConnectedComponentImageFilter()
    pieces.Execute(tumour)
    voxels = int(sitk.GetArrayViewFromImage(tumour).sum())
    assert voxels, f"{name}: an empty SEG"
    print(name, about.get("Manufacturer"), about.get("ManufacturerModelName"), repr(about.get("SeriesDescription")), image.GetSize(),
          [round(s, 4) for s in image.GetSpacing()], frames, "frames,", voxels, "voxels,",
          round(voxels * np.prod(image.GetSpacing()) / 1000, 1), "ml,", pieces.GetObjectCount(), "pieces", flush=True)
