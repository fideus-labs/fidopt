"""4D-Lung, the tumour and the involved lymph nodes on the fan-beam CT: one folder a case, from TCIA
(doi.org/10.7937/K9/TCIA.2016.ELN8YGLE).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

cases.json names each case's two series: one respiratory phase of a 4D fan-beam CT and the structure set the
radiation oncologist drew on that phase. They come from the NBIA API, which needs no account, one folder a series in
RAW. The ten patients are those L2R_ThoraxCBCT does not hold (it holds 100, 101, 102, 105, 108, 109, 110, 111, 114 and
117, matched by image); put in the order of sha256("2026:4D-Lung:<patient>"), the first five (106, 112, 113, 116, 119)
give the test cases and the last five (103, 104, 107, 115, 118) the development cases. A patient gives two cases: the
50% phase of the first and of the last 4D-CT that has structure sets, or, when one 4D-CT only has them (103, 104,
106), its 0% and 50% phases. The pool is the 20 cases cases.json names. Each folder gets:

- CT.nii.gz, the phase as read, in 16-bit integers (Hounsfield units);
- labels.nii.gz, the contours filled slice by slice on the CT's grid, a contour inside another being a hole:
  1 the tumour (Tumor), 2 the lymph nodes (LN and LN2). Where the two share a voxel the nodes keep it.

The structure sets also hold, and this leaves out: one vertebra and the carina, drawn as reference marks; the
fiducial markers; and the lungs, heart, oesophagus and cord, drawn on some 0% phases only.

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

LABELS = {"Tumor": 1, "LN": 2, "LN2": 2}


def fill(polygon: np.ndarray, mask: np.ndarray) -> None:
    """Flip the pixels of a slice whose centres lie inside the polygon (i, j): a contour inside another is a hole."""
    lo = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(polygon.max(0)).astype(int) + 1, mask.shape[::-1])
    j, i = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    x, y = i.reshape(-1, 1), j.reshape(-1, 1)
    x0, y0 = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    mask[lo[1]:hi[1], lo[0]:hi[0]] ^= (crossings.sum(1) % 2 == 1).reshape(j.shape)


def labels(rtstruct: pydicom.Dataset, image: sitk.Image) -> sitk.Image:
    names = {roi.ROINumber: re.sub(r"_ ?c\d\d$", "", roi.ROIName) for roi in rtstruct.StructureSetROISequence}  # Tumor_c50
    label = np.zeros(image.GetSize()[::-1], np.uint8)
    for value in (1, 2):
        mask = np.zeros(label.shape, bool)
        for roi in rtstruct.ROIContourSequence:
            if LABELS.get(names[roi.ReferencedROINumber]) == value:
                for contour in getattr(roi, "ContourSequence", []):
                    points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
                    k = round(points[0, 2])
                    assert np.allclose(points[:, 2], k, atol=0.01) and 0 <= k < label.shape[0], (names[roi.ReferencedROINumber], points[0])
                    fill(points[:, :2], mask[k])
        label[mask] = value
    result = sitk.GetImageFromArray(label)
    result.CopyInformation(image)
    return result


if __name__ == "__main__":
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    if sys.argv[1] == "--pool":
        for name in cases:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, cases[name]["ct"]))), sitk.sitkInt16)
        label = labels(pydicom.dcmread(next(tcia_series(raw, cases[name]["rtstruct"]).glob("*.dcm"))), image)
        sitk.WriteImage(image, str(folder / "CT.nii.gz"), True)
        sitk.WriteImage(label, str(folder / "labels.nii.gz"), True)
        print(name, image.GetSize(), image.GetSpacing(), np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=3)[1:].tolist(), flush=True)
