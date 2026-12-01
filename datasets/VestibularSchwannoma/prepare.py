"""Vestibular-Schwannoma-SEG: one folder a patient, from TCIA (doi.org/10.7937/TCIA.9YTJ-5Q73).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each patient had a contrast-enhanced T1 (ceT1) and a high-resolution T2 (hrT2) in one Gamma Knife session, the head
fixed in a Leksell frame. The hrT2, whose field of view lies inside the ceT1's but for a few millimetres at its edges, is
the fixed image, the ceT1 the moving one. The two share the scanner's frame of reference. The tumour and the cochlea were drawn once, each on one of the two images, and the planning software (Leksell
GammaPlan) exported them into both through the transform it computed from the frame's fiducials.

- Labels: each image's RT structure set, 1 the tumour (the case's first structure, the one the dataset's own converter
  exports, github.com/KCL-BMEIS/VS_Seg) and 2 the cochlea, filled slice by slice on that image's grid.
- Landmarks: the points of the same two contours in the collection's contours.json, given in the frame of each image.
  Point n of one file is point n of the other carried by the frame transform, so the two files are pairs.

The collection's contour archive (Vestibular-Schwannoma-SEG-contours-Mar-2021.zip on its page, 16.7 MB) is read whole
into memory and checked against its MD5; RAW receives the series from the NBIA API, which needs no account, one folder
a series. The pool is the patients whose two series are on NBIA and whose cochlea was drawn (140 of the 242), less the
test and development patients of VestibularSchwannoma_T1T2_Syn, so that no image is in two datasets. The images are
written as NIfTI as read, nothing else changed. Needs pydicom, SimpleITK, numpy and requests.
"""
import hashlib
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
CONTOURS = "https://www.cancerimagingarchive.net/wp-content/uploads/Vestibular-Schwannoma-SEG-contours-Mar-2021.zip"
MD5 = "aec58df4bff7d70a2307a26ca8d8ae10"
HERE = Path(__file__).resolve().parent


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


def labels(rtstruct: pydicom.Dataset, image: sitk.Image, names: list[str]) -> sitk.Image:
    """The structures named, numbered 1, 2... in that order, on the image's grid."""
    number = {roi.ROIName: roi.ROINumber for roi in rtstruct.StructureSetROISequence}
    contours = {roi.ReferencedROINumber: roi.ContourSequence for roi in rtstruct.ROIContourSequence}
    label = np.zeros(image.GetSize()[::-1], np.uint8)
    for value, name in enumerate(names, 1):
        mask = np.zeros(label.shape, bool)
        for contour in contours[number[name]]:
            points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
            k = round(points[0, 2])
            assert np.allclose(points[:, 2], k, atol=0.01) and 0 <= k < label.shape[0], (name, points[0])
            fill(points[:, :2], mask[k])
        label[mask] = value
    result = sitk.GetImageFromArray(label)
    result.CopyInformation(image)
    return result


reply = _session().get(CONTOURS, timeout=600)
reply.raise_for_status()
if hashlib.md5(reply.content).hexdigest() != MD5:
    raise SystemExit("Vestibular-Schwannoma-SEG-contours-Mar-2021.zip is not the archive pinned")
archive = zipfile.ZipFile(io.BytesIO(reply.content))
structures = {}  # patient -> {"t1": [...], "t2": [...]}, each structure with its contours in that image's frame
for item in archive.namelist():
    match = re.fullmatch(r"contours/vs_gk_(\d+)_(t[12])/contours.json", item)
    if match:
        structures.setdefault(f"VS-SEG-{int(match[1]):03d}", {})[match[2]] = json.loads(archive.read(item))
with urllib.request.urlopen(f"{API}getSeries?Collection=Vestibular-Schwannoma-SEG&format=json", timeout=600) as response:
    listing = json.load(response)
on_nbia = {item["SeriesInstanceUID"] for item in listing}
rtstructs = {}
for item in listing:
    if item["Modality"] == "RTSTRUCT":
        rtstructs.setdefault(item["PatientID"], []).append(item["SeriesInstanceUID"])
synthesis = json.loads((HERE.parent / "VestibularSchwannoma_T1T2_Syn" / "dataset.json").read_text())
usable = [p for p, s in structures.items() if all(s[side][0]["MR_SeriesInstanceUID"] in on_nbia for side in s)
          and any(c["structure_name"].lower() == "cochlea" for c in s["t1"])
          and p not in synthesis["cases"] + synthesis["development"]]
if sys.argv[1] == "--pool":
    for patient in usable:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((HERE / "dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in usable:
        raise SystemExit(f"{patient}: not a case of this dataset (--pool)")
    t1, t2 = structures[patient]["t1"], structures[patient]["t2"]
    names = [t1[0]["structure_name"]] + [s["structure_name"] for s in t1 if s["structure_name"].lower() == "cochlea"]
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    points = {}
    for side, sequence, contours in (("fixed", "T2", t2), ("moving", "T1", t1)):
        uid = contours[0]["MR_SeriesInstanceUID"]
        image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid))
        sitk.WriteImage(image, str(folder / f"{side}_{sequence}.nii.gz"), True)
        rtstruct = next(d for d in (pydicom.dcmread(next(tcia_series(raw, s).glob("*.dcm"))) for s in rtstructs[patient])
                        if d.SOPInstanceUID == contours[0]["RTSTRUCT_SOPInstanceUID"])
        label = labels(rtstruct, image, names)
        sitk.WriteImage(label, str(folder / f"{side}_labels.nii.gz"), True)
        points[side] = [p for s in contours if s["structure_name"] in names for c in s["LPS_contour_points"] for p in c]
        np.savetxt(folder / f"{side}_landmarks.csv", points[side], fmt="%.17g", delimiter=",")
        voxels = np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=3)[1:].tolist()
        print(patient, sequence, image.GetSize(), image.GetSpacing(), names, voxels, len(points[side]), "points", flush=True)
    assert len(points["fixed"]) == len(points["moving"]), patient
