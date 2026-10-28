"""Duke-Breast-Cancer-MRI, 3D breast, fibroglandular tissue and vessel segmentations (TCIA, doi.org/10.7937/TCIA.e3sv-re93,
CC BY-NC 4.0): one folder a patient, the fat-saturated T1-weighted series before contrast and its three tissues.

    python prepare.py --pin MAPPING RAW  source.json, from the provider's file path mapping table
    python prepare.py --pool OUT         one empty folder a segmented patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...] the cases named, by default the descriptor's test and development cases

RAW holds the supplement "3D Breast and FGT MRI Segmentations" as its package delivers it ("PKG -
Duke-Breast-Cancer-MRI-Supplement-v3"): "Download" on the collection's page is an IBM Aspera faspex public link, no
account, which IBM's free ascp or ascli receives whole (42 MB). Its .sums file, pinned here by its SHA-256, holds the
MD5 of every mask, checked here. For each of its 100 patients it holds Segmentation_<patient>_Breast.seg.nrrd (the breast) and
Segmentation_<patient>_Dense_and_Vessels.seg.nrrd (the fibroglandular tissue, "Dense", and the vessels), 3D Slicer
segmentations whose header names each segment's value and layer.

The provider's mapping table (Breast-Cancer-MRI-filepath_filename-mapping.xlsx on the collection's page, 51,952,623
bytes, ETag "318bbef-6053e667e6321") names each DICOM file's sequence; source.json pins, for each of the 100 patients,
the series of its "pre" files (the fat-saturated gradient echo T1 before contrast), their number and the SHA-256 of
their sorted SOP Instance UIDs; --pin writes it (it needs openpyxl). RAW also receives that series from the NBIA API,
which needs no account, one folder a series, checked against its pin.

- image.nii.gz: the pre series read by SimpleITK (GDCM), values unchanged;
- labels.nii.gz, on its grid (the masks lie on it voxel for voxel, or the case stops): 1 the breast outside the
  fibroglandular tissue and the vessels, 2 the fibroglandular tissue, 3 the vessels (where a layered file lets the
  two overlap, the vessels).

Needs pydicom, SimpleITK, numpy and requests.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

here = Path(__file__).parent
SOURCE = here / "source.json"
PACKAGE = "PKG - Duke-Breast-Cancer-MRI-Supplement-v3"
MASKS = f"{PACKAGE}/Duke-Breast-Cancer-MRI-Supplement-v3/Segmentation_Masks_NRRD"
SUMS = f"{PACKAGE}/Duke-Breast-Cancer-MRI_3D_Breast_and_FGT_MRI_Segmentations.sums"
SUMS_SHA256 = "2ee19d363b12229374ef682ad0dfbfdfed6f7c8f3e22e72ea8e3fe1ed8a72f8d"  # 32,987 bytes, 200 masks


def digest(uids) -> str:
    return hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest()


def series(raw: Path, pin: dict) -> sitk.Image:
    folder = tcia_series(raw, pin["series"])
    heads = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in folder.glob("*.dcm")}
    if len(heads) != pin["files"] or digest(h.SOPInstanceUID for h in heads.values()) != pin["sop_uids_sha256"]:
        raise SystemExit(f"{pin['series']}: not the series pinned")
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder)))


def segments(path: Path, sums: dict) -> dict:
    """Each segment of a 3D Slicer .seg.nrrd by name: a boolean array (z, y, x), its value read in its layer."""
    if hashlib.md5(path.read_bytes()).hexdigest() != sums[path.name]:
        raise SystemExit(f"{path}: MD5 differs from the package's .sums")
    image = sitk.ReadImage(str(path))
    values = sitk.GetArrayFromImage(image)
    if image.GetNumberOfComponentsPerPixel() == 1:
        values = values[..., None]
    found = {}
    for key in ("Name", "LabelValue", "Layer"):
        for index, value in ((k[len("Segment"):].split("_")[0], image.GetMetaData(k)) for k in image.GetMetaDataKeys()
                             if re.fullmatch(rf"Segment\d+_{key}", k)):
            found.setdefault(index, {})[key] = value
    return {s["Name"]: values[..., int(s["Layer"])] == int(s["LabelValue"]) for s in found.values()}, image


if sys.argv[1] == "--pin":
    import openpyxl
    sheet = openpyxl.load_workbook(sys.argv[2], read_only=True).worksheets[0]
    found = {}  # patient -> {series: [sop uids]} of its pre files
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[1] and row[1].split("/")[2] == "pre":
            found.setdefault(row[1].split("/")[1], {}).setdefault(row[2].split("/")[3], []).append(row[0])
    patients = {}
    for case in sorted(p.name for p in (Path(sys.argv[3]) / MASKS).iterdir()):
        (uid, sops), = found[case].items()
        patients[case] = {"series": uid, "files": len(sops), "sop_uids_sha256": digest(sops)}
    SOURCE.write_text(json.dumps(patients, indent=1) + "\n")
    sys.exit()

pins = json.loads(SOURCE.read_text())
if sys.argv[1] == "--pool":
    for case in pins:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((here / "dataset.json").read_text())
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
if hashlib.sha256((raw / SUMS).read_bytes()).hexdigest() != SUMS_SHA256:
    raise SystemExit(f"{raw / SUMS}: not the .sums file pinned")
sums = {Path(line.split(None, 1)[1].strip()).name: line.split()[0] for line in (raw / SUMS).read_text().splitlines() if line.strip()}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    image = series(raw, pins[case])
    breast, grid = segments(raw / MASKS / case / f"Segmentation_{case}_Breast.seg.nrrd", sums)
    tissues, other = segments(raw / MASKS / case / f"Segmentation_{case}_Dense_and_Vessels.seg.nrrd", sums)
    for mask in (grid, other):
        if mask.GetSize() != image.GetSize() or not (np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=1e-3) and
                np.allclose(mask.GetSpacing(), image.GetSpacing(), atol=1e-4) and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-6)):
            raise SystemExit(f"{case}: a mask is not on the image's grid")
    labels = np.zeros(breast["Breast"].shape, np.uint8)
    labels[breast["Breast"]] = 1
    labels[tissues["Dense"]] = 2
    labels[tissues["Vessels"]] = 3
    out_map = sitk.GetImageFromArray(labels)
    out_map.CopyInformation(image)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(out_map, str(folder / "labels.nii.gz"), True)
    ml = [round(float((labels == k).sum() * np.prod(image.GetSpacing()) / 1000), 1) for k in (1, 2, 3)]
    outside = int(((tissues["Dense"] | tissues["Vessels"]) & ~breast["Breast"]).sum())
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), "mL", ml, "overlap", int((tissues["Dense"] & tissues["Vessels"]).sum()),
          "outside the breast", outside, flush=True)
