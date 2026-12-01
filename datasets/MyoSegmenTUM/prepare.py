"""MyoSegmenTUM_thigh: one folder a subject's water image of the thigh stack nearest the hip, from the authors' OSF
project (osf.io/svwa7, through its view-only link, no account), one zip a session.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a subject, HV001 to HV015 and P001 to P004; the pool is the 19 (ZIPS). A zip is read by HTTP ranges, only the
members asked for, nothing to RAW; its size is checked against the one pinned and zipfile checks each member's CRC.
Only each subject's first session (<id>_1) is used. A case gets:

- image.nii.gz: <id>_1/ImageData/<id>_1_WATER/<id>_1_WATER_stack1.nii, the water image of the chemical shift encoding
  (Philips Ingenia, 3 T), its voxels as delivered (64-bit floats). Its header gives 1 mm pixels where the stack's own
  DICOM (<id>_1_WATER_stack1.dcm, Pixel Measures) gives 0.78125 mm (healthy volunteers) or 0.81875 mm (patients), and,
  for the patients, 1 mm between slices where the DICOM gives 4 mm (Spacing Between Slices): prepare.py writes the
  DICOM's spacing and keeps the header's origin and axes, which match the DICOM's first frame.
- labels.nii.gz: the eight masks <id>_1/SegmentationMask(s)/<id>_1_stack1_<side>_<muscle>.mha, drawn on that image's
  voxels (their headers carry the same wrong spacing, and on the patients an origin 8 mm off), merged into one map:
  quadriceps (QF), sartorius (SA), gracilis (GR) and hamstrings (HS), left then right. A voxel two masks claim (a few
  dozen at most, where muscles touch) goes to the smaller muscle. A case stops with an error when a mask is not of the
  image's size.

Needs SimpleITK, numpy, pydicom and requests.
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

VIEW = "c2c980c17b3a40fca35d088a3cdd83e2"  # the authors' view-only link
ZIPS = {  # subject: (OSF file, bytes) of <subject>_1.zip
    "HV001": ("26dzr", 153579426), "HV002": ("dfqxg", 141698397), "HV003": ("gta6h", 149612460),
    "HV004": ("gjbsf", 136920932), "HV005": ("pq8ga", 133578821), "HV006": ("5tm3v", 144012577),
    "HV007": ("v5qkc", 115112573), "HV008": ("k8seq", 127754018), "HV009": ("crp3j", 136807011),
    "HV010": ("pg9cm", 132435384), "HV011": ("htyjz", 132437456), "HV012": ("n2q7m", 72544088),
    "HV013": ("nekvr", 71444528), "HV014": ("6rf7j", 67401439), "HV015": ("dnmpj", 67047125),
    "P001": ("duxv6", 49304921), "P002": ("h9e3f", 58348163), "P003": ("kjq8d", 55053388), "P004": ("um7a8", 53196407),
}
MUSCLES = ["L_QF", "R_QF", "L_SA", "R_SA", "L_GR", "R_GR", "L_HS", "R_HS"]  # label 1 to 8

if sys.argv[1] == "--pool":
    for subject in ZIPS:
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()


def spacing(dicom: pydicom.Dataset) -> tuple[float, float, float]:
    """The pixel size and the distance between slices the stack's DICOM gives, wherever its Philips export put them."""
    groups = [dicom] + list(dicom.get("SharedFunctionalGroupsSequence", [])) + list(dicom.get("PerFrameFunctionalGroupsSequence", [])[:1])
    pixel = {tuple(float(v) for v in m.PixelSpacing) for g in groups for m in g.get("PixelMeasuresSequence", [g]) if m.get("PixelSpacing")}
    between = {float(g.SpacingBetweenSlices) for g in groups + ([dicom[0x2005, 0x140F][0]] if (0x2005, 0x140F) in dicom else [])
               if g.get("SpacingBetweenSlices")}
    assert len(pixel) == 1 and len(between) == 1, (pixel, between)
    (x, y), (z,) = pixel.pop(), between
    return y, x, z  # DICOM's PixelSpacing is row, then column


out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    archive = open_zip(f"https://osf.io/download/{ZIPS[name][0]}/?view_only={VIEW}")
    if archive.fp.raw.size != ZIPS[name][1]:
        raise SystemExit(f"{name}_1.zip is not the archive pinned")
    folder, stem = out / name, f"{name}_1"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".nii", dir=folder) as raw:
        raw.write(archive.read(f"{stem}/ImageData/{stem}_WATER/{stem}_WATER_stack1.nii"))
        raw.flush()
        image = sitk.ReadImage(raw.name)
    dicom = pydicom.dcmread(io.BytesIO(archive.read(f"{stem}/ImageData/{stem}_WATER/{stem}_WATER_stack1.dcm")), stop_before_pixels=True)
    image.SetSpacing(spacing(dicom))
    labels = np.zeros(sitk.GetArrayViewFromImage(image).shape, np.uint8)
    masks = {m.rsplit("_", 2)[-2] + "_" + m.rsplit("_", 1)[-1][:-4]: m for m in archive.namelist()
             if m.startswith(f"{stem}/SegmentationMask") and f"_stack1_" in m and m.endswith(".mha")}
    assert sorted(masks) == sorted(MUSCLES), (name, sorted(masks))
    read = {}
    for muscle in MUSCLES:
        with tempfile.NamedTemporaryFile(suffix=".mha", dir=folder) as raw:
            raw.write(archive.read(masks[muscle]))
            raw.flush()
            read[muscle] = sitk.GetArrayFromImage(sitk.ReadImage(raw.name)) > 0
        if read[muscle].shape != labels.shape:
            raise SystemExit(f"{name}: {muscle} is not of the image's size")
    shared = int((sum(m.astype(np.uint8) for m in read.values()) > 1).sum())
    for muscle in sorted(MUSCLES, key=lambda m: -read[m].sum()):  # the smaller muscle written last keeps a shared voxel
        labels[read[muscle]] = MUSCLES.index(muscle) + 1
    written = sitk.GetImageFromArray(labels)
    written.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(written, str(folder / "labels.nii.gz"), True)
    print(name, image.GetSize(), image.GetSpacing(), np.bincount(labels.ravel(), minlength=9)[1:].tolist(), f"{shared} shared", flush=True)
