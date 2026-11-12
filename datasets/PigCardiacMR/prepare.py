"""Cardiac cine MR of pigs at 7 T: one folder a scan, from the archive of zenodo.org/records/7684034
(cmr-cine-sscrofa.zip, 1.8 GB, the content of the DataLad dataset https://github.com/chfc-cmi/cmr-cine-sscrofa).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is read by HTTP ranges, only the scans asked for, nothing to RAW; its size is checked against the one
pinned and zipfile checks each member's CRC. A case is a scan as the provider names it (A27;
data/metadata/measurements.tsv gives its pig and its time point); the pool is the 40 scans of
data/metadata/obs0_rep0.tsv, eleven pigs at up to four time points, so a test pig's other scans belong in fidopt's
--avoid. Needs pydicom, numpy, Pillow, SimpleITK and requests.

Each slice of a short-axis stack is its own DICOM series (data/raw/images/<scan>/<series>_BEATSASTACK.../..._i<n>.dcm)
holding the two frames the observers contoured, instance n being frame n - 1 of 30; data/metadata/obs0_rep0.tsv names
them (es, ed). The fixed image is the end-diastolic frame, the moving image the end-systolic one: the slices where
their headers put them, stacked along the slice normal, values as stored.

The labels are the provider's masks of observer one's first reading (data/png/masks/obs0_rep0/
<scan>_slice<z>_frame<t>-mask.png: 1 the left ventricular cavity, 2 the myocardium), which the provider's
code/tsv_to_png.py drew from the Medis contours. Slice z of a mask is the series numbered (the scan's highest series
number - z), as the provider's code/dcm_to_png.sh names the images of the same slices. Nothing else is changed.
"""
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/7684034/files/cmr-cine-sscrofa.zip/content"
SIZE = 1823202127
DATA = "cmr-cine-sscrofa/data/"

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("cmr-cine-sscrofa.zip is not the archive pinned")
names = archive.namelist()
phases = {}  # scan -> {side: frame}
for line in archive.read(DATA + "metadata/obs0_rep0.tsv").decode().splitlines()[1:]:
    scan, es, ed = line.split()
    phases[scan] = {"fixed": int(ed), "moving": int(es)}
if sys.argv[1] == "--pool":
    for scan in phases:
        (Path(sys.argv[2]) / scan).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for scan in sys.argv[3:] or info["cases"] + info["development"]:
    slices = {}  # series number -> {frame: DICOM}
    for name in names:
        match = re.fullmatch(rf"{DATA}raw/images/{scan}/(\d+)_[^/]+/[^/]+_i(\d+)\.dcm", name)
        if match:
            slices.setdefault(int(match[1]), {})[int(match[2]) - 1] = pydicom.dcmread(io.BytesIO(archive.read(name)))
    top, first = max(slices), next(iter(slices[max(slices)].values()))
    row, column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(row, column)
    where = {s: float(np.dot(next(iter(f.values())).ImagePositionPatient, normal)) for s, f in slices.items()}
    order = sorted(slices, key=where.get)
    steps = np.diff([where[s] for s in order])
    assert np.ptp(steps) < 0.01 and all(np.allclose(d.ImageOrientationPatient, first.ImageOrientationPatient) and
                                        d.PixelSpacing == first.PixelSpacing for f in slices.values() for d in f.values()), f"{scan}: irregular stack"
    folder = out / scan
    folder.mkdir(parents=True, exist_ok=True)
    for side, frame in phases[scan].items():
        pixels = np.stack([slices[s][frame].pixel_array for s in order])
        labels = np.stack([np.array(Image.open(io.BytesIO(archive.read(f"{DATA}png/masks/obs0_rep0/{scan}_slice{top - s:03d}_frame{frame:03d}-mask.png"))))
                           for s in order])
        assert set(np.unique(labels)) <= {0, 1, 2}, f"{scan}: labels {np.unique(labels)}"
        for array, name in ((pixels, f"{side}_MR.nii.gz"), (labels.astype(np.uint8), f"{side}_labels.nii.gz")):
            image = sitk.GetImageFromArray(array)
            image.SetSpacing([float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(steps.mean())])
            image.SetOrigin([float(v) for v in next(iter(slices[order[0]].values())).ImagePositionPatient])
            image.SetDirection(np.column_stack([row, column, normal]).ravel().tolist())
            sitk.WriteImage(image, str(folder / name), True)
    print(scan, f"slices {len(order)} x {steps.mean():.2f} mm, pixels {first.Rows} x {first.Columns} of {first.PixelSpacing[0]:.3f} mm,",
          f"frames ED {phases[scan]['fixed']} ES {phases[scan]['moving']}", flush=True)
