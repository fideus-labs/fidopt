"""Micro-Ultrasound Prostate Segmentation Dataset (zenodo.org/records/10475293, CC BY 4.0): one folder a patient, from
the record's archive Micro_Ultrasound_Prostate_Segmentation_Dataset.zip (3,570,972,743 bytes, md5
263379f4ba5a9e4d8496c763b801f82e), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A CASE is a patient as the archive numbers it: test_01 to test_20, its test patients, or train_01 to train_55, its
training patients; the pool is the 75. Only the files of the cases asked are read out of the archive (30 to 75 MB a
case), not the 3.6 GB, nothing is written to RAW, and zipfile checks each one's CRC-32.

A case is the patient's sweep, micro_ultrasound_scans/microUS_<case>.nii.gz, as image.nii.gz, and the expert
annotation, expert_annotations/expert_annotation_<case>.nii.gz, as labels.nii.gz (1 the prostate). The other
annotators' outlines (non_expert_annotations of the training patients; clinician_, master_student_ and
medical_student_annotations of the test patients) are not part of the cases.

One change, to the headers. The files give 1 x 1 mm pixels, and 4 between frames (the 55 training patients and 9 test
patients) or 1 (the 11 other test patients, whose frames run over the gland as the others' do). Each frame is the
device's image, 46.08 mm wide and 28, 38 or 48 mm deep, scaled to fit the 1372 x 962 frame and centred in it: 1372 x 833
pixels with black rows above and below (48 patients), 1166 x 961 (21) or 923 x 962 (6) with black columns on both sides.
Its pixel is 46.08 mm over the columns it fills: 0.033586 mm, the provider's own pixel size (TransUNet/utils.py of
github.com/mirthAI/MicroSegNet, 46.08 mm over 1372), or 0.039520 and 0.049924 mm. The frames are 4 degrees of the
probe's rotation apart (the descriptor's notes). Both files are written with a spacing of that pixel, twice, and 4,
their origin, axes and voxels as delivered. The sweep's values (0 to 254, float64 in the archive) are written as
float32, none moving by more than 1e-11, the annotation (0 and 1, float64 for test_05, 8-bit for the others) as 8-bit.
Needs SimpleITK, numpy and requests.
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/10475293/files/Micro_Ultrasound_Prostate_Segmentation_Dataset.zip/content"
SIZE = 3570972743
ROOT = "Micro_Ultrasound_Prostate_Segmentation_Dataset/"
WIDTH = 0.033586 * 1372  # mm: the device's image across, the provider's pixel size times the 1372 columns it fills
FORMATS = (1372, 1166, 923)  # the columns it fills at a depth of 28, 38 and 48 mm, the only three among the 75 sweeps
STEP = 4.0  # the frames' 4 degrees of rotation, given as 4 (see the notes)

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("Micro_Ultrasound_Prostate_Segmentation_Dataset.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for name in archive.namelist():
        if match := re.fullmatch(ROOT + r"(?:test|train)/micro_ultrasound_scans/microUS_(\w+)\.nii\.gz", name):
            (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
out.mkdir(parents=True, exist_ok=True)
for case in sys.argv[3:] or info["cases"] + info["development"]:
    split = case.split("_")[0]
    files = {"image": f"{split}/micro_ultrasound_scans/microUS_{case}.nii.gz",
             "labels": f"{split}/expert_annotations/expert_annotation_{case}.nii.gz"}
    read = {}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for key, name in files.items():
            with archive.open(ROOT + name) as stream, open(f"{scratch}/{key}.nii.gz", "wb") as copy:
                shutil.copyfileobj(stream, copy, 1 << 24)
            read[key] = sitk.ReadImage(f"{scratch}/{key}.nii.gz")
    image, labels = read["image"], read["labels"]
    delivered = image.GetSpacing()
    assert (labels.GetSize(), labels.GetSpacing(), labels.GetOrigin(), labels.GetDirection()) == \
        (image.GetSize(), delivered, image.GetOrigin(), image.GetDirection()), case
    assert delivered[:2] == (1.0, 1.0) and delivered[2] in (1.0, 4.0), (case, delivered)
    values = np.unique(sitk.GetArrayViewFromImage(labels))
    assert set(values.tolist()) <= {0, 1}, (case, values)
    voxels = sitk.GetArrayViewFromImage(image)
    columns = np.flatnonzero(voxels.max(axis=(0, 1)) > 0)  # the columns the device's image fills, in some frame
    width = int(columns[-1] - columns[0] + 1)
    assert width in FORMATS and abs(columns[0] - (1371 - columns[-1])) <= 1, (case, columns[0], columns[-1])
    change = float(np.abs(voxels.astype(np.float32) - voxels).max())  # what float32 does to the values
    assert change < 1e-6, (case, change)
    image, labels = sitk.Cast(image, sitk.sitkFloat32), sitk.Cast(labels, sitk.sitkUInt8)
    for written in (image, labels):
        written.SetSpacing((WIDTH / width, WIDTH / width, STEP))
    (out / case).mkdir(exist_ok=True)
    sitk.WriteImage(image, str(out / case / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    frames = np.flatnonzero(sitk.GetArrayViewFromImage(labels).any(axis=(1, 2)))
    print(case, image.GetSize(), f"image {width} columns wide, pixel {WIDTH / width:.6f} mm", f"header step {delivered[2]:g}",
          f"labelled frames {frames[0]}..{frames[-1]}", f"float32 moves values by {change:.1e} at most", flush=True)
