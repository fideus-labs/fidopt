"""The labels of the MSLesSeg pairs: SynthSeg's segmentation of each FLAIR (SynthSeg-robust 2.0 with the cortical
parcellation, mri_synthseg of FreeSurfer 7.4.1, the image pinned below), its subcortical structures and the
Desikan-Killiany cortical regions, at 1 mm, brought back onto the image's grid by nearest neighbour. Where the dataset's
lesion mask of that visit marks a lesion, the labels are set to 0: the lesions change between the two visits, and they
are scored on their own.

    python labels.py PREPARED CASE ...

writes PREPARED/CASE/fixed_labels.nii.gz and moving_labels.nii.gz from the case's <side>_FLAIR.nii.gz,
<side>_lesions.nii.gz and <side>_brain.nii.gz (prepare.py). Needs docker, SimpleITK and numpy. SynthSeg runs out of
10 GB on a whole field of view, and on more than 160 x 192 x 160 mm: the FLAIR is cropped to the provider's brain and
10 mm around it, and SynthSeg reads at most that size at the crop's centre (its --crop), which holds the brain on every
visit built. mri_synthseg needs no FreeSurfer licence key.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

IMAGE = "freesurfer/freesurfer:7.4.1@sha256:10b6468cbd9fcd2db3708f4651d59ad75d4da849a2c5d8bb6dba217f08b8c46b"

prepared, wanted = Path(sys.argv[1]), sys.argv[2:]
for name in wanted:
    for side in ("fixed", "moving"):
        image_path, out = prepared / name / f"{side}_FLAIR.nii.gz", prepared / name / f"{side}_labels.nii.gz"
        if out.exists():
            continue
        image = sitk.ReadImage(str(image_path))
        shape = sitk.LabelShapeStatisticsImageFilter()
        shape.Execute(sitk.ReadImage(str(prepared / name / f"{side}_brain.nii.gz")))
        box, margin = shape.GetBoundingBox(1), [int(np.ceil(10 / s)) for s in image.GetSpacing()]  # box: first voxel, then sizes
        start = [max(0, b - m) for b, m in zip(box[:3], margin)]
        end = [min(n, b + w + m) for b, w, m, n in zip(box[:3], box[3:], margin, image.GetSize())]
        with tempfile.TemporaryDirectory() as work:
            sitk.WriteImage(sitk.RegionOfInterest(image, [e - s for e, s in zip(end, start)], start), f"{work}/brain.nii.gz")
            subprocess.run(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "--memory", "10g", "-v", f"{work}:/work",
                            IMAGE, "mri_synthseg", "--i", "/work/brain.nii.gz", "--o", "/work/labels.nii.gz", "--robust", "--parc",
                            "--crop", "160", "192", "160", "--threads", "8", "--cpu"], check=True, stdout=subprocess.DEVNULL)
            labels = sitk.Resample(sitk.ReadImage(f"{work}/labels.nii.gz"), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
        labels = sitk.Mask(labels, sitk.ReadImage(str(prepared / name / f"{side}_lesions.nii.gz")) == 0)
        sitk.WriteImage(labels, str(out), True)
        print(name, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)
