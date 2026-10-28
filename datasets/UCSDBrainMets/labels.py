"""The labels of the UCSD-BMETS-Longitudinal pairs: SynthSeg's segmentation of each T1c (SynthSeg-robust 2.0 with the
cortical parcellation, mri_synthseg of FreeSurfer 7.4.1, the image pinned below), its subcortical structures and the
Desikan-Killiany cortical regions, at 1 mm, brought back onto the image's grid by nearest neighbour. Where the dataset's
own segmentation of that date marks tumour, oedema or a resection cavity (its labels 1 to 4), the labels are set to 0:
the classes of a healthy brain mean nothing there, and that tissue changes between the two dates.

    python labels.py PREPARED CASE ...

writes PREPARED/CASE/fixed_labels.nii.gz and moving_labels.nii.gz from the case's <side>_t1c.nii.gz and
<side>_seg.nii.gz (prepare.py). Needs docker, SimpleITK and numpy. The image is cropped to the skull-stripped brain
before SynthSeg, which otherwise takes 22 GB on the CPU; mri_synthseg needs no FreeSurfer licence key. FastSurfer was
tried first and left most of the cortex unlabelled on several T1c (BMETS0049 at its first date: 61 ml of cortex).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import SimpleITK as sitk

IMAGE = "freesurfer/freesurfer:7.4.1@sha256:10b6468cbd9fcd2db3708f4651d59ad75d4da849a2c5d8bb6dba217f08b8c46b"

prepared, wanted = Path(sys.argv[1]), sys.argv[2:]
for name in wanted:
    for side in ("fixed", "moving"):
        image_path, out = prepared / name / f"{side}_t1c.nii.gz", prepared / name / f"{side}_labels.nii.gz"
        if out.exists():
            continue
        image = sitk.ReadImage(str(image_path))
        shape = sitk.LabelShapeStatisticsImageFilter()
        shape.Execute(sitk.Cast(image > 0, sitk.sitkUInt8))
        box = shape.GetBoundingBox(1)  # x, y, z of the first voxel, then the sizes
        with tempfile.TemporaryDirectory() as work:
            sitk.WriteImage(sitk.RegionOfInterest(image, box[3:], box[:3]), f"{work}/brain.nii.gz")
            subprocess.run(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "--memory", "10g", "-v", f"{work}:/work",
                            IMAGE, "mri_synthseg", "--i", "/work/brain.nii.gz", "--o", "/work/labels.nii.gz", "--robust", "--parc",
                            "--threads", "8", "--cpu"], check=True, stdout=subprocess.DEVNULL)
            labels = sitk.Resample(sitk.ReadImage(f"{work}/labels.nii.gz"), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
        tumour = sitk.ReadImage(str(prepared / name / f"{side}_seg.nii.gz"))
        tumour.CopyInformation(image)  # the provider's segmentation is on its image's grid
        labels = sitk.Mask(labels, tumour == 0)
        sitk.WriteImage(labels, str(out), True)
        print(name, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)
