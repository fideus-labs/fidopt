"""The labels of the AFIDs pairs: SynthSeg's segmentation of each T1 (SynthSeg-robust 2.0 with the cortical
parcellation, mri_synthseg of FreeSurfer 7.4.1, the image pinned below), its subcortical structures and the
Desikan-Killiany cortical regions, at 1 mm, brought back onto the image's grid by nearest neighbour. The fiducials stay
the ranked truth; these labels are shown beside them.

    python labels.py PREPARED CASE ...

writes PREPARED/CASE/fixed_labels.nii.gz and moving_labels.nii.gz from the case's <side>_T1.nii.gz (prepare.py). Needs
docker and SimpleITK. The images are whole heads, not skull-stripped: SynthSeg reads at most 192 x 224 x 192 mm at the
centre of the field of view (its --crop), which holds the brain on every image built, and runs out of 24 GB on the
whole field of view of a 1.5 T head. mri_synthseg needs no FreeSurfer licence key.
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
        image_path, out = prepared / name / f"{side}_T1.nii.gz", prepared / name / f"{side}_labels.nii.gz"
        if out.exists():
            continue
        image = sitk.ReadImage(str(image_path))
        with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as work:
            sitk.WriteImage(image, f"{work}/head.nii.gz")
            subprocess.run(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "--memory", "32g", "-v", f"{work}:/work",
                            IMAGE, "mri_synthseg", "--i", "/work/head.nii.gz", "--o", "/work/labels.nii.gz", "--robust", "--parc",
                            "--crop", "192", "224", "192", "--threads", "8", "--cpu"], check=True, stdout=subprocess.DEVNULL)
            labels = sitk.Resample(sitk.ReadImage(f"{work}/labels.nii.gz"), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
        sitk.WriteImage(labels, str(out), True)
        print(name, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)
