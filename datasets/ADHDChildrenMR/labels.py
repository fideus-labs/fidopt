"""The automatic labels of the ADHDChildrenMR pairs: FastSurfer's segmentation of each image (FastSurferCNN, release v2.5.4,
../LUMIR/labels_setup.sh), its subcortical structures and DKT cortical parcellation (aparc.DKTatlas+aseg.deep), brought back
from FastSurfer's conformed grid onto the image's own grid by nearest neighbour. FastSurfer (nibabel) reads a NIfTI's
sform when its code is set, ITK reads the qform, and 14 of these source files carry an sform that differs from the qform
by up to 35 mm; FastSurfer is therefore given a copy written by SimpleITK, so both sides read one frame.

    FASTSURFER/venv/bin/python labels.py FASTSURFER PREPARED PAIR ...

writes PREPARED/PAIR/fixed_labels.nii.gz and moving_labels.nii.gz. These are automatic annotations, not independent pediatric ground truth (see dataset.json).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import SimpleITK as sitk

fastsurfer, prepared, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
for name in wanted:
    for side in ("fixed", "moving"):
        image_path, out = prepared / name / f"{side}.nii.gz", prepared / name / f"{side}_labels.nii.gz"
        if out.exists():
            continue
        with tempfile.TemporaryDirectory() as work:
            image = sitk.ReadImage(str(image_path))
            sitk.WriteImage(image, f"{work}/t1.nii.gz")  # sform == qform == ITK's frame
            subprocess.run([str(fastsurfer / "run_fastsurfer.sh"), "--t1", f"{work}/t1.nii.gz", "--sid", "s", "--sd", work,
                            "--seg_only", "--no_cereb", "--no_hypothal", "--threads", "4", "--py", sys.executable,
                            "--allow_root"],  # a rented GPU is often a container run as root
                           check=True, stdout=subprocess.DEVNULL)
            segmentation = nib.load(f"{work}/s/mri/aparc.DKTatlas+aseg.deep.mgz")
            nib.save(nib.Nifti1Image(segmentation.get_fdata().astype("uint16"), segmentation.affine), f"{work}/labels.nii.gz")
            labels = sitk.Resample(sitk.ReadImage(f"{work}/labels.nii.gz"), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
            sitk.WriteImage(labels, str(out), True)
        print(name, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)
