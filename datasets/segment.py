"""Labels made by TotalSegmentator (segment_setup.sh) on both images of each case, for a dataset whose own truth is
missing, on one image only or copied from one image to the other. They are the task's multilabel map on each image's
own grid; a descriptor that uses them grades them "automatic".

    TOTALSEG/venv/bin/python segment.py TASK PREPARED FIXED MOVING CASE ...

TASK is an open task (total for CT and CBCT, total_mr for MR); FIXED and MOVING are the file names of the two images
in a case folder of PREPARED. fixed_labels.nii.gz and moving_labels.nii.gz are written next to them.
"""
import sys
import tempfile
from pathlib import Path

import SimpleITK as sitk
from totalsegmentator.python_api import totalsegmentator

def main(task: str, prepared: Path, files: dict, cases: list[str]) -> None:
    for case in cases:
        for side, name in files.items():
            out = prepared / case / f"{side}_labels.nii.gz"
            if out.exists():
                continue
            image = sitk.ReadImage(str(prepared / case / name))
            with tempfile.TemporaryDirectory() as work:
                totalsegmentator(str(prepared / case / name), f"{work}/labels.nii.gz", ml=True, task=task, quiet=True)
                labels = sitk.ReadImage(f"{work}/labels.nii.gz")
            if labels.GetSize() == image.GetSize():  # the same grid, its header written with fewer digits
                labels.CopyInformation(image)
            else:
                labels = sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            sitk.WriteImage(sitk.Cast(labels, sitk.sitkUInt16), str(out), True)
            print(case, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    main(sys.argv[1], Path(sys.argv[2]), {"fixed": sys.argv[3], "moving": sys.argv[4]}, sys.argv[5:])
