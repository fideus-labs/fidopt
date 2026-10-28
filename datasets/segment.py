"""Labels made by TotalSegmentator (segment_setup.sh) on both images of each case, for a dataset whose own truth is
missing, on one image only or copied from one image to the other. They are the task's multilabel map on each image's
own grid; a descriptor that uses them grades them "automatic".

    TOTALSEG/venv/bin/python segment.py TASK PREPARED FIXED MOVING CASE ...

TASK is an open task (total for CT and CBCT, total_mr for MR); FIXED and MOVING are the file names of the two images
in a case folder of PREPARED. fixed_labels.nii.gz and moving_labels.nii.gz are written next to them. A pair of an MR and
a CT takes one task a side, TASK written fixed,moving (total_mr,total): both maps are then reduced to the structures the
two tasks name, in total_mr's ids, as MultimodalHC_MRCT reduces its provider's maps (the CT's lung lobes make the two
lungs, its S1 joins its sacrum; the MR's vertebral bodies and discs, which the CT's task names otherwise, are left out).
"""
import sys
import tempfile
from pathlib import Path

import SimpleITK as sitk
import numpy as np
from totalsegmentator.map_to_binary import class_map
from totalsegmentator.python_api import totalsegmentator

# the CT structures (task total) that make one MR structure (task total_mr); any other MR structure is the CT's of its name
PARTS = {"lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
         "lung_right": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
         "sacrum": ["sacrum", "vertebrae_S1"], "vertebrae": [], "intervertebral_discs": []}


def lookups(tasks: dict) -> dict:
    """Each side's id map onto total_mr's ids for the structures both tasks name, or none when both sides share a task."""
    if len(set(tasks.values())) == 1:
        return {}
    ids = {task: {name: i for i, name in class_map[task].items()} for task in ("total", "total_mr")}
    out = {side: np.zeros(256, np.uint16) for side in tasks}
    for name, i in ids["total_mr"].items():
        parts = PARTS.get(name, [name])
        if parts and all(p in ids["total"] for p in parts):
            for side, task in tasks.items():
                out[side][[ids["total"][p] for p in parts] if task == "total" else [i]] = i
    return out

def main(task: str, prepared: Path, files: dict, cases: list[str]) -> None:
    tasks = dict(zip(files, task.split(",") * 2 if "," not in task else task.split(",")))
    lookup = lookups(tasks)
    for case in cases:
        for side, name in files.items():
            out = prepared / case / f"{side}_labels.nii.gz"
            if out.exists():
                continue
            image = sitk.ReadImage(str(prepared / case / name))
            with tempfile.TemporaryDirectory() as work:
                totalsegmentator(str(prepared / case / name), f"{work}/labels.nii.gz", ml=True, task=tasks[side], quiet=True)
                labels = sitk.ReadImage(f"{work}/labels.nii.gz")
            if labels.GetSize() == image.GetSize():  # the same grid, its header written with fewer digits
                labels.CopyInformation(image)
            else:
                labels = sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            labels = sitk.Cast(labels, sitk.sitkUInt16)
            if lookup:
                reduced = sitk.GetImageFromArray(lookup[side][sitk.GetArrayViewFromImage(labels)])
                reduced.CopyInformation(labels)
                labels = reduced
            sitk.WriteImage(labels, str(out), True)
            print(case, side, len(set(sitk.GetArrayViewFromImage(labels).ravel().tolist())) - 1, "labels", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    main(sys.argv[1], Path(sys.argv[2]), {"fixed": sys.argv[3], "moving": sys.argv[4]}, sys.argv[5:])
