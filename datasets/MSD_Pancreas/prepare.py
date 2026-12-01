"""Medical Segmentation Decathlon, Task07 Pancreas (medicaldecathlon.com, CC BY-SA 4.0): one folder a case, from
Task07_Pancreas.tar on the decathlon's AWS mirror, which needs no account
(https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar, 12,289,971,712 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../MSD_Spleen/prepare.py, the decathlon's reader, run on this task: only the training cases have labels, a case
is a training case as the task names it (pancreas_006), the pool is the training cases but those the reader leaves out
(its docstring says which and why), OUT/<case>/image.nii.gz and labels.nii.gz are its files of imagesTr/ and labelsTr/
copied byte for byte, and from the mirror only the tar's headers and the members asked for are read, by HTTP ranges,
nothing to RAW. Needs requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("msd", Path(__file__).resolve().parents[1] / "MSD_Spleen" / "prepare.py")
msd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msd)

if __name__ == "__main__":
    msd.standard("MSD_Pancreas")
