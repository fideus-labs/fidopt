"""Medical Segmentation Decathlon, Task05 Prostate (medicaldecathlon.com, CC BY-SA 4.0): one folder a case, from
Task05_Prostate.tar on the decathlon's AWS mirror, which needs no account
(https://msd-for-monai.s3-us-west-2.amazonaws.com/Task05_Prostate.tar, 229 MB), or from a local copy of it.

    python prepare.py --list                             the cases: the training cases but those left out below
    python prepare.py OUT CASE ... [--archive TAR]

It is ../MSD_Spleen/prepare.py, the decathlon's reader, run on this task: only the 32 training cases have labels, a
case is a training case as the task names it (prostate_00, prostate_47), and from the mirror only the tar's headers
and the members asked for are read, by HTTP ranges. Needs requests and SimpleITK.

The task's image is one 4D NIfTI of two volumes on one grid, the T2 then the ADC map (the archive's dataset.json:
"modality": {"0": "T2", "1": "ADC"}), the ADC already resampled by the provider onto the T2's grid. OUT/<case>/image.nii
holds the same two volumes as one 3D image of two components a voxel, in that order, their values and pixel type
untouched, under the T2's 3D header; labels.nii.gz is the label map of labelsTr/ copied byte for byte (0 background,
1 PZ, 2 TZ), which the script checks lies on the image's grid. image.nii is written uncompressed: fidopt build
compresses it the same way every time.

Left out, so that no image is in two datasets of the corpus: the seven training cases that are PROMISE12 images, the
decathlon's T2 holding the voxels of PROMISE12's image of the same size exactly (both Radboud's, RUNMC in PROMISE12):
prostate_20, 21, 24, 25, 32, 35 and 37 are PROMISE12's test-Case00, test-Case01, test-Case03, test-Case04, live-Case15,
live-Case17 and live-Case19, the first six in the corpus's PROMISE12 pairs, the seventh in a pair of its pool not drawn
(PROMISE12's test-Case02, -05, -06 and live-Case16 and -18 are the decathlon's test images prostate_23, 26, 30, 33 and
36, which have no labels and are not used). And one case whose label is wrong: prostate_18's label map holds the
whole gland (102 mL) as label 1, the peripheral zone, and no label 2 (prostate_32, among the seven above, also holds
label 1 only).
"""
import importlib.util
import sys
from pathlib import Path

import SimpleITK as sitk

PROMISE12 = {"prostate_20", "prostate_21", "prostate_24", "prostate_25", "prostate_32", "prostate_35",
             "prostate_37"}

spec = importlib.util.spec_from_file_location("msd", Path(__file__).resolve().parents[1] / "MSD_Spleen" / "prepare.py")
msd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msd)
msd.TASKS["MSD_Prostate"] = "Task05_Prostate"
msd.LEFT_OUT["MSD_Prostate"] = PROMISE12 | {"prostate_18"}  # its whole gland labelled peripheral zone


def channels(folder: Path) -> None:
    """The case's 4D image.nii.gz as image.nii, one 3D image of two components (T2, ADC) a voxel."""
    four = sitk.ReadImage(str(folder / "image.nii.gz"))
    assert four.GetDimension() == 4 and four.GetSize()[3] == 2, f"{folder.name}: not two volumes"
    volumes = [four[:, :, :, k] for k in range(2)]
    image = sitk.Compose(volumes)
    image.CopyInformation(volumes[0])
    labels = sitk.ReadImage(str(folder / "labels.nii.gz"))
    assert labels.GetSize() == image.GetSize() and all(abs(a - b) < 1e-4 for a, b in zip(
        labels.GetSpacing() + labels.GetOrigin() + labels.GetDirection(),
        image.GetSpacing() + image.GetOrigin() + image.GetDirection())), f"{folder.name}: labels off the image's grid"
    sitk.WriteImage(image, str(folder / "image.nii"))
    (folder / "image.nii.gz").unlink()


if __name__ == "__main__":
    sys.argv.insert(1, "MSD_Prostate")
    msd.main()
    if "--list" not in sys.argv:
        out, cases = Path(sys.argv[2]), [a for a in sys.argv[3:] if not a.startswith("--")]
        if "--archive" in sys.argv:
            cases.remove(sys.argv[sys.argv.index("--archive") + 1])
        for case in cases:
            channels(out / case)
            print(case, "image.nii", flush=True)
