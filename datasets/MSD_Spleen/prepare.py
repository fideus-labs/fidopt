"""Medical Segmentation Decathlon (medicaldecathlon.com, CC BY-SA 4.0): one folder a case for MSD_Spleen (Task09),
from the task's tar on the decathlon's AWS mirror, which needs no account
(https://msd-for-monai.s3-us-west-2.amazonaws.com/<task>.tar, 0.2 to 28.9 GB, its size pinned in TASKS).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The other tasks' prepare.py (MSD_Colon, MSD_HepaticVessel, MSD_Liver, MSD_Lung, MSD_Pancreas, MSD_Prostate) run
standard() on their own task.

Only the training cases have labels: the test cases' were never released. A case is a training case as the task names
it (spleen_2, colon_001, ...), and OUT/<case>/image.nii.gz and labels.nii.gz are its files of imagesTr/ and labelsTr/,
copied byte for byte. The pool is the task's training cases but those left out below. From the mirror only the tar's
headers and the members asked for are read, by HTTP ranges: the archive is never stored, nothing goes to RAW. Needs
requests.

Left out, so that no scan is in two datasets of the corpus. The hepatic vessel and spleen tasks hold scans of TCIA's
Colorectal-Liver-Metastases, Memorial Sloan Kettering's too, from which CRLMCT draws its pairs, and the tasks share
scans with one another:
- MSD_HepaticVessel: hepaticvessel_263 to hepaticvessel_460, the collection's patients: hepaticvessel_N is
  CRLM-CT-(N+738). 181 of the 190 cases in that range have the slice count and pixel size of their CRLM scan, among them
  the twin of each of the 40 scans CRLMCT holds, and a slice of hepaticvessel_284 is a slice of CRLM-CT-1022, values
  clipped at -1024; the collection has no CRLM-CT-1024, and hepaticvessel_286 is a byte-for-byte copy of
  hepaticvessel_287.
- MSD_Spleen: spleen_12, spleen_14, spleen_18 and spleen_19, a slice of each a slice of the collection's CRLM-CT-1032,
  -1033, -1114 and -1003; spleen_19 is the fixed image of CRLMCT's development pair 1003_1091, voxel for voxel once
  its -3024 are clipped to -1024.
- MSD_Colon: colon_041, voxel for voxel spleen_32, which MSD_Spleen keeps (the headers differ).
- MSD_Pancreas: pancreas_291, a byte-for-byte copy of pancreas_290.
And one case whose label is wrong: lung_022's mask is the tumour segmentation of TCIA's NSCLC Radiogenomics for its
patient (R01-023) mirrored head to feet and moved 8 slices (5 mm), a Dice of 0.52 with that segmentation on the slices
it was drawn on, where the labels of the 19 other cases drawn first are that segmentation voxel for voxel.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_tar

MIRROR = "https://msd-for-monai.s3-us-west-2.amazonaws.com"
TASKS = {  # dataset: its task, and the size of the task's tar on the mirror
    "MSD_Spleen": ("Task09_Spleen", 1610352640), "MSD_Colon": ("Task10_Colon", 6242760704),
    "MSD_Lung": ("Task06_Lung", 9163696640), "MSD_HepaticVessel": ("Task08_HepaticVessel", 9347254784),
    "MSD_Pancreas": ("Task07_Pancreas", 12289971712)}
LEFT_OUT = {
    "MSD_Spleen": {"spleen_12", "spleen_14", "spleen_18", "spleen_19"},
    "MSD_Colon": {"colon_041"},
    "MSD_Lung": {"lung_022"},
    "MSD_HepaticVessel": {f"hepaticvessel_{n:03d}" for n in range(263, 461)},
    "MSD_Pancreas": {"pancreas_291"},
}


def read(dataset: str, out: Path | None, wanted: set) -> set:
    """One pass over the task's tar: with out, the wanted cases' files copied into it, and the (case, file) pairs
    copied; without, the task's training cases but those left out."""
    (task, size), found = TASKS[dataset], set()
    with open_tar(f"{MIRROR}/{task}.tar") as tar:
        if tar.fileobj.raw.size != size:
            raise SystemExit(f"{task}.tar is not the archive pinned")
        for member in tar:
            match = re.fullmatch(rf"{task}/(imagesTr|labelsTr)/([a-z]+_\d+)\.nii\.gz", member.name)
            if not match:
                continue  # the test images, dataset.json, macOS's ._ files
            folder, case = match.groups()
            if out is None:
                found |= {case} if folder == "labelsTr" and case not in LEFT_OUT[dataset] else set()
            elif case in wanted:
                (out / case).mkdir(parents=True, exist_ok=True)
                name = "image.nii.gz" if folder == "imagesTr" else "labels.nii.gz"
                with tar.extractfile(member) as data, open(out / case / name, "wb") as copy:
                    shutil.copyfileobj(data, copy, 1 << 24)
                found.add((case, name))
                print(case, name, member.size, flush=True)
                if len(found) == 2 * len(wanted):
                    break
    if out is not None and len(found) < 2 * len(wanted):
        raise SystemExit(f"not in the archive: {sorted({(c, n) for c in wanted for n in ('image.nii.gz', 'labels.nii.gz')} - found)}")
    return found


def standard(dataset: str) -> list[str]:
    """The docstring's two lines on the dataset's task, sys.argv after the script: the cases prepared, none for --pool."""
    if sys.argv[1] == "--pool":
        for case in read(dataset, None, set()):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return []
    info = json.loads((Path(__file__).resolve().parents[1] / dataset / "dataset.json").read_text())
    cases = sys.argv[3:] or info["cases"] + info["development"]
    if set(cases) & LEFT_OUT[dataset]:
        raise SystemExit(f"left out (see the docstring): {sorted(set(cases) & LEFT_OUT[dataset])}")
    read(dataset, Path(sys.argv[2]), set(cases))
    return cases


if __name__ == "__main__":
    standard("MSD_Spleen")
