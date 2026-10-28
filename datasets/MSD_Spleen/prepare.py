"""Medical Segmentation Decathlon (medicaldecathlon.com, CC BY-SA 4.0): one folder a case for MSD_Spleen (Task09),
MSD_Colon (Task10), MSD_Lung (Task06), MSD_HepaticVessel (Task08) and MSD_Pancreas (Task07), from the task's tar on the
decathlon's AWS mirror, which needs no account (https://msd-for-monai.s3-us-west-2.amazonaws.com/<task>.tar, 1.6 to
12.3 GB), or from a local copy of it.

    python prepare.py DATASET --list                     the cases: the task's training cases but those left out below
    python prepare.py DATASET OUT CASE ... [--archive TAR]

Only the training cases have labels: the test cases' were never released. A case is a training case as the task names
it (spleen_2, colon_001, ...), and OUT/<case>/image.nii.gz and labels.nii.gz are its files of imagesTr/ and labelsTr/,
copied byte for byte. From the mirror only the tar's headers and the members asked for are read, by HTTP ranges: the
archive is never stored. Needs requests.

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
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_tar

MIRROR = "https://msd-for-monai.s3-us-west-2.amazonaws.com"
TASKS = {"MSD_Spleen": "Task09_Spleen", "MSD_Colon": "Task10_Colon", "MSD_Lung": "Task06_Lung",
         "MSD_HepaticVessel": "Task08_HepaticVessel", "MSD_Pancreas": "Task07_Pancreas"}
LEFT_OUT = {
    "MSD_Spleen": {"spleen_12", "spleen_14", "spleen_18", "spleen_19"},
    "MSD_Colon": {"colon_041"},
    "MSD_Lung": {"lung_022"},
    "MSD_HepaticVessel": {f"hepaticvessel_{n:03d}" for n in range(263, 461)},
    "MSD_Pancreas": {"pancreas_291"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="One folder a case of an MSD task (see the docstring).")
    parser.add_argument("dataset", choices=TASKS)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--list", action="store_true", help="print the dataset's cases")
    parser.add_argument("--archive", help="a local copy of the task's tar (default: the mirror)")
    a = parser.parse_args()
    task, wanted, found = TASKS[a.dataset], set(a.cases), set()
    if not a.list and (not a.out or not wanted or wanted & LEFT_OUT[a.dataset]):
        raise SystemExit("OUT and cases are needed, none of them left out (--list gives the cases)")
    with open_tar(a.archive or f"{MIRROR}/{task}.tar") as tar:
        for member in tar:
            match = re.fullmatch(rf"{task}/(imagesTr|labelsTr)/([a-z]+_\d+)\.nii\.gz", member.name)
            if not match:
                continue  # the test images, dataset.json, macOS's ._ files
            folder, case = match.groups()
            if a.list:
                found |= {case} if folder == "labelsTr" and case not in LEFT_OUT[a.dataset] else set()
            elif case in wanted:
                (a.out / case).mkdir(parents=True, exist_ok=True)
                name = "image.nii.gz" if folder == "imagesTr" else "labels.nii.gz"
                with tar.extractfile(member) as data, open(a.out / case / name, "wb") as copy:
                    shutil.copyfileobj(data, copy, 1 << 24)
                found.add((case, name))
                print(case, name, member.size, flush=True)
                if len(found) == 2 * len(wanted):
                    break
    if a.list:
        print(*sorted(found), sep="\n")
    elif len(found) < 2 * len(wanted):
        raise SystemExit(f"not in the archive: {sorted({(c, n) for c in wanted for n in ('image.nii.gz', 'labels.nii.gz')} - found)}")


if __name__ == "__main__":
    main()
