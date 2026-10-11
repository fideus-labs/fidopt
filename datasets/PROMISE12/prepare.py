"""PROMISE12: one folder a pair of patients, from the challenge's test and live-challenge archives
(zenodo.org/records/8026660, version of 2023-06-07).

    python prepare.py SOURCE OUT [PAIR ...]

SOURCE is a folder holding test_data.zip and livechallenge_test_data.zip, or the record's URL
(https://zenodo.org/api/records/8026660/files), from which remotezip reads only the cases asked for. Each case is a
transverse T2-weighted MR of the prostate with the reference segmentation of the gland (Case<nn>_segmentation: 1
the prostate, 0 elsewhere), as MetaImage files: 30 test cases and 20 live-challenge cases, whose segmentations the
2023 version of the record includes. The 50 training cases (training_data.zip) are not used, so that a model trained
on them has seen none of the corpus's pairs.

Each of the four centres provided 25 cases, split at random into training, test and live cases, stratified by centre
(doi.org/10.1016/j.media.2013.12.002, section 2.1). The paper gives the centre of each test and live case (its
figures 3 and 4, which number the cases from 1; the archives from Case00):

             test        live
    HK       Case22-29   Case05-09    Siemens 1.5 T, endorectal coil
    BIDMC    Case07-13   Case10-14    GE 3 T, endorectal coil
    UCL      Case14-21   Case00-04    Siemens 1.5 and 3 T
    RUNMC    Case00-06   Case15-19    Siemens 3 T

A case is named test-Case<nn> or live-Case<nn>. A pair joins two patients of one centre: the test and live cases of
a centre are put in the order of sha256("2026:PROMISE12:<case>") and paired two by two in that order, the first of a
pair being the fixed image. UCL and HK have 13 cases and leave the last one out (live-Case00, test-Case27): 24 pairs,
all of them, or the ones named. The image and its segmentation are written as NIfTI (fixed_T2.nii.gz,
fixed_prostate.nii.gz, moving_T2.nii.gz, moving_prostate.nii.gz), nothing else changed. Needs SimpleITK, and remotezip
for the URL.

The organ labels are TotalSegmentator's (task total_mr) on each image, written next to these files afterwards by
datasets/segment.py: segment.py total_mr OUT fixed_T2.nii.gz moving_T2.nii.gz PAIR ...
"""
import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path

import SimpleITK as sitk

ARCHIVES = {"test": "test_data.zip", "live": "livechallenge_test_data.zip"}
CENTRES = {"HK": {"test": range(22, 30), "live": range(5, 10)}, "BIDMC": {"test": range(7, 14), "live": range(10, 15)},
           "UCL": {"test": range(14, 22), "live": range(0, 5)}, "RUNMC": {"test": range(0, 7), "live": range(15, 20)}}

pairs = {}
for parts in CENTRES.values():
    cases = sorted((f"{part}-Case{n:02d}" for part, numbers in parts.items() for n in numbers),
                   key=lambda c: hashlib.sha256(f"2026:PROMISE12:{c}".encode()).hexdigest())
    pairs |= {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(cases[::2], cases[1::2])}

if __name__ == "__main__":
    source, out = sys.argv[1], Path(sys.argv[2])
    if source.startswith("http"):
        from remotezip import RemoteZip
        archives = {part: RemoteZip(f"{source}/{name}/content") for part, name in ARCHIVES.items()}
    else:
        archives = {part: zipfile.ZipFile(Path(source) / name) for part, name in ARCHIVES.items()}
    with tempfile.TemporaryDirectory() as work:
        for name in sys.argv[3:] or pairs:
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            for side, case in zip(("fixed", "moving"), pairs[name]):
                part, number = case.split("-")
                for item, target in ((number, "T2"), (f"{number}_segmentation", "prostate")):
                    archives[part].extract(f"{item}.mhd", f"{work}/{part}"), archives[part].extract(f"{item}.raw", f"{work}/{part}")
                    image = sitk.ReadImage(f"{work}/{part}/{item}.mhd")
                    if target == "prostate":  # stored as signed 8-bit, 0 and 1
                        image = sitk.Cast(image, sitk.sitkUInt8)
                    sitk.WriteImage(image, str(folder / f"{side}_{target}.nii.gz"), True)
            print(name, flush=True)
