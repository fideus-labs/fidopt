"""The training set of TotalSegmentator's task liver_segments_mr, version 2.0.0: one folder a case, from the dataset's
archive (Dataset576_liver_segments_mr.zip of zenodo.org/records/20746820, 1,109,462,143 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only what is needed is read from the archive (URL below), by HTTP range requests, and nothing is written to RAW: with
--pool the 115 label maps (3 MB), otherwise the image and the label map of each CASE named. Uses SimpleITK, numpy and
requests.

The archive is in nnU-Net v2's layout, 115 cases under random ids: imagesTr/<id>_0000.nii.gz the MR image and
labelsTr/<id>.nii.gz its label map, numbered as TotalSegmentator's task liver_segments_mr numbers the Couinaud segments,
1 liver_segment_1 to 8 liver_segment_8. 56 maps are empty, the paper's negative cohort of scans without the liver; 59
hold segments. Eight of the empty maps carry direction cosines that ITK refuses as not orthonormal: --pool names them
and leaves them out with the other empty ones.

SHARED: 21 images are scans of TotalSegmentator MRI 3.0.0 (zenodo.org/records/22688334) that datasets/TotalSegMRI
selects, found on 2026-10-12 from the same size and affine and the same voxels within 0.006 (the provider wrote them
again as 32-bit or unsigned 16-bit integers with a scale factor, so their bytes differ). 20 are images of TotalSegMRI's
pairs, 12 of its test pairs and 8 of its development pairs: they stay out of the pool, since the corpus holds an image
once. s0253, which TotalSegMRI left over, stays in.

ELSEWHERE: 1oqsYgz8VneMqTBF is TCGA-B8-5158's series AX OP from TCIA's TCGA-KIRC (TotalSegmentator MRI's s0037, an image
of the Imaging Data Commons; found on 2026-10-13 from IDC's index, scanner and slice count, and confirmed by its voxels),
a patient whose MR and CT L2R_AbdomenMRCT holds (Learn2Reg AbdomenMRCT's subject 0002): it stays out of the pool too.
The pool is the 59 cases that hold segments less those 21: 38.

A case folder holds the image and its label map, copied byte for byte (image.nii.gz, labels.nii.gz). A case stops with
an error when it is one of TotalSegMRI's images or when its label map is not on its image's grid.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/20746820/files/Dataset576_liver_segments_mr.zip/content"
SIZE = 1109462143
ROOT = "Dataset576_liver_segments_mr"
SHARED = {  # case: (the TotalSegmentator MRI scan it is, its pair in TotalSegMRI)
    "AgZ8ljfI39gVofxC": ("s0168", "test s0238_s0168"), "1TXdtAw1x4e9dHvl": ("s0182", "test s0260_s0182"),
    "v0a0G8khhAzeMsxS": ("s0184", "test s0265_s0184"), "o3WmgY50gmBK32iq": ("s0189", "test s0189_s0170"),
    "Gd5398ZYMOJifYu3": ("s0195", "test s0195_s0271"), "N6UddFM0xQMPHiuE": ("s0213", "test s0278_s0213"),
    "YIMSjo3ZL9jfEIsC": ("s0235", "test s0235_s0248"), "nV9RzI18Sw46Y34u": ("s0248", "test s0235_s0248"),
    "PRM45ZiupGJDmpQo": ("s0260", "test s0260_s0182"), "fvNc4vwTIxZM4llb": ("s0272", "test s0204_s0272"),
    "GwCmdjK29ciGmNZb": ("s0281", "test s0228_s0281"), "3kz5yIBfcwwl7sLm": ("s0295", "test s0295_s0180"),
    "7PjFSiY4Oyjj5nlh": ("s0155", "development s0155_s0207"), "k4ZAEnBOXvo9i0iK": ("s0158", "development s0242_s0158"),
    "DIJNNIsFW7nNMLKo": ("s0166", "development s0166_s0159"), "sn1hmJlj6lXCNl5c": ("s0197", "development s0254_s0197"),
    "4fBAadbkrWlohMl5": ("s0199", "development s0293_s0199"), "doPJ7LGkZu8HIzw9": ("s0252", "development s0252_s0171"),
    "VkzC3WplSCKBlqCa": ("s0289", "development s0289_s0270"), "edm8Zr6tCazTHVpR": ("s0293", "development s0293_s0199"),
    "9hkzufdr5cw30T4M": ("s0253", ""),  # left over by TotalSegMRI: in the pool
}
ELSEWHERE = {"1oqsYgz8VneMqTBF": "TCGA-B8-5158, whose MR and CT L2R_AbdomenMRCT holds"}  # case: the patient another dataset holds
CORPUS = {case for case, (_, pair) in SHARED.items() if pair} | set(ELSEWHERE)

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("Dataset576_liver_segments_mr.zip is not the archive pinned")


def read(member: str, path: Path) -> sitk.Image:
    """The member's bytes written to path as they are, and the image they hold."""
    path.write_bytes(archive.read(f"{ROOT}/{member}"))
    return sitk.ReadImage(str(path))


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


if sys.argv[1] == "--pool":
    with tempfile.TemporaryDirectory() as work:
        for info in archive.infolist():
            name = info.filename.removeprefix(f"{ROOT}/labelsTr/")
            if name == info.filename or not name.endswith(".nii.gz") or name[:-7] in CORPUS:
                continue
            try:
                labels = sitk.GetArrayFromImage(read(f"labelsTr/{name}", Path(work) / name))  # a copy: a view outlives no image
            except RuntimeError as error:  # an empty map whose direction cosines ITK refuses (see above)
                print(f"{name[:-7]}: left out, {str(error).strip().splitlines()[-1]}", file=sys.stderr)
                continue
            if labels.any():
                (Path(sys.argv[2]) / name[:-7]).mkdir(parents=True, exist_ok=True)
    sys.exit()
out, descriptor = Path(sys.argv[2]), json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or descriptor["cases"] + descriptor["development"]:
    if case in CORPUS:
        raise SystemExit(f"{case}: " + (ELSEWHERE[case] if case in ELSEWHERE else f"TotalSegMRI's {SHARED[case][0]}") + ", already in the corpus")
    (out / case).mkdir(parents=True, exist_ok=True)
    image = read(f"imagesTr/{case}_0000.nii.gz", out / case / "image.nii.gz")
    if not same_grid(image, read(f"labelsTr/{case}.nii.gz", out / case / "labels.nii.gz")):
        raise SystemExit(f"{case}: the label map is not on the image's grid")
    print(case, "written", flush=True)
