"""PI-CAI Public Training and Development Dataset (Zenodo record 6624726, version 2.0, CC BY-NC 4.0), with the
lesion delineations of DIAGNijmegen/picai_labels (CC BY-NC 4.0): one folder a case, for its clinically significant
prostate cancer lesions drawn by people.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The images are read from the record's five archives (picai_public_images_fold0.zip to fold4.zip, 5.2 to 5.6 GB each)
by HTTP ranges, only the members asked for, without an account, or from RAW/<archive> when it is there; a case's
three sequences are extracted to RAW/<patient_id>/. The lesion maps and the pool's lists are read from picai_labels at
commit ce4a4723d7c46d882a6cbaacb40ed6c4be86282f, a case's map kept as RAW/<folder>/<case>.nii.gz. A case is a study as
PI-CAI names it, <patient_id>_<study_id> (10354_1000360). Needs requests, numpy and SimpleITK.

The pool: the studies whose label map holds a lesion drawn by a person, that is the 220 positive maps of
csPCa_lesion_delineations/human_expert/resampled/ (the delineations of PI-CAI's trained investigators and resident under
expert radiologists, resampled by the provider onto the axial T2) and the 205 of human_expert/Pooch25/ (drawn by hand
for Pooch et al. 2025 on the studies that had only an AI label). The AI-derived maps
(csPCa_lesion_delineations/AI/Bosma22a, anatomical_delineations/) are never read: the repository's folders tell the
human labels from the AI ones. These 425 studies are the ones clinical_information/marksheet.csv marks case_csPCa YES,
which --pool reads instead of the maps. Studies without a lesion (1,075, their map empty) are not cases. Left out: every
study of the 327 patients the repository's additional_resources/ProstateX-mapping.json names (328 studies, 111 of them
in the pool), the PROSTATEx patients the corpus's PROSTATEx_Seg draws from; no patient left has two studies in the pool
(the earliest would be kept). Left out too, BROKEN: a study whose lesion map is not on its T2's grid (found among the
cases drawn).

OUT/<case>/image.nii holds the axial T2 (t2w), the ADC map (adc) and the high b-value diffusion image (hbv) as one
image of three components a voxel, in that order, as 32-bit floats on the T2's grid: the ADC and the high b-value
image, which come on their own (diffusion) grid, are resampled onto the T2 in the scanner's coordinates, with no
transform, by B-spline interpolation, 0 outside, as PI-CAI's own preprocessing (picai_prep, Sample.resample_to_first_scan,
commit 9544f73) does. OUT/<case>/labels.nii.gz is the lesion map, 1 in every lesion whatever its ISUP grade (the expert
maps give 2 to 5, Pooch25's 1), under the T2's header after the script checks it lies on that grid. image.nii is
written uncompressed: fidopt build compresses it the same way every time.
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

RECORD = "https://zenodo.org/api/records/6624726/files"
ARCHIVES = [f"picai_public_images_fold{k}.zip" for k in range(5)]
LABELS = "https://raw.githubusercontent.com/DIAGNijmegen/picai_labels/ce4a4723d7c46d882a6cbaacb40ed6c4be86282f"
HUMAN = ("csPCa_lesion_delineations/human_expert/resampled", "csPCa_lesion_delineations/human_expert/Pooch25")
SEQUENCES = ("t2w", "adc", "hbv")  # the channels t2, adc, dwi, in this order
BROKEN = {"10845_1000861": "its lesion map is not on its T2's grid", "11154_1001177": "its lesion map is not on its T2's grid"}  # found among the cases drawn (2026-10-19)
session = _session()


def repository(path: str):
    """A file of picai_labels at the commit pinned, or None when it has none."""
    reply = session.get(f"{LABELS}/{path}", timeout=300)
    if reply.status_code == 404:
        return None
    reply.raise_for_status()
    return reply


def pool() -> list[str]:
    """The studies with a human lesion map that holds a lesion, the earliest of a patient, less PROSTATEx patients."""
    mapping = repository("additional_resources/ProstateX-mapping.json").json()
    prostatex = {study.split("_")[0] for study in mapping.values()}
    rows = csv.DictReader(io.StringIO(repository("clinical_information/marksheet.csv").text))
    first = {}
    for row in sorted((row for row in rows if row["case_csPCa"] == "YES"), key=lambda row: int(row["study_id"])):
        first.setdefault(row["patient_id"], f"{row['patient_id']}_{row['study_id']}")
    return [case for case in first.values() if case.split("_")[0] not in prostatex and case not in BROKEN]


def lesion_map(raw: Path, case: str) -> Path:
    """RAW/<folder>/<case>.nii.gz, the case's human lesion map: the one of HUMAN's folders that holds a lesion."""
    for folder in HUMAN:
        path = raw / Path(folder).name / f"{case}.nii.gz"
        if not path.exists():
            if (reply := repository(f"{folder}/{case}.nii.gz")) is None:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(reply.content)
        if sitk.GetArrayViewFromImage(sitk.ReadImage(str(path))).any():
            return path
    raise SystemExit(f"{case}: no human lesion map of picai_labels holds a lesion")


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3) and np.allclose(
        a.GetOrigin(), b.GetOrigin(), atol=1e-2) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


if sys.argv[1] == "--pool":
    for case in pool():
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
archives = [open_zip(raw / name if (raw / name).exists() else f"{RECORD}/{name}/content") for name in ARCHIVES]
where = {name: z for z in archives for name in z.namelist()}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    files = []
    for sequence in SEQUENCES:
        member = f"{case.split('_')[0]}/{case}_{sequence}.mha"
        files.append(where[member].extract(member, raw))
    t2, *diffusion = [sitk.Cast(sitk.ReadImage(f), sitk.sitkFloat32) for f in files]
    channels = [t2] + [sitk.Resample(d, t2, sitk.Transform(), sitk.sitkBSpline, 0.0, sitk.sitkFloat32) for d in diffusion]
    image = sitk.Compose(channels)
    image.CopyInformation(t2)
    labels = sitk.ReadImage(str(lesion_map(raw, case)))
    assert same_grid(labels, t2), f"{case}: the lesion map is not on the T2's grid"
    labels = sitk.Cast(sitk.GetImageFromArray((sitk.GetArrayViewFromImage(labels) > 0).astype(np.uint8)), sitk.sitkUInt8)
    labels.CopyInformation(t2)
    (out / case).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out / case / "image.nii"))
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    print(case, flush=True)
