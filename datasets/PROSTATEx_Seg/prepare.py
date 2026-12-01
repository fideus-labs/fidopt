"""PROSTATEx gland zones: one folder an exam, from github.com/rcuocolo/PROSTATEx_masks (commit 21b9dfd, 2022-07-26).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The repository holds, for the 204 exams of the PROSTATEx training set (TCIA, Radboud University Medical Centre), the
axial T2 the readers drew on, converted from the DICOM series with dcm2niix (Files/prostate/Images, the series named
in Files/prostate/image_list.csv), and three binary masks on its grid: the whole gland (mask_prostate), the
peripheral zone (mask_pz) and the rest of the gland, that is the transition zone, the central zone and the anterior
stroma (mask_tz). The files asked for are downloaded into RAW under the repository's own paths, about 4 MB an exam.
The pool is the 204 exams image_list.csv names less the one left out below, 203; a case is an exam (ProstateX-0000).

T2.nii.gz is the repository's file, byte for byte. labels.nii.gz is 1 where mask_pz is set and 2 where mask_tz is,
on the T2's grid (the masks' headers repeat it within 0.01 mm); the two never overlap, and mask_prostate, which is
their union but for a few voxels on 57 exams (at most 0.04 mL), is not used. Nothing else changed.

Left out: ProstateX-0082, whose T2 series is ProstateISBI2013's test case Prostate3T-03-0001, voxel for voxel. The
lesion masks (Files/lesions) are not used. Three kinds of file name in the mask folders: ProstateX-0000_pz, the
patient's number on three digits for thirteen exams, VOLUME-0202 and VOLUME-0203.
Needs SimpleITK and numpy.
"""
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BASE = "https://raw.githubusercontent.com/rcuocolo/PROSTATEx_masks/21b9dfde9da4f7b719c206fe1ca00ae31d6f5cf3/Files/prostate/"
ELSEWHERE = {"ProstateX-0082"}  # in ProstateISBI2013
if sys.argv[1] == "--pool":
    with urllib.request.urlopen(BASE + "image_list.csv", timeout=600) as reply:
        for case in {line.split("_")[0] for line in reply.read().decode().split()[1:]} - ELSEWHERE:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def fetch(*names: str) -> Path:
    """The first of these repository files that exists, kept in RAW."""
    for name in names:
        path = raw / "Files/prostate" / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(BASE + name, timeout=600) as reply:
                    path.write_bytes(reply.read())
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                continue
        return path
    raise SystemExit(f"none of {names} in the repository")


series = {line.split("_")[0]: line for line in fetch("image_list.csv").read_text().split()[1:]}  # ProstateX-0000_t2_tse_tra_4
assert len(series) == 204, len(series)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case in ELSEWHERE:
        raise SystemExit(f"{case} is in another dataset of the corpus")
    n = int(case[-4:])
    t2 = fetch(f"Images/{series[case]}.nii.gz")
    image, labels = sitk.ReadImage(str(t2)), None
    for value, zone in ((1, "pz"), (2, "tz")):
        mask = sitk.ReadImage(str(fetch(*(f"mask_{zone}/{stem}_{zone}.nii.gz" for stem in (case, f"ProstateX-{n:03d}", f"VOLUME-{n:04d}")))))
        assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.01) \
            and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-3), (case, zone)
        array = sitk.GetArrayFromImage(mask) > 0
        assert array.any(), (case, zone)
        labels = np.zeros(array.shape, np.uint8) if labels is None else labels
        assert not labels[array].any(), (case, "the two zones overlap")
        labels[array] = value
    label = sitk.GetImageFromArray(labels)
    label.CopyInformation(image)
    (out / case).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(t2, out / case / "T2.nii.gz")
    sitk.WriteImage(label, str(out / case / "labels.nii.gz"), True)
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), np.bincount(labels.ravel(), minlength=3)[1:].tolist(), flush=True)
