"""NFBS (Neurofeedback Skull-stripped repository): one folder a participant's T1-weighted MR, from the Preprocessed
Connectomes Project's archive on INDI's public bucket, NFBS_Dataset.tar.gz (1,751,464,473 bytes, MD5
06c467ac9ab6cbdb8185e6643879721d), no account.

    python prepare.py RAW OUT [CASE ...]    the participants named, by default the descriptor's test and development cases
    python prepare.py --pool RAW OUT        one empty folder a participant, for fidopt draw

The archive is gzip, which cannot be read by ranges: it is fetched whole into RAW once and checked against its MD5.
A participant's folder NFBS_Dataset/<id>/ holds sub-<id>_ses-NFB3_T1w.nii.gz (the defaced T1, MPRAGE, 1 mm) and
sub-<id>_ses-NFB3_T1w_brainmask.nii.gz; a case gets the T1 as image.nii.gz, byte for byte, and the mask as labels.nii.gz,
1 in the brain. The masks are stored as floats: 1 in the brain, 0 outside, and on each up to a few hundred voxels hold a
fraction (a resampling's trace); those of 0.5 or more count as brain. A case stops with an error when the mask is not
on the image's grid. Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_tar

URL = "https://fcp-indi.s3.amazonaws.com/data/Projects/RocklandSample/NFBS_Dataset.tar.gz"
MD5 = "06c467ac9ab6cbdb8185e6643879721d"

pool = sys.argv[1] == "--pool"
raw, out = Path(sys.argv[2 if pool else 1]), Path(sys.argv[3 if pool else 2])
archive = download_file(raw / "NFBS_Dataset.tar.gz", URL, MD5)
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
names = None if pool else set(sys.argv[3:] or info["cases"] + info["development"])
with open_tar(archive) as tar:  # one pass through the gzip stream
    for member in tar:
        parts = Path(member.name).parts
        if len(parts) != 3 or not member.isfile():
            continue
        case, file = parts[1], parts[2]
        if pool:
            (out / case).mkdir(parents=True, exist_ok=True)
            continue
        if case not in names:
            continue
        role = {f"sub-{case}_ses-NFB3_T1w.nii.gz": "image", f"sub-{case}_ses-NFB3_T1w_brainmask.nii.gz": "labels"}.get(file)
        if role:
            (out / case).mkdir(parents=True, exist_ok=True)
            (out / case / f"{role}.nii.gz").write_bytes(tar.extractfile(member).read())
if not pool:
    for case in sorted(names):
        image, mask = (sitk.ReadImage(str(out / case / f"{f}.nii.gz")) for f in ("image", "labels"))
        same = image.GetSize() == mask.GetSize() and np.allclose(image.GetOrigin(), mask.GetOrigin(), atol=1e-3) and \
            np.allclose(image.GetSpacing(), mask.GetSpacing(), atol=1e-4) and np.allclose(image.GetDirection(), mask.GetDirection(), atol=1e-4)
        if not same:
            raise SystemExit(f"{case}: the mask is not on the image's grid")
        values = sitk.GetArrayViewFromImage(mask)
        fractions = int(((values > 0) & (values < 1)).sum())
        sitk.WriteImage(sitk.Cast(mask >= 0.5, sitk.sitkUInt8), str(out / case / "labels.nii.gz"), True)
        print(case, image.GetSize(), np.round(image.GetSpacing(), 2), f"{fractions} fractional voxels", flush=True)
