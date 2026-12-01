"""NFBS (Neurofeedback Skull-stripped repository): one folder a participant's T1-weighted MR, from the Preprocessed
Connectomes Project's archive on INDI's public bucket, NFBS_Dataset.tar.gz (1,751,464,473 bytes, MD5
06c467ac9ab6cbdb8185e6643879721d), no account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a participant; the pool is the archive's 125 participant folders (POOL). The archive is gzip, which cannot be
read by ranges: it is fetched whole into RAW once and checked against its MD5.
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
POOL = """A00028185 A00028352 A00032875 A00033747 A00034854 A00035072 A00035827 A00035840 A00037112 A00037511 A00037848
A00038642 A00038998 A00039391 A00039431 A00040151 A00040193 A00040524 A00040573 A00040623 A00040628 A00040640
A00040944 A00043299 A00043520 A00043677 A00043704 A00043721 A00043722 A00043998 A00045590 A00050940 A00051539
A00051548 A00051676 A00051927 A00052125 A00052181 A00052340 A00052500 A00052560 A00053455 A00053473 A00053475
A00053850 A00053851 A00053902 A00054019 A00054441 A00054504 A00054857 A00054914 A00055121 A00055373 A00055446
A00055447 A00055542 A00055738 A00055763 A00055806 A00056097 A00056306 A00056452 A00056556 A00056627 A00056898
A00056949 A00057005 A00057035 A00057182 A00057203 A00057235 A00057372 A00057444 A00057786 A00057808 A00057965
A00058214 A00058218 A00058503 A00058552 A00058667 A00058952 A00058999 A00059344 A00059346 A00059428 A00059756
A00059845 A00059911 A00060006 A00060093 A00060169 A00060259 A00060279 A00060372 A00060407 A00060430 A00060471
A00060480 A00060516 A00060632 A00060848 A00060925 A00061204 A00061276 A00061387 A00061709 A00061711 A00061806
A00062210 A00062248 A00062266 A00062282 A00062288 A00062351 A00062917 A00062934 A00062942 A00063008 A00063103
A00063326 A00063368 A00063589 A00064081""".split()  # the archive's participant folders

if sys.argv[1] == "--pool":
    for case in POOL:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
archive = download_file(raw / "NFBS_Dataset.tar.gz", URL, MD5)
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
names = set(sys.argv[3:] or info["cases"] + info["development"])
with open_tar(archive) as tar:  # one pass through the gzip stream
    for member in tar:
        parts = Path(member.name).parts
        if len(parts) != 3 or not member.isfile() or parts[1] not in names:
            continue
        case, file = parts[1], parts[2]
        role = {f"sub-{case}_ses-NFB3_T1w.nii.gz": "image", f"sub-{case}_ses-NFB3_T1w_brainmask.nii.gz": "labels"}.get(file)
        if role:
            (out / case).mkdir(parents=True, exist_ok=True)
            (out / case / f"{role}.nii.gz").write_bytes(tar.extractfile(member).read())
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
