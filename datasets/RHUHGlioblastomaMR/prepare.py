"""RHUH-GBM: one folder a patient, the pre-operative MR and its tumour labels, from TCIA (doi.org/10.7937/4545-c905).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's NIfTI package, version 1, as "Download" on the collection page gives it (Brain-extracted
Images, Segmentations, CC BY 4.0): an IBM Aspera faspex public link, no account, to one package of 2.9 GB that IBM's
aspera-cli receives whole (ascli faspex5 packages receive --url=<link> 684 /RHUH-GBM_nii_v1 /RHUH-GBM-nii-v1.sums
--to-folder=RAW); single files are symbolic links the server will not send. RAW/RHUH-GBM_nii_v1/RHUH-nnnn/<t>/ holds
three timepoints, 0 before surgery, 1 early after, 2 at recurrence, each RHUH-nnnn_<t>_{t1,t1ce,t2,flair,adc,
segmentations}.nii.gz; every file is checked against the package's RHUH-GBM-nii-v1.sums.

A case is a patient's timepoint 0; the pool is the package's 40 patients, RHUH-0001 to RHUH-0040 (the collection
page's clinical data lists the same). OUT/<case> receives image.nii, the T1, post-contrast T1, T2 and FLAIR as one
image of four components a voxel in that order, their values and pixel type untouched, and seg.nii.gz, the
segmentation copied byte for byte (1 necrosis, 2 peritumoral signal change, 3 enhancing tumour). The provider
registered every series to the post-contrast T1 on SRI24 at 1 mm and skull-stripped it, so the sequences and the labels
lie on one grid, which the script checks. The ADC map is not used. image.nii is written uncompressed: fidopt build
compresses it the same way every time.

Needs SimpleITK.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("t1", "t1ce", "t2", "flair")  # the channels, in this order

if sys.argv[1] == "--pool":
    for n in range(1, 41):  # the package's .sums: 720 files, six for each of three timepoints of 40 patients
        (Path(sys.argv[2]) / f"RHUH-{n:04d}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
sums = dict(reversed(line.split()) for line in (raw / "RHUH-GBM-nii-v1.sums").read_text().splitlines())
assert len(sums) == 720 and hashlib.md5((raw / "RHUH-GBM-nii-v1.sums").read_bytes()).hexdigest() == "7c3fea9841c8fb509178d347c8d73370", "not the package pinned"
for case in sys.argv[3:] or info["cases"] + info["development"]:
    files = {q: raw / f"RHUH-GBM_nii_v1/{case}/0/{case}_0_{q}.nii.gz" for q in (*SEQUENCES, "segmentations")}
    for path in files.values():
        assert hashlib.md5(path.read_bytes()).hexdigest() == sums[str(path.relative_to(raw))], f"{path}: not the package's file"
    images = [sitk.ReadImage(str(files[q])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files["segmentations"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{case}: the sequences and the labels are not on one grid, or not of one pixel type"
    (out / case).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / case / "image.nii"))
    shutil.copyfile(files["segmentations"], out / case / "seg.nii.gz")
    print(case, flush=True)
