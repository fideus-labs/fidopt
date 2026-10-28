"""T2-weighted Kidney MRI: one folder a subject, from the dataset's two archives (Healthy_Control.zip, 77 MB, and
CKD.zip, 83 MB, of zenodo.org/records/5153568), unpacked into one folder.

    unzip Healthy_Control.zip -d RAW && unzip CKD.zip -d RAW && python prepare.py RAW OUT

The archives hold a scan and its mask a file each, <subject>_T2W.nii.gz and <subject>_T2W_mask.nii.gz, for the 60
subjects of subject_information.csv: HC_01 to HC_30, healthy volunteers, and CKD_01 to CKD_30, patients with chronic
kidney disease. The ten subjects scanned five times in one session, HC_26 to HC_30 and CKD_26 to CKD_30, have
<subject>_T2W_1 to _5 instead: they keep their first scan, so that a subject is one case. The scan and its mask are
copied byte for byte as T2W.nii.gz and T2W_mask.nii.gz; nothing is changed (the masks of some subjects are stored as
floats, 0.0 and 1.0, which the scorer reads as labels).
"""
import shutil
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for scan in sorted(raw.glob("*_T2W.nii.gz")) + sorted(raw.glob("*_T2W_1.nii.gz")):
    subject = scan.name.split("_T2W")[0]
    (out / subject).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scan, out / subject / "T2W.nii.gz")
    shutil.copyfile(scan.with_name(scan.name.replace(".nii.gz", "_mask.nii.gz")), out / subject / "T2W_mask.nii.gz")
    print(subject, flush=True)
