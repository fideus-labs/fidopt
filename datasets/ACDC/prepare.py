"""ACDC: one folder a patient, from the ACDC collection of the CREATIS portal
(https://humanheart-project.creatis.insa-lyon.fr/database/#collection/637218c173e9f0047faa00fb: its folder "database"
holds training/ and testing/, one folder a patient; public download, no account).

    python prepare.py RAW OUT CASE...

RAW holds the patient folders (in any subfolder), CASE is a patient as the portal names it (patient101). Needs SimpleITK.

Info.cfg of each patient gives its end-diastolic and end-systolic frames (ED, ES); the folder holds those two frames
of the cine (patient101_frame01.nii.gz) and their labels (patient101_frame01_gt.nii.gz: 1 the right ventricular
cavity, 2 the myocardium, 3 the left ventricular cavity). The fixed image is the ED frame, the moving image the ES
frame, voxels as stored, the two on one grid.

The files' headers contradict themselves: pixdim holds the scan's voxel size (1.5625 x 1.5625 x 10 mm on patient103),
but the one transform they set, the sform, has 1 mm voxels. ITK reads pixdim (and warns of
"unexpected scales in sform"), nibabel the sform. Each file is written again with SimpleITK, with the geometry ITK
reads (pixdim, the identity direction, the origin at zero), so that every reader finds one; no voxel is changed.
"""
import sys
from pathlib import Path

import SimpleITK as sitk

raw, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
for case in wanted:
    (folder,) = raw.rglob(case)
    info = dict(line.split(":", 1) for line in (folder / "Info.cfg").read_text().splitlines() if ":" in line)
    (out / case).mkdir(parents=True, exist_ok=True)
    for side, phase in (("fixed", "ED"), ("moving", "ES")):
        frame = f"{case}_frame{int(info[phase]):02d}"
        for source, name in ((f"{frame}.nii.gz", f"{side}_MR.nii.gz"), (f"{frame}_gt.nii.gz", f"{side}_labels.nii.gz")):
            sitk.WriteImage(sitk.ReadImage(str(folder / source)), str(out / case / name), True)
    print(case, info["Group"].strip(), "ED", info["ED"].strip(), "ES", info["ES"].strip(), flush=True)
