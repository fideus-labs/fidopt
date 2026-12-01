"""NCI-ISBI 2013 prostate: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2015.zF0vlOPv).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The cases are the challenge's 20 held-out cases, those of its leaderboard (Prostate3T-02-*, ProstateDx-02-*) and of
its test (Prostate3T-03-*, ProstateDx-03-*). Each is the transverse T2 series of one patient, from the
TCIA collections Prostate-3T (Radboud University Nijmegen Medical Centre, Siemens 3 T, no endorectal coil) and
PROSTATE-DIAGNOSIS (Boston Medical Center, Philips 1.5 T, endorectal coil), with the central gland and the peripheral
zone outlined by experts, as an NRRD label map the analysis result released after the challenge. The 60 training cases
are neither test nor development cases: 18 of their 30 Prostate-3T images are PROMISE12's RUNMC cases, five of them in
that dataset's pairs, and they are the cases models of this task are trained on. The pool is all 80, the training ones
included, listed from the members of the three label archives (Training/<case>.nrrd, ProstateDx-01-0006's
<case>_correctedLabels.nrrd, <split>/<case>_truth.nrrd), and prepare.py builds any of them.

The three label archives come from the analysis result's page (www.cancerimagingarchive.net/wp-content/uploads/), the
series from the NBIA API, which needs no account, one folder a series in RAW: the one series of a Prostate-3T patient
(its name starting t2_tse_tra), the T2W_TSE_AX series of a PROSTATE-DIAGNOSIS patient, the series the challenge's
manifests list: the one with as many slices as the label map (ProstateDx-01-0055 has two). The
T2 is the series as read: Siemens' 16-bit values, and Philips' stored values times the series' rescale slope (11.7 to
24.9, one a series), which the reader applies, kept as float32. An NRRD holds the voxels of its T2 series; the
Prostate-3T ones place them half a voxel off in their header (the first voxel's corner where the DICOM gives its
centre): each label map is written on its T2's grid, 1 the peripheral zone and 2 the central gland, as delivered.
T2.nii.gz and labels.nii.gz, nothing else changed. Needs SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
LABELS = "https://www.cancerimagingarchive.net/wp-content/uploads/NCI-ISBI-2013-Prostate-Challenge-{}.zip"
T2 = {"Prostate-3T": "t2_tse_tra", "PROSTATE-DIAGNOSIS": "T2W_TSE_AX"}  # the series description of the challenge's T2
if sys.argv[1] == "--pool":
    for split in ("Training", "Leaderboard", "Test"):
        for member in open_zip(LABELS.format(split)).namelist():
            if member.endswith(".nrrd"):
                (Path(sys.argv[2]) / Path(member).stem.split("_")[0]).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=600) as response:
        return response.read()


labels = {}  # case -> its NRRD in RAW
for split in ("Training", "Leaderboard", "Test"):
    archive = raw / f"{split}.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(get(LABELS.format(split)))
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.endswith(".nrrd"):
                labels[Path(member).stem.split("_")[0]] = Path(z.extract(member, raw / "labels"))

series = {}  # case -> its T2 series as the API lists them
for collection, description in T2.items():
    for item in json.loads(get(f"{API}getSeries?Collection={collection}&format=json")):
        if item["PatientID"] in labels and (item.get("SeriesDescription") or "").startswith(description):
            series.setdefault(item["PatientID"], []).append(item)

for case in sys.argv[3:] or info["cases"] + info["development"]:
    label = sitk.ReadImage(str(labels[case]))
    uid, = (item["SeriesInstanceUID"] for item in series[case] if item["ImageCount"] == label.GetSize()[2])  # one T2 a case
    t2 = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid))
    if t2.GetPixelID() == sitk.sitkFloat64:  # Philips: the rescale slope applied
        t2 = sitk.Cast(t2, sitk.sitkFloat32)
    corner = np.array(t2.TransformPhysicalPointToContinuousIndex(label.GetOrigin()))  # the NRRD's first voxel, in T2 voxels
    assert label.GetSize() == t2.GetSize() and np.allclose(label.GetDirection(), t2.GetDirection(), atol=1e-3), case
    assert np.all(np.abs(corner) <= 0.5 + 1e-3), (case, corner)
    values = np.unique(sitk.GetArrayViewFromImage(label))
    assert set(values.tolist()) <= {0, 1, 2}, (case, values)
    label = sitk.Cast(label, sitk.sitkUInt8)
    label.CopyInformation(t2)
    (out / case).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(t2, str(out / case / "T2.nii.gz"), True)
    sitk.WriteImage(label, str(out / case / "labels.nii.gz"), True)
    print(case, t2.GetSize(), np.round(t2.GetSpacing(), 3).tolist(), np.round(corner, 2).tolist(),
          np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=3)[1:].tolist(), flush=True)
