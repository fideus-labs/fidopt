"""3D MR image database of multiple sclerosis patients (lit.fe.uni-lj.si/en/research/resources/3D-MR-MS/, University of
Ljubljana): one folder a patient, its four co-registered MR sequences as one image, its brain mask and the consensus
of its white matter lesions.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The page links six zips of five patients each, 3D-MR-MS_patient01-05.zip to 3D-MR-MS_patient26-30.zip, pinned below
by their ETags; the pool is their 30 patients. A patient's folder, patientNN/, holds patientNN_T1W, _T1WKS
(contrast-enhanced), _T2W and _FLAIR, co-registered to the FLAIR and bias corrected by the provider,
patientNN_brainmask and patientNN_consensus_gt (all .nii.gz), the affine transforms and raw/ (the sequences in their
own space). A case is patient NN, named patientNN. Only its six co-registered files are read, by HTTP range requests,
nothing to RAW.

- image.nii: the four sequences as one vector image on the FLAIR's grid, channels t1, t1c, t2, flair, their 16-bit
  values as 32-bit floats.
- mask.nii.gz: the provider's brain mask, 1 inside.
- labels.nii.gz: 1 where the consensus mask is not 0, under the FLAIR's header. The consensus files' origin is half
  a voxel off the FLAIR's along each axis (0.4, 0.23, 0.23 mm on patient01); their voxels are the FLAIR's: the lesions
  read brightest on the FLAIR unmoved, darker moved one voxel either way along any axis.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

PAGE = "https://lit.fe.uni-lj.si/data/research/resources/3D-MR-MS/3D-MR-MS_patient{:02d}-{:02d}.zip"
ETAGS = {1: "2e224a28-55d10d66ed180", 6: "2b3feaaf-55d10d9e3d400", 11: "2ee9a699-55d10de4cfa80",
         16: "2a6b4ab5-55e7979425f80", 21: "2f13be29-55e796f7bee80", 26: "2abef9d5-55e797c004700"}
SEQUENCES = ("T1W", "T1WKS", "T2W", "FLAIR")  # the channels t1, t1c, t2, flair, in this order

if sys.argv[1] == "--pool":
    for patient in range(1, 31):
        (Path(sys.argv[2]) / f"patient{patient:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

archives = {}
for first, etag in ETAGS.items():
    url = PAGE.format(first, first + 4)
    assert _session().head(url, timeout=300).headers["ETag"].strip('"') == etag, f"{url} changed"
    archives[first] = open_zip(url)


def read(patient: int, suffix: str) -> sitk.Image:
    name = f"patient{patient:02d}/patient{patient:02d}_{suffix}.nii.gz"
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(archives[(patient - 1) // 5 * 5 + 1].read(name)), file.flush()
        return sitk.ReadImage(file.name)


def binary(image: sitk.Image, grid: sitk.Image) -> sitk.Image:
    off = np.abs(np.subtract(image.GetOrigin(), grid.GetOrigin()))
    assert image.GetSize() == grid.GetSize() and np.all(off <= np.array(grid.GetSpacing()) / 2 + 1e-3)
    out = sitk.GetImageFromArray((sitk.GetArrayViewFromImage(image) != 0).astype(np.uint8))
    out.CopyInformation(grid)
    return out


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    patient, folder = int(case[7:]), Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    images = [read(patient, s) for s in SEQUENCES]
    flair = images[-1]
    for image in images:
        assert image.GetSize() == flair.GetSize() and np.allclose(image.GetOrigin(), flair.GetOrigin(), atol=1e-3) and \
            np.allclose(image.GetSpacing(), flair.GetSpacing(), atol=1e-4) and np.allclose(image.GetDirection(), flair.GetDirection(), atol=1e-4), case
        image.CopyInformation(flair)
    sitk.WriteImage(sitk.Compose([sitk.Cast(i, sitk.sitkFloat32) for i in images]), str(folder / "image.nii"))
    sitk.WriteImage(binary(read(patient, "brainmask"), flair), str(folder / "mask.nii.gz"), True)
    labels = binary(read(patient, "consensus_gt"), flair)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(flair.GetSpacing()) / 1000
    print(case, flair.GetSize(), np.round(flair.GetSpacing(), 3).tolist(),
          [sitk.GetPixelIDValueAsString(i.GetPixelID()) for i in images], f"{ml:.2f} mL", flush=True)
