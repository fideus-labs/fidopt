"""PSMA-PET-CT-Lesions (autoPET III and IV), lesions on the PET: one folder a study, from TCIA (doi.org/10.7937/r7ep-3x37).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the PET and the SEG of each study from TCIA's NBIA API, which needs no account (the defaced images, CC BY
4.0), one folder a series. The CT is not downloaded: a case is the PET alone. In each case folder of OUT, both on the
PET's own grid, as ../AutoPET_Seg/prepare.py makes them for the FDG studies:

- SUV.nii.gz: the attenuation-corrected PET (Bq/mL, each slice's rescale slope applied by the reader) in body-weight
  SUV, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor (the weight over the dose decayed from the injection to the
  start of the series, the time all three scanners correct every slice to); float32.
- lesions.nii.gz: the SEG's lesion segment, 1 inside, as ../AutoPSMA/prepare.py reads it (its lesions: each frame to
  the PET slice at its position).
- ignore.nii.gz: 1 where the PET reads exactly 0, which holds no data: the box the defacing blanked over the skull
  base and the neck, and the air around the body, which these PETs store as exact zeros.

The pool is the 270 studies the descriptor's strata list by scanner: each patient's first study with lesions, less the
patients of AutoPSMA, PSMAFollowUp and AutoPSMA_CTPET_Syn. Every study of the pool is positive by its SEG's description
("Tumor lesions detected"). PSMA_e3c4639102fe5c51 is out of the pool: its header gives no SUV
(../AutoPSMA_CTPET_Syn/prepare.py). The list reads those datasets and a header, so it is the descriptor's rather than
redrawn from the API. Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import TCIA, tcia_series  # noqa: E402


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    auto, syn = sibling("AutoPSMA"), sibling("AutoPET_CTPET_Syn")
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=PSMA-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    studies = {}
    for item in listing:
        studies.setdefault(f"{item['PatientID']}_{item['StudyDate'][:10]}", {})[item["Modality"]] = item["SeriesInstanceUID"]
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        uids, folder = studies[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        series = tcia_series(raw, uids["PT"])
        pet = sitk.Cast(auto.read(series, uids["PT"]), sitk.sitkFloat32) * syn.suv_factor(series)
        lesions = auto.lesions(tcia_series(raw, uids["SEG"]), pet, uids["PT"])
        blank = sitk.Cast(pet == 0, sitk.sitkUInt8)
        for image, file in ((pet, "SUV"), (lesions, "lesions"), (blank, "ignore")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(lesions) > 0]
        print(name, pet.GetSize(), f"{inside.size} lesion voxels, {(inside == 0).sum()} where the PET reads 0, SUV in them: "
              f"median {np.median(inside):.1f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        strata = json.loads((HERE / "dataset.json").read_text())["draw"]["strata"]
        for name in set().union(*strata.values()):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
