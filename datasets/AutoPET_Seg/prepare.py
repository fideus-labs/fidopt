"""FDG-PET-CT-Lesions (autoPET), lesions on the PET: one folder a study, from TCIA (doi.org/10.7937/gkr0-xv29).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the PET and the SEG of each study from TCIA's NBIA API, which needs no account (the defaced images, CC BY
4.0), one folder a series. The CT is not downloaded: a case is the PET alone. The pool is the 470 studies of the
descriptor's strata, each a patient's first study with lesions (the collection's clinical file gives the diagnosis): a
negative study, or a patient's later one, is no case here. In each case folder of OUT, both on the PET's own grid:

- SUV.nii.gz: the attenuation-corrected PET (Bq/mL, each slice's rescale slope applied by the reader) in body-weight
  SUV, as ../AutoPET_CTPET_Syn/prepare.py computes it (its suv_factor: the weight over the dose decayed from the
  injection to the start of the series, the time the scanner corrects every slice to); float32.
- lesions.nii.gz: the SEG's lesion segment, 1 inside, as ../AutoPETCT/prepare.py reads it (its lesions: each frame to
  the PET slice at its position, the SEGs whose rows run bottom up included).
- ignore.nii.gz: 1 where the PET reads exactly 0, which holds no data: the box the defacing blanked from the base of
  the neck up, where the collection keeps the lesions drawn on the original images (its page: "retained but are not
  useful with the defaced images"), and the air around the body, which these PETs store as exact zeros.

Every study of the pool is positive by the collection's clinical file. Two studies drawn were taken out of the pool and
the draw redone: PETCT_76ebd5c736_2005-12-29, whose three lesions all lie in the blanked box (no truth where its PET
holds data), and PETCT_1f65acff65_2007-05-06, whose header puts the injection 5.6 minutes before the PET starts
against the protocol's 60, so that no SUV can be computed (suv_factor stops on it). A third, drawn when the dataset
grew, was taken out too: PETCT_aa27cb9156_2003-12-14, whose SEG refers to another PET series than its study's (lesions
stops on it). Needs pydicom, SimpleITK, numpy and requests.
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
from fetch import TCIA, tcia_series


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    auto, syn = sibling("AutoPETCT"), sibling("AutoPET_CTPET_Syn")
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=FDG-PET-CT-Lesions&format=json", timeout=600) as response:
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
        for name in set().union(*json.loads((HERE / "dataset.json").read_text())["draw"]["strata"].values()):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
