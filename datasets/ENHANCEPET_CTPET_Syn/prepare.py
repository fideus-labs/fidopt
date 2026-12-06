"""ENHANCE.PET 1.6k (AWS Open Data, s3://enhance-pet-1-6k, release of 2025-08-13), its Leipzig studies (CC BY 4.0), CT
to PET: one folder a patient, the CT and the FDG-PET of one PET/CT session, on the PET's grid.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --pin                source.json: the ETag of each file of the descriptor's cases

The files are fetched into RAW as ../EnhancePETBodyCT/prepare.py fetches them (If-Match on the ETags source.json pins
for the descriptor's cases, on those the bucket lists for any other), whose one-study-a-patient rule makes the pool:
Leipzig's 373 patients, listed from PT-details.xlsx. Leipzig's PETs are in Bq/mL (PT-details.xlsx's Units, BQML); 180
of Careggi's 199 are scanner counts (CNTS) that the files give no factor to convert, so Careggi is left out as a
whole. A case reads, all three on the PET's grid:

- CT.nii.gz: imaging-data/images/CT/<study>.nii.gz brought onto the PET's grid through the scanner's frame (one session,
  one frame), as ../AutoPET_CTPET_Syn/prepare.py brings it: a cubic B-spline, -1024 outside the CT, rounded to whole
  Hounsfield units;
- SUV.nii.gz: imaging-data/images/PT/<study>.nii.gz in body-weight SUV: the weight over the dose decayed from the
  injection to the series time (PT-details.xlsx's Weight, Dose, Radiopharmaceutical Start Time and Series Time, the
  half-life of fluorine-18, 6586.2 s), float32;
- mask.nii.gz: the body where the PET holds data, as ../AutoPET_CTPET_Syn/prepare.py makes it.

Needs SimpleITK, numpy and requests (and pydicom, which the sibling imports).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
HALF_LIFE = 6586.2  # fluorine-18, seconds


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def keys(study: str) -> list[str]:
    return [f"imaging-data/images/CT/{study}.nii.gz", f"imaging-data/images/PT/{study}.nii.gz"]


def main() -> None:
    seg = sibling("EnhancePETBodyCT")
    if sys.argv[1] == "--pool":
        for study in seg.patients([r for r in seg.studies() if seg.SITES.get(r["Data-Source"]) == "Leipzig"]):
            (Path(sys.argv[2]) / study).mkdir(parents=True, exist_ok=True)
        return
    auto = sibling("AutoPET_CTPET_Syn")
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--pin":
        seg.pin(HERE, {case: keys(case) for case in info["cases"] + info["development"]})
        return
    source, rows = json.loads((HERE / "source.json").read_text()), {r["Patient"]: r for r in seg.studies()}
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        row = rows[case]
        assert seg.SITES.get(row["Data-Source"]) == "Leipzig" and row["Units"] == "BQML", (case, row["Data-Source"], row["Units"])
        ct_key, pt_key = keys(case)
        etags = source.get(case) or seg.listing(keys(case))
        pet = sitk.Cast(sitk.ReadImage(str(seg.fetch(raw, pt_key, etags[pt_key]))), sitk.sitkFloat32)
        ct = sitk.ReadImage(str(seg.fetch(raw, ct_key, etags[ct_key])))
        elapsed = (float(row["Series Time"]) - float(row["Radiopharmaceutical Start Time"])) * 86400
        assert 1800 < elapsed < 4 * 3600, (case, elapsed)
        suv = pet * (float(row["Weight [kg]"]) * 1000 / (float(row["Dose [MBq]"]) * 1e6 * 0.5 ** (elapsed / HALF_LIFE)))
        ct = sitk.Cast(sitk.Round(sitk.Resample(ct, pet, sitk.Transform(), sitk.sitkBSpline, -1024, sitk.sitkFloat32)), sitk.sitkInt16)
        mask = auto.body(ct, pet)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for image, file in ((ct, "CT"), (suv, "SUV"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(suv)[sitk.GetArrayViewFromImage(mask) > 0]
        print(case, pet.GetSize(), np.round(pet.GetSpacing(), 2).tolist(), f"uptake {elapsed / 60:.0f} min, SUV in the body: median {np.median(inside):.2f},"
              f" max {inside.max():.1f}", flush=True)


if __name__ == "__main__":
    main()
