"""MCT-LTDiag (Harvard Dataverse, doi.org/10.7910/DVN/S3RW15, version 3.1, CC0 1.0), the CT before contrast to the
portal venous phase: one folder a patient, two phases of one examination on the portal venous phase's grid.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the deposit's 517 patients, one tar each, as the Dataverse API lists version 3.1. The patient's tar is
fetched and read as ../MCTLTDiag/prepare.py does (MD5 checked). A case reads:

- nc.nii.gz, the source: NIFTI/nc.nii.gz as delivered, the non-contrast phase the provider registered onto the portal
  venous phase (ITKElastix, B-spline interpolation), 32-bit floats in Hounsfield units;
- pvp.nii.gz, the target: NIFTI/pvp.nii.gz as delivered, checked to lie on the source's grid;
- mask.nii.gz: the body on the source, made as ../MyelomaSpineDECT_Syn/prepare.py makes it, where the source holds
  data: the registration writes exactly 0 outside the non-contrast scan's field, the target reads below -1024 outside
  its reconstructed circle (scored()). A non-contrast file in 16-bit integers is the raw scan, not the registration: it
  stops the case.

Nothing is registered or resampled here. Needs SimpleITK, numpy, pydicom and requests.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scored(nc: sitk.Image, pvp: sitk.Image, myeloma) -> sitk.Image:
    """The body on the source where both phases hold data: the provider's registration writes exactly 0 outside the
    non-contrast scan's field, and the target reads below -1024 outside its reconstructed circle."""
    data = sitk.Cast((nc != 0) & (pvp >= -1024), sitk.sitkUInt8)
    return myeloma.body(sitk.Mask(nc, data, -1024)) & data


def main() -> None:
    seg, myeloma = sibling("MCTLTDiag"), sibling("MyelomaSpineDECT_Syn")
    files = seg.version()
    if sys.argv[1] == "--pool":
        for name in files:
            if name.endswith(".tar"):
                (Path(sys.argv[2]) / name[:-4]).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((HERE / "dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        with seg.tar(files, raw, case) as archive:
            nc = seg.member(archive, "NIFTI/nc.nii.gz", folder)
            pvp = seg.member(archive, "NIFTI/pvp.nii.gz", folder)
        assert nc.GetSize() == pvp.GetSize() and np.allclose(nc.GetOrigin(), pvp.GetOrigin(), atol=0.01) \
            and np.allclose(nc.GetSpacing(), pvp.GetSpacing(), atol=1e-4) and np.allclose(nc.GetDirection(), pvp.GetDirection(), atol=1e-4), \
            f"{case}: the phases lie on two grids"
        assert nc.GetPixelID() == sitk.sitkFloat32, f"{case}: the non-contrast phase is not the provider's registration"
        mask = scored(nc, pvp, myeloma)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        a, b = (sitk.GetArrayViewFromImage(i)[inside].astype(np.float32) for i in (nc, pvp))
        print(case, nc.GetSize(), np.round(nc.GetSpacing(), 3).tolist(), f"body {inside.sum() * np.prod(nc.GetSpacing()) / 1e6:.1f} L,",
              f"|nc - pvp| {np.abs(a - b).mean():.1f} HU, |median - pvp| {np.abs(np.median(b) - b).mean():.1f} HU", flush=True)


if __name__ == "__main__":
    main()
