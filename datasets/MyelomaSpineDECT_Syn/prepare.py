"""Spinal-Multiple-Myeloma-SEG (TCIA collection, doi.org/10.7937/k4qv-hh78, version 1), conventional CT to the virtual
monoenergetic image at 40 keV: one folder a patient, two reconstructions of one dual-layer low-dose scan cropped to
the spine.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient, named by its TCIA patient ID; the pool is the collection's 67 patients, as TCIA's listing gives
them (the draw holds out MyelomaSpineCT's test and development patients). The series come from TCIA's NBIA API, without
an account, one folder a series in RAW, as ../MyelomaSpineCT/prepare.py lists, fetches and reads them (the same RAW
serves both: the conventional CT is fetched once). A study holds eight image series reconstructed from one acquisition;
this reads two of them, 270 to 580 MB each, from the patient's first study. For each case:

- conv.nii.gz, the source, and vmi40.nii.gz, the target: the series "<patient>_konv" and "MonoE 40keV[HU]" as read, in
  Hounsfield units, 16 bits (rescale slope 1; both stored on 12 bits, -1024 to 3071). Before anything is written they
  are checked to be one grid: one frame of reference, the same number of slices at the same positions (within
  0.01 mm), axial and evenly spaced, the same pixel size, matrix, field of view and slice thickness. Nothing is
  resampled.
- mask.nii.gz: the body, from the conventional CT: above -500 HU, opened by one voxel in the slice so that the table
  comes apart, its largest connected part, the holes of each axial slice filled (the lungs, the gas of the bowel).
  Arms that do not touch the trunk stay out of it.

Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
SAME = ("FrameOfReferenceUID", "SliceThickness", "ReconstructionDiameter", "PixelSpacing", "Rows", "Columns", "RescaleSlope",
        "RescaleIntercept")


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def main() -> None:
    spine = sibling("MyelomaSpineCT")
    found = spine.studies()
    if sys.argv[1] == "--pool":
        for patient in found:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    for patient in sys.argv[3:] or info["cases"] + info["development"]:
        items = found[patient]["konv"], found[patient]["MonoE 40keV[HU]"]
        folders = [spine.fetch.tcia_series(raw, item["SeriesInstanceUID"]) for item in items]
        conv, vmi = (spine.read(folder, item) for folder, item in zip(folders, items))
        heads = [[pydicom.dcmread(f, stop_before_pixels=True) for f in sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), item["SeriesInstanceUID"])]
                 for folder, item in zip(folders, items)]
        for key in SAME:
            assert len({str(h.get(key)) for hs in heads for h in hs}) == 1, (patient, key)
        assert np.allclose(*([[float(v) for v in h.ImagePositionPatient] for h in hs] for hs in heads), atol=0.01), f"{patient}: slices elsewhere"
        assert conv.GetSize() == vmi.GetSize() and np.allclose(conv.GetSpacing(), vmi.GetSpacing(), atol=1e-6) \
            and np.allclose(conv.GetOrigin(), vmi.GetOrigin(), atol=0.01), patient
        vmi.CopyInformation(conv)  # one grid (checked), written with one header
        mask = body(conv)
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        for image, file in ((conv, "conv"), (vmi, "vmi40"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        a, b = (sitk.GetArrayViewFromImage(i)[inside].astype(np.float32) for i in (conv, vmi))
        print(patient, conv.GetSize(), np.round(conv.GetSpacing(), 3).tolist(), f"body {inside.sum() * np.prod(conv.GetSpacing()) / 1e6:.1f} L,",
              f"|conv - vmi40| {np.abs(a - b).mean():.1f} HU, |median - vmi40| {np.abs(np.median(b) - b).mean():.1f} HU, vmi40 median {np.median(b):.0f},",
              f"at 3071: conv {(a == 3071).mean():.2%}, vmi40 {(b == 3071).mean():.2%}", flush=True)


if __name__ == "__main__":
    main()
