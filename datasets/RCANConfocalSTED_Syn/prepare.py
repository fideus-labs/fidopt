"""3D-RCAN's confocal to STED pairs (Zenodo record 4624364, Confocal_2_STED.zip): one folder a field of fixed mouse
embryonic fibroblasts, its confocal volume (the source) and the STED volume of the same field taken on the same
microscope (the target). The cases are the nuclei stained with SiR-DNA, dna_01 to dna_33.

    python prepare.py --pool OUT              one empty folder a pair, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

Only the members asked for are read from the zip, by range requests (at most 9 MB a volume), and kept in RAW as the
provider's TIFF files: SirDNA/Training/RAW/Processed_Res-to-STED Fixed_<n>raw.tif (confocal) and
SirDNA/Training/GT/Processed_Res-to-STED Fixed_<n>gt.tif (STED), n from 1 to 33. For each case:

- confocal.nii.gz and sted.nii.gz: the two TIFF volumes as delivered, float32, on the provider's 0 to 1 scale. The
  files carry no pixel size. The paper gives slices 0.16 µm apart and, for these nuclei, 2048 x 2048 pixels of 25 nm; the
  files hold 1024 x 1024, so the header takes pixels of 50 nm, the same field in half the pixels (an inference: the
  nuclei then measure 10 to 20 µm across), in micrometres. The array axes slice, row, column are z, y, x. The two volumes of a pair have one shape, checked, and nothing is
  resampled or rescaled.
- mask.nii.gz: the nuclei, the same outline on every slice. The STED volume's brightest value along z, smoothed by a
  Gaussian of 0.3 µm, above Otsu's threshold, grown by 1 µm. Most of a field is dark background (the median of every
  STED volume is 0), where an empty image would score well: the mask keeps the scores on the nuclei.

The archive's microtubule and nuclear pore pairs (mt_NN and np_NN: 26 training and 6 test pairs each, the two labels of
one field under one number) are 6 slices thick (1024 x 1024 pixels of 25 nm), under the 7 voxels the benchmark's SSIM needs along every axis: this
script prepares them when asked by name, and the descriptor does not list them. The live-cell series (confocal only)
have no STED volume. Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

ARCHIVE = "https://zenodo.org/api/records/4624364/files/Confocal_2_STED.zip/content"
FOLDERS = {"mt": "Confocal_2_STED/Microtubule", "np": "Confocal_2_STED/Nuclear_Pore_complex"}
TEST = (27, 28, 29, 30, 31, 33)  # the provider's test pairs of the two thin sets
SPACING = {"dna": (0.05, 0.05, 0.16), "mt": (0.025, 0.025, 0.16), "np": (0.025, 0.025, 0.16)}  # µm, see above


def members(case: str) -> tuple[str, str]:
    """The confocal and the STED member of a case."""
    structure, number = case.split("_")
    if structure == "dna":
        name = f"Confocal_2_STED/SirDNA/Training/{{}}/Processed_Res-to-STED Fixed_{int(number)}{{}}.tif"
        return name.format("RAW", "raw"), name.format("GT", "gt")
    if int(number) in TEST:
        return f"{FOLDERS[structure]}/test/{case}.tif", f"{FOLDERS[structure]}/test/testgt/{case}.tif"
    return f"{FOLDERS[structure]}/Training/raw/{case}.tif", f"{FOLDERS[structure]}/Training/gt/{case}.tif"


def main() -> None:
    if sys.argv[1] == "--pool":
        for n in range(1, 34):
            (Path(sys.argv[2]) / f"dna_{n:02d}").mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    archive = None
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        volumes = []
        for member in members(case):
            path = raw / member
            if not path.exists():
                archive = archive or fetch.open_zip(ARCHIVE)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(member))
            volumes.append(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
        confocal, sted = volumes
        assert confocal.shape == sted.shape and confocal.ndim == 3 and confocal.dtype == sted.dtype == np.float32, case
        assert np.isfinite(confocal).all() and np.isfinite(sted).all(), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        spacing = SPACING[case.split("_")[0]]
        flat = sitk.GetImageFromArray(sted.max(0))
        flat.SetSpacing(spacing[:2])
        nuclei = sitk.BinaryDilate(sitk.OtsuThreshold(sitk.SmoothingRecursiveGaussian(flat, 0.3), 0, 1), [round(1 / spacing[0])] * 2)
        mask = np.broadcast_to(sitk.GetArrayFromImage(nuclei), sted.shape).astype(np.uint8)
        for values, file in ((confocal, "confocal"), (sted, "sted"), (mask, "mask")):
            image = sitk.GetImageFromArray(values)
            image.SetSpacing(spacing)
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = mask > 0
        print(case, sted.shape, f"mask {inside.mean():.0%} of the field, STED there: median {np.median(sted[inside]):.3f}, mean {sted[inside].mean():.3f};",
              f"confocal mean {confocal[inside].mean():.3f}, |confocal - STED| {np.abs(confocal - sted)[inside].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
