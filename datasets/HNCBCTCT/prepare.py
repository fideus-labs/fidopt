"""Head Neck CBCT CT (HUST): one folder a patient, from the dataset's archive (Head-Neck-CBCT-CT.rar of
zenodo.org/records/13231287).

    python prepare.py Head-Neck-CBCT-CT.rar OUT [CASE ...]
    TOTALSEG/venv/bin/python prepare.py --labels OUT CASE ...        then the labels on both images

The archive holds ct/<n>.nii.gz and cbct/<n>.nii.gz for 190 patients, n from 0 to 195 (52, 60, 76, 99, 120 and 149 are
missing from both). Patient n becomes the folder case<nnn> with ct.nii.gz and cbct.nii.gz, copied byte for byte; the
CASE arguments, when given, are the only folders written. This step needs unrar-cffi (pip install unrar-cffi).

The segmentations the dataset's paper describes are not in the archive. The labels are TotalSegmentator's (task total,
as datasets/segment.py runs it) on each image, with two differences:
- The values are not Hounsfield units (0 to 255, the scale not stated), and TotalSegmentator, trained on Hounsfield
  units, finds little on them. It reads a copy of each image rescaled linearly so that 0 (the air and the background)
  reads -1000 and the most frequent value inside the body (soft tissue) 40. The case keeps the provider's values.
- The two fields of view do not end at the same levels. The CT's labels are cut to the part the CBCT's grid covers
  through the case's transform, the build's own (alignment/<case>.tfm, ANTs' rigid stage, computed here by regbench's
  code and kept when the repository does not hold it yet): no registration can match the rest. The CBCT's labels past
  the CT's grid are dropped by the build, which resamples them onto it.
It needs SimpleITK, TotalSegmentator (datasets/segment_setup.sh) and, for a new case, ANTs (methods/ants/setup.sh).
"""
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def labels(out: Path, cases: list[str]) -> None:
    from totalsegmentator.python_api import totalsegmentator
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from regbench.build import alignment
    for case in cases:
        images = {"fixed": sitk.ReadImage(str(out / case / "ct.nii.gz")), "moving": sitk.ReadImage(str(out / case / "cbct.nii.gz"))}
        maps = {}
        for side, image in images.items():
            values = sitk.GetArrayViewFromImage(image)
            peak = np.bincount(values[values > 0].astype(int)).argmax()
            with tempfile.TemporaryDirectory() as work:
                sitk.WriteImage(sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) * (1040.0 / peak) - 1000, sitk.sitkInt16), f"{work}/image.nii.gz")
                totalsegmentator(f"{work}/image.nii.gz", f"{work}/labels.nii.gz", ml=True, task="total", quiet=True)
                maps[side] = sitk.Cast(sitk.ReadImage(f"{work}/labels.nii.gz"), sitk.sitkUInt16)
            maps[side].CopyInformation(image)
        grid = sitk.Image(images["moving"].GetSize(), sitk.sitkUInt16) + 1
        grid.CopyInformation(images["moving"])
        with tempfile.TemporaryDirectory() as pair:  # the pair under the names the build gives it
            for side, name in (("fixed", "ct.nii.gz"), ("moving", "cbct.nii.gz")):
                (Path(pair) / f"{side}.nii.gz").symlink_to((out / case / name).resolve())
            transform = alignment("HNCBCTCT", case, Path(pair), "ants")
        maps["fixed"] *= sitk.Resample(grid, images["fixed"], transform, sitk.sitkNearestNeighbor, 0)
        for side, found in maps.items():
            sitk.WriteImage(found, str(out / case / f"{side}_labels.nii.gz"), True)
            print(case, side, len(np.unique(sitk.GetArrayViewFromImage(found))) - 1, "labels", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    if sys.argv[1] == "--labels":
        labels(Path(sys.argv[2]), sys.argv[3:])
    else:
        from unrar.cffi import rarfile
        archive, out, wanted = rarfile.RarFile(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
        for item in archive.namelist():
            match = re.fullmatch(r"Head-Neck-CBCT-CT/(ct|cbct)/(\d+)\.nii\.gz", item)
            if match and (not wanted or f"case{int(match[2]):03d}" in wanted):
                folder = out / f"case{int(match[2]):03d}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{match[1]}.nii.gz").write_bytes(archive.read(item))
