"""Pituitary neuroendocrine tumours on contrast-enhanced T1-weighted MR: one folder a patient, from
Pituitary_MRI_tumor_carotids.zip of figshare (doi.org/10.6084/m9.figshare.27894084.v1).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Pituitary_MRI_tumor_carotids.zip (47,245,902,155 bytes, https://ndownloader.figshare.com/files/50793273) is read from
figshare by HTTP range requests, without an account, only the cases asked for, nothing to RAW: its size is checked
against the one pinned and zipfile checks each member's CRC. A case is named by the patient's anonymised identifier,
the prefix of its files; the pool is the 130 patients below, listed from the archive's members.

The archive holds, for each of 136 patients, <id>_T1.nii.gz, the contrast-enhanced T1-weighted image the provider
resampled to 0.5 mm (80's is on its acquisition grid), <id>_tumor_f.nii.gz, the mask of the tumour (of the tumour and
the gland together where the two cannot be told apart), <id>_carotids_f.nii.gz, the mask of both internal carotid
arteries, and for 100 of them <id>_T2_f.nii.gz, a T2-weighted image the provider registered to the T1 (macOS's
__MACOSX/ entries aside). Two masks are named without the _f: 73_tumor.nii.gz and 132_carotids.nii.gz. Left out:

- 73 and 75, which have no carotid mask, and 132, whose carotid mask is an empty file: their carotids are in the image
  and in no label, so a method that outlined them would be scored for false positives;
- 87 and 125, which lack their own image: 87_T1.nii.gz is 2_T1.nii.gz byte for byte, and 125_T1.nii.gz is
  124_T1.nii.gz (125's masks lie on its T2's grid, 37 mm from that T1's);
- 2, whose T1 is that same file: its masks lie neither on its grid nor on a crop of it, so which patient it shows
  cannot be told from the files.

In each patient folder of OUT:

- T1.nii.gz: the archive's file, byte for byte.
- labels.nii.gz: 1 the tumour, 2 the internal carotid arteries, 0 elsewhere, as 8-bit integers under the T1's header.
  Each mask holds 0 and 1 and lies on the T1's grid, but on 8, 9, 14, 16 and 21, whose T1 the provider cut by
  8 columns after the masks were drawn (the paper crops the face away after segmentation): the masks keep the T1's
  origin, and the columns past its end, empty, are dropped. 80_tumor_f.nii.gz has no sform and a qform 37.5 mm from
  its T1's along the slices; its array has the T1's size, and is taken on the T1's grid, where the tumour sits above
  and between the carotids, as its carotid mask (which carries the T1's header) has them. SimpleITK reads a mask's
  sform, the T1's; 167 masks also carry a qform 6 to 55 mm away, which a reader that prefers it gets wrong.

The T2 is not used: a segmentation method receives one image, and a quarter of the patients have none.
Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL, SIZE = "https://ndownloader.figshare.com/files/50793273", 47245902155
LEFT_OUT = {"73", "75", "132", "87", "125", "2"}


def mask(path: Path, image: sitk.Image, header_of_image: bool = False) -> np.ndarray:
    """A mask of the archive as a boolean array on the T1's grid (numpy order: slice, row, column)."""
    found = sitk.ReadImage(str(path))
    if header_of_image:
        assert found.GetSize() == image.GetSize(), f"{path.name}: {found.GetSize()} for {image.GetSize()}"
        found.CopyInformation(image)
    spacing = np.array(image.GetSpacing())
    assert np.allclose(found.GetSpacing(), spacing, rtol=1e-3) and np.allclose(found.GetDirection(), image.GetDirection(), atol=1e-3) \
        and np.allclose(found.GetOrigin(), image.GetOrigin(), atol=0.05 * spacing.min()), \
        f"{path.name}: not on the T1's grid, {found.GetSize()} {found.GetSpacing()} {found.GetOrigin()} {found.GetDirection()}"
    values = sitk.GetArrayFromImage(found)
    assert set(np.unique(values).tolist()) <= {0, 1}, f"{path.name}: values {np.unique(values)}"
    size = image.GetSize()[::-1]
    assert all(a >= b for a, b in zip(values.shape, size)) and not values[size[0]:].any() and not values[:, size[1]:].any() \
        and not values[:, :, size[2]:].any(), f"{path.name}: {values.shape[::-1]} for {size[::-1]}, or labels past the T1's end"
    return values[:size[0], :size[1], :size[2]] == 1


def main(out: Path, names: list[str], pool: bool = False) -> None:
    archive = open_zip(URL, expires=5)  # figshare's signed links last 10 s
    if archive.fp.raw.size != SIZE:
        raise SystemExit("Pituitary_MRI_tumor_carotids.zip is not the archive pinned")
    files = {}  # id -> {"T1" | "tumor" | "carotids" | "T2": member}
    for name in archive.namelist():
        if not name.startswith("__MACOSX/") and name.endswith(".nii.gz"):
            pid, _, kind = name[:-len(".nii.gz")].partition("_")
            files.setdefault(pid, {})[kind.removesuffix("_f")] = name
    cases = sorted(set(files) - LEFT_OUT, key=int)
    assert len(files) == 136 and all({"T1", "tumor", "carotids"} <= files[c].keys() for c in cases)
    if pool:
        for case in cases:
            (out / case).mkdir(parents=True, exist_ok=True)
        return
    with tempfile.TemporaryDirectory() as work:
        for case in names:
            assert case in cases, f"{case}: left out"
            folder = out / case
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "T1.nii.gz").write_bytes(archive.read(files[case]["T1"]))
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(folder / "T1.nii.gz"))
            reader.ReadImageInformation()
            image = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
            image.SetOrigin(reader.GetOrigin()), image.SetSpacing(reader.GetSpacing()), image.SetDirection(reader.GetDirection())
            found = {}
            for kind in ("tumor", "carotids"):
                path = Path(work) / f"{kind}.nii.gz"
                path.write_bytes(archive.read(files[case][kind]))
                found[kind] = mask(path, image, header_of_image=(case, kind) == ("80", "tumor"))
            tumour, carotids = found["tumor"], found["carotids"]
            assert tumour.any() and carotids.any() and not (tumour & carotids).any(), f"{case}: an empty mask, or the two overlap"
            labels = sitk.GetImageFromArray((tumour + 2 * carotids).astype(np.uint8))
            labels.CopyInformation(image)
            sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
            ml = np.prod(image.GetSpacing()) / 1000
            print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"tumour {tumour.sum() * ml:.2f} ml",
                  f"carotids {carotids.sum() * ml:.2f} ml", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        main(Path(sys.argv[2]), [], pool=True)
    else:
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        main(Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
