"""MMOTU's CEUS subset (OTU_CEUS, the authors' folder OTU_3d), ovarian tumours in contrast-enhanced ultrasound: one folder
an image, from the authors' public Google Drive folder (github.com/cv516Buaa/MMOTU_DS2Net, "MMOTU: google drive"),
file by file.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the folder's 170 images (the descriptor's draw.held_out leaves one image a lesion group). Each file is read
from Google Drive, which needs no account, by the id source.json gives it (the OTU_3d folder's images/<n>.JPG and
annotations/<n>_binary.PNG), nothing to RAW. The folder carries no version: every file read is checked against the MD5
pinned in source.json (SonoCorpus's manifest, doi:10.5281/zenodo.22770825, gives the same MD5s, and all 340 files read
from Drive matched them). Drive now and then hands back a truncated file: it is asked again, up to four times.

A case is named by its file number, ceus_<nnn>. source.json's group is the lesion group an image belongs to, named by its
lowest-numbered image: runs of one tumour type in file-number order (val_cls.txt, train_cls.txt), checked by eye and by
image correlation (see the descriptor's split).

image.nii.gz is the JPEG as stored, in colour, one vector of red, green and blue a pixel; the files give no pixel size, so
its spacing is 1. labels.nii.gz is the provider's binary mask (<n>_binary.PNG, 0 and 1), 1 kept, ovarian_tumour; the
class map <n>.PNG is not read. Nothing else is changed.
Needs SimpleITK, numpy, Pillow and requests.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

HERE = Path(__file__).parent
DRIVE = "https://drive.usercontent.google.com/download?export=download&id="


def main() -> None:
    pins = json.loads((HERE / "source.json").read_text())
    if sys.argv[1] == "--pool":
        for case in pins:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    session = _session()

    def read(case: str, role: str) -> bytes:
        file_id, md5 = pins[case][role]
        for _ in range(4):
            reply = session.get(DRIVE + file_id, timeout=300)
            reply.raise_for_status()
            if hashlib.md5(reply.content).hexdigest() == md5:
                return reply.content
        raise SystemExit(f"{case} {role}: not the file pinned in source.json")

    for case in sys.argv[3:] or info["cases"] + info["development"]:
        photo = np.array(Image.open(io.BytesIO(read(case, "image"))).convert("RGB"))
        mask = np.array(Image.open(io.BytesIO(read(case, "mask"))))
        assert mask.shape == photo.shape[:2] and set(np.unique(mask)) == {0, 1}, case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(photo, isVector=True)
        labels = sitk.GetImageFromArray(mask.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, photo.shape[:2], f"tumour {mask.mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
