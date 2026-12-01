"""ACOUSLIC-AI, blind-sweep obstetric ultrasound with the fetal abdomen drawn as an ellipse: one folder a case, one frame
of its six sweeps, from the challenge's training set on Zenodo (record 12697994, version 1.1,
doi:10.5281/zenodo.12697994, acouslic-ai-train-set.zip, 38 GB).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case of the archive is one examination, named by a uuid: images/stacked_fetal_ultrasound/<uuid>.mha, its six sweeps
of 140 frames stacked (744 x 562 x 840 bytes, 0.28 mm), and masks/stacked_fetal_abdomen/<uuid>.mha, 1 where the abdomen
was drawn on an optimal plane, 2 on a suboptimal one. circumferences/fetal_abdominal_circumferences_per_sweep.csv names
each case's subject; the second case of the 19 subjects with two is in draw.held_out.

The frame is the first of the stack that holds a 1, or a 2 when none does: the first frame of a run, which the readers
drew by hand (frames inside a run are interpolated between drawn ones). Only the two members of a case are read, by
range requests, the image as far as that frame, since deflate is read from the start (up to 140 MB a case); nothing is
written to RAW. The archive's listing (each member's name, CRC-32 and size) is pinned by its SHA-256; zipfile checks
the CRC-32 of the mask, read whole, and the image's first frames are taken unchecked.

image.nii.gz is that frame as stored, grey, its spacing 0.28 mm. labels.nii.gz is 1, fetal_abdomen, where the mask
holds a 1 or a 2 on that frame.
Needs SimpleITK and numpy, and requests.
"""
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).parent
URL = "https://zenodo.org/api/records/12697994/files/acouslic-ai-train-set.zip/content"
LISTING = "a2bfcebc2cd625fae718a176a8f786263922b3a31cf70a7779b824a99d5a8b74"  # the zip: name, CRC-32, size
ROOT = "acouslic-ai-train-set/"


def archive() -> zipfile.ZipFile:
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 22))  # 4 MB a request: an image is read 130 MB deep
    listing = "".join(f"{i.filename}\t{i.CRC:08x}\t{i.file_size}\n" for i in sorted(z.infolist(), key=lambda i: i.filename))
    if hashlib.sha256(listing.encode()).hexdigest() != LISTING:
        raise SystemExit("acouslic-ai-train-set.zip: not the archive pinned")
    return z


def frames(stream):
    """A MetaImage stream's spacing, then its frames one after the other, each a 562 x 744 array of bytes."""
    head = stream.read(4096)
    end = head.index(b"\n", head.index(b"ElementDataFile = LOCAL")) + 1
    fields = dict(line.split(" = ", 1) for line in head[:end].decode().splitlines())
    assert fields["ElementType"] == "MET_UCHAR" and fields["CompressedData"] == "False", fields
    width, height, count = map(int, fields["DimSize"].split())
    yield float(fields["ElementSpacing"].split()[0])
    rest = head[end:]
    for _ in range(count):
        data = rest + stream.read(width * height - len(rest))
        rest = b""
        yield np.frombuffer(data, np.uint8).reshape(height, width)


def main() -> None:
    if sys.argv[1] == "--pool":
        for name in archive().namelist():
            if match := re.fullmatch(rf"{ROOT}images/stacked_fetal_ultrasound/([0-9a-f-]{{36}})\.mha", name):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    z = archive()
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        optimal = drawn = None  # (index, mask) of the first frame holding a 1, and of the first holding anything
        with z.open(f"{ROOT}masks/stacked_fetal_abdomen/{case}.mha") as stream:
            masks = frames(stream)
            next(masks)
            for index, mask in enumerate(masks):
                if drawn is None and mask.any():
                    drawn = index, mask.copy()
                if optimal is None and (mask == 1).any():
                    optimal = index, mask.copy()
        index, mask = optimal or drawn
        with z.open(f"{ROOT}images/stacked_fetal_ultrasound/{case}.mha") as stream:
            images = frames(stream)
            spacing = next(images)
            for _ in range(index + 1):
                grey = next(images)
        assert abs(spacing - 0.28) < 1e-6 and set(np.unique(mask)) <= {0, 1, 2}, case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(grey.copy())
        image.SetSpacing((spacing, spacing))
        labels = sitk.GetImageFromArray((mask > 0).astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, f"frame {index} (sweep {index // 140 + 1}), {'optimal' if optimal else 'suboptimal'} plane, "
              f"abdomen {(mask > 0).mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
