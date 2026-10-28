"""FIVES, colour photographs of the retina with their vessels drawn by hand: one folder an image, from the deposit's one
archive on figshare (doi:10.6084/m9.figshare.19688169.v1, file 34969398).

    python prepare.py --pool OUT [--training]      one empty folder an image of the provider's test split (or with
                                                   --training its training split), for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]        the cases named, by default the descriptor's test and development cases

SOURCE is the archive, local or at its URL (https://ndownloader.figshare.com/files/34969398, which answers with a signed
link valid ten seconds, asked again as it ages). From the URL only the members of the cases asked for are read, by range
requests: the 200 test images fill the archive's first 431 MB. The archive is RAR 5, read with libarchive-c on
libarchive 3, which checks each member against the CRC-32 of its header. The deposit carries no version but its file
id: the CRC-32 of every member, read from the archive's headers on 2026-10-21, is pinned in source.json, and a member
that differs stops the script.

A case is named by its split and its file, test_<n>_<X> or train_<n>_<X>, X the diagnosis (A AMD, D diabetic
retinopathy, G glaucoma, N normal); the numbers restart in each split, so test_1_A and train_1_A are two images.

image.nii.gz is the photograph as stored (Original/<n>_<X>.png, 2048 x 2048), in colour, one vector of red, green and
blue a pixel; the files give no pixel size, so its spacing is 1. labels.nii.gz is the provider's ground truth (Ground
truth/<n>_<X>.png, three equal channels), 255 made label 1, retinal_vessel. A PNG stored as RGBA (test_28_A's ground
truth) has an opaque alpha, dropped. Nothing else is changed.
Needs libarchive-c, SimpleITK, numpy and Pillow, and requests for the URL.
"""
import io
import json
import re
import sys
import zlib
from pathlib import Path

import libarchive
import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).parent
MEMBER = re.compile(r"FIVES A Fundus Image Dataset for AI-based Vessel Segmentation/(test|train)/(Original|Ground truth)/"
                    r"(\d+_[ADGN])\.png")


def pixels(case: str, data: bytes) -> np.ndarray:
    """A PNG's pixels, RGB; some files are RGBA (test_28_A's ground truth), their alpha opaque and dropped."""
    a = np.array(Image.open(io.BytesIO(data)))
    if a.ndim == 3 and a.shape[2] == 4:
        assert (a[..., 3] == 255).all(), f"{case}: a transparent pixel"
        a = a[..., :3]
    assert a.ndim == 3 and a.shape[2] == 3, f"{case}: not RGB"
    return a


def write(case: str, photo: bytes, truth: bytes, out: Path) -> None:
    photo, truth = pixels(case, photo), pixels(case, truth)
    assert truth.shape == photo.shape, case
    assert (truth == truth[..., :1]).all() and set(np.unique(truth)) <= {0, 255}, f"{case}: the truth is not binary"
    vessel = truth[..., 0] == 255
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(photo, isVector=True)
    labels = sitk.GetImageFromArray(vessel.astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, f"vessel {vessel.mean():.1%} of the image", flush=True)


def main() -> None:
    pins = json.loads((HERE / "source.json").read_text())
    if sys.argv[1] == "--pool":
        split = "train_" if "--training" in sys.argv else "test_"
        for case in pins:
            if case.startswith(split):
                (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1], Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    wanted = set(sys.argv[3:] or info["cases"] + info["development"])
    if unknown := wanted - set(pins):
        raise SystemExit(f"not in source.json: {sorted(unknown)}")
    archive = (libarchive.stream_reader(Remote(source, expires=7), block_size=1 << 16) if source.startswith("https://")
               else libarchive.file_reader(source))  # 64 KB blocks: a member skipped costs one block, its header's
    found = {}  # case -> {role: PNG}; the masks come before the photographs in the archive
    with archive as entries:
        for entry in entries:
            match = MEMBER.fullmatch(entry.pathname)
            case = match and f"{match[1]}_{match[3]}"
            if case not in wanted:
                continue
            role, data = "image" if match[2] == "Original" else "mask", b"".join(entry.get_blocks())
            if f"{zlib.crc32(data):08x}" != pins[case][role]:
                raise SystemExit(f"{entry.pathname}: not the member pinned in source.json")
            found.setdefault(case, {})[role] = data
            if len(found[case]) == 2:
                write(case, found[case]["image"], found.pop(case)["mask"], out)
                wanted.discard(case)
            if not wanted:
                break
    if wanted:
        raise SystemExit(f"not found in the archive: {sorted(wanted)}")


if __name__ == "__main__":
    main()
