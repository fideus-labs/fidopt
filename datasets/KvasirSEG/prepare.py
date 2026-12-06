"""Kvasir-SEG, colonoscopy photographs of polyps with each polyp's outline: one folder an image, from the copy that
HyperKvasir's OSF deposit holds (osf.io/mh9sj, segmented-images), file by file.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each file is read from OSF by its download link, nothing to RAW (Simula's kvasir-seg.zip,
datasets.simula.no/downloads/kvasir-seg.zip, holds the same files byte for byte), and checked against the SHA-256 OSF
gives it: link and SHA-256 as source.json pins them for the descriptor's cases, as OSF's API lists them for any other. A
case is named by its file, a Labelbox identifier (cju..., ck...).

The pool is the images whose mask the OSF deposit holds (OSF's segmented-images/masks holds 348 of the 1000; its images
folder all 1000), listed by OSF's API, less EXCLUDED: 326. The test cases are the pool's images among FCBFormer's 100
test images (Sanderson and Matuszewski 2022, ESandML/FCBFormer at c353199, Data/dataloaders.py split_ids: the 1000
names sorted, then scikit-learn's train_test_split(range(1000), test_size=100, random_state=42), whose test part is the
first 100 of numpy.random.RandomState(42).permutation(1000)), taken whole; the development cases come from the others.

image.nii.gz is the photograph as stored (a JPEG), in colour, one vector of red, green and blue a pixel; the files give no
pixel size, so its spacing is 1. labels.nii.gz is the provider's mask, polyp: the mask is a JPEG too (black and white on
the cases checked, no grey value between 20 and 235), so a pixel is polyp where it is above 127. Nothing else is changed.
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
MASKS = "https://api.osf.io/v2/nodes/mh9sj/files/osfstorage/5dfb584f0236b8000c746407/"  # segmented-images/masks
IMAGES = "https://api.osf.io/v2/nodes/mh9sj/files/osfstorage/5dfb5841a95d73000c3abc5d/"  # segmented-images/images
#: images left out of the pool, and why: one view of a polyp another image shows the same month, and the test candidates
#: (FCBFormer's test images) whose polyp or examination FCBFormer's training or validation images hold, by thumbnail and
#: by the date and clock burnt into the frames ("same recorder": the same text layout)
EXCLUDED = {
    "cju3tp94kfstl08181awh6z49": "the lobulated polyp of cju2s9g11pnra0993gn4eh793 seen from another side, the same month "
                                 "(09/2014) burnt into both frames: one patient",
    "cju5enq1tcn1i0755hnkon787": "the lobulated polyp of cju8bn7m2rmm70817hgxpb1uq four seconds apart (11/07/2015)",
    "cju1efbr0rqxz09931z0lf4vf": "the polyp of cju353d1eda8c07992afde611 (27/02/2012)",
    "cju1f8w0t65en0799m9oacq0q": "the polyp of cju353d1eda8c07992afde611 (27/02/2012) and cju1efbr0rqxz09931z0lf4vf",
    "cju1bm8063nmh07996rsjjemq": "the polyp of cju6wuojavt740818b5qcv3iw and cju88rl5eo94l0850kf5wtrm1 (09/2015)",
    "cju1ats0y372e08011yazcsxm": "05/07/2012 at 08:29, cju5vutu7ll8w0871dfp92n9p the same morning at 08:17",
    "cju1d31sp4d4k0878r3fr02ul": "10/12/2012, the day of cju15jr8jz8sb0855ukmkswkz, same recorder",
    "cju1expq45zst0855rjqwwj4m": "'?5/03/2012', its day half hidden: the day of cju0qkwl35piu0993l0dewei2 (15/03/2012) or "
                                 "cju30mm25a53s0799qa5wiqe8 (05/03/2012), same recorder",
    "cju5cetivauok0987ok3e5bre": "'?1/12/2012', its day half hidden: cju1gkndf6yi10801o1qnje19's 21/12/2012, same recorder",
    "cju2yyhsp933j0855hp32e012": "'?/12/2014 ..:00:22', its day hidden: cju7ap09p1kz10850ldccjebj (31/12/2014 10:09) or "
                                 "cju8c5zcbsdfz0801o5t6jag1 (18/12/2014 16:04) within ten minutes, same recorder",
    "cju1cnnziug1l0835yh4ropyg": "'?/01/2013 ?8:00', its day hidden: cju8bh8surexp0987o5pzklk1 (28/01/2013 17:57:43), "
                                 "same recorder",
    "cju5f0dezct4q08183ydw11dx": "14/04/2014 10:20: cju3u815rg4ek0850vvhtcvcm (?/04/2014, ?:49 after 25 minutes) may be "
                                 "the same examination, same recorder",
    # 2026-10-19, when the test set took FCBFormer's whole test split: the 16 test images not drawn before, screened the same way
    "cju0tl3uz8blh0993wxvn7ly3": "'?/03/2013 <00:13:08> CVP:2', its day hidden: cju1hirfi7ekp0855q0vgm9qq (12/03/2013 "
                                 "<00:12:15> CVP:1) 53 s earlier in the same counter, same recorder",
    "cju1c4fcu40hl07992b8gj0c8": "08/10/2014 at 08:41, the day of cju3y79ofj3va (08/10/2014 11:51), same recorder",
    "cju1fmsyf6gxb0801cimx2gle": "'?/12/2012 16:19', its day hidden: December 2012 holds training images of the same recorder "
                                 "(cju15jr8jz8sb0855ukmkswkz, 10/12/2012, among them)",
    "cju2hugv9vget0799hhk7ksvg": "19/03/2012 <00:26:26> CVP:6, the day of cju7dtb1e2j0t0818deq51ib3 (19/03/2012 <00:37:45> "
                                 "CVP:9), same recorder",
    "cju2p0eveqtdc0835gpi3p93i": "14/12/2011 <00:17:07> CVP:5: cju1gi7jlwyld0835cdf6g6qz ('?12/2011 <00:47:30> CVP:6', its day "
                                 "hidden) may be the same examination",
    "cju2rqo702wpx0855fn7d5cxh": "10/12/2012, the day of cju15jr8jz8sb0855ukmkswkz, same recorder",
    "cju2zkpdl9h7t0799ix60teqg": "'?/10/2012 <00:44:34> CVP:8', its day hidden: October 2012 holds training images of the same "
                                 "recorder (cju8b0jr0r2oi0801jiquetd5, 04/10/2012 <01:08:44> CVP:18, among them)",
    "cju3v56bwgy8v0871w14pz8fx": "'?/12/2012', its day hidden: December 2012 holds training images of the same recorder",
    # and two development candidates
    "cju3x9lttikfb0818a0g104zn": "the polyp of cju1hhj6mxfp90835n3wofrap, a development case, four seconds later (01/02/2015)",
    "cju2y40d8ulqo0993q0adtgtb": "28/01/2013 17:04: cju2hlm19vjjf0801o69qnber ('?/01/2013', its day hidden), a development case, "
                                 "may be the same examination",
}


def files(session, folder: str, name: str = "") -> dict[str, dict]:
    """The files of an OSF folder, or those whose name holds ``name``, by name without .jpg: the download link and the
    SHA-256 OSF lists for each."""
    url, found = f"{folder}?page[size]=100" + (f"&filter[name]={name}" if name else ""), {}
    while url:
        page = session.get(url, timeout=300).json()
        for f in page["data"]:
            sha256 = f["attributes"]["extra"]["hashes"]["sha256"]
            found[f["attributes"]["name"].removesuffix(".jpg")] = {"url": f["links"]["download"], "sha256": sha256}
        url = page["links"].get("next")
    return found


def main() -> None:
    session = _session()
    if sys.argv[1] == "--pool":
        for name in set(files(session, MASKS)) - set(EXCLUDED):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    pins = json.loads((HERE / "source.json").read_text())
    info = json.loads((HERE / "dataset.json").read_text())

    def read(case: str, role: str) -> bytes:
        pin = pins[case][role] if case in pins else files(session, {"image": IMAGES, "mask": MASKS}[role], case)[case]
        reply = session.get(pin["url"], timeout=300)
        reply.raise_for_status()
        if hashlib.sha256(reply.content).hexdigest() != pin["sha256"]:
            raise SystemExit(f"{case} {role}: not the file {'pinned in source.json' if case in pins else 'OSF lists'}")
        return reply.content

    for case in sys.argv[3:] or info["cases"] + info["development"]:
        photo = np.array(Image.open(io.BytesIO(read(case, "image"))).convert("RGB"))
        polyp = np.array(Image.open(io.BytesIO(read(case, "mask"))).convert("L")) > 127
        assert polyp.shape == photo.shape[:2] and polyp.any(), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(photo, isVector=True)
        mask = sitk.GetImageFromArray(polyp.astype(np.uint8))
        mask.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
        print(case, photo.shape[:2], f"polyp {polyp.mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
