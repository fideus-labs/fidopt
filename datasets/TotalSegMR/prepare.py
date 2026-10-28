"""TotalSegmentator MRI 3.0.0, MR of any region and sequence: one folder an image, from the dataset's archive
(TotalsegmentatorMRI_dataset_v300.zip of zenodo.org/records/22688334).

    python prepare.py SOURCE OUT [CASE ...]
    python prepare.py SOURCE OUT --pool        the two pools as empty folders, OUT/test/<id> and OUT/training/<id>

SOURCE is the archive (15.2 GB) or its URL (https://zenodo.org/api/records/22688334/files/TotalsegmentatorMRI_dataset_v300.zip/content),
from which only meta.csv and the images named are read, by default the descriptor's test and development cases: one
HTTP range request a case, its 50 masks and its image, 1 to 75 MB (with --pool, the masks alone of every image left
by the lists below, 0.3 GB in about 1060 requests, some ten minutes at Zenodo's 133 requests a minute). Uses SimpleITK
and numpy, and requests and remotezip for the URL.

A case is an image of meta.csv, named by its image_id (s0002). The test cases are drawn from the pool of meta.csv's
test split, the development cases from the pool of its training split:

    python prepare.py SOURCE POOLS --pool
    fidopt draw TotalSegMR --from POOLS/test
    fidopt draw TotalSegMR --from POOLS/training --development 10

A pool is its split less five kinds of images:
- Images with no truth: all 50 masks empty (64 of the images the other rules leave, 6 of them in the test split:
  the leg, the wrist, the ankle, the hand, the forearm, the breast, the jaw).
- BROKEN: images whose truth is wrong on a structure whatever the merge below. The masks of 91 test images, those of the
  pool among them, and of the ten development images were screened on 2026-10-13 for pairs of masks sharing 1 mL
  and a tenth of either, and for pieces of 1 mL or more lying nine tenths inside another mask; the flagged images the
  draw reaches were looked at one by one. On s1094 the right hip bone's mask holds the right femoral head (12 mL, 39 %
  of the mask), which the femur's mask holds too: either merge gives the head to the hip bone. On s1268, whose kidneys
  are polycystic (1.1 and 1.2 L), the small bowel's and the colon's masks lie on cysts inside the kidneys' (161 mL in
  the left, 78 mL in the right): either merge gives the cysts to the bowel.
  On 2026-10-19, when the test set took the whole test pool, the three flagged test images not looked at before were
  looked at: on s0892 a 9 mL piece of the small bowel's mask lies inside the liver's, on tissue that reads as liver,
  and the merge gives it to the bowel; s0327's colon piece inside the spleen and s0367's portal vein inside the liver
  go to the spleen and the vein, as they should. The 20 new development images were screened the same way: the pairs
  found lie at borders: the liver with its veins, the gallbladder and the adrenal gland, the pancreas with the duodenum,
  and the spinal cord with the brain at the foramen magnum (s0427).
- HELD: the images other datasets of the corpus hold. TotalSegMRI takes 41 axial T1-weighted slabs of the upper
  abdomen from this archive (38 in its pairs, s0163, s0203 and s0253 left over); LiverSegmentsMR holds 20 images of
  the TotalSegmentator MRI project under other ids, rewritten with a scale factor: on 2026-10-12 each was found here
  from the same size, spacing, origin and direction, and the same voxels within 3e-2 (2e-6 on 19 of them).
- ACQUISITIONS: images that share a grid with another image of the archive (the same size, spacing, origin and
  direction), found on 2026-10-12 from the headers of all 1296 images: 36 images in 16 groups, each one acquisition.
  Eight groups are one image twice under two ids: six voxel for voxel (s0001 and s1225, s0008 and s0623, s0011 and
  s0642, s0015 and s0644, s0016 and s1233, s0613 and s0895), two with 99 % of their voxels equal (s0175 and s1283,
  s0236 and s1215). The eight others hold other images of one acquisition, their voxels unlike. Six groups cross the
  two splits (the test images s0015, s0175, s0623, s1085, s1204 and s1254), so all 36 are left out: one image a
  patient, and no test image whose acquisition the training split holds.
- Images that may be one patient: meta.csv names no patient, so images with the same age, sex, institute and study
  type (age and sex given) count as one. Those both splits hold are left out of both pools: 32 test images, 26 of them
  among those version 3.0.0 added, 22 of them whole-body images, where one patient's other series or examinations seem
  to sit in the training split (s1110 and s1108, each of a man of 74, are an in-phase and an opposed-phase image of
  320 x 240 x 359 voxels whose origins lie 2.6 cm apart). A pool then keeps the first of each in the order of
  sha256("2026:TotalSegMR:<id>").
That leaves 62 test images and 791 training images.

A case folder holds the archive's mri.nii.gz (image.nii.gz), copied byte for byte unless its values or its header need
one of the changes below, and the 50 masks of its segmentations/ in one label map on the image's grid (labels.nii.gz),
numbered as TotalSegmentator's task total_mr numbers its classes, 1 spleen to 50 brain (CLASSES, class_map["total_mr"],
whose names are the names of the mask files). The masks overlap at their borders: a voxel two masks claim goes to the
smaller structure, as TotalSegMRI merges the same masks, since the larger mask is the one that spills (the liver's over
the gallbladder). A case stops with an error when a mask is missing or not on its image's grid.

One image's values are shifted: those of s1289 lie between -32768 and -30965, the background at -32768, as if unsigned
values had been moved into a signed type (the 19 other images of the draw and of development start at 0). An image
whose values all lie below zero gets 32768 added back, its header unchanged, and is compressed again (gzip, level 6,
no time stamp).

One header field is changed where ITK cannot read a file. The files place their voxels by their sform alone (qform_code
0), a rotation stored in float32 digits that is orthonormal to about 1e-4 only, or less, on 95 of the 1296 images, which
ITK refuses ("ITK only supports orthonormal direction cosines"). Such a file gets its qform_code set to its sform_code:
ITK then reads the qform the file already holds, the nearest rotation (nibabel still reads the sform). It is then
compressed again (gzip, level 6, no time stamp), the voxels unchanged.
"""
import csv
import gzip
import hashlib
import io
import json
import struct
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = "Totalsegmentator_dataset_v300"
CLASSES = ["spleen", "kidney_right", "kidney_left", "gallbladder", "liver", "stomach", "pancreas", "adrenal_gland_right",
           "adrenal_gland_left", "lung_left", "lung_right", "esophagus", "small_bowel", "duodenum", "colon",
           "urinary_bladder", "prostate", "sacrum", "vertebrae", "intervertebral_discs", "spinal_cord", "heart", "aorta",
           "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left", "iliac_artery_right",
           "iliac_vena_left", "iliac_vena_right", "humerus_left", "humerus_right", "scapula_left", "scapula_right",
           "clavicula_left", "clavicula_right", "femur_left", "femur_right", "hip_left", "hip_right",
           "gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right",
           "gluteus_minimus_left", "gluteus_minimus_right", "autochthon_left", "autochthon_right", "iliopsoas_left",
           "iliopsoas_right", "brain"]  # TotalSegmentator's class_map["total_mr"], 1 to 50
HELD = {  # image: the dataset of the corpus that holds it (see above)
    **{scan: "TotalSegMRI" for scan in (
        "s0155 s0158 s0159 s0163 s0166 s0168 s0170 s0171 s0180 s0181 s0182 s0184 s0189 s0195 s0197 s0199 s0201 s0203 "
        "s0204 s0207 s0213 s0222 s0228 s0235 s0238 s0241 s0242 s0248 s0252 s0254 s0260 s0265 s0270 s0271 s0272 s0278 "
        "s0281 s0289 s0293 s0295").split()},
    "s0001": "LiverSegmentsMR a1B8NQX1CHIcaQqs", "s1225": "LiverSegmentsMR a1B8NQX1CHIcaQqs",
    "s0009": "LiverSegmentsMR czc240y2ffX78Qsv", "s0011": "LiverSegmentsMR fGFJmCNTgP3PbPNk",
    "s0642": "LiverSegmentsMR fGFJmCNTgP3PbPNk", "s0016": "LiverSegmentsMR If5Yua91GRtsUbU2",
    "s1233": "LiverSegmentsMR If5Yua91GRtsUbU2", "s0017": "LiverSegmentsMR kbdGS2laG0N4H0q6",
    "s0019": "LiverSegmentsMR L4gnh3LeEscexzJz", "s0023": "LiverSegmentsMR tqIyK0QqZiVxnASR",
    "s0028": "LiverSegmentsMR VKOefmxCV65H4sJk", "s0029": "LiverSegmentsMR rj2wpmGm1b0oHr9Y",
    "s0030": "LiverSegmentsMR FjaNhQ2Vgr3CT4dP", "s0033": "LiverSegmentsMR OAW7sGirT9OjiRyT",
    "s0037": "LiverSegmentsMR 1oqsYgz8VneMqTBF", "s0041": "LiverSegmentsMR QqIPw7GVi8YiXjfX",
    "s0059": "LiverSegmentsMR RkfJ5Qyx0yA2Cx8s", "s0126": "LiverSegmentsMR 754qsTkWT9ByD3UR",
    "s0128": "LiverSegmentsMR fo2GfcEtcV18VDSC", "s0139": "LiverSegmentsMR u9KfljEa4AEIZCqH",
    "s0167": "LiverSegmentsMR bx1BXmAJZZl6Mxek", "s0253": "LiverSegmentsMR 9hkzufdr5cw30T4M (left over by TotalSegMRI)",
    "s0287": "LiverSegmentsMR r50A4gr80MS3vcBx",
}
BROKEN = {"s1094": "its right hip bone's mask holds the right femoral head (see above)",
          "s1268": "its bowel's masks lie on the cysts of its polycystic kidneys (see above)",
          "s0892": "a 9 mL piece of its small bowel's mask lies inside the liver's, on tissue that reads as liver (see above)"}
ACQUISITIONS = ["s0001 s1225", "s0005 s0306", "s0008 s0623", "s0011 s0642", "s0015 s0644", "s0016 s1233", "s0175 s1283",
                "s0236 s1215", "s0335 s0338 s0352", "s0613 s0895", "s0646 s1085 s1227", "s1089 s1200", "s1182 s1261",
                "s1192 s1204 s1210 s1262", "s1234 s1254", "s1237 s1251"]  # images that share a grid (see above)

source, out = sys.argv[1], Path(sys.argv[2])
if source.startswith("http"):
    import requests
    from remotezip import RemoteZip
    from urllib3.util import Retry
    session = requests.Session()  # Zenodo times out now and then, and answers 429 past 133 requests a minute
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(10, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504])))
    archive = RemoteZip(source, session=session, timeout=120)
else:
    archive = zipfile.ZipFile(source)
offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]
members = {}  # image: its folder's files
for info in archive.infolist():
    if info.filename.count("/") > 1 and not info.is_dir():
        members.setdefault(info.filename.split("/")[1], []).append(info)


def pools(meta: list[dict]) -> dict[str, list[str]]:
    """The images the test cases and the development cases may be drawn from (see above)."""
    from concurrent.futures import ThreadPoolExecutor

    left = set(HELD) | set(BROKEN) | {scan for group in ACQUISITIONS for scan in group.split()}
    candidates = [row["image_id"] for row in meta if row["image_id"] not in left]
    with ThreadPoolExecutor(4) as threads:  # an image whose masks are all empty holds no truth
        truth = dict(zip(candidates, threads.map(lambda case: any(
            np.frombuffer(nii, np.uint8, offset=int(struct.unpack("<f", nii[108:112])[0])).any()
            for nii in map(gzip.decompress, files(case, masks=True).values())), candidates)))

    def patient(row: dict) -> tuple | None:  # what may tell one patient, meta.csv naming none
        return (row["age"], row["gender"], row["institute"], " ".join(row["study_type"].split())) if row["age"] and row["gender"] else None

    both = {patient(row) for row in meta if row["split"] == "test"} & {patient(row) for row in meta if row["split"] == "train"} - {None}
    out = {"test": [], "training": []}
    for split, name in (("test", "test"), ("train", "training")):
        seen = set()
        for row in sorted(meta, key=lambda row: hashlib.sha256(f"2026:TotalSegMR:{row['image_id']}".encode()).hexdigest()):
            who = patient(row)
            if row["split"] != split or not truth.get(row["image_id"]) or who in seen or who in both:
                continue
            seen |= {who} - {None}
            out[name].append(row["image_id"])
    print("images with no truth:", " ".join(sorted(case for case, held in truth.items() if not held)))
    return out


def files(case: str, masks: bool = False) -> dict[str, bytes]:
    """{member name: content} of an image's folder, or of its masks alone; from the URL in one range request (a
    folder's members lie one after the other in the archive, the masks first), each member checked by its CRC."""
    infos = sorted((i for i in members[case] if not (masks and i.filename.endswith("/mri.nii.gz"))), key=lambda i: i.header_offset)
    if not source.startswith("http"):
        return {i.filename: archive.read(i) for i in infos}
    start, end = infos[0].header_offset, offsets[offsets.index(infos[-1].header_offset) + 1]
    response = session.get(source, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=600)
    response.raise_for_status()
    block, content = response.content, {}
    for i in infos:
        at = i.header_offset - start
        name, extra = struct.unpack("<HH", block[at + 26:at + 30])  # the local header's own lengths
        data = block[at + 30 + name + extra:][:i.compress_size]
        data = zlib.decompress(data, -15) if i.compress_type == zipfile.ZIP_DEFLATED else data
        if zlib.crc32(data) != i.CRC:
            raise SystemExit(f"{i.filename}: CRC mismatch")
        content[i.filename] = data
    return content


def readable(raw: bytes) -> bytes:
    """An uncompressed NIfTI-1 file as delivered, or with its qform_code set to its sform_code where ITK refuses its
    sform and the qform is unused (see above)."""
    with tempfile.NamedTemporaryFile(suffix=".nii") as file:
        file.write(raw), file.flush()
        reader = sitk.ImageFileReader()
        reader.SetFileName(file.name)
        try:
            reader.ReadImageInformation()
            return raw
        except RuntimeError:
            qform, sform = struct.unpack("<hh", raw[252:256])
            if qform or not sform:
                raise
            return raw[:252] + struct.pack("<h", sform) + raw[254:]


def unshifted(raw: bytes) -> bytes:
    """An uncompressed NIfTI-1 file as delivered, or with 32768 added to its 16-bit values when all lie below zero
    (see above)."""
    at = int(struct.unpack("<f", raw[108:112])[0])
    values = np.frombuffer(raw, np.int16, offset=at)
    if struct.unpack("<h", raw[70:72])[0] != 4 or values.max() >= 0:
        return raw
    return raw[:at] + (values.astype(np.int32) + 32768).astype(np.int16).tobytes()


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def write(case: str, folder: Path) -> None:
    if case in HELD or case in BROKEN or any(case in group.split() for group in ACQUISITIONS):
        raise SystemExit(f"{case}: not in the pools (see above)")
    content = files(case)
    folder.mkdir(parents=True, exist_ok=True)
    raw = gzip.decompress(content[f"{ROOT}/{case}/mri.nii.gz"])
    fixed = readable(unshifted(raw))
    (folder / "image.nii.gz").write_bytes(content[f"{ROOT}/{case}/mri.nii.gz"] if fixed is raw else gzip.compress(fixed, 6, mtime=0))
    image = sitk.ReadImage(str(folder / "image.nii.gz"))
    patched, masks = [] if fixed is raw else ["mri"], {}
    with tempfile.TemporaryDirectory() as work:
        for number, name in enumerate(CLASSES, 1):
            path = Path(work) / "mask.nii"
            raw = gzip.decompress(content[f"{ROOT}/{case}/segmentations/{name}.nii.gz"])
            fixed = readable(raw)
            patched += [] if fixed is raw else [name]
            path.write_bytes(fixed)
            mask = sitk.ReadImage(str(path))
            if not same_grid(mask, image):
                raise SystemExit(f"{case}: {name} is not on the image's grid")
            masks[number] = sitk.GetArrayFromImage(mask) > 0.5
    labels = np.zeros(image.GetSize()[::-1], np.uint8)
    for number in sorted(masks, key=lambda k: masks[k].sum(), reverse=True):  # where masks overlap, the smaller structure
        labels[masks[number]] = number
    claimed = sum(m.astype(np.uint8) for m in masks.values())
    overlaps = {f"{CLASSES[a - 1]}/{CLASSES[b - 1]}": int((masks[a] & masks[b]).sum())
                for a in masks for b in masks if a < b and masks[a].any() and masks[b].any() and (masks[a] & masks[b]).any()}
    merged = sitk.GetImageFromArray(labels)
    merged.CopyInformation(image)
    sitk.WriteImage(merged, str(folder / "labels.nii.gz"), True)
    print(case, f"{len(np.unique(labels)) - 1} structures, {(claimed > 0).sum()} labelled voxels, {(claimed > 1).sum()} in two masks,",
          f"{len(patched)} files changed ({' '.join(patched[:2])}{' ...' if len(patched) > 2 else ''})", json.dumps(dict(sorted(overlaps.items(), key=lambda kv: -kv[1])[:6])), flush=True)


meta = list(csv.DictReader(io.StringIO(archive.read(f"{ROOT}/meta.csv").decode("utf-8-sig")), delimiter=";"))
if "--pool" in sys.argv:
    for name, scans in pools(meta).items():
        for scan in scans:
            (out / name / scan).mkdir(parents=True, exist_ok=True)
        print(name, len(scans), "images")
    sys.exit()
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    write(case, out / case)
