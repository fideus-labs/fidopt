"""TotalSegmentator MRI 3.0.0: one folder a pair of patients, from the dataset's archive
(TotalsegmentatorMRI_dataset_v300.zip of zenodo.org/records/22688334).

    python prepare.py SOURCE OUT [PAIR ...]
    python prepare.py SOURCE OUT --list        the pairs, none written

SOURCE is the archive (15.2 GB) or its URL (https://zenodo.org/api/records/22688334/files/TotalsegmentatorMRI_dataset_v300.zip/content),
from which only meta.csv and the scans of the PAIRs named are read, by default the descriptor's test and development
cases: one HTTP range request a scan, about 5 MB. Uses SimpleITK, and requests and remotezip for the URL.

The scans: those of meta.csv that version 2.0.0 already held (s0001 to s0616, the examinations the paper describes),
from the University Hospital Basel (source usb), from an examination of the abdomen (study_type "mri abdomen"), of an
adult (age 18 or more), acquired as a T1-weighted gradient echo with slices of 3 to 3.3 mm (scanning_sequence GR,
repetition time under 10 ms): 41 axial slabs. s0163 stays out: its slab holds the pelvis and no liver.

meta.csv does not say which image of a Dixon acquisition a slab is, so KINDS gives it, read off the images on
2026-10-11 from the median of each structure over the image's 99th percentile and checked by eye: a fat image when the
spleen and kidneys are under 0.15 of it, a fat-suppressed image after contrast ("water") when the liver is over 0.5,
otherwise an in-phase or an opposed-phase image, told apart by the echo time (2.46 ms and more at 3 T, 4.77 ms at
1.5 T for in phase). Within each kind the scans are put in the order of sha256("2026:TotalSegMRI:<id>") and paired two
by two, the first of a pair being the fixed image; a scan enters one pair only, and the last of an odd kind stays out
(s0203 and s0253). A pair is named by its two scans, fixed first (s0155 and s0207 make s0155_s0207).

A pair folder holds the archive's mri.nii.gz of each scan, copied byte for byte (fixed_MR.nii.gz, moving_MR.nii.gz),
and its 50 masks of segmentations/ in one label map on the image's grid, numbered as TotalSegmentator's task total_mr
numbers them, 1 spleen to 50 brain (fixed_labels.nii.gz, moving_labels.nii.gz). The masks overlap at their borders
(0.07 to 4.1 % of a scan's labelled voxels): a voxel two masks claim goes to the smaller structure, since on these scans
the larger mask is the one that spills (the liver's over the gallbladder on s0201, s0272 and s0278). TotalSegmentator's
own merge, a later class over an earlier one, would take half or all of those gallbladders. A pair stops with an error
when a mask is missing or not on its image's grid.
"""
import csv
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
KINDS = {  # the image each slab is, read off the images (see above)
    "fat": "s0168 s0171 s0180 s0181 s0184 s0197 s0201 s0204 s0222 s0228 s0238 s0241 s0252 s0254 s0265 s0270 s0272 s0281 s0289 s0295",
    "water": "s0155 s0158 s0182 s0195 s0203 s0207 s0235 s0242 s0248 s0260 s0271",
    "in phase": "s0159 s0166 s0213 s0278",
    "opposed phase": "s0170 s0189 s0199 s0253 s0293"}
KIND = {scan: kind for kind, scans in KINDS.items() for scan in scans.split()}
PELVIS = {"s0163"}  # its slab holds the pelvis and no liver

source, out = sys.argv[1], Path(sys.argv[2])
only = [a for a in sys.argv[3:] if a != "--list"]
if source.startswith("http"):
    import requests
    from remotezip import RemoteZip
    from urllib3.util import Retry
    session = requests.Session()  # Zenodo times out now and then
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(10, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504])))
    archive = RemoteZip(source, session=session, timeout=120)
else:
    archive = zipfile.ZipFile(source)
offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]


def files(scan: str) -> dict[str, bytes]:
    """{member name: content} of a scan's folder; from the URL in one range request, each member checked by its CRC."""
    infos = sorted((i for i in archive.infolist() if i.filename.startswith(f"{ROOT}/{scan}/") and not i.is_dir()),
                   key=lambda i: i.header_offset)
    if not source.startswith("http"):
        return {i.filename: archive.read(i) for i in infos}
    start, end = infos[0].header_offset, offsets[offsets.index(infos[-1].header_offset) + 1]
    response = session.get(source, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=300)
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


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def write(scan: str, folder: Path, side: str) -> None:
    content = files(scan)
    image_file = folder / f"{side}_MR.nii.gz"
    image_file.write_bytes(content[f"{ROOT}/{scan}/mri.nii.gz"])
    image = sitk.ReadImage(str(image_file))
    masks = {}
    with tempfile.TemporaryDirectory() as work:
        for number, name in enumerate(CLASSES, 1):
            path = Path(work) / f"{name}.nii.gz"
            path.write_bytes(content[f"{ROOT}/{scan}/segmentations/{name}.nii.gz"])
            mask = sitk.ReadImage(str(path))
            if not same_grid(mask, image):
                raise SystemExit(f"{scan}: {name} is not on the image's grid")
            masks[number] = sitk.GetArrayFromImage(mask) > 0.5
    labels = np.zeros(image.GetSize()[::-1], np.uint8)
    for number in sorted(masks, key=lambda k: masks[k].sum(), reverse=True):  # where masks overlap, the smaller structure
        labels[masks[number]] = number
    claimed = sum(m.astype(np.uint8) for m in masks.values())
    merged = sitk.GetImageFromArray(labels)
    merged.CopyInformation(image)
    sitk.WriteImage(merged, str(folder / f"{side}_labels.nii.gz"), True)
    print(scan, f"{(labels > 0).sum()} labelled voxels, {(claimed > 1).sum()} in two masks", flush=True)


meta = list(csv.DictReader(io.StringIO(archive.read(f"{ROOT}/meta.csv").decode("utf-8-sig")), delimiter=";"))
groups = {}  # kind of image: scans
for row in meta:
    scan = row["image_id"]
    if (int(scan[1:]) <= 616 and row["source"] == "usb" and " ".join(row["study_type"].split()) == "mri abdomen"
            and row["age"] and float(row["age"]) >= 18 and row["scanning_sequence"] == "GR"
            and float(row["repetition_time"]) < 10 and 3 <= float(row["slice_thickness"]) <= 3.3 and scan not in PELVIS):
        if scan not in KIND:
            raise SystemExit(f"{scan}: a slab this script does not know")
        groups.setdefault(KIND[scan], []).append(scan)
pairs = {}  # name: (fixed, moving, kind)
for kind, scans in groups.items():
    order = sorted(scans, key=lambda s: hashlib.sha256(f"2026:TotalSegMRI:{s}".encode()).hexdigest())
    pairs.update({f"{f}_{m}": (f, m, kind) for f, m in zip(order[::2], order[1::2])})
for name, (_, _, kind) in pairs.items():
    print(name, kind)
if "--list" in sys.argv:
    sys.exit()
if not only:
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    only = info["cases"] + info["development"]
for name in only:
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, scan in zip(("fixed", "moving"), pairs[name][:2]):
        write(scan, out / name, side)
    print(name, "written", flush=True)
