"""TotalSegmentator CT 2.0.1: one folder a CT, from the dataset's archive (Totalsegmentator_dataset_v201.zip of
zenodo.org/records/10047292).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive (23,581,218,285 bytes, md5 fe250e5718e0a3b5df4c4ea9d58a62fe) is read by HTTP ranges: its member list,
then the CTs named, one range request a CT, 20 MB as a rule and up to 70 MB, each member checked by the archive's
CRC-32; nothing is written to RAW. Uses SimpleITK and requests.

A case is a CT of meta.csv, named by its image_id (s0038); the pool is every CT folder of the archive but the broken
ones below (BROKEN), from its member list. Its folder holds the archive's ct.nii.gz, copied byte for
byte unless its header needs the change below, and the 117 masks of its segmentations/ in one label map on the image's
grid (labels.nii.gz), numbered as TotalSegmentator's task total numbers its classes, 1 spleen to 117 costal_cartilages
(CLASSES, class_map["total"] of TotalSegmentator 2.x, whose names are the names of the mask files). Where masks
overlap, the later class takes the voxel, as the provider's own conversion to nnU-Net does (combine_labels of
resources/convert_dataset_to_nnunet.py in github.com/wasserth/TotalSegmentator). A case stops with an error when a mask
is missing or not on its image's grid.

The test cases are drawn among the CTs of meta.csv's test split, those whose truth is broken left out (BROKEN): a mask
with a piece of 1 mL or more, nine tenths of it inside another organ's mask, where that organ cannot hold it. The masks
of the first seventeen CTs of the draw's seeded order, the ten test cases among them, and of the ten development CTs
were screened for such pieces on 2026-10-12 (pieces of 50 voxels or more, half or more inside another mask, looked at
one by one): three CTs are broken. On s1121, an angiography of the pelvis and legs that stops in the dome of the liver,
below the heart, the heart's mask is a 39 mL blob in the right lobe of the liver (all but 14 of its 11,596 voxels inside
the liver's mask); on s1412, a 20 mL piece of the left lower lobe's mask lies inside the spleen (5,876 voxels, all in
the spleen's mask, at its density), and on s1413 a 29 mL one (8,527 voxels, 90 % in the spleen's mask). Elsewhere the
pieces found lie where two structures meet, under 0.6 mL, or in the structure that holds them (a kidney cyst in its
kidney); the largest misplaced one, on s0802, is 149 voxels (0.5 mL) of the left lower lobe inside the stomach. A broken
case's folder is not written.
On 2026-10-19, when the test set took the whole test split, the 76 test CTs not yet screened and the 20 new
development CTs were screened the same way (pieces of 1 mL or more, half or more inside another mask): two more are
broken. On s1414 a 40 mL piece of the small bowel's mask lies in the left kidney (91 % of it in the kidney's mask) and a
1.2 mL piece of the right kidney's in the small bowel; on s1426 a 2.7 mL piece of the stomach's mask lies wholly in the
colon's. The other pieces found lie where two structures meet (costal cartilage on a rib, duodenum on the stomach, 52 to
78 % inside), are a kidney cyst in its kidney (s1425), or, on s0308, two pieces of the small bowel (1.8 and 8.6 mL) 69
and 88 % inside the colon, at the bowel's junction with it, under the nine tenths.

One header field is changed where ITK cannot read a file. The files place their voxels by their sform alone (qform_code
0), a rotation stored in float32 digits that is orthonormal to about 1e-4 only on some CTs, which ITK refuses ("ITK only
supports orthonormal direction cosines"). Such a file gets its qform_code set to its sform_code: ITK then reads the qform
the file already holds, the nearest rotation, within 0.05 mm of the sform at the corners of the CTs checked (nibabel
still reads the sform). Its ct.nii.gz is then compressed again (gzip, level 6, no time stamp), the voxels unchanged.
"""
import gzip
import json
import struct
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, open_zip

CLASSES = ["spleen", "kidney_right", "kidney_left", "gallbladder", "liver", "stomach", "pancreas", "adrenal_gland_right",
           "adrenal_gland_left", "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
           "lung_middle_lobe_right", "lung_lower_lobe_right", "esophagus", "trachea", "thyroid_gland", "small_bowel",
           "duodenum", "colon", "urinary_bladder", "prostate", "kidney_cyst_left", "kidney_cyst_right", "sacrum",
           "vertebrae_S1", "vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2", "vertebrae_L1", "vertebrae_T12",
           "vertebrae_T11", "vertebrae_T10", "vertebrae_T9", "vertebrae_T8", "vertebrae_T7", "vertebrae_T6", "vertebrae_T5",
           "vertebrae_T4", "vertebrae_T3", "vertebrae_T2", "vertebrae_T1", "vertebrae_C7", "vertebrae_C6", "vertebrae_C5",
           "vertebrae_C4", "vertebrae_C3", "vertebrae_C2", "vertebrae_C1", "heart", "aorta", "pulmonary_vein",
           "brachiocephalic_trunk", "subclavian_artery_right", "subclavian_artery_left", "common_carotid_artery_right",
           "common_carotid_artery_left", "brachiocephalic_vein_left", "brachiocephalic_vein_right", "atrial_appendage_left",
           "superior_vena_cava", "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left",
           "iliac_artery_right", "iliac_vena_left", "iliac_vena_right", "humerus_left", "humerus_right", "scapula_left",
           "scapula_right", "clavicula_left", "clavicula_right", "femur_left", "femur_right", "hip_left", "hip_right",
           "spinal_cord", "gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right",
           "gluteus_minimus_left", "gluteus_minimus_right", "autochthon_left", "autochthon_right", "iliopsoas_left",
           "iliopsoas_right", "brain", "skull", "rib_left_1", "rib_left_2", "rib_left_3", "rib_left_4", "rib_left_5",
           "rib_left_6", "rib_left_7", "rib_left_8", "rib_left_9", "rib_left_10", "rib_left_11", "rib_left_12", "rib_right_1",
           "rib_right_2", "rib_right_3", "rib_right_4", "rib_right_5", "rib_right_6", "rib_right_7", "rib_right_8",
           "rib_right_9", "rib_right_10", "rib_right_11", "rib_right_12", "sternum", "costal_cartilages"]  # 1 to 117
BROKEN = {"s1121": "its heart mask lies in the liver (see above)",
          "s1412": "a piece of its left lower lobe's mask lies in the spleen (see above)",
          "s1413": "a piece of its left lower lobe's mask lies in the spleen (see above)",
          "s1414": "a 40 mL piece of its small bowel's mask lies in the left kidney (see above)",
          "s1426": "a 2.7 mL piece of its stomach's mask lies in the colon (see above)",
          "s0735": "its kidney_cyst_left mask is not on its image's grid"}

URL = "https://zenodo.org/api/records/10047292/files/Totalsegmentator_dataset_v201.zip/content"
SIZE = 23581218285

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("Totalsegmentator_dataset_v201.zip is not the archive pinned")
remote = Remote(URL)  # files() reads a folder in one range request
offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]


def files(case: str) -> dict[str, bytes]:
    """{member name: content} of a CT's folder, in one range request (a folder's members lie one after the other in
    the archive), each member checked by its CRC."""
    infos = sorted((i for i in archive.infolist() if i.filename.startswith(f"{case}/") and not i.is_dir()),
                   key=lambda i: i.header_offset)
    start, end = infos[0].header_offset, offsets[offsets.index(infos[-1].header_offset) + 1]
    remote.seek(start)
    block, content = remote.read(end - start), {}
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


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def write(case: str, folder: Path) -> None:
    if case in BROKEN:
        raise SystemExit(f"{case}: left out, {BROKEN[case]}")
    content = files(case)
    folder.mkdir(parents=True, exist_ok=True)
    raw = gzip.decompress(content[f"{case}/ct.nii.gz"])
    fixed = readable(raw)
    (folder / "ct.nii.gz").write_bytes(content[f"{case}/ct.nii.gz"] if fixed is raw else gzip.compress(fixed, 6, mtime=0))
    image = sitk.ReadImage(str(folder / "ct.nii.gz"))
    patched = [] if fixed is raw else ["ct"]
    labels = np.zeros(image.GetSize()[::-1], np.uint8)
    claimed = np.zeros(labels.shape, np.uint8)
    overlaps = {}  # (earlier class, later class): voxels both masks claim
    with tempfile.TemporaryDirectory() as work:
        for number, name in enumerate(CLASSES, 1):
            path = Path(work) / "mask.nii"
            raw = gzip.decompress(content[f"{case}/segmentations/{name}.nii.gz"])
            fixed = readable(raw)
            patched += [] if fixed is raw else [name]
            path.write_bytes(fixed)
            mask = sitk.ReadImage(str(path))
            if not same_grid(mask, image):
                raise SystemExit(f"{case}: {name} is not on the image's grid")
            inside = sitk.GetArrayViewFromImage(mask) > 0
            for earlier in np.unique(labels[inside & (labels > 0)]):
                overlaps[CLASSES[earlier - 1], name] = int((inside & (labels == earlier)).sum())
            labels[inside] = number  # a later class over an earlier one, as the provider's conversion
            claimed += inside
    merged = sitk.GetImageFromArray(labels)
    merged.CopyInformation(image)
    sitk.WriteImage(merged, str(folder / "labels.nii.gz"), True)
    print(case, f"{len(np.unique(labels)) - 1} structures, {(claimed > 0).sum()} labelled voxels, {(claimed > 1).sum()} in two masks,",
          f"qform used in {len(patched)} files ({' '.join(patched[:2])}{' ...' if len(patched) > 2 else ''})",
          json.dumps(dict(sorted(((f"{a}/{b}", n) for (a, b), n in overlaps.items()), key=lambda kv: -kv[1]))), flush=True)


if sys.argv[1] == "--pool":
    for case in {i.filename.split("/")[0] for i in archive.infolist() if i.filename.endswith("/ct.nii.gz")} - set(BROKEN):
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    write(case, out / case)
