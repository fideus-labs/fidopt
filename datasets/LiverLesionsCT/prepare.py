"""TotalSegmentator's training set for its task liver_lesions (Dataset591_liver_lesions.zip of zenodo.org/records/20272572,
38,869,495,182 bytes): one folder a CT, its liver lesions the truth.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the members of the cases named are read from the archive (DEPOSIT below), nothing written to RAW: a CT (7 to 163
MB, 44 MB as a rule) and its label map, one HTTP range request each. Uses SimpleITK and requests.

The deposit holds 842 abdominal CTs, each with one label map, 1 liver lesion (its dataset.json). The pool is the CTs
whose lesions hold 0.06 mL or more, the smallest lesion the paper (Nicoli et al. 2025) counts: 796 of the 842: 27 label maps are
empty and 19 hold less. --pool reads every label map (16 MB, in 16 MB range requests) to find them.

For each case, the deposit's files as delivered:
- image.nii.gz: the CT at its own spacing, cropped by the provider, stored as 16-bit integers with a scale and an
  intercept or as 32-bit integers: Hounsfield units once read through the header, as ITK and nibabel read it;
- labels.nii.gz: 1 in the lesions, 0 elsewhere, on the CT's grid.
A case stops when its label map is not on its CT's grid. One header field is changed where ITK cannot read a file:
some files place their voxels by a sform alone (qform_code 0) whose rotation is orthonormal to about 1e-4 only, which
ITK refuses; such a file gets its qform_code set to its sform_code, so that ITK reads the qform it already holds, the
nearest rotation (as TotalSegCT's prepare.py does), and is compressed again (gzip, level 6, no time stamp), its
voxels unchanged.
"""
import gzip
import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, open_zip

DEPOSIT = "https://zenodo.org/api/records/20272572/files/Dataset591_liver_lesions.zip/content"
SIZE = 38869495182
SMALLEST_ML = 0.06


def span(remote: Remote, start: int, size: int) -> bytes:
    """size bytes from start, 16 MB a range request, each tried up to five times (Zenodo cuts long replies now and
    then; requests' errors are OSErrors)."""
    out = bytearray()
    while len(out) < size:
        for attempt in range(5):
            try:
                remote.seek(start + len(out))
                out += remote.read(min(1 << 24, size - len(out)))
                break
            except OSError:
                if attempt == 4:
                    raise
    return bytes(out)


def deposit():
    archive = open_zip(DEPOSIT)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("Dataset591_liver_lesions.zip is not the archive pinned")
    return archive


def run(prefix: str) -> dict[str, bytes]:
    """{member name: content} of the archive's members under prefix, which lie one after the other: read as one
    span, each checked by its CRC."""
    archive = deposit()
    infos = sorted((i for i in archive.infolist() if i.filename.startswith(prefix) and not i.is_dir()), key=lambda i: i.header_offset)
    offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]
    start, end = infos[0].header_offset, offsets[offsets.index(infos[-1].header_offset) + 1]
    block, out = span(Remote(DEPOSIT), start, end - start), {}
    for i in infos:
        at = i.header_offset - start
        name, extra = struct.unpack("<HH", block[at + 26:at + 30])  # the local header's own lengths
        data = block[at + 30 + name + extra:][:i.compress_size]
        data = zlib.decompress(data, -15) if i.compress_type == 8 else data
        if zlib.crc32(data) != i.CRC:
            raise SystemExit(f"{i.filename}: CRC mismatch")
        out[i.filename] = data
    return out


def readable(content: bytes) -> tuple[bytes, bool]:
    """A .nii.gz as delivered, or with its qform_code set to its sform_code where ITK refuses its sform and the qform
    is unused (see above); and whether it was changed."""
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(content), file.flush()
        reader = sitk.ImageFileReader()
        reader.SetFileName(file.name)
        try:
            reader.ReadImageInformation()
            return content, False
        except RuntimeError:
            raw = gzip.decompress(content)
            qform, sform = struct.unpack("<hh", raw[252:256])
            if qform or not sform:
                raise
            return gzip.compress(raw[:252] + struct.pack("<h", sform) + raw[254:], 6, mtime=0), True


def image(content: bytes) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(readable(content)[0]), file.flush()
        return sitk.ReadImage(file.name)


def pool() -> list[str]:
    out, empty = [], 0
    for name, content in sorted(run("labelsTr/").items()):
        labels = image(content)
        ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(labels.GetSpacing()) / 1000
        empty += ml == 0
        out += [Path(name).name[:-len(".nii.gz")]] if ml >= SMALLEST_ML else []
    print(f"{len(out)} of the deposit's label maps hold {SMALLEST_ML} mL of lesions or more, {empty} are empty", flush=True)
    return out


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def write(archive, case: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    changed = []
    for member, name in ((f"imagesTr/{case}_0000.nii.gz", "image.nii.gz"), (f"labelsTr/{case}.nii.gz", "labels.nii.gz")):
        content, fixed = readable(archive.read(member))
        (folder / name).write_bytes(content)
        changed += [name] if fixed else []
    ct, labels = sitk.ReadImage(str(folder / "image.nii.gz")), sitk.ReadImage(str(folder / "labels.nii.gz"))
    if not same_grid(ct, labels):
        raise SystemExit(f"{case}: the label map is not on the CT's grid")
    lesions = sitk.GetArrayViewFromImage(labels) > 0
    print(case, f"lesions {lesions.sum() * np.prod(ct.GetSpacing()) / 1000:.2f} mL, spacing {np.round(ct.GetSpacing(), 3).tolist()},",
          f"qform used in {changed or 'no file'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in pool():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((Path(__file__).parent / "dataset.json").read_text())
        archive = deposit()
        for case in sys.argv[3:] or info["cases"] + info["development"]:
            write(archive, case, Path(sys.argv[2]) / case)
