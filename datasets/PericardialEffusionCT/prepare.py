"""TotalSegmentator's training set for its task pleural_pericard_effusion (Dataset315_pleural_pericard_effusion.zip of
zenodo.org/records/20272295, 8,993,659,396 bytes): the CTs of the pericardial effusion study (Wilder-Smith et al.,
Diagnostics 2022) that hold an effusion, one folder a CT, the pericardial effusion its truth.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the members of the cases named are read from the archive (DEPOSIT below), by HTTP range requests, nothing to RAW:
a CT (14 to 24 MB) and its label map (under 1 MB). Uses SimpleITK and requests.

The deposit holds 600 CTs from the University Hospital Basel, each with one label map: 1 lung, 2 pleural effusion,
3 pericardial effusion (its dataset.json). It merges the CTs of two studies whose readers drew one effusion each, and
says not who drew the other effusion on each study's CTs, nor the lungs (the descriptor's notes). The pool is the CTs
whose pericardial effusion was drawn by the study's readers: the deposit's CTs that are CTs of the study's own public
release (PericardialEffusion_USB.zip of zenodo.org/records/6384747, its 316 training CTs downsampled to 2 mm, 158 with
an effusion map and 158 without) and have an effusion there. A deposit CT is a release CT when the corners of their
two volumes lie within 3 mm of each other: 301 of the 600 match one release CT each, within 1.25 mm, the next closest
6.25 mm or more away; 157 of them are the release's CTs with an effusion (measured 2026-10-13). --pool reads every
label map of both archives (69 MB and 1.4 MB, read in 16 MB range requests) to find them.

For each case:
- image.nii.gz: the deposit's CT, byte for byte (1.5 mm along each axis, 16 bits stored with an intercept of -1024:
  Hounsfield units once read through the header's scaling, as ITK and nibabel read it);
- labels.nii.gz: the deposit's pericardial effusion, 3 where it is and 0 elsewhere (8 bits), on the CT's grid; the lung
  and pleural effusion labels are left out, their makers unstated. A case stops when its label map is not on its CT's
  grid.
"""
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

DEPOSIT = "https://zenodo.org/api/records/20272295/files/Dataset315_pleural_pericard_effusion.zip/content"
STUDY = "https://zenodo.org/api/records/6384747/files/PericardialEffusion_USB.zip/content"
SIZES = {DEPOSIT: 8993659396, STUDY: 3168095999}
PERICARDIAL = 3  # the deposit's label for the pericardial effusion
MATCH_MM = 3.0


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


def pinned(url: str):
    archive = open_zip(url)
    if archive.fp.raw.size != SIZES[url]:
        raise SystemExit(f"{url}: not the archive pinned")
    return archive


def run(source: str, prefix: str) -> dict[str, bytes]:
    """{member name: content} of the archive's members under prefix, which lie one after the other: read as one
    span, each checked by its CRC."""
    archive = pinned(source)
    infos = sorted((i for i in archive.infolist() if i.filename.startswith(prefix) and not i.is_dir()), key=lambda i: i.header_offset)
    offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]
    start, end = infos[0].header_offset, offsets[offsets.index(infos[-1].header_offset) + 1]
    block, out = span(Remote(source), start, end - start), {}
    for i in infos:
        at = i.header_offset - start
        name, extra = struct.unpack("<HH", block[at + 26:at + 30])  # the local header's own lengths
        data = block[at + 30 + name + extra:][:i.compress_size]
        data = zlib.decompress(data, -15) if i.compress_type == 8 else data
        if zlib.crc32(data) != i.CRC:
            raise SystemExit(f"{i.filename}: CRC mismatch")
        out[i.filename] = data
    return out


def image(content: bytes, header_only: bool = False):
    """A NIfTI file's image, or with header_only its reader, holding its geometry."""
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(content), file.flush()
        reader = sitk.ImageFileReader()
        reader.SetFileName(file.name)
        if header_only:
            reader.ReadImageInformation()
            return reader
        return reader.Execute()


def box(geometry) -> np.ndarray:
    """The volume's outer corners, min and max along each world axis, in mm (an image or a reader)."""
    size, origin = np.array(geometry.GetSize()), np.array(geometry.GetOrigin())
    axes = np.array(geometry.GetDirection()).reshape(3, 3) * np.array(geometry.GetSpacing())
    corners = np.array([[i, j, k] for i in (-0.5, size[0] - 0.5) for j in (-0.5, size[1] - 0.5) for k in (-0.5, size[2] - 0.5)])
    world = corners @ axes.T + origin
    return np.concatenate([world.min(0), world.max(0)])


def pool() -> list[str]:
    deposit = {Path(n).name[:-len(".nii.gz")]: box(image(c, True)) for n, c in run(DEPOSIT, "labelsTr/").items()}
    study = {Path(n).name: image(c) for n, c in run(STUDY, "PericardialEffusion_USB/pericardeffusion/labelsTr/").items()}
    names = sorted(study)
    boxes = np.array([box(study[n]) for n in names])
    effusion = np.array([bool(sitk.GetArrayViewFromImage(study[n]).any()) for n in names])
    out, matched = [], 0
    for case, corners in sorted(deposit.items()):
        distance = np.abs(boxes - corners).max(1)
        if distance.min() < MATCH_MM:
            matched += 1
            out += [case] if effusion[distance.argmin()] else []
    print(f"{matched} of the deposit's {len(deposit)} CTs are release CTs, {len(out)} of them with an effusion", flush=True)
    return out


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


def write(archive, case: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(archive.read(f"imagesTr/{case}_0000.nii.gz"))
    ct, labels = sitk.ReadImage(str(folder / "image.nii.gz")), image(archive.read(f"labelsTr/{case}.nii.gz"))
    if not same_grid(ct, labels):
        raise SystemExit(f"{case}: the label map is not on the CT's grid")
    effusion = sitk.GetArrayFromImage(labels) == PERICARDIAL
    out = sitk.GetImageFromArray(effusion.astype(np.uint8) * PERICARDIAL)
    out.CopyInformation(ct)
    sitk.WriteImage(out, str(folder / "labels.nii.gz"), True)
    print(case, f"pericardial effusion {effusion.sum() * np.prod(ct.GetSpacing()) / 1000:.1f} mL", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in pool():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((Path(__file__).parent / "dataset.json").read_text())
        archive = pinned(DEPOSIT)
        for case in sys.argv[3:] or info["cases"] + info["development"]:
            write(archive, case, Path(sys.argv[2]) / case)
