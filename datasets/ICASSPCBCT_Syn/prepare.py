"""ICASSP-2024 3D-CBCT challenge, validation set (Zenodo record 8377374): one folder a patient, a cone-beam CT simulated
at a tenth of the clinical dose from a chest CT of LIDC-IDRI (the source) and the noiseless reconstruction of the same
simulated scan (the target), on one grid.

    python prepare.py --pool OUT              one empty folder a patient (0801 to 0900), for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

The record holds one zip of 29 GB cut in 28 parts (validate.z01 to validate.z27, then validate.zip), which zipfile does
not read. The central directory at the end of the last part says in which part and where each member starts: a member
is read by range requests from the parts it lies in (60 MB a volume), checked against its CRC and kept in RAW as the
provider's .npy, so that only the volumes of the cases asked for are downloaded and never the sinograms. For each case:

- cbct.nii.gz, the source: <patient>_fdk_low_dose_256.npy, the provider's FDK reconstruction of the sinogram simulated
  at 10% of the clinical dose; ct.nii.gz, the target: <patient>_clean_fdk_256.npy, the provider's "ground truth", an
  over-sampled noiseless reconstruction. Both are the arrays as delivered, float32, 256 voxels a side, in the
  provider's unit (the attenuation relative to water: air near 0, water near 1), written with the geometry the
  challenge states: voxels of 1.171875 mm, a cube of 300 mm about the axis of rotation. The array axes are slice, row,
  column, the order of the CT's own DICOM slices (checked against LIDC-IDRI: x to the patient's left, y to the back, z
  to the head). Nothing is resampled or rescaled.
- mask.nii.gz: the body where the simulated scan holds. The body is the target above 0.5 (-500 HU), opened by one
  voxel in the slice so that the table comes apart, its largest connected part, the holes of each slice filled (the
  lungs). It is kept inside the scanner's field of view (FIELD, two voxels inside its edge) and inside the slices
  every projection sees across that field (SLAB): past them the reconstructions darken, the target's too.

No patient of the record is left out. Needs SimpleITK, numpy and requests.
"""
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

RECORD = "https://zenodo.org/api/records/8377374/files/validate.{}/content"
VOXEL = 300 / 256  # mm: the challenge's geometry, a cube of 300 mm in 256 voxels
DISTANCE, DETECTOR, HALF = 575, 1050, 300  # mm: source to axis, source to detector, half the detector's side
FIELD = DISTANCE * np.sin(np.arctan(HALF / DETECTOR)) - 2 * VOXEL  # the radius every projection sees, two voxels in
SLAB = (DISTANCE - DISTANCE * np.sin(np.arctan(HALF / DETECTOR))) * HALF / DETECTOR  # |z| seen at that radius
DISKS = 28  # validate.z01 to validate.z27, then validate.zip, which ends with the central directory
_parts = {}


def part(disk: int) -> fetch.Remote:
    if disk not in _parts:
        _parts[disk] = fetch.Remote(RECORD.format("zip" if disk == DISKS - 1 else f"z{disk + 1:02d}"))
    return _parts[disk]


def span(disk: int, offset: int, count: int) -> bytes:
    """``count`` bytes from ``offset`` of a part, running on into the next parts: a member is cut where a part ends."""
    out = b""
    while len(out) < count:
        source = part(disk)
        source.seek(offset)
        out += source.read(min(count - len(out), source.size - offset))
        disk, offset = disk + 1, 0
    return out


def directory() -> dict:
    """{member: (part, offset in it, compressed size, size, method, crc)}, from the zip64 central directory: zipfile
    refuses an archive in several parts."""
    last = part(DISKS - 1)
    tail = span(DISKS - 1, last.size - (1 << 16), 1 << 16)
    end = tail.rfind(b"PK\x06\x06")
    disk, count, size, offset = struct.unpack("<I8xQQQ", tail[end + 20:end + 56])
    records, at, out = span(disk, offset, size), 0, {}
    for _ in range(count):
        assert records[at:at + 4] == b"PK\x01\x02"
        method, crc, packed, full, n, m, k, disk, offset = struct.unpack("<H4xIIIHHHH6xI", records[at + 10:at + 46])
        name, extra = records[at + 46:at + 46 + n].decode(), records[at + 46 + n:at + 46 + n + m]
        while extra:  # the zip64 field holds, in this order, the values that do not fit the record
            tag, length = struct.unpack("<HH", extra[:4])
            if tag == 1:
                wide = iter(struct.unpack(f"<{length // 8}Q", extra[4:4 + length // 8 * 8]))
                full = next(wide) if full == 0xFFFFFFFF else full
                packed = next(wide) if packed == 0xFFFFFFFF else packed
                offset = next(wide) if offset == 0xFFFFFFFF else offset
            extra = extra[4 + length:]
        assert disk != 0xFFFF
        out[name] = (disk, offset, packed, full, method, crc)
        at += 46 + n + m + k
    return out


def member(entry: tuple) -> np.ndarray:
    """The .npy array of a member, read by range requests from the parts it lies in and checked against its CRC."""
    disk, offset, packed, full, method, crc = entry
    n, m = struct.unpack("<HH", span(disk, offset, 30)[26:])
    disk, offset = divmod(disk * part(0).size + offset + 30 + n + m, part(0).size)
    data = span(disk, offset, packed)
    data = zlib.decompress(data, -15) if method == 8 else data
    assert len(data) == full and zlib.crc32(data) == crc
    return np.load(io.BytesIO(data))


def volume(raw: Path, directory: dict, patient: str, kind: str) -> np.ndarray:
    path = raw / f"{patient}_{kind}_256.npy"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        np.save(path, member(directory[f"validate/{path.name}"]))
    values = np.load(path)
    assert values.shape == (256, 256, 256) and values.dtype == np.float32 and np.isfinite(values).all(), path
    return values


def image(values: np.ndarray) -> sitk.Image:
    out = sitk.GetImageFromArray(values)
    out.SetSpacing([VOXEL] * 3)
    out.SetOrigin([-127.5 * VOXEL] * 3)  # the axis of rotation and the middle slice at 0
    return out


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > 0.5, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.GetArrayFromImage(sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])]))
    z, y, x = (np.indices(filled.shape, np.float32) - 127.5) * VOXEL
    out = sitk.GetImageFromArray((filled * (np.hypot(y, x) < FIELD) * (np.abs(z) <= SLAB)).astype(np.uint8))
    out.CopyInformation(ct)
    return out


def main() -> None:
    members = directory()
    patients = sorted({Path(name).name[:4] for name in members if name.endswith("_clean_fdk_256.npy")})
    if sys.argv[1] == "--pool":
        for patient in patients:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        print(len(patients), "patients:", patients[0], "to", patients[-1])
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    assert set(names) <= set(patients), sorted(set(names) - set(patients))
    for patient in names:
        cbct, ct = (image(volume(raw, members, patient, kind)) for kind in ("fdk_low_dose", "clean_fdk"))
        mask = body(ct)
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        for item, file in ((cbct, "cbct"), (ct, "ct"), (mask, "mask")):
            sitk.WriteImage(item, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        a, b = (sitk.GetArrayViewFromImage(i)[inside] for i in (cbct, ct))
        print(patient, f"mask {inside.sum() * VOXEL ** 3 / 1e6:.1f} L, |cbct - ct| {np.abs(a - b).mean():.3f}, cbct - ct {(a - b).mean():+.3f},",
              f"ct median {np.median(b):.3f}", flush=True)


if __name__ == "__main__":
    main()
