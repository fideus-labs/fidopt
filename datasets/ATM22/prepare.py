"""ATM22: one folder a CT, from the first training archive of the ATM'22 challenge (TrainBatch1.rar, 32,280,842,728
bytes, md5 6bf7d81c4622413dcb19098dd5f2dd50, on zenodo.org/records/7949582).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A CASE is the challenge's name without its _0000, ATM_001 to ATM_172. The pool is the archive's 150 cases less ATM_164,
whose label the provider says is misaligned, and ATM_172, from LIDC-IDRI.

From the archive at its URL only the files of the cases asked are read (HTTP range requests, 150 to 310 MB a case, not
the 32 GB), and nothing is written to RAW: the archive is RAR 5, its index (the quick-open record) at its end says where
each file lies.
The CTs are stored in it uncompressed and are copied out byte for byte; the airway masks are compressed, each on its
own, so each is cut out with its header into a RAR of one file that libarchive unpacks (the system's library, through
ctypes: the standard library reads no RAR). Both are checked against the CRC-32 the archive gives.

imagesTr/<case>_0000.nii.gz becomes image.nii.gz (Hounsfield units) and labelsTr/<case>_0000.nii.gz, the airway tree
(0 and 1), labels.nii.gz. Nothing is changed. Standard library only, requests and libarchive for the masks out of the
archive.
"""
import ctypes
import ctypes.util
import json
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

URL = "https://zenodo.org/api/records/7949582/files/TrainBatch1.rar/content"
SIZE = 32280842728
LEFT_OUT = {"ATM_164", "ATM_172"}  # a misaligned label; a CT of LIDC-IDRI


def vint(b: bytes, i: int) -> tuple[int, int]:
    """RAR 5's variable-length integer at b[i:] (seven bits a byte, low ones first), and where it ends."""
    value = shift = 0
    while True:
        value |= (b[i] & 127) << shift
        shift, i = shift + 7, i + 1
        if not b[i - 1] & 128:
            return value, i


def header(b: bytes) -> dict:
    """A RAR 5 header, checked against its CRC: its type, the size of the data that follow it and, for a file, its
    name, CRC-32 and whether it is stored uncompressed."""
    size, start = vint(b, 4)
    if zlib.crc32(b[4:start + size]) != struct.unpack_from("<I", b)[0]:
        raise OSError("a RAR header does not match its CRC")
    h = {"size": start + size, "data": 0, "bytes": b[:start + size]}
    h["type"], i = vint(b, start)
    flags, i = vint(b, i)
    if flags & 1:  # an extra area
        _, i = vint(b, i)
    if flags & 2:
        h["data"], i = vint(b, i)
    if h["type"] in (2, 3):  # a file, a service record
        file_flags, i = vint(b, i)
        _, i = vint(b, i)  # unpacked size
        _, i = vint(b, i)  # attributes
        i += 4 * (file_flags >> 1 & 1)  # modification time
        if file_flags & 4:
            h["crc"], = struct.unpack_from("<I", b, i)
            i += 4
        compression, i = vint(b, i)
        h["stored"] = not compression >> 7 & 7
        _, i = vint(b, i)  # host system
        n, i = vint(b, i)
        h["name"] = b[i:i + n].decode()
    h["rest"] = b[i:start + size]
    return h


def index(archive) -> dict:
    """name: header of every file of a RAR 5 archive, with the offset of its data ("at"), from the quick-open record
    the main header's locator points to."""
    archive.seek(0)
    start = archive.read(512)
    if start[:8] != b"Rar!\x1a\x07\x01\x00":
        raise OSError("not a RAR 5 archive")
    locator = header(start[8:])["rest"]  # archive flags, then the locator: size, type 1, flags, quick-open offset
    i = vint(locator, 0)[1]
    for _ in range(3):
        _, i = vint(locator, i)
    position = 8 + vint(locator, i)[0]
    archive.seek(position)
    record = header(archive.read(512))
    archive.seek(position + record["size"])
    cache, i, files = archive.read(record["data"]), 0, {}
    while i < len(cache):  # entries: CRC, size, flags, offset back from the record, size of the header copied, the header
        size, j = vint(cache, i + 4)
        i, (_, j) = j + size, vint(cache, j)
        back, j = vint(cache, j)
        _, j = vint(cache, j)
        h = header(cache[j:i])
        if h["type"] == 2:
            files[h["name"]] = h | {"at": position - back + h["size"]}
    return files


def unrar(archive: bytes) -> bytes:
    """The one file of a small RAR archive held in memory, unpacked by libarchive."""
    lib = ctypes.CDLL(ctypes.util.find_library("archive") or "libarchive.so.13")
    lib.archive_read_new.restype = lib.archive_error_string.restype = ctypes.c_void_p
    lib.archive_entry_size.restype = lib.archive_read_data.restype = ctypes.c_int64
    for f in (lib.archive_read_support_format_rar5, lib.archive_read_open_memory, lib.archive_read_next_header,
              lib.archive_entry_size, lib.archive_read_data, lib.archive_read_free, lib.archive_error_string):
        f.argtypes = [ctypes.c_void_p] + {"archive_read_open_memory": [ctypes.c_char_p, ctypes.c_size_t],
                                          "archive_read_next_header": [ctypes.POINTER(ctypes.c_void_p)],
                                          "archive_read_data": [ctypes.c_char_p, ctypes.c_size_t]}.get(f.__name__, [])
    reader, entry = lib.archive_read_new(), ctypes.c_void_p()
    lib.archive_read_support_format_rar5(reader)
    if lib.archive_read_open_memory(reader, archive, len(archive)) or lib.archive_read_next_header(reader, ctypes.byref(entry)):
        raise OSError(ctypes.string_at(lib.archive_error_string(reader)).decode())
    out = ctypes.create_string_buffer(lib.archive_entry_size(entry))
    if lib.archive_read_data(reader, out, len(out)) != len(out):
        raise OSError(ctypes.string_at(lib.archive_error_string(reader)).decode())
    lib.archive_read_free(reader)
    return out.raw


def block(body: bytes) -> bytes:
    """A RAR 5 header of that body (type, flags, fields), with its size and CRC."""
    body = bytes([len(body)]) + body
    return struct.pack("<I", zlib.crc32(body)) + body


def extract(archive, entry: dict, target: Path) -> None:
    """One file of the archive written to target and checked against its CRC-32."""
    archive.seek(entry["at"])
    crc = 0
    with open(target, "wb") as out:
        if entry["stored"]:
            for left in range(entry["data"], 0, -(1 << 24)):
                chunk = archive.read(min(left, 1 << 24))
                crc = zlib.crc32(chunk, crc)
                out.write(chunk)
        else:  # a RAR of this one file: signature, main header, the file's header and data, end of archive
            data = unrar(b"Rar!\x1a\x07\x01\x00" + block(b"\x01\x00\x00") + entry["bytes"] + archive.read(entry["data"])
                         + block(b"\x05\x00\x00"))
            crc = zlib.crc32(data)
            out.write(data)
    if crc != entry["crc"]:
        raise OSError(f"{entry['name']}: CRC-32 {crc:08x}, the archive says {entry['crc']:08x}")


if __name__ == "__main__":
    archive = Remote(URL)
    if archive.size != SIZE:
        raise SystemExit("TrainBatch1.rar is not the archive pinned")
    files = index(archive)
    if sys.argv[1] == "--pool":
        for name in files:
            case = Path(name).name.removesuffix("_0000.nii.gz")
            if name.startswith("TrainBatch1/imagesTr/") and case not in LEFT_OUT:
                (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        sys.exit()
    out = Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        (out / case).mkdir(parents=True, exist_ok=True)
        for part, target in (("imagesTr", "image.nii.gz"), ("labelsTr", "labels.nii.gz")):
            extract(archive, files[f"TrainBatch1/{part}/{case}_0000.nii.gz"], out / case / target)
        print(case, flush=True)
