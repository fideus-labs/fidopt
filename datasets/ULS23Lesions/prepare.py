"""ULS23Lesions: one folder a lesion, the CT volume of interest centred on it and its 3D mask, from the novel data of the
ULS23 challenge's public training set: the images from Part 1 on Zenodo (record 10035161, version 1.0.1, a zip split
in four, ULS23_Part1.z01 to .z03 and .zip, 15,878,129,407 bytes), the masks from the challenge's repository
(github.com/DIAGNijmegen/ULS23 at commit 06a2bffc433418f72d04f7ecbb23b28694c81e6b).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Part 1 stores, uncompressed, one inner zip of images a part: ULS23_DeepLesion3D (750 volumes of DeepLesion lesions,
segmented by trained students in triplicate, the majority kept) and ULS23_Radboudumc_Bone (744 bone lesions,
segmented by an experienced radiologist). Each inner zip is read in place by HTTP ranges across the four pieces (its local
header at the byte of the pieces put end to end that INNER gives), so only the
volumes asked for are fetched, nothing to RAW; zipfile checks each against its CRC-32, pinned with its size in
source.json for the descriptor's cases, and each of their masks' zip is checked against the SHA-256 there (another
case's mask is read at the pinned commit). ULS23_Radboudumc_Pancreas is not read: its patients may be
PANORAMA's.

A case is a volume of interest, named as the release names it: <patient>_<study>_<series>_<slice>_lesion_<k> for
DeepLesion, bone_<id>_lesion_<k> for the bone lesions. The pool is one volume a patient, the first by name among
those that have a mask (the release's DeepLesion numbers patients first; the bone id is the only one it gives), of
both parts, listed from the inner zips' member lists and the repository's tree.

- image.nii.gz: the volume of interest as delivered, 256 x 256 x 128 voxels on the scan's own spacing, centred on a
  voxel of the lesion drawn at random by the provider, padded where the scan ended with its minimum less one. A
  volume whose minimum is -1 or more (air at 0, padding at -1) holds Hounsfield units plus 1024 (fat near 925: the
  bone lesions on 1.5 mm slices); 1024 is taken off it, so that every volume is in Hounsfield units.
- labels.nii.gz: the lesion's mask as delivered, 1 the lesion, on the image's grid.

Needs requests and SimpleITK.
"""
import hashlib
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
RECORD = "https://zenodo.org/api/records/10035161/files/{}/content"
PIECES = ["ULS23_Part1.z01", "ULS23_Part1.z02", "ULS23_Part1.z03", "ULS23_Part1.zip"]
SIZES = [4294967296, 4294967296, 4294967296, 2993227519]
INNER = {"ULS23_DeepLesion3D": (1517248952, 3900061057), "ULS23_Radboudumc_Bone": (5891746773, 9986381111)}  # local header, size
LABELS = "https://raw.githubusercontent.com/DIAGNijmegen/ULS23/06a2bffc433418f72d04f7ecbb23b28694c81e6b/"
TREE = "https://api.github.com/repos/DIAGNijmegen/ULS23/git/trees/06a2bffc433418f72d04f7ecbb23b28694c81e6b?recursive=1"


class Pieces(io.RawIOBase):
    """The bytes [start, start + size) of the four pieces put end to end, each read by HTTP ranges."""

    def __init__(self, start: int, size: int):
        self.remotes, self.start, self.size, self.position = [Remote(RECORD.format(p)) for p in PIECES], start, size, 0
        if [r.size for r in self.remotes] != SIZES:
            raise OSError("The pieces of Part 1 differ from the pinned release")
        self.ends = [sum(SIZES[:i + 1]) for i in range(len(SIZES))]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        at = self.start + self.position
        i = next(i for i, end in enumerate(self.ends) if at < end)
        n = min(len(buffer), self.size - self.position, self.ends[i] - at)
        if n <= 0:
            return 0
        self.remotes[i].seek(at - (self.ends[i] - SIZES[i]))
        n = self.remotes[i].readinto(memoryview(buffer)[:n])
        self.position += n
        return n


def inner(part: str) -> zipfile.ZipFile:
    """The part's zip of images, stored in Part 1 at the local header pinned in INNER."""
    at, size = INNER[part]
    header = Pieces(at, 30 + 64).read(94)
    signature, length, extra = struct.unpack("<I22xHH", header[:30])
    if signature != 0x04034B50 or header[30:30 + length].decode() != f"ULS23/novel_data/{part}/images.zip":
        raise OSError(f"{part}: not where the pinned release has it")
    return zipfile.ZipFile(io.BufferedReader(Pieces(at + 30 + length + extra, size), 1 << 16))


def part(case: str) -> str:
    return "ULS23_Radboudumc_Bone" if case.startswith("bone_") else "ULS23_DeepLesion3D"


def subject(case: str) -> str:
    return case.split("_")[1] if case.startswith("bone_") else case.split("_")[0]


if sys.argv[1] == "--pool":
    import requests
    tree = requests.get(TREE, timeout=300).json()["tree"]
    for name in INNER:
        images = {Path(i.filename).name[:-len(".nii.gz")] for i in inner(name).infolist() if i.filename.endswith(".nii.gz")}
        masks = {Path(t["path"]).name[:-len(".nii.gz.zip")] for t in tree if t["path"].startswith(f"annotations/ULS23/novel_data/{name}/labels/")}
        first = {}
        for case in sorted(images & masks):
            first.setdefault(subject(case), case)
        for case in first.values():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        print(name, len(images), "volumes,", len(images & masks), "with a mask,", len(first), "patients", flush=True)
    sys.exit()

import requests
import SimpleITK as sitk

info, pins = json.loads((HERE / "dataset.json").read_text()), json.loads((HERE / "source.json").read_text())
out, archives = Path(sys.argv[2]), {}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    name = part(case)
    archive = archives.setdefault(name, inner(name))
    member = archive.getinfo(f"images/{case}.nii.gz")
    if case in pins and [member.file_size, member.CRC] != pins[case]["image"]:
        raise OSError(f"{case}: the volume differs from source.json")
    reply = requests.get(f"{LABELS}annotations/ULS23/novel_data/{name}/labels/{case}.nii.gz.zip", timeout=300)
    reply.raise_for_status()
    if case in pins and hashlib.sha256(reply.content).hexdigest() != pins[case]["labels"]:
        raise OSError(f"{case}: the mask differs from source.json")
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(archive.read(member))  # zipfile checks the CRC-32
    image = sitk.ReadImage(str(folder / "image.nii.gz"))
    if sitk.GetArrayViewFromImage(image).min() >= -1:  # Hounsfield units plus 1024, padded with its minimum less one
        sitk.WriteImage(sitk.Cast(image - 1024, image.GetPixelID()), str(folder / "image.nii.gz"), True)
    with zipfile.ZipFile(io.BytesIO(reply.content)) as labels:
        (folder / "labels.nii.gz").write_bytes(labels.read(f"{case}.nii.gz"))
    print(case, flush=True)
