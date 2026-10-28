"""CSI 2014 vertebrae (zenodo.org/records/7049844, version 1.0.0, ODC-By 1.0): one folder a scan, the spine CT and its
thoracic and lumbar vertebra masks, as the record normalised them.

    python prepare.py --pool OUT              one empty folder a scan, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

The record holds <nn>_image.mha and <nn>_mask.mha for the challenge's 20 scans, nn = 01 to 20: 1 to 10 its training
set, 11 to 20 its test set. A case is scan nn, named case<nn>. Its two files are downloaded into RAW when they are not
there and checked against the record's MD5 either way.

- image.mha: the record's CT as delivered, Hounsfield units clipped to -1000..3095, origin at 0, axes reordered by
  the uploader to RAI (the identity direction).
- labels.mha: the record's mask as delivered, 8 = T1 to 24 = L5 (only the thoracic and lumbar vertebrae kept).

Needs requests.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

FILE = "https://zenodo.org/api/records/7049844/files/{}/content"
MD5 = {  # the record's checksums
    1: ("0c5ea08a4074d2a65037ca0e537696d9", "092f3eff3e6ec3e1730552325d2a38d9"),
    2: ("76ab01c0c47b03a9ad41189e83220aee", "2ef2720357022437b6704e67f42485fc"),
    3: ("877dd0297765a52b33d466ac61392e37", "1161cb3c51685894e503f5a570180adf"),
    4: ("f989f19fde61184d71a162904a845139", "5786627516104c642427892a2ad9daac"),
    5: ("29d1219655707bf8d6efdc566803b76e", "6989e1ff34a1386fd8905eda75be4562"),
    6: ("a4f1a7c71da65b86cd7b3061980e8d32", "29cc397458ccfc6255948c46c04ae984"),
    7: ("bb12aa1791fbcec59a38bb38aa0a2169", "5d23072296c62ca37fd058181eb16cc2"),
    8: ("d1fe1b5a67762c96163359935e50c910", "ba1014c5c2c8f0363007fcd1404a603a"),
    9: ("506c5d9968d232ee1c274bc333349149", "da097c0bdaf510bb17ecdb5c246a16f8"),
    10: ("782ff9f72d99e0e0383e6e3cf5d6f60a", "a9082de5287e947765350afa75c099b2"),
    11: ("6ac502664e872ea2c7d1697d7dbf3253", "4f32d084a587824be07b9250ff644cad"),
    12: ("8d083e7d7af57e68150418cd39f47c6e", "a148b053776e7804748511bb25a3c109"),
    13: ("90f3b5764117f8ff3fe08f79b2474768", "756386a86f63ca1d94550b429459ba12"),
    14: ("35654f343de69cde5b6435ce40992037", "af372ea3c6dc52402f830a1b359cffc3"),
    15: ("32368c700ec7929e9575cfbb4e61a8b4", "35c2a9a2ff0e2f5e8361f498371df111"),
    16: ("bc9ecf420679803e5e2a16412cbd1256", "c00ccc7e1fae21b0fc3d0b2489c4e1fc"),
    17: ("16af1cf8c2c993124fe1b2567acffc3a", "5ece2d5aaa41c402d2580229420a8425"),
    18: ("7a448aa59b58e4ced1db51d36d7ce46c", "bfaf29c87d3d1ab9833d369d1e2d6f80"),
    19: ("0728e166eb53322ffda51f0b4fd7c3c3", "f9440771cbb4f7526c258d0b0c0fdd21"),
    20: ("fca195f2321265f2836cd897e3dd146a", "b86e6dc8f9156e91626750e841fd4f58"),
}

if sys.argv[1] == "--pool":
    for scan in MD5:
        (Path(sys.argv[2]) / f"case{scan:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    scan, folder = int(case[4:]), out / case
    folder.mkdir(parents=True, exist_ok=True)
    for kind, target, md5 in zip(("image", "mask"), ("image.mha", "labels.mha"), MD5[scan]):
        name = f"{scan:02d}_{kind}.mha"
        shutil.copyfile(download_file(raw / name, FILE.format(name), md5), folder / target)
    print(case, flush=True)
