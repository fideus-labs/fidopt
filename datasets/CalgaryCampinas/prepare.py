"""Calgary-Campinas-359 (CC-359), T1 brain MR between two healthy adults scanned on the same scanner model: one folder
a pair, the volumes read by HTTP ranges out of the deposit's Original.zip on the CONP server (no account), checked
against the ETag and size pinned.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    FASTSURFER/venv/bin/python ../ADHDChildrenMR/labels.py FASTSURFER OUT CASE ...    the labels, then

Pairs: the subjects without a manual brain mask (those 12 are CalgaryCampinas_Seg's), within each of the six scanners
(vendor and field strength, from the file names), in the order of sha256("2026:CalgaryCampinas:subjects:<subject>"),
taken two by two, the first fixed; a scanner's odd subject is left out. A pair is <fixed>__<moving> (CC0001__CC0002).
In each folder: fixed.nii.gz and moving.nii.gz, the deposit's volumes byte for byte; labels.py (FastSurfer v2.5.4,
../LUMIR/labels_setup.sh) adds fixed_labels.nii.gz and moving_labels.nii.gz.

The starting alignment (elastix rigid, computed by fidopt build from the intensities) is a transform of CC BY-ND
images: it is kept on the reference machine, not in the repository. With CALGARY_ALIGNMENT naming that folder,
each pair's <pair>.tfm is checked against its sha256 in ALIGNMENT and copied into alignment/ here (ignored by git),
where the build reads it. Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

BASE = "https://sftp.conp.ca/users/calgary-campinas/CC359/Reconstructed/"
ORIGINAL = ("Original.zip", '"f79187dc-5b45ba678d40a"', 4153509852)
MANUAL = ("Manual.zip", '"195bb4-5b45ae7b2570a"', 1661876)
ALIGNMENT = {  # <pair>.tfm: sha256, the starts the build computed, kept on the reference machine
    "CC0009__CC0033.tfm": "7ecbf7fddd004929b3904f0175534e0b5476e7ebde7a9ad813f08ef3e0894814",
    "CC0022__CC0048.tfm": "7fb87f05822c7bc9134f507cc35a309c409de78fb1f872c5886af5928525a3fd",
    "CC0030__CC0044.tfm": "5da12e24664a3f672f76d466e61c7e3f9764734a45d6f1a10006a03fca433298",
    "CC0045__CC0059.tfm": "69ecf6f6bbe4668413753697950227a8262d69cb284d85fef6e18cf47731e256",
    "CC0058__CC0016.tfm": "2c623f5300a58c76720bb12047473492089d05ea6511c59d50eaaaf1391a2a1e",
    "CC0064__CC0062.tfm": "cc13cb0e24400f185a467e2fbcb1abb0fe6b9434602364f21507888ff21d9083",
    "CC0068__CC0089.tfm": "1b570e64c557f100395f4490179bfac6ff360b2fe731a17c0d196e6652d56b21",
    "CC0072__CC0071.tfm": "ce29b4badeef7ba5eeab25a64493718e661b642238bb14e37939d8e5b43f5589",
    "CC0074__CC0094.tfm": "fafc75b2fc5cfa86f46a42585a496e53756df74f0384f46d96c7d32eb6a9add3",
    "CC0076__CC0104.tfm": "1bf03bcc6470a395bb72a5d9a2b8f52a22379a683e65d940be7ffe5b72a5f3e2",
    "CC0092__CC0117.tfm": "9543c3c33accd5de6c5b8d88081a0ea29d2567a4ea24557c1bc673251cb6cbb5",
    "CC0123__CC0169.tfm": "aa4d09f4d659d1425811e49cde1445a97bc8f5f890e115fa74289278fd50ff85",
    "CC0130__CC0159.tfm": "774f655f3759e8369014964dba9dbb48ad519bb1b4431a9e96a7f5a980b62093",
    "CC0146__CC0127.tfm": "a9211c30038ceca44d350c696f25cc5fae595915ad19ad2c4380089974a8195a",
    "CC0147__CC0177.tfm": "efa95fa70c1bca31d54495cce5f3ea67a567b4c9ef509f22c8ecddb8386f6e4d",
    "CC0160__CC0153.tfm": "818e918eee6fec822a8b0af9a288c95e9fc7f6288bb8d3bfc57c1ef8a0c72db3",
    "CC0163__CC0154.tfm": "2dd36109d37829b4ac00f72aea32c1b5cccde9ce251d1673c5be375f5a0ba27b",
    "CC0194__CC0185.tfm": "9788342fdf14b5b5072ee013103de4bb0b075641d090307815888447783ebcaa",
    "CC0198__CC0222.tfm": "ce86d7c3361d9da957030e4bb6f3d4595a7570c8d88b0771ed144798e44b1b03",
    "CC0214__CC0200.tfm": "9dc238d7cbe3fea8b1aee3d322aeb2bf604ef21a068f6356da1110aa266afa16",
    "CC0224__CC0226.tfm": "86b0838ae94b10e186da30119d3eb56768474cd2f9f14d451d5ba1a963b80ccd",
    "CC0231__CC0192.tfm": "280e06e6253ef4c1029a1517c856fc0a2a3afe66783a2e5137c7666dddea9b9d",
    "CC0245__CC0285.tfm": "0c97c76235f09385b54588ab75797b3f2d1a056a90bf9f53d6c84bbcbee0887d",
    "CC0256__CC0270.tfm": "456fd01f638bea35068d42448920fd73997e0089dc07b436be8792a7a51cade4",
    "CC0277__CC0259.tfm": "9b4392fba861af21e82c77cf74a17776944e9ae75f58cb67516ca4d528b9c8ef",
    "CC0283__CC0268.tfm": "d5bd006aadaa4ba238a1b008a68474b7b70134ba89fad3f7e5d4b79816584e80",
    "CC0295__CC0243.tfm": "78971ae420b537656c0cf597076163e023e01b0c0b15aa82446f960ecd2e205e",
    "CC0303__CC0301.tfm": "56171a52f1711985152f89be494273a92504fb3c7bf7b2133e4df708b58aa30a",
    "CC0310__CC0353.tfm": "77824505e5abeb4f9fb921b1907a3405b99be6f99ada047a6672e3bfb62e18b1",
    "CC0315__CC0331.tfm": "07295f1cd9c7b7b9bcb3f94b99371c1c3767fb8132bc9d5a0b18d89f662fe8b2",
    "CC0319__CC0304.tfm": "63cd069e3328b7bd42d8325287c6def172ca607f64c98891a2121ff243236fa3",
    "CC0338__CC0329.tfm": "939b693a76f7026f85409c5472736b19a35d984e2fdfe71c4e02923041cd59c8",
}
HERE = Path(__file__).resolve().parent


def archive(name: str, etag: str, size: int):
    with _session().head(BASE + name, timeout=300) as reply:
        reply.raise_for_status()
        if reply.headers["ETag"] != etag or int(reply.headers["Content-Length"]) != size:
            raise SystemExit(f"{name}: not the archive pinned")
    return open_zip(BASE + name)


def stems(original) -> dict:
    """subject (CC0001) -> file stem (CC0001_philips_15_55_M)."""
    return {Path(n).name.split("_")[0]: Path(n).name.removesuffix(".nii.gz") for n in original.namelist()
            if n.startswith("Original/CC") and n.endswith(".nii.gz")}


def pairs(original) -> list[str]:
    manual = {Path(n).name.split("_")[0] for n in archive(*MANUAL).namelist() if n.startswith("Manual/CC")}
    scanners = {}
    for subject, stem in stems(original).items():
        if subject not in manual:
            scanners.setdefault("_".join(stem.split("_")[1:3]), []).append(subject)
    out = []
    for subjects in scanners.values():
        order = sorted(subjects, key=lambda s: hashlib.sha256(f"2026:CalgaryCampinas:subjects:{s}".encode()).hexdigest())
        out += [f"{a}__{b}" for a, b in zip(order[0::2], order[1::2])]
    return sorted(out)


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    original = archive(*ORIGINAL)
    stem = stems(original)
    raw.mkdir(parents=True, exist_ok=True)
    reference = os.environ.get("CALGARY_ALIGNMENT")
    for name in names:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side, subject in zip(("fixed", "moving"), name.split("__")):
            path = raw / f"{stem[subject]}.nii.gz"
            if not path.exists():
                path.with_suffix(".part").write_bytes(original.read(f"Original/{stem[subject]}.nii.gz"))
                path.with_suffix(".part").rename(path)
            shutil.copyfile(path, folder / f"{side}.nii.gz")
        if reference:
            data = (Path(reference) / f"{name}.tfm").read_bytes()
            if hashlib.sha256(data).hexdigest() != ALIGNMENT[f"{name}.tfm"]:
                raise SystemExit(f"{name}: not the alignment pinned")
            (HERE / "alignment").mkdir(exist_ok=True)
            (HERE / "alignment" / f"{name}.tfm").write_bytes(data)
        print(name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in pairs(archive(*ORIGINAL)):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
