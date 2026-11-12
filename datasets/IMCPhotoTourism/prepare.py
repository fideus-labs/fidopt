"""IMCPhotoTourism: one folder a scene, two tourists' photographs of one landmark and the points that the provider's
reconstruction carries from one to the other, from the Image Matching Challenge 2021's PhotoTourism archives
(www.cs.ubc.ca/research/kmyi_data/imc2021-public/):

    imc-2021-test-gt-phototourism.tar.gz      the 9 test scenes with their ground truth, 542,614,538 bytes,
        md5 9a783bc3b8783df7c2b8c2f99a14cc0a, sha256 1e4275cc1e8efe708d08eceb84beb2f5b5b27b68c5f45b059dd3b9e1f931b969,
        ETag "2057a40a-5eaf5107fdb34" (replaced on 14 October 2022: the md5 on the data page, 2adf7ee7..., is the
        earlier file's)
    imc-2021-validation-phototourism.tar.gz   the 3 validation scenes, 223,714,540 bytes,
        md5 3602292142140a6d0d78e58bae1f9c82 (as the data page gives it), ETag "d559cec-5c1fec721c021"

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a scene; the pool is the 12 scenes of the two archives (ARCHIVES below). The challenge's training scenes come
only as archives of 3 to 13 GB each and are not used. RAW is a folder: an archive that holds a scene asked for is
downloaded into it if missing and checked against its MD5. Uses numpy, h5py and SimpleITK, and requests for the
download.

The pair: among the challenge's stereo pairs of the scene (set_100/new-vis-pairs/keys-th-0.1.npy, the pairs of its 100
images that share at least 10% of what they see), the first in the order of sha256("2026:IMCPhotoTourism:<scene>:<key>"),
a rule set before any pair was looked at. Its first image is the fixed one, its second the moving one, each as delivered:
8-bit RGB (or grey) decoded from its JPEG, spacing 1 (a photograph has no pixel size).

The truth: each image's calibration (calibration_<image>.h5: K, and R, T taking a world point X to R X + T in the camera,
COLMAP's convention, pixel centres at x + 0.5) and depth map (depth_maps/<image>.h5, the scene's units along the
camera's axis, 0 where the cleaned multi-view stereo gave none). The points are a 16 x 16 grid of pixel centres on the
fixed image, the pixel nearest the centre of each of 16 equal strips along each side, kept where the fixed image has a
depth, the point lands inside the moving image in front of its camera, and the moving image's depth at the nearest pixel
agrees with the point's within 5% (the point is seen, not hidden): each point and its projection, in pixels from 0 at the
first pixel's centre, one file per image.
"""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://www.cs.ubc.ca/research/kmyi_data/imc2021-public/"
ARCHIVES = {  # md5, scenes
    "imc-2021-test-gt-phototourism.tar.gz": ("9a783bc3b8783df7c2b8c2f99a14cc0a", [
        "british_museum", "florence_cathedral_side", "lincoln_memorial_statue", "london_bridge", "milan_cathedral",
        "mount_rushmore", "piazza_san_marco", "sagrada_familia", "st_pauls_cathedral"]),
    "imc-2021-validation-phototourism.tar.gz": ("3602292142140a6d0d78e58bae1f9c82", [
        "reichstag", "sacre_coeur", "st_peters_square"]),
}
GRID = 16


def members(path: Path, wanted) -> dict:
    """The archive's files whose path (less a leading ./) passes ``wanted``, read in one pass over the gzip stream."""
    found = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if member.isfile() and "/._" not in "/" + name and wanted(name):
                found[name] = archive.extractfile(member).read()
    return found


if sys.argv[1] == "--pool":
    for _, scenes in ARCHIVES.values():
        for scene in scenes:
            (Path(sys.argv[2]) / scene).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
wanted = sys.argv[3:] or info["cases"] + info["development"]
for file, (md5, scenes) in ARCHIVES.items():
    if not set(scenes) & set(wanted):
        continue
    archive = download_file(raw / file, URL + file, md5)
    keys = members(archive, lambda n: n.endswith("set_100/new-vis-pairs/keys-th-0.1.npy"))
    pairs = {}
    for name, data in keys.items():
        scene = name.split("/")[1]
        if scene not in wanted:
            continue
        key = min(np.load(io.BytesIO(data)), key=lambda k: hashlib.sha256(f"2026:IMCPhotoTourism:{scene}:{k}".encode()).hexdigest())
        pairs[scene] = key.split("-")
    files = {f"phototourism/{scene}/set_100/{kind}": None for scene, images in pairs.items() for image in images
             for kind in (f"images/{image}.jpg", f"calibration/calibration_{image}.h5", f"depth_maps/{image}.h5")}
    files = members(archive, lambda n: n in files)
    for scene, (a, b) in sorted(pairs.items()):
        base, folder = f"phototourism/{scene}/set_100/", out / scene
        folder.mkdir(parents=True, exist_ok=True)
        geometry = []
        for side, image in (("fixed", a), ("moving", b)):
            jpeg = folder / f"{side}.jpg"
            jpeg.write_bytes(files[f"{base}images/{image}.jpg"])
            picture = sitk.ReadImage(str(jpeg))
            jpeg.unlink()
            picture.SetSpacing((1.0, 1.0))
            sitk.WriteImage(picture, str(folder / f"{side}.nii.gz"), True)
            with h5py.File(io.BytesIO(files[f"{base}calibration/calibration_{image}.h5"])) as c, \
                    h5py.File(io.BytesIO(files[f"{base}depth_maps/{image}.h5"])) as d:
                geometry.append((c["K"][()], c["R"][()], c["T"][()].reshape(3, 1), d["depth"][()].astype(float)))
            assert geometry[-1][3].shape == picture.GetSize()[::-1], (scene, image)
        (Ka, Ra, Ta, za), (Kb, Rb, Tb, zb) = geometry
        height, width = za.shape
        xs = np.round((np.arange(GRID) + 0.5) * width / GRID - 0.5).astype(int)
        ys = np.round((np.arange(GRID) + 0.5) * height / GRID - 0.5).astype(int)
        points = np.array([(x, y) for y in ys for x in xs])
        z = za[points[:, 1], points[:, 0]]
        camera = np.stack([(points[:, 0] + 0.5 - Ka[0, 2]) * z / Ka[0, 0], (points[:, 1] + 0.5 - Ka[1, 2]) * z / Ka[1, 1], z])
        other = Rb @ (Ra.T @ (camera - Ta)) + Tb
        with np.errstate(divide="ignore", invalid="ignore"):
            moved = np.stack([Kb[0, 0] * other[0] / other[2] + Kb[0, 2] - 0.5, Kb[1, 1] * other[1] / other[2] + Kb[1, 2] - 0.5], 1)
        high, wide = zb.shape
        inside = (z > 0) & (other[2] > 0) & ((moved >= 0) & (moved <= [wide - 1, high - 1])).all(1)
        index = np.round(np.where(inside[:, None], moved, 0)).astype(int)
        seen = zb[index[:, 1], index[:, 0]]
        keep = inside & (seen > 0) & (np.abs(seen - other[2]) < 0.05 * other[2])
        np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
        np.savetxt(folder / "moving_points.txt", moved[keep], fmt="%.17g")
        print(scene, a, b, keep.sum(), "points", flush=True)
