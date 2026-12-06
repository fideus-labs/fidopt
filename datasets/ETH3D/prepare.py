"""ETH3D: one folder a scene, two of its DSLR photographs and the points that the provider's laser-scan depth and
camera poses carry from one to the other, from the high-res multi-view training data of www.eth3d.net/datasets:
<scene>_dslr_jpg.7z (the photographs as the camera saved them, and their calibration) and <scene>_dslr_depth.7z (a
depth map an image, rendered by the provider from its laser scans), each checked against the size and ETag pinned in
ARCHIVES.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a scene; the pool is the 13 scenes of ARCHIVES. RAW is a folder: each archive is downloaded into it if
missing. Uses numpy, SimpleITK, requests and py7zr (the archives are 7z).

The pair: the scene's middle image by name (number of images // 2, counting from 0) is the fixed image, and the moving
image is the one that shares the most of its keypoints with it, by the triangulated keypoint observations of the
provider's images.txt (COLMAP's, from the images alone): a rule set on one scene before the draw. Each is as
delivered: 8-bit RGB decoded from its JPEG, 6048 x 4032, spacing 1 (a photograph has no pixel size).

The truth follows the provider's documentation (www.eth3d.net/documentation). cameras.txt gives the camera's
THIN_PRISM_FISHEYE model (fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1), images.txt each image's pose (a
quaternion and a translation taking a world point to the camera), pixel (0, 0) at the corner of the first pixel. A
depth map is the depth along the camera's axis a pixel of the distorted image, float32, row by row, infinite where the
laser scan gives none (about nine pixels in ten): occlusions and the provider's image masks are accounted for in it.
The points: in each of 16 x 16 equal cells of the fixed image, the pixel with a depth nearest the cell's centre. Each
is undistorted (Newton's method on the camera model), carried with its depth and the two poses into the moving
camera, and projected through its model; it is kept when it lands inside the moving image in front of its camera and
the moving image's depth, within 3 pixels of where it lands, agrees with its own within 5% (the point is seen, not
hidden). Each point and its image, in pixels from 0 at the first pixel's centre, one file per image.

relief and relief_2 photograph two reliefs in one hall of ETH Zurich's main building: one is kept, the first in the
order of sha256("2026:ETH3D:<name>"), relief, leaving 12 scenes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

URL = "https://www.eth3d.net/data/"
ARCHIVES = {  # size, ETag
    "courtyard_dslr_jpg.7z": (425492376, '"59347bbf-195c7f98"'), "courtyard_dslr_depth.7z": (428289105, '"5ad0ce7d-19872c51"'),
    "delivery_area_dslr_jpg.7z": (372958192, '"59347f4c-163ae3f0"'), "delivery_area_dslr_depth.7z": (388144128, '"5ad0d0d4-17229c00"'),
    "electro_dslr_jpg.7z": (422635933, '"59348367-1930e99d"'), "electro_dslr_depth.7z": (655596830, '"5ad0d6d3-27139d1e"'),
    "facade_dslr_jpg.7z": (1161258255, '"59348a2f-4537650f"'), "facade_dslr_depth.7z": (804421080, '"5ad0daa9-2ff27dd8"'),
    "kicker_dslr_jpg.7z": (408604363, '"59348e46-185acecb"'), "kicker_dslr_depth.7z": (415014798, '"5ad0dc59-18bc9f8e"'),
    "meadow_dslr_jpg.7z": (240843557, '"593491ca-e5afb25"'), "meadow_dslr_depth.7z": (146736485, '"5ad0dcff-8bf0565"'),
    "office_dslr_jpg.7z": (231734054, '"5934949c-dcffb26"'), "office_dslr_depth.7z": (441352937, '"5ad0df75-1a4e82e9"'),
    "pipes_dslr_jpg.7z": (109668393, '"5934972c-6896829"'), "pipes_dslr_depth.7z": (127725253, '"5ad0e052-79ceec5"'),
    "playground_dslr_jpg.7z": (516165725, '"59349c31-1ec4105d"'), "playground_dslr_depth.7z": (283987129, '"5ad0e1e3-10ed4cb9"'),
    "relief_dslr_jpg.7z": (287532557, '"59349eff-1123660d"'), "relief_dslr_depth.7z": (686900728, '"5ad0e4f9-28f145f8"'),
    "relief_2_dslr_jpg.7z": (286463962, '"5934a26a-111317da"'), "relief_2_dslr_depth.7z": (646673138, '"5ad10be6-268b72f2"'),
    "terrace_dslr_jpg.7z": (233760734, '"5934a757-deee7de"'), "terrace_dslr_depth.7z": (376720366, '"5ad10d4f-16744bee"'),
    "terrains_dslr_jpg.7z": (357963793, '"5934aaa9-15561811"'), "terrains_dslr_depth.7z": (529179696, '"5ad10f9b-1f8aa430"'),
}
GRID, WINDOW = 16, 3


def fetch(raw: Path, name: str) -> Path:
    size, etag = ARCHIVES[name]
    path = raw / name
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        part = path.with_name(name + ".part")
        with requests.get(URL + name, stream=True, timeout=600) as reply, part.open("wb") as out:
            reply.raise_for_status()
            if reply.headers.get("ETag") != etag:
                raise OSError(f"{name}: the server's file changed")
            for chunk in reply.iter_content(1 << 22):
                out.write(chunk)
        part.rename(path)
    if path.stat().st_size != size:
        raise OSError(f"{path}: not the pinned size")
    return path


def read(archive: Path, names: list[str] | None = None) -> dict:
    """The archive's files named, or all of them, in one pass over its solid stream."""
    with py7zr.SevenZipFile(archive) as z:
        return {name: data.read() for name, data in (z.read(names) if names else z.readall()).items()}


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(p: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """THIN_PRISM_FISHEYE: normalised camera coordinates to pixel coordinates, (0, 0) the first pixel's corner."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = p
    r = np.hypot(x, y)
    theta = np.arctan(r)
    s = np.where(r > 1e-12, theta / np.maximum(r, 1e-12), 1.0)
    u, v, t2 = x * s, y * s, theta * theta
    radial = 1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4
    un = u * radial + 2 * p1 * u * v + p2 * (t2 + 2 * u * u) + sx1 * t2
    vn = v * radial + 2 * p2 * u * v + p1 * (t2 + 2 * v * v) + sy1 * t2
    return fx * un + cx, fy * vn + cy


def unproject(p: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of project, by Newton's method from the pinhole guess (a numerical Jacobian)."""
    x, y = (u - p[2]) / p[0], (v - p[3]) / p[1]
    for _ in range(50):
        fu, fv = project(p, x, y)
        (a, c), (b, d) = project(p, x + 1e-7, y), project(p, x, y + 1e-7)
        j11, j21, j12, j22 = (a - fu) / 1e-7, (c - fv) / 1e-7, (b - fu) / 1e-7, (d - fv) / 1e-7
        det, ru, rv = j11 * j22 - j12 * j21, u - fu, v - fv
        x, y = x + (j22 * ru - j12 * rv) / det, y + (j11 * rv - j21 * ru) / det
    return x, y


def scene(raw: Path, out: Path, name: str) -> None:
    calibration = f"{name}/dslr_calibration_jpg/"
    files = read(fetch(raw, f"{name}_dslr_jpg.7z"))
    cameras = {f[0]: (int(f[2]), int(f[3]), np.array(f[4:], float)) for f in
               (line.split() for line in files[calibration + "cameras.txt"].decode().splitlines() if line and not line[0] == "#")}
    lines = [line for line in files[calibration + "images.txt"].decode().splitlines() if line and not line.startswith("#")]
    images, seen = {}, {}
    for head, observations in zip(lines[::2], lines[1::2]):
        f = head.split()
        images[f[9]] = (np.array(f[1:5], float), np.array(f[5:8], float), cameras[f[8]])
        ids = np.array(observations.split(), float).reshape(-1, 3)[:, 2]
        seen[f[9]] = set(ids[ids >= 0].astype(int))
    names = sorted(images)
    fixed = names[len(names) // 2]
    moving = max((n for n in names if n != fixed), key=lambda n: (len(seen[fixed] & seen[n]), n))
    depths = read(fetch(raw, f"{name}_dslr_depth.7z"), [f"{name}/ground_truth_depth/{fixed}", f"{name}/ground_truth_depth/{moving}"])
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    depth = []
    for side, image in (("fixed", fixed), ("moving", moving)):
        jpeg = folder / f"{side}.jpg"
        jpeg.write_bytes(files[f"{name}/images/{image}"])
        picture = sitk.ReadImage(str(jpeg))
        jpeg.unlink()
        width, height, _ = images[image][2]
        assert picture.GetSize() == (width, height), (name, image)
        picture.SetSpacing((1.0, 1.0))
        sitk.WriteImage(picture, str(folder / f"{side}.nii.gz"), True)
        depth.append(np.frombuffer(depths[f"{name}/ground_truth_depth/{image}"], np.float32).reshape(height, width))
    (qa, ta, (width, height, pa)), (qb, tb, (wide, high, pb)) = images[fixed], images[moving]
    points = []
    for i in range(GRID):
        for j in range(GRID):
            y0, y1, x0, x1 = i * height // GRID, (i + 1) * height // GRID, j * width // GRID, (j + 1) * width // GRID
            ys, xs = np.nonzero(np.isfinite(depth[0][y0:y1, x0:x1]))
            if len(xs):
                k = np.argmin((ys + y0 - (y0 + y1 - 1) / 2) ** 2 + (xs + x0 - (x0 + x1 - 1) / 2) ** 2)
                points.append((xs[k] + x0, ys[k] + y0))
    points = np.array(points)
    z = depth[0][points[:, 1], points[:, 0]].astype(float)
    x, y = unproject(pa, points[:, 0] + 0.5, points[:, 1] + 0.5)
    other = rotation(qb) @ (rotation(qa).T @ (np.stack([x * z, y * z, z]) - ta[:, None])) + tb[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = project(pb, other[0] / other[2], other[1] / other[2])
    moved = np.stack([u - 0.5, v - 0.5], 1)
    keep = (other[2] > 0) & ((moved >= 0) & (moved <= [wide - 1, high - 1])).all(1)
    for k in np.nonzero(keep)[0]:
        cx, cy = np.round(moved[k]).astype(int)
        window = depth[1][max(cy - WINDOW, 0):cy + WINDOW + 1, max(cx - WINDOW, 0):cx + WINDOW + 1]
        window = window[np.isfinite(window)]
        keep[k] = window.size > 0 and np.abs(window - other[2, k]).min() < 0.05 * other[2, k]
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", moved[keep], fmt="%.17g")
    print(name, fixed, moving, keep.sum(), "points", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in {archive.split("_dslr_")[0] for archive in ARCHIVES}:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    import py7zr  # read() needs it, the pool does not
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        scene(Path(sys.argv[1]), Path(sys.argv[2]), name)
