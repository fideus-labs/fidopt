"""Which cores show the same tissue in their H&E and CD44 sections: the screen behind "pool" in screen.json.

    python screen.py CACHE        reads every cancer core both stains hold, writes screen.json next to this file

The deposit says nothing of how far apart the two sections of a core are, and many pairs do not show the same tissue
(other glands, a torn, folded or cropped section). The screen looks at the images only, never at the epithelium masks
nor at a method's result. Each section is read from the deposit's zips and reduced 32 times (about 8 micrometres a
pixel; CACHE keeps the reductions as <stain>_<core>.png, so that a second run downloads nothing).

1. By eye ("eye" in screen.json, written before any score was computed): every one of the 247 pairs was looked at side
   by side at about 250 pixels a core. "same" only when a distinctive feature sits at the same place in both sections
   (a cleft, a large lumen, a mucin pool, a stroma band, a lymphoid aggregate, a cut edge); "different" when the
   architecture differs or a section is torn, folded, cropped, out of focus or pen-marked; "unclear" otherwise (dense
   cores without such a feature). The pool's cores were looked at a second time, at the full reduction (about 300
   pixels), and two demoted to unclear: A048-4 (its H&E image holds only part of the core) and A100-5 (the mucin
   pool of the H&E is not in the CD44). 46 same (34 patients), 56 different, 145 unclear.
2. A score, measured to have a number beside the eye: where each section holds stain (optical density 0.1 above the
   glass, smoothed by 4 pixels) inside the core, the cores' centroids put together; the CD44 map is fitted to the H&E
   one rigidly, mirrored or not, every rotation in 2-degree steps then 0.5 degree around the best, each with the
   translation within 20 pixels that maximises the cross-correlation; the score is the normalised correlation at that
   fit, inside both cores eroded by 6 pixels. The null is the same score for mismatched pairs: the H&E of each
   patient's first core against the CD44 of the next patient's first core. It does not separate the pairs: median
   0.43 for "same", 0.37 for "different", 0.27 for "unclear", 0.29 for the null (90th percentile 0.42, maximum
   0.70). Torn and holed sections score high (large structure on both sides), dense cores low, and the best of 720
   rigid fits finds some agreement between any two cores; restricting the fit to rotations within 20 degrees, no
   mirror, did not help (same 0.31, different 0.26, null 0.15). So it is recorded and not used.

A core is kept when it is "same" by eye; a patient gives its lowest-numbered core kept. Needs numpy, scipy, Pillow and requests.
"""
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

Image.MAX_IMAGE_PIXELS = None
ZIPS = {"HE": "https://dataverse.no/api/access/datafile/233917", "CD44": "https://dataverse.no/api/access/datafile/233913"}
SEP = {"HE": "__", "CD44": "_"}
REDUCE = 32
RULE = ("a core is kept when its two sections show the same tissue by eye (eye: same); a patient gives its "
        "lowest-numbered core kept. The score is recorded, not used: it does not separate the pairs (screen.py)")


def reduced(cache: Path, stain: str, core: str, archive=None) -> np.ndarray:
    path = cache / f"{stain}_{core}.png"
    if not path.exists():
        member = f"{stain}/Cancer/{stain}{SEP[stain]}{core}.jpg"
        with Image.open(io.BytesIO(archive.read(member))) as im:
            size = im.size
            im.draft("RGB", (size[0] // 8, size[1] // 8))  # JPEG decodes at 1/8 directly
            im.convert("RGB").resize((size[0] // REDUCE, size[1] // REDUCE), Image.BOX).save(path)
    return np.asarray(Image.open(path).convert("RGB"), float)


def features(rgb: np.ndarray, canvas: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the core holds stain (smoothed 0/1) and the core itself, its centroid at the centre of a square canvas."""
    od = -np.log((rgb + 1) / 256).sum(-1)
    background = np.percentile(od, 1)  # the slide's glass, about 0.2 (grey 237), and the lumens inside the core
    core = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.gaussian_filter(od, 2) > background + 0.12), iterations=3)
    parts, _ = ndimage.label(core)
    core = parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1  # the largest piece
    stained = ndimage.gaussian_filter((od > background + 0.1).astype(float), 4)
    out = [np.zeros((canvas, canvas)) for _ in range(2)]
    cy, cx = ndimage.center_of_mass(core)
    y, x = int(round(canvas / 2 - cy)), int(round(canvas / 2 - cx))
    out[0][y:y + od.shape[0], x:x + od.shape[1]] = stained * core
    out[1][y:y + od.shape[0], x:x + od.shape[1]] = core
    return out[0], out[1]


def score_at(f, ft, m, mt, window: int = 20) -> tuple[float, int, int]:
    """The translation, within the window around the centroids put together, that maximises the cross-correlation,
    and the masked normalised correlation there."""
    fz, mz = ((a - a[t > 0.5].mean()) * (t > 0.5) for a, t in ((f, ft), (m, mt)))
    xc = signal.fftconvolve(fz, mz[::-1, ::-1], mode="same")
    c = f.shape[0] // 2
    near = xc[c - window:c + window + 1, c - window:c + window + 1]
    dy, dx = (int(k) - window for k in np.unravel_index(np.argmax(near), near.shape))
    m, mt = (np.roll(a, (dy, dx), (0, 1)) for a in (m, mt))
    inside = ndimage.binary_erosion(ft > 0.5, iterations=6) & ndimage.binary_erosion(mt > 0.5, iterations=6)
    a, b = f[inside] - f[inside].mean(), m[inside] - m[inside].mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12)), dy, dx


def screen(pair: tuple[np.ndarray, np.ndarray]) -> dict:
    fixed, moving = pair
    if min(*fixed.shape[:2], *moving.shape[:2]) < 32:  # a scrap (HE A036-6 is 160 x 128 pixels whole)
        return {"score": -1.0, "mirrored": False, "angle": 0.0, "shift_px": [0, 0]}
    canvas = int(2 * max(*fixed.shape[:2], *moving.shape[:2]))
    f, ft = features(fixed, canvas)
    m0, mt0 = features(moving, canvas)
    best = (-2.0,)
    for mirror in (False, True):
        m1, mt1 = (a[:, ::-1] if mirror else a for a in (m0, mt0))
        for angles in (np.arange(0, 360, 2.0), None):
            if angles is None:
                if best[1] != mirror:
                    continue
                angles = best[2] + np.arange(-1.5, 2.0, 0.5)
            for angle in angles:
                m = ndimage.rotate(m1, angle, reshape=False, order=1)
                mt = ndimage.rotate(mt1, angle, reshape=False, order=1)
                s = score_at(f, ft, m, mt)
                if s[0] > best[0]:
                    best = (s[0], mirror, float(angle % 360), s[1], s[2])
    return {"score": round(best[0], 4), "mirrored": best[1], "angle": best[2], "shift_px": [best[3] * REDUCE, best[4] * REDUCE]}


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    archives = {stain: open_zip(url, expires=600) for stain, url in ZIPS.items()}
    held = {stain: {Path(n).stem.split(SEP[stain], 1)[1] for n in archive.namelist()
                    if n.startswith(f"{stain}/Cancer/") and n.endswith(".jpg")} for stain, archive in archives.items()}
    cores = sorted(held["HE"] & held["CD44"])
    for core in cores:  # one stream at a time
        for stain, archive in archives.items():
            reduced(cache, stain, core, archive)
    firsts = {}
    for core in cores:
        firsts.setdefault(core.split("-")[0], core)
    patients = sorted(firsts)
    null = [(firsts[p], firsts[q]) for p, q in zip(patients, patients[1:] + patients[:1])]
    jobs = [(c, c) for c in cores] + null
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(screen, [(reduced(cache, "HE", a), reduced(cache, "CD44", b)) for a, b in jobs], chunksize=4))
    scored = {c: r for c, r in zip(cores, rows)}
    nulls = [{"HE": a, "CD44": b, **r} for (a, b), r in zip(null, rows[len(cores):])]
    null90 = float(np.percentile([r["score"] for r in nulls], 90))
    out = Path(__file__).parent / "screen.json"
    eye = json.loads(out.read_text())["eye"]  # written by hand before the scores: what a look at the pair showed
    pool_ = {}
    for core in cores:  # each patient's lowest-numbered core that passes
        if eye[core] == "same":
            pool_.setdefault(core.split("-")[0], core)
    out.write_text(json.dumps({"rule": RULE, "null_90th_percentile": round(null90, 4), "pool": sorted(pool_.values()),
                               "eye": eye, "cores": scored, "null": nulls}, indent=1) + "\n")
    print(len(cores), "cores,", len(pool_), "patients kept")
