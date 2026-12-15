#!/usr/bin/env python3
"""The icon of each fidopt KonfAI app: python icon.py <out_dir> [App ...] writes <out_dir>/<App>/icon.png.

- 256 x 256 RGBA, transparent around one squircle tile that floats on a soft shadow. The tile's gradient is the
  task and the dimension (KIND): segmentation cool (3D blue, 2D teal), synthesis warm (3D rose, 2D amber).
- One pictogram, drawn in 256 units, fitted and centred into the central 62 % of the tile; check() fails an icon
  whose pictogram comes closer to the tile's edge than 18 % of its size.
- Duotone: the anatomy in a light tone on the tile, the labels in 2 to 5 bright accents (ACC) with a soft sheen,
  round joins, strokes of 6 units or more, a soft shadow under the shapes. No photographic texture.
- Segmentation: the anatomy with its labels. Synthesis: the scan split in two, the source half in its look
  (MR or CT tones, CBCT streaks, noise dots, low-resolution blocks, a soft edge) -> the clean target half.
- The apps of one method share its motif: TotalSegmentator's are a card framing the body region, MR with a
  badge; nnsyn's differ by region and source.
- No text but the 2-letter MR badge; no logo or mark of any project. A new app is one row of APPS.
"""

import math
import random
import sys
from functools import reduce
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

S = 4  # drawn at 4x in 256-unit coordinates, then downsampled
N = 256 * S
TILE = (22, 18, 234, 230)
SAFE, MARGIN = 0.62, 0.18  # the pictogram is fitted into SAFE of the tile; check() fails it closer than MARGIN
KIND = {"seg3": ("#6f93ff", "#2c40bd"), "seg2": ("#3fd8c2", "#0a7b90"),
        "syn3": ("#ff8f86", "#c83570"), "syn2": ("#ffca5c", "#e96526")}
ACC = {"coral": "#ff5468", "amber": "#ffb01f", "mint": "#19cf95", "sky": "#29b3ff", "violet": "#8b5cff",
       "pink": "#ff5ab0"}


# --- masks, in 256 units -----------------------------------------------------------------------------------------
def _m(f):
    m = Image.new("L", (N, N))
    f(ImageDraw.Draw(m))
    return m


def ell(*b): return _m(lambda d: d.ellipse([v * S for v in b], 255))
def rect(*b, r=0): return _m(lambda d: d.rounded_rectangle([v * S for v in b], r * S, 255))
def pie(b, a0, a1): return _m(lambda d: d.pieslice([v * S for v in b], a0, a1, 255))
def U(*ms): return reduce(ImageChops.lighter, ms)
def X(a, b): return ImageChops.multiply(a, b)
def D(a, b): return ImageChops.subtract(a, b)
def mirror(m): return m.transpose(Image.FLIP_LEFT_RIGHT)
def both(m): return U(m, mirror(m))
def rot(m, deg, cx, cy): return m.rotate(deg, Image.BICUBIC, center=(cx * S, cy * S))
def blur(m, r): return m.filter(ImageFilter.GaussianBlur(r * S))


def poly(pts, soft=0):
    m = _m(lambda d: d.polygon([(x * S, y * S) for x, y in pts], 255))
    return grow(grow(m, soft), -soft) if soft else m


def line(pts, w):
    def f(d):
        p = [(x * S, y * S) for x, y in pts]
        d.line(p, 255, round(w * S), joint="curve")
        for x, y in p:
            d.ellipse([x - w * S / 2, y - w * S / 2, x + w * S / 2, y + w * S / 2], 255)
    return _m(f)


def curve(p0, p1, p2, w):  # a quadratic Bezier stroke
    t = [i / 16 for i in range(17)]
    return line([((1 - s) ** 2 * p0[0] + 2 * s * (1 - s) * p1[0] + s * s * p2[0],
                  (1 - s) ** 2 * p0[1] + 2 * s * (1 - s) * p1[1] + s * s * p2[1]) for s in t], w)


def grow(m, r):  # dilate (r > 0) or erode (r < 0) by about r units: a blur, then a threshold
    return blur(m, abs(r) / 1.9).point(lambda v: 255 * (v > (8 if r > 0 else 247)))


def squircle(x0, y0, x1, y1, n=5):
    cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    t = [math.radians(i / 2) for i in range(720)]
    return poly([(cx + a * math.copysign(abs(math.cos(v)) ** (2 / n), math.cos(v)),
                  cy + b * math.copysign(abs(math.sin(v)) ** (2 / n), math.sin(v))) for v in t])


def affine(img, x, y, z, cx=128, cy=128):  # design point (x, y) goes to (cx, cy), scaled by z
    return img.transform((N, N), Image.AFFINE, (1 / z, 0, (x - cx / z) * S, 0, 1 / z, (y - cy / z) * S),
                         Image.BICUBIC)


# --- paint ---------------------------------------------------------------------------------------------------------
def rgb(c):
    c = ACC.get(c, c)
    return c if isinstance(c, tuple) else tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def mix(c, d, t): return tuple(round(a + (b - a) * t) for a, b in zip(rgb(c), rgb(d)))


def paint(img, m, c, a=1.0, sheen=0.18):
    """Fill mask m with colour c, or with a [top, bottom] gradient; a colour gets a lighter top, a soft sheen."""
    box = m.getbbox()
    if not box:
        return
    w, h = box[2] - box[0], box[3] - box[1]
    top, bot = map(rgb, c) if isinstance(c, list) else (mix(c, "#ffffff", sheen), mix(c, "#000000", sheen / 2))
    fill = Image.composite(Image.new("RGB", (w, h), bot), Image.new("RGB", (w, h), top),
                            Image.linear_gradient("L").resize((w, h)))
    img.paste(fill, box, m.crop(box) if a == 1 else m.crop(box).point(lambda v: round(v * a)))


def palette(kind):
    top, bot = KIND[kind]
    mid = mix(top, bot, 0.5)
    return {"tile": [top, bot], "deep": mix(bot, "#000000", 0.5), "light": ["#ffffff", mix(mid, "#ffffff", 0.84)],
            "tint": mix(mid, "#ffffff", 0.7), "tint2": mix(mid, "#ffffff", 0.45)}


def pixelate(img, g): return img.resize((N // (g * S),) * 2, Image.BOX).resize((N, N), Image.NEAREST)


# --- segmentation scenes: name -> mask, drawn in order; labels colour some, the rest is context ------------------
def torso():  # coronal, patient's right on the viewer's left: the TotalSegmentator family
    lung = poly([(116, 96), (125, 104), (125, 150), (88, 158), (90, 118)], 5)
    upper = poly([(80, 80), (130, 80), (130, 118), (80, 140)])
    kidney = ell(94, 176, 110, 202)
    return {"body": U(ell(111, 40, 145, 78), rect(119, 70, 137, 96),
                      poly([(86, 90), (170, 90), (184, 104), (178, 256), (78, 256), (72, 104)], 12),
                      both(line([(80, 100), (66, 150), (62, 204)], 15))),
            "brain": ell(116, 46, 140, 66),
            "lung_ru": X(lung, upper), "lung_rl": D(lung, upper),
            "lung_lu": mirror(X(lung, upper)), "lung_ll": mirror(D(lung, upper)),
            "lung_r": lung, "lung_l": mirror(lung),
            "thorax": rect(86, 94, 170, 158, r=22), "abdomen": rect(86, 162, 170, 232, r=20),
            "mediastinum": rect(120, 96, 136, 150, r=6),
            "pericardium": D(ell(112, 118, 156, 162), ell(118, 124, 150, 156)),
            "heart": ell(117, 124, 151, 158),
            "effusion": both(D(ell(84, 136, 128, 164), ell(84, 126, 128, 156))),
            "pericardial": D(ell(113, 119, 155, 161), ell(119, 125, 149, 155)),
            "airways": U(line([(128, 72), (128, 104)], 6), both(line([(128, 102), (108, 118), (98, 136)], 5))),
            "arteries": both(U(line([(124, 112), (104, 106), (94, 116)], 4.5), line([(104, 106), (100, 92)], 4.5),
                               line([(118, 128), (100, 140), (94, 152)], 4.5))),
            "veins": both(U(line([(122, 140), (106, 128), (96, 130)], 4.5), line([(112, 150), (100, 152)], 4.5))),
            "nodules": U(ell(97, 111, 109, 123), ell(140, 131, 152, 143), ell(107, 137, 117, 147)),
            "liver": poly([(84, 156), (102, 148), (134, 148), (128, 162), (106, 178), (88, 182)], 6),
            "liver_vessels": U(line([(126, 158), (110, 162), (94, 158)], 4), line([(112, 162), (104, 176)], 4),
                               line([(118, 160), (114, 151)], 4)),
            "liver_tumor": ell(88, 162, 102, 176),
            "stomach": poly([(136, 152), (158, 148), (166, 166), (150, 178), (136, 168)], 4),
            "spleen": ell(160, 150, 174, 176),
            "kidney_r": kidney, "kidney_l": mirror(kidney),
            "cysts": U(ell(91, 176, 102, 187), ell(101, 191, 111, 201), mirror(ell(97, 181, 108, 192))),
            "spine": U(*[rect(122, y, 134, y + 8, r=2) for y in range(160, 250, 11)]),
            "discs": U(*[rect(123, y + 8, 133, y + 11, r=1) for y in range(160, 250, 11)]),
            "hips": both(poly([(84, 214), (118, 222), (112, 250), (90, 248)], 4)),
            "bladder": ell(116, 216, 140, 236)}


def head():  # front view of the head and neck: the TotalSegmentator head tasks
    jaw = poly([(84, 118), (172, 118), (158, 170), (128, 186), (98, 170)], 10)
    return {"body": U(ell(80, 34, 176, 168), jaw, rect(104, 160, 152, 240, r=10), ell(24, 200, 232, 330),
                      both(ell(70, 92, 88, 132))),
            "skull": X(ell(80, 34, 176, 168), rect(0, 0, 256, 88)),
            "sinus_frontal": ell(116, 62, 140, 80),
            "sinus_maxillary": both(ell(94, 112, 120, 136)),
            "mandible": D(poly([(90, 132), (100, 132), (106, 164), (128, 176), (150, 164), (156, 132), (166, 132),
                                (158, 172), (128, 190), (98, 172)], 3), rect(0, 0, 256, 120)),
            "teeth": U(rect(108, 142, 148, 152, r=4), rect(110, 155, 146, 165, r=4)),
            "eyes": both(ell(94, 86, 118, 108)),
            "glands": U(both(ell(76, 116, 94, 152)), both(ell(98, 168, 116, 184))),
            "cavities": U(ell(115, 100, 127, 138), ell(129, 100, 141, 138), rect(119, 146, 137, 220, r=8)),
            "palate": rect(110, 136, 146, 144, r=4), "auditory": both(ell(74, 104, 84, 114))}


def ax_head():  # axial, at the ventricles
    brain = ell(90, 64, 166, 192)
    return {"scalp": ell(78, 52, 178, 204), "bone": ell(83, 57, 173, 199), "gm": brain,
            "wm": grow(brain, -12), "csf": both(rot(ell(112, 104, 123, 146), -14, 117, 125))}


def ax_thorax():
    body, lung = ell(38, 74, 218, 192), poly([(68, 92), (118, 88), (122, 122), (112, 172), (64, 168), (52, 130)], 10)
    return {"soft": body, "fat": D(body, grow(body, -9)), "lung_r": lung, "lung_l": mirror(lung),
            "heart": ell(98, 92, 160, 150), "aorta": ell(136, 148, 154, 166),
            "bone": U(ell(116, 158, 140, 180), rect(124, 172, 132, 190, r=3), rect(118, 78, 138, 90, r=4),
                      both(ell(50, 122, 62, 140)), both(ell(66, 172, 80, 184)))}


def ax_abdomen():
    body = ell(40, 70, 216, 196)
    return {"soft": body, "fat": D(body, grow(body, -9)),
            "liver": poly([(54, 124), (72, 92), (122, 84), (126, 110), (100, 140), (72, 160)], 8),
            "stomach": poly([(132, 90), (172, 96), (180, 120), (150, 130), (132, 114)], 8),
            "spleen": ell(172, 124, 198, 164), "kidney_r": ell(80, 142, 104, 176), "kidney_l": ell(152, 142, 176, 176),
            "aorta": ell(135, 138, 151, 154), "bone": U(ell(116, 152, 140, 174), rect(124, 168, 132, 188, r=3))}


def cor_brain():  # coronal: two hemispheres, the temporal lobes below the Sylvian fissures
    brain = D(U(ell(48, 48, 208, 176), both(ell(54, 104, 120, 200))), rect(126, 40, 130, 108))
    return D(brain, both(poly([(40, 132), (100, 136), (40, 146)])))


def cor_head():
    brain = cor_brain()
    return {"scalp": ell(34, 28, 222, 226), "bone": ell(40, 34, 216, 220), "csf": ell(46, 40, 210, 214),
            "gm": brain, "wm": grow(brain, -13), "csf_v": both(rot(ell(106, 92, 122, 132), 18, 114, 112))}


def sag_brain():  # sagittal, FastSurfer's outline: the hemisphere, the cerebellum, the brainstem, a ventricle
    cortex = U(ell(42, 54, 208, 170), ell(62, 110, 176, 182))
    return {"gm": U(cortex, ell(146, 148, 204, 194), poly([(130, 160), (152, 158), (148, 214), (134, 214)], 4)),
            "wm": grow(cortex, -14), "csf": D(ell(88, 94, 164, 140), ell(92, 104, 160, 150))}


def layer(c, scene, labels, pale, pix, body, ctx):
    base, lab = Image.new("RGBA", (N, N)), Image.new("RGBA", (N, N))
    for k, m in scene().items():
        if k in labels:
            paint(lab, m, labels[k])
        elif k in ("body", "soft"):
            paint(base, m, body)
        elif k in pale:
            paint(base, m, ctx, sheen=0.05)
    base.alpha_composite(pixelate(lab, pix) if pix else lab)
    return base


def seg(art, c, scene, labels, pale=(), pix=0):
    art.alpha_composite(layer(c, scene, labels, pale, pix, c["light"], c["tint"]))


def ts(art, c, labels, pale=(), pix=0, zoom=(128, 140, 0.8), mr=False, scene=torso):
    """TotalSegmentator: a white card framing the body region, the body in the tile's tint, its labels."""
    card = rect(46, 46, 210, 210, r=34)
    paint(art, card, c["light"])
    lay = affine(layer(c, scene, labels, pale, pix, c["tint"], c["tint2"]), *zoom)
    lay.putalpha(X(lay.getchannel("A"), card))
    art.alpha_composite(lay)
    if mr:  # the MR badge
        pill = rect(150, 40, 214, 72, r=16)
        paint(art, grow(pill, 3), "#ffffff", sheen=0)
        paint(art, pill, "violet")
        paint(art, U(line([(164, 64), (164, 48), (172, 58), (180, 48), (180, 64)], 4.5),
                     line([(189, 64), (189, 48), (197, 48), (201, 52), (197, 56), (189, 56)], 4.5),
                     line([(195, 56), (202, 64)], 4.5)), "#ffffff", sheen=0)


# --- synthesis: the scan split in two, source -> target --------------------------------------------------------------
# grey levels, flattened to four tones, then coloured by the modality's ramp: MR violet, CT neutral, CBCT steel blue
CT = {"scalp": 120, "bone": 255, "gm": 175, "wm": 185, "csf": 60, "soft": 150, "fat": 105, "lung": 0,
      "heart": 180, "aorta": 230, "liver": 190, "stomach": 90, "spleen": 175, "kidney": 205,
      "ramp": ("#2b2e3d", "#ffffff")}
MR = {"scalp": 235, "bone": 20, "gm": 140, "wm": 250, "csf": 20, "soft": 150, "fat": 255, "lung": 0,
      "heart": 110, "aorta": 20, "liver": 210, "stomach": 70, "spleen": 130, "kidney": 160,
      "ramp": ("#2d1c74", "#f3eeff")}
CBCT = {**CT, "ramp": ("#123d55", "#e4f6ff")}
ACTIN, TUBULIN = {"fil": 255, "ramp": ("#3a1236", ACC["pink"])}, {"fil": 255, "ramp": ("#12303a", ACC["mint"])}
T2 = {"scalp": 200, "bone": 20, "gm": 170, "wm": 110, "csf": 255, "ramp": MR["ramp"]}


def dots(g, a):  # noise, as a few dots
    r, d = random.Random(5), ImageDraw.Draw(g)
    x0, y0, x1, y1 = (v / S for v in a.getbbox())
    for i in range(18):
        x, y = r.uniform(x0 + 6, x1 - 6), r.uniform(y0 + 6, y1 - 6)
        d.ellipse([(x - 4.5) * S, (y - 4.5) * S, (x + 4.5) * S, (y + 4.5) * S], 255 if i % 2 else 10)
    return g, a


def cbct(g, a):  # lower contrast, streaks from the bone
    g = g.point(lambda v: round(60 + 0.5 * v))
    g.paste(255, (0, 0, N, N), U(*[line([(128, 128), (128 + 90 * math.cos(math.radians(t)),
                                                     128 + 90 * math.sin(math.radians(t)))], 7) for t in (150, 210)]))
    return g, a


def lowres(k): return lambda g, a: (pixelate(g, k), pixelate(a, k).point(lambda v: 255 * (v > 127)))
def soft(r): return lambda g, a: (blur(g, r), blur(a, r))


def syn(art, c, scene, src, dst, fx=None, to=None, zoom=1.0, gap=8):  # fx and to: the source's and target's looks
    parts = scene()
    shape = U(*parts.values())
    for i, (style, f) in enumerate(((src, fx), (dst, to))):
        g = Image.new("L", (N, N))
        for k, m in parts.items():
            v = style.get(k, style.get(k.split("_")[0]))
            if v is not None:
                g.paste(v, (0, 0, N, N), m)
        g, a = affine(g, 128, 128, zoom), affine(shape, 128, 128, zoom)
        g, a = f(g, a) if f else (g, a)
        g = g.point(lambda v: (0, 110, 190, 255)[(v > 50) + (v > 140) + (v > 215)])
        im = ImageOps.colorize(g, *style["ramp"]).convert("RGBA")
        im.putalpha(X(a, rect(0, 0, 128, 256) if i == 0 else rect(128, 0, 256, 256)))
        art.alpha_composite(ImageChops.offset(im, (gap // 2 * S) * (1 if i else -1), 0))
    paint(art, ell(108, 108, 148, 148), "#ffffff", sheen=0.06)
    paint(art, U(line([(117, 128), (138, 128)], 7), line([(130, 119.5), (139, 128), (130, 136.5)], 7)), c["deep"],
          sheen=0)


def cell(actin):  # a cell, its F-actin bundles or its microtubules from the centrosome
    body = poly([(60, 82), (120, 50), (192, 70), (210, 140), (166, 202), (84, 196), (46, 140)], 24)
    if actin:
        fil = U(*[line([(20 + i * 30, 220), (88 + i * 30, 36)], 8) for i in range(7)])
    else:
        ends = ((80, -60, 60, -150), (90, 30, 150, 70), (-40, 80, -90, 100), (-80, -20, -110, -80),
                (10, -90, -30, -120), (40, 70, 60, 120))
        fil = U(*[curve((124, 128), (124 + a, 128 + b), (124 + e, 128 + d), 8) for a, b, e, d in ends])
    return {"cell": body, "fil": X(body, fil)}


# --- 2D images ------------------------------------------------------------------------------------------------------
def fundus(art, c):
    retina = ell(46, 46, 210, 210)
    paint(art, retina, ["#fff1e8", "#ffcdb4"])
    paint(art, ell(84, 106, 114, 136), "#ffb594", sheen=0)
    vessels = U(curve((158, 116), (130, 60), (58, 86), 9), curve((158, 132), (130, 196), (58, 170), 9),
                line([(168, 114), (184, 92), (192, 76)], 7), line([(168, 134), (184, 156), (192, 172)], 7),
                line([(172, 124), (200, 122)], 7), curve((112, 77), (100, 96), (104, 110), 6),
                curve((112, 179), (100, 160), (104, 146), 6))
    paint(art, X(vessels, grow(retina, -6)), "coral")
    paint(art, ell(148, 108, 176, 138), "amber")


def endoscopy(art, c):  # the colon's lumen through the scope, its folds, a polyp on the wall
    view = poly([(80, 44), (176, 44), (212, 80), (212, 176), (176, 212), (80, 212), (44, 176), (44, 80)], 10)
    paint(art, view, c["light"])
    for b, w in (((58, 52, 206, 196), 9), ((84, 64, 184, 160), 8)):
        paint(art, X(view, D(ell(*b), ell(b[0] + w, b[1] + w, b[2] - w, b[3] - w))), c["tint"], sheen=0)
    paint(art, ell(110, 82, 158, 122), c["deep"], sheen=0)
    paint(art, grow(ell(58, 126, 120, 186), 4), "#ffffff", sheen=0)
    paint(art, ell(58, 126, 120, 186), "mint")


def dermoscopy(art, c):
    paint(art, rect(44, 44, 212, 212, r=46), ["#fff3ea", "#ffd9c2"])
    lesion = poly([(92, 80), (150, 72), (176, 106), (168, 158), (122, 178), (84, 156), (76, 112)], 12)
    paint(art, lesion, "violet")
    paint(art, X(lesion, U(ell(104, 98, 122, 116), ell(136, 124, 152, 140), ell(112, 138, 124, 150))),
          mix("violet", "#000000", 0.35), sheen=0)


def cxr(art, c):
    paint(art, rect(52, 40, 204, 216, r=26), c["deep"], sheen=0.1)
    paint(art, U(rect(72, 78, 184, 216, r=36), rect(116, 46, 140, 90, r=8)), c["light"])
    lung = poly([(116, 84), (124, 94), (124, 176), (82, 186), (84, 116)], 10)
    paint(art, lung, "sky")
    paint(art, mirror(lung), "violet")
    paint(art, ell(114, 134, 162, 184), "coral")
    paint(art, both(rot(rect(74, 76, 122, 88, r=6), -12, 98, 82)), "amber")


def ultrasound(art, c):
    fan = D(pie((-42, -126, 298, 214), 58, 122), ell(98, 14, 158, 74))
    paint(art, fan, c["light"])
    for r in (96, 132):
        paint(art, X(fan, D(ell(128 - r, 44 - r, 128 + r, 44 + r), ell(134 - r, 50 - r, 122 + r, 38 + r))),
              c["tint"], sheen=0)
    paint(art, grow(ell(84, 112, 168, 186), 4), "#ffffff", sheen=0)
    paint(art, ell(84, 112, 168, 186), "amber")
    paint(art, ell(146, 80, 168, 102), "mint")


NUC = [(80, 92, 15, 11, 20), (118, 70, 13, 10, -30), (160, 84, 14, 12, 60), (94, 132, 13, 15, 0),
       (138, 118, 16, 12, 35), (178, 130, 12, 14, -20), (72, 168, 13, 11, -40), (118, 164, 15, 12, 15),
       (156, 170, 13, 15, 70), (140, 204, 12, 10, 0), (100, 202, 11, 9, 30)]
HEX = ((1, 0), (.5, .9), (-.6, .8), (-1, -.1), (-.4, -.9), (.6, -.8))


def cells(art, c, field=None, cyto=False, star=False):  # each nucleus its own colour
    disc = ell(48, 48, 208, 208)
    paint(art, disc, field or (c["deep"] if cyto else c["light"]), sheen=0.1)
    nuc = [rot(poly([(x + a * dx, y + b * dy) for dx, dy in HEX], 2) if star else ell(x - a, y - b, x + a, y + b),
               t, x, y) for x, y, a, b, t in NUC]
    if cyto:
        paint(art, X(grow(disc, -4), U(*[grow(m, 12) for m in nuc])), c["tint2"], sheen=0.1)
    for m, k in zip(nuc, ["coral", "amber", "sky", "violet"] * 3):
        paint(art, X(grow(disc, -4), m), k)


def otsu(art, c):  # one label for every nucleus, the histogram cut at its threshold
    paint(art, rect(46, 44, 210, 212, r=40), c["light"])
    for x, y, a, b, t in NUC[:8]:
        paint(art, rot(ell(x - a, y - 0.8 * b - 12, x + a, y + 0.8 * b - 12), t, x, y - 12), "amber")
    for i, h in enumerate([10, 22, 30, 18, 8, 6, 14, 24, 16]):
        x = 68 + i * 14
        paint(art, rect(x, 196 - h, x + 10, 198, r=3), "amber" if i >= 5 else c["tint2"], sheen=0)
    paint(art, rect(131, 158, 136, 202, r=2.5), c["deep"], sheen=0)


# --- brains and lungs ------------------------------------------------------------------------------------------------
def brain_lateral(art, c):  # FastSurfer: the cortical parcels on the surface, the cerebellum, the brainstem
    cortex = U(ell(42, 54, 208, 170), ell(62, 110, 176, 182))
    cereb, stem = ell(146, 148, 204, 194), poly([(130, 160), (152, 158), (148, 214), (134, 214)], 4)
    paint(art, grow(U(cortex, cereb, stem), 4), c["light"])
    paint(art, stem, c["tint2"], sheen=0.05)
    paint(art, cereb, "pink")
    sylvian = [(52, 152), (96, 134), (140, 128), (178, 122), (256, 150)]
    central, occ = [(116, 0), (114, 50), (104, 92), (98, 132)], [(188, 0), (188, 70), (178, 122)]
    for k, pts in (("sky", [(0, 0)] + central + [(0, 160)]), ("amber", central + sylvian[2:4] + occ[::-1]),
                   ("mint", occ + [(256, 150), (256, 0)]), ("coral", sylvian + [(256, 256), (0, 256), (0, 160)])):
        paint(art, X(cortex, poly(pts)), k)
    paint(art, X(cortex, U(line(sylvian[:4], 5), line(central[1:], 5), line(occ[1:], 5))), "#ffffff", sheen=0)


def brain_coronal(art, c, parc):  # SynthSeg: the cortex as one label per side (1.0) or as its parcels (2.0)
    brain = cor_brain()
    inner = grow(brain, -14)
    ribbon = D(brain, inner)
    cols = ["sky", "amber", "mint", "coral", "violet", "pink"] if parc else ["coral"] * 3 + ["pink"] * 3
    for i, k in enumerate(cols):
        paint(art, X(ribbon, pie((-128, -128, 384, 384), 150 + i * 40, 190 + i * 40)), k)
    paint(art, inner, c["light"])
    paint(art, both(rot(ell(106, 92, 122, 132), 18, 114, 112)), "violet")
    paint(art, both(ell(84, 114, 102, 146)), "sky")
    paint(art, both(ell(106, 134, 124, 154)), "mint")
    paint(art, both(ell(80, 158, 100, 176)), "amber")


def brats(art, c):  # axial brain, the glioma's oedema, enhancing rim and core
    paint(art, ell(72, 42, 184, 214), c["light"])
    paint(art, U(rect(125, 48, 131, 92, r=3), rect(125, 162, 131, 208, r=3),
                 both(rot(ell(110, 104, 122, 152), -14, 116, 128))), c["tint"], sheen=0)
    paint(art, grow(U(ell(130, 62, 172, 120), ell(140, 96, 176, 146), ell(124, 92, 152, 124)), 5), "mint")
    paint(art, D(ell(134, 74, 166, 110), ell(142, 82, 158, 100)), "amber")
    paint(art, ell(142, 82, 158, 100), "coral")


def lungs(art, c, lobes):
    lung = poly([(114, 54), (124, 66), (124, 182), (50, 194), (54, 112)], 14)
    trachea = U(line([(128, 52), (128, 94)], 14), both(line([(128, 92), (112, 108)], 10)))
    paint(art, grow(U(lung, mirror(lung), trachea), 6), c["light"])
    if not lobes:
        paint(art, lung, "sky")
        paint(art, mirror(lung), "coral")
        return
    up, mid = poly([(0, 0), (256, 0), (124, 104), (0, 124)]), poly([(0, 124), (124, 104), (40, 200), (0, 200)])
    lu = poly([(128, 0), (256, 0), (256, 150), (132, 96)])
    for m, k in ((up, "sky"), (mid, "mint"), (D(rect(0, 0, 128, 256), U(up, mid)), "violet"),
                 (lu, "coral"), (D(rect(128, 0, 256, 256), lu), "amber")):
        paint(art, X(U(lung, mirror(lung)), grow(m, -2)), k)


# --- the apps ------------------------------------------------------------------------------------------------------
TOTAL = {"brain": "violet", "lung_r": "sky", "lung_l": "sky", "heart": "coral", "liver": "amber", "stomach": "amber",
         "spleen": "amber", "kidney_r": "mint", "kidney_l": "mint", "spine": "violet", "hips": "violet",
         "bladder": "mint"}
AXIAL = {"liver": "amber", "stomach": "pink", "spleen": "violet", "kidney_r": "mint", "kidney_l": "mint",
         "aorta": "coral", "lung_r": "sky", "lung_l": "sky", "heart": "coral", "bone": "violet"}


def nnsyn(scene, src, zoom):
    return syn, {"scene": scene, "src": src, "dst": CT, "fx": cbct if src is CBCT else None, "zoom": zoom}


APPS = {  # name: (tile, motif, its arguments)
    "TotalSegmentator": ("seg3", ts, {"labels": TOTAL}),
    "TotalSegmentator_total_3mm": ("seg3", ts, {"labels": TOTAL, "pix": 10}),
    "TotalSegmentator_total_6mm": ("seg3", ts, {"labels": TOTAL, "pix": 18}),
    "TotalSegmentator_MR": ("seg3", ts, {"labels": {**TOTAL, "discs": "sky"}, "mr": True}),
    "TotalSegmentator_lung_nodules": ("seg3", ts, {
        "labels": {"lung_r": "sky", "lung_l": "sky", "nodules": "coral"}, "zoom": (128, 128, 1.45)}),
    "TotalSegmentator_lung_vessels": ("seg3", ts, {
        "labels": {"airways": "mint", "arteries": "sky", "veins": "coral"}, "pale": ("lung_r", "lung_l"),
        "zoom": (128, 126, 1.45)}),
    "TotalSegmentator_pleural_pericard_effusion": ("seg3", ts, {
        "labels": {"lung_r": "sky", "lung_l": "sky", "effusion": "amber", "pericardial": "coral"}, "pale": ("heart",),
        "zoom": (128, 134, 1.45)}),
    "TotalSegmentator_trunk_cavities": ("seg3", ts, {
        "labels": {"thorax": "sky", "abdomen": "mint", "mediastinum": "amber", "pericardium": "coral"},
        "zoom": (128, 163, 1.0)}),
    "TotalSegmentator_liver_vessels": ("seg3", ts, {
        "labels": {"liver_vessels": "sky", "liver_tumor": "amber"}, "pale": ("liver",), "zoom": (114, 164, 2.2)}),
    "TotalSegmentator_kidney_cysts": ("seg3", ts, {
        "labels": {"cysts": "coral"}, "pale": ("kidney_r", "kidney_l", "spine"), "zoom": (128, 188, 2.0)}),
    "TotalSegmentator_craniofacial_structures": ("seg3", ts, {
        "labels": {"skull": "amber", "sinus_frontal": "sky", "sinus_maxillary": "sky", "mandible": "coral",
                   "teeth": "mint"}, "scene": head, "zoom": (128, 134, 0.8)}),
    "TotalSegmentator_head_glands_cavities": ("seg3", ts, {
        "labels": {"eyes": "sky", "glands": "mint", "cavities": "violet", "palate": "coral", "auditory": "amber"},
        "scene": head, "zoom": (128, 134, 0.8)}),
    "MONAI_WholeBody": ("seg3", seg, {"scene": ax_abdomen, "labels": AXIAL}),
    "MONAI_WholeBody_Lowres": ("seg3", seg, {"scene": ax_abdomen, "labels": AXIAL, "pix": 9}),
    "CTFM_WholeBody": ("seg3", seg, {"scene": ax_thorax, "labels": {**AXIAL, "aorta": "amber"}}),
    "Lungmask": ("seg3", lungs, {"lobes": False}),
    "Lungmask_Lobes": ("seg3", lungs, {"lobes": True}),
    "FastSurferVINN": ("seg3", brain_lateral, {}),
    "SynthSeg": ("seg3", brain_coronal, {"parc": True}),
    "SynthSeg_v1": ("seg3", brain_coronal, {"parc": False}),
    "MONAI_BraTS": ("seg3", brats, {}),
    "Cellpose_cyto3": ("seg2", cells, {"cyto": True}),
    "InstanSeg": ("seg2", cells, {}),
    "StarDist_HE": ("seg2", cells, {"field": ["#ffe0ee", "#ffaed2"], "star": True}),
    "Otsu_Nuclei": ("seg2", otsu, {}),
    "FCBFormer": ("seg2", endoscopy, {}),
    "LWNet": ("seg2", fundus, {}),
    "VMUNet": ("seg2", dermoscopy, {}),
    "TXV_PSPNet": ("seg2", cxr, {}),
    "MedicalSAM3": ("seg2", ultrasound, {}),
    "nnsyn_MR_HN": ("syn3", *nnsyn(ax_head, MR, 1.0)),
    "nnsyn_MR_TH": ("syn3", *nnsyn(ax_thorax, MR, 0.82)),
    "nnsyn_MR_AB": ("syn3", *nnsyn(ax_abdomen, MR, 0.82)),
    "nnsyn_CBCT_HN": ("syn3", *nnsyn(ax_head, CBCT, 1.0)),
    "nnsyn_CBCT_TH": ("syn3", *nnsyn(ax_thorax, CBCT, 0.82)),
    "nnsyn_CBCT_AB": ("syn3", *nnsyn(ax_abdomen, CBCT, 0.82)),
    "SynthSR": ("syn3", syn, {"scene": sag_brain, "src": T2, "dst": MR, "fx": lowres(14), "zoom": 0.8}),
    "ANTs_Denoise": ("syn3", syn, {"scene": ax_head, "src": MR, "dst": MR, "fx": dots}),
    "DIPY_NLMeans": ("syn3", syn, {"scene": cor_head, "src": MR, "dst": MR, "fx": dots, "zoom": 0.72}),
    "Gaussian_Blur": ("syn3", syn, {"scene": ax_head, "src": MR, "dst": MR, "fx": dots, "to": soft(7)}),
    "DFCAN_Factin": ("syn2", syn, {"scene": lambda: cell(True), "src": ACTIN, "dst": ACTIN, "fx": soft(5),
                                   "zoom": 0.8}),
    "DFCAN_MTs": ("syn2", syn, {"scene": lambda: cell(False), "src": TUBULIN, "dst": TUBULIN, "fx": soft(5),
                                "zoom": 0.8}),
}


def bbox(art): return [v / S for v in art.getchannel("A").point(lambda v: 255 * (v > 24)).getbbox()]


def check(name, art):
    """Fail when the pictogram, apart from the tile, comes closer to its edge than MARGIN of the tile's size."""
    x0, y0, x1, y1 = bbox(art)
    gap = min(x0 - TILE[0], y0 - TILE[1], TILE[2] - x1, TILE[3] - y1) / (TILE[2] - TILE[0])
    if gap < MARGIN:
        raise SystemExit(f"{name}: its pictogram is {gap:.0%} from the tile's edge, under {MARGIN:.0%}")


def icon(name):
    kind, motif, kw = APPS[name]
    c, img = palette(kind), Image.new("RGBA", (N, N))
    tile, centre = squircle(*TILE), ((TILE[0] + TILE[2]) / 2, (TILE[1] + TILE[3]) / 2)
    paint(img, blur(ImageChops.offset(tile, 0, 6 * S), 6), (16, 20, 40), a=0.35, sheen=0)
    paint(img, tile, c["tile"])
    paint(img, X(tile, blur(ell(TILE[0] - 30, TILE[1] - 140, TILE[2] + 30, TILE[1] + 80), 14)), "#ffffff", a=0.2)
    paint(img, X(tile, D(tile, blur(grow(tile, -6), 10))), c["deep"], a=0.3, sheen=0)
    art = Image.new("RGBA", (N, N))
    motif(art, c, **kw)
    x0, y0, x1, y1 = bbox(art)
    z = SAFE * (TILE[2] - TILE[0]) / max(x1 - x0, y1 - y0)
    art = affine(art.convert("RGBa"), (x0 + x1) / 2, (y0 + y1) / 2, z, *centre).convert("RGBA")
    check(name, art)
    paint(img, X(blur(ImageChops.offset(art.getchannel("A"), 0, 3 * S), 3), tile), c["deep"], a=0.4, sheen=0)
    img.alpha_composite(art)
    return img.convert("RGBa").resize((256, 256), Image.LANCZOS).convert("RGBA")


if __name__ == "__main__":
    out, names = Path(sys.argv[1]), sys.argv[2:] or list(APPS)
    if unknown := set(names) - set(APPS):
        sys.exit(f"no icon for {', '.join(sorted(unknown))}: add a row to APPS")
    for name in names:
        (out / name).mkdir(parents=True, exist_ok=True)
        icon(name).save(out / name / "icon.png")
