"""UVDoc benchmark: one folder a sample, a flat document texture and its rendering on a measured sheet of paper, from
https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip (775,129,594 bytes, linked from
https://github.com/tanguymagne/UVDoc-Dataset), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a sample of the benchmark, 00000 to 00049, the pool. Its four files (img/<case>.png, and the texture, uvmap
and seg its metadata_sample/<case>.json names) are extracted to RAW/UVDoc_benchmark/; source_checksums.json pins the
SHA-256 of those of the descriptor's cases, and zipfile checks every member's CRC. Requires h5py, numpy, SimpleITK and
requests. UV coordinates follow the provider's create_final.py: torch grid_sample(..., align_corners=False).
"""
import hashlib
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip"
SIZE = 775129594


def prepare(raw, out, case, metadata, checks):
    rels = {'fixed': 'textures/' + metadata['texture_name'], 'moving': 'img/' + case + '.png',
            'uv': 'uvmap/' + metadata['geom_name'] + '.mat', 'seg': 'seg/' + metadata['geom_name'] + '.mat'}
    for rel in rels.values():
        archive.extract('UVDoc_benchmark/' + rel, raw.parent)
        if 'UVDoc_benchmark/' + rel not in checks:
            continue
        with (raw / rel).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != checks['UVDoc_benchmark/' + rel]:
                raise ValueError('Source checksum mismatch: ' + rel)
    fixed = sitk.ReadImage(str(raw / rels['fixed']))
    moving = sitk.ReadImage(str(raw / rels['moving']))
    if fixed.GetDimension() != 2 or moving.GetDimension() != 2 or fixed.GetNumberOfComponentsPerPixel() != 3 or moving.GetNumberOfComponentsPerPixel() != 3:
        raise ValueError('Expected two RGB source PNGs')
    with h5py.File(raw / rels['uv']) as file:
        uv = file['uv'][:].transpose(2, 1, 0)
    with h5py.File(raw / rels['seg']) as file:
        seg = file['seg'][:].T
    width, height = moving.GetSize()
    if uv.shape != (height, width, 2) or seg.shape != (height, width):
        raise ValueError('UV/segmentation axes do not match the released PNG')
    if not set(np.unique(seg)) <= {0, 1}:
        raise ValueError('Expected binary document support')
    invalid_support = int(np.count_nonzero((seg > 0) & ~np.isfinite(uv).all(axis=2)))
    seg = ((seg > 0) & np.isfinite(uv).all(axis=2)).astype('uint8')
    samples = []
    for y in np.linspace(1, height-2, 32, dtype=int):
        for x in np.linspace(1, width-2, 32, dtype=int):
            if seg[y, x] and np.all((uv[y, x] > .02) & (uv[y, x] < .98)):
                samples.append((int(x), int(y)))
    samples.sort(key=lambda p: hashlib.sha256(f'2026:UVDoc:{case}:{p[0]}:{p[1]}'.encode()).digest())
    moving_points = np.array(samples[:256], dtype=float)
    if len(moving_points) < 100:
        raise ValueError('Insufficient interior UV correspondences')
    indices = moving_points.astype(int)
    fixed_points = uv[indices[:, 1], indices[:, 0]] * fixed.GetSize() - .5
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, image, points in [('fixed', fixed, fixed_points), ('moving', moving, moving_points)]:
        image.SetSpacing((1.0, 1.0)); image.SetOrigin((0.0, 0.0)); image.SetDirection((1.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(folder / f'{side}.nii.gz'), True)
        np.savetxt(folder / f'{side}_points.txt', points, fmt='%.12g')
    mask = sitk.GetImageFromArray(seg.astype('uint8')); mask.CopyInformation(moving)
    sitk.WriteImage(mask, str(folder / 'moving_mask.nii.gz'), True)
    report = {'case': case, 'metadata': metadata, 'uv_shape_y_x_c': uv.shape,
              'sampling': '32x32 image-coordinate grid; document support and UV in (0.02,0.98); first 256 under seeded SHA256 order.',
              'fixed_pixel_formula': 'uv * texture_size - 0.5 (align_corners=False)', 'points': len(moving_points), 'source_support_pixels_without_finite_uv': invalid_support}
    (folder / 'provenance.json').write_text(json.dumps(report, indent=1) + '\n')
    print(case, len(moving_points), 'known UV correspondences', flush=True)


archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit('UVDoc_benchmark.zip is not the archive pinned')
if sys.argv[1] == '--pool':
    for name in archive.namelist():
        if name.startswith('UVDoc_benchmark/img/') and name.endswith('.png'):
            (Path(sys.argv[2]) / name[len('UVDoc_benchmark/img/'):-len('.png')]).mkdir(parents=True, exist_ok=True)
    sys.exit()
here = Path(__file__).parent
checks = {x['file']: x['sha256'] for x in json.loads((here / 'source_checksums.json').read_text())}
info = json.loads((here / 'dataset.json').read_text())
for case in sys.argv[3:] or info['cases'] + info['development']:
    metadata = json.loads(archive.read(f'UVDoc_benchmark/metadata_sample/{case}.json'))
    prepare(Path(sys.argv[1]) / 'UVDoc_benchmark', Path(sys.argv[2]), case, metadata, checks)
