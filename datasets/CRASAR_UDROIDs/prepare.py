"""CRASAR-U-DROIDs: one folder a drone (UAS) orthomosaic and the crewed aircraft image of the same area, from the
provider's Hugging Face repository CRASAR/CRASAR-U-DROIDs at the revision pinned.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a UAS orthomosaic of the provider's test or training split, named as its file without .geo.tif; the pool
is the 38 that have a crewed image of the same area (CREWED), listed by the Hub's API. A case of selection.json takes
the crewed image and the buildings listed there; another takes the crewed image nearest in date to the flight (the
month and day that open the area's name, after the year when it opens with one) and the buildings both annotations
share. Its two images, their building_damage_assessment and building_alignment_adjustments annotations are
downloaded whole into RAW at their repository paths, then checked: against the size and SHA-256 that
source_checksums.json and annotation_checksums.json pin for the repository's cases, against the SHA-256 (LFS) or
git blob id the Hub publishes for another case. Requires rasterio, pyproj, numpy and requests.

UAS RGB pixels remain native; geographic-degree crewed RGB is reprojected once to
its UAS UTM zone at GDAL's suggested output resolution. Provider alpha/nodata metadata determines a separate validity mask.
"""
import contextlib
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

REVISION = 'c3f5421e1167bb7e88a765e3afa38bebd9898479'
LISTING = f'https://huggingface.co/api/datasets/CRASAR/CRASAR-U-DROIDs/revision/{REVISION}?blobs=true'
URL = f'https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/resolve/{REVISION}/'


def centroid(p):
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    if abs(cross.sum()) < 1e-8:
        raise ValueError('Degenerate building polygon')
    return ((p + q) * cross[:, None]).sum(0) / (3 * cross.sum())


def header(path, width, height, channels, spacing, origin):
    text = ('ObjectType = Image\nNDims = 2\nBinaryData = True\nBinaryDataByteOrderMSB = False\n'
            'CompressedData = False\nTransformMatrix = 1 0 0 1\n'
            f'Offset = {origin[0]:.15g} {origin[1]:.15g}\n'
            f'ElementSpacing = {spacing[0]:.15g} {spacing[1]:.15g}\nDimSize = {width} {height}\n')
    if channels > 1:
        text += f'ElementNumberOfChannels = {channels}\n'
    path.write_bytes((text + 'ElementType = MET_UCHAR\nElementDataFile = LOCAL\n').encode())


def prepare(raw, annotations, out, pair):
    folder = out / pair['case']
    folder.mkdir(parents=True, exist_ok=True)
    with rasterio.open(raw / pair['uas']) as fixed:
        crs = fixed.crs
        if not crs.is_projected or crs.linear_units != 'metre':
            raise ValueError('The UAS reference must use projected metres')
        ref = (fixed.transform.c, fixed.transform.f)
    maps, metadata = [], []
    for side, key, ak in [('fixed', 'uas', 'uas_annotations'), ('moving', 'other', 'other_annotations')]:
        annpath = annotations / pair[ak]
        records = {x['building_id']: x for x in json.loads(annpath.read_text())}
        adjustments = np.asarray(json.loads(Path(str(annpath).replace('building_damage_assessment', 'building_alignment_adjustments')).read_text()), dtype=float)
        if adjustments.ndim != 3 or adjustments.shape[1:] != (2, 2) or not len(adjustments):
            raise ValueError('Missing independent human alignment adjustments')
        with contextlib.ExitStack() as stack:
            source = stack.enter_context(rasterio.open(raw / pair[key]))
            if source.count not in (3, 4) or set(source.dtypes) != {'uint8'}:
                raise ValueError('Expected RGB uint8, optionally with alpha')
            converter = Transformer.from_crs(source.crs, crs, always_xy=True)
            image = source
            if source.crs != crs:
                transform, width, height = calculate_default_transform(source.crs, crs, source.width, source.height, *source.bounds)
                image = stack.enter_context(WarpedVRT(source, crs=crs, transform=transform, width=width, height=height,
                                                      resampling=Resampling.bilinear, add_alpha=source.count == 3))
            t = image.transform
            if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
                raise ValueError('Expected north-up output grid')
            spacing = (t.a, -t.e)
            origin = (t.c + .5 * t.a - ref[0], ref[1] - t.f - .5 * t.e)
            image_path, mask_path = folder / f'{side}.mha', folder / f'{side}_mask.mha'
            header(image_path, image.width, image.height, 3, spacing, origin)
            header(mask_path, image.width, image.height, 1, spacing, origin)
            with image_path.open('ab') as rgb, mask_path.open('ab') as valid:
                for y in range(0, image.height, 128):
                    window = Window(0, y, image.width, min(128, image.height-y))
                    values = image.read([1, 2, 3], window=window)
                    rgb.write(np.moveaxis(values, 0, -1).tobytes())
                    valid.write((image.dataset_mask(window=window) > 0).astype('uint8').tobytes())
            points = {}
            for ident in pair['buildings']:
                row = records[ident]
                if row['label'] not in ('no damage', 'minor damage'):
                    continue
                poly = np.array([(x['x'], x['y']) for x in row['pixels']], dtype=float)
                center = centroid(poly)
                index = int(np.argmin(np.linalg.norm(adjustments[:, 0] - center, axis=1)))
                adjusted = center + adjustments[index, 1] - adjustments[index, 0]
                if np.any(adjusted < 0) or adjusted[0] >= source.width or adjusted[1] >= source.height:
                    continue
                sx, sy = source.transform * tuple(adjusted + .5)
                mx, my = converter.transform(sx, sy)
                col, line = (~t) * (mx, my)
                # Resulting voxel indices are centers, not PixelIsArea corners.
                voxel = np.array([col-.5, line-.5])
                if np.any(voxel < 0) or voxel[0] >= image.width or voxel[1] >= image.height:
                    continue
                if not image.dataset_mask(window=Window(int(col), int(line), 1, 1))[0, 0]:
                    continue
                points[ident] = {'voxel': voxel.tolist(), 'world': [mx-ref[0], ref[1]-my],
                                 'adjustment': index, 'source_pixel': adjusted.tolist()}
            maps.append(points)
            metadata.append({'side': side, 'source_crs': str(source.crs), 'output_crs': str(crs),
                             'source_transform': list(source.transform), 'output_transform': list(t),
                             'size': [image.width, image.height], 'spacing': spacing, 'origin': origin,
                             'reprojected': source.crs != crs, 'rgb_only': True})
    chosen, groups = [], set()
    for ident in sorted(set(maps[0]) & set(maps[1])):
        group = (maps[0][ident]['adjustment'], maps[1][ident]['adjustment'])
        if group not in groups:
            chosen.append(ident)
            groups.add(group)
    if len(chosen) < 10:
        raise ValueError(f'Only {len(chosen)} distinct adjustment-pair references survive')
    for side, points in zip(('fixed', 'moving'), maps):
        np.savetxt(folder / f'{side}_points.txt', [points[i]['voxel'] for i in chosen], fmt='%.12g')
    residual = np.array([maps[0][i]['world'] for i in chosen]) - np.array([maps[1][i]['world'] for i in chosen])
    provenance = {'case': pair['case'], 'reference_utm_corner': ref, 'images': metadata,
                  'selection': 'One lexicographically first building per distinct pair of nearest human corrections; no/minor damage in both views.',
                  'building_ids': chosen, 'points': [{s: m[i] for s, m in zip(('fixed', 'moving'), maps)} for i in chosen],
                  'initial_tre_m': float(np.linalg.norm(residual, axis=1).mean())}
    (folder / 'provenance.json').write_text(json.dumps(provenance, indent=1) + '\n')
    print(pair['case'], len(chosen), 'points', provenance['initial_tre_m'], 'metres', flush=True)


def fetch(raw, name, files, pinned):
    """raw/<name>, the repository's file at the revision pinned, downloaded once and checked."""
    path = raw / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + '.part')
        with _session().get(URL + name, stream=True, timeout=600) as reply, part.open('wb') as target:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 24):
                target.write(chunk)
        part.replace(path)
    size, entry = path.stat().st_size, files[name]
    with path.open('rb') as stream:
        if name in pinned:
            same = size == pinned[name]['bytes'] and hashlib.file_digest(stream, 'sha256').hexdigest() == pinned[name]['sha256']
        elif 'lfs' in entry:
            same = size == entry['size'] and hashlib.file_digest(stream, 'sha256').hexdigest() == entry['lfs']['sha256']
        else:
            same = hashlib.sha1(b'blob %d\0' % size + stream.read()).hexdigest() == entry['blobId']
    if not same:
        raise ValueError('Pinned source checksum mismatch: ' + name)
    return path


def nearest(area, others):
    """The crewed image nearest in date to the drone flight of the area."""
    def apart(other):
        taken = re.search(r'\.geo\.tif_(\d{8})', other)[1]
        digits = re.match(r'\d+', area)[0]
        flight = taken[:4] + (digits[4:8] if digits.startswith(taken[:4]) else digits[:4])
        return abs((datetime.datetime.strptime(flight, '%Y%m%d') - datetime.datetime.strptime(taken, '%Y%m%d')).days), other
    return min(others, key=apart)


if __name__ == '__main__':
    files = {row['rfilename']: row for row in _session().get(LISTING, timeout=300).json()['siblings']}
    areas = {}  # area: its UAS orthomosaic and crewed images
    for name in sorted(files):
        match = re.fullmatch(r'(test|train)/imagery/CREWED/(.+?)\.geo\.tif_\d{8}[a-z]?_RGB\.geo\.tif', name)
        if match and f'{match[1]}/imagery/UAS/{match[2]}.geo.tif' in files:
            areas.setdefault(match[2], (f'{match[1]}/imagery/UAS/{match[2]}.geo.tif', []))[1].append(name)
    if sys.argv[1] == '--pool':
        for area in areas:
            (Path(sys.argv[2]) / area).mkdir(parents=True, exist_ok=True)
        sys.exit()

    import numpy as np  # the pool needs none of these
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform
    from rasterio.windows import Window
    from pyproj import Transformer

    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    here = Path(__file__).resolve().parent
    selection = {pair['case']: pair for pair in json.loads((here / 'selection.json').read_text())}
    pinned = {row['file']: row for manifest in ('source_checksums.json', 'annotation_checksums.json')
              for row in json.loads((here / manifest).read_text())}
    info = json.loads((here / 'dataset.json').read_text())
    annotations = lambda image: re.sub(r'/imagery/(\w+)/(.+)', r'/annotations/\1/building_damage_assessment/\2.json', image)
    for case in sys.argv[3:] or info['cases'] + info['development']:
        if case not in areas:
            raise SystemExit(f'{case}: not an area of the pool (--pool)')
        uas, others = areas[case]
        other = nearest(case, others)
        pair = selection.get(case) or {'case': case, 'uas': uas, 'other': other, 'uas_annotations': annotations(uas),
                                       'other_annotations': annotations(other)}
        for key in ('uas', 'other', 'uas_annotations', 'other_annotations'):
            fetch(raw, pair[key], files, pinned)
            if key.endswith('annotations'):
                fetch(raw, pair[key].replace('building_damage_assessment', 'building_alignment_adjustments'), files, pinned)
        if 'buildings' not in pair:
            shared = [{row['building_id'] for row in json.loads((raw / pair[key]).read_text())} for key in ('uas_annotations', 'other_annotations')]
            pair['buildings'] = sorted(shared[0] & shared[1])
        prepare(raw, raw, out, pair)
