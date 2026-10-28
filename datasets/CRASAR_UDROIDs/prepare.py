"""python prepare.py RAW ANNOTATIONS OUT [CASE ...]. Requires rasterio, pyproj, numpy.
RAW and ANNOTATIONS retain the pinned Hugging Face repository relative paths.
UAS RGB pixels remain native; geographic-degree crewed RGB is reprojected once to
its UAS UTM zone at GDAL's suggested output resolution. Provider alpha/nodata metadata determines a separate validity mask.
"""
import contextlib
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window
from pyproj import Transformer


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


if __name__ == '__main__':
    selection = json.loads(Path(__file__).with_name('selection.json').read_text())
    wanted = sys.argv[4:]
    if any(c not in {p['case'] for p in selection} for c in wanted):
        raise ValueError('Unknown case')
    for pair in selection:
        if not wanted or pair['case'] in wanted:
            image_names = {pair['uas'], pair['other']}
            annotation_names = {pair['uas_annotations'], pair['other_annotations']}
            annotation_names |= {n.replace('building_damage_assessment', 'building_alignment_adjustments') for n in list(annotation_names)}
            for manifest, base, names in [('source_checksums.json', Path(sys.argv[1]), image_names), ('annotation_checksums.json', Path(sys.argv[2]), annotation_names)]:
                rows = {row['file']: row for row in json.loads(Path(__file__).with_name(manifest).read_text())}
                for name in sorted(names):
                    path = base / name
                    if path.stat().st_size != rows[name]['bytes'] or hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() != rows[name]['sha256']:
                        raise ValueError('Pinned source checksum mismatch: ' + name)
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), pair)
