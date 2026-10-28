"""python prepare.py RAW OUT [SCENARIO ...].
RAW/<scenario>/{bmode,meshes}/ retain members of that scenario's two source ZIPs.
Different source ZIPs reuse the internal mhd/ path: never extract them together.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import maximum_filter


def mesh(path):
    text = path.read_text()
    if text.splitlines()[2].strip() != 'ASCII':
        raise ValueError('Expected source ASCII VTK')
    match = re.search(r'POINTS\s+(\d+)\s+\w+\s+', text)
    points = np.fromstring(text[match.end():].split('CELLS')[0], sep=' ').reshape(int(match[1]), 3)
    topology = text.split('CELLS', 1)[1].split('POINT_DATA')[0].split('CELL_DATA')[0]
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite mesh points')
    return points, topology.split()


def prepare(raw, out, name, sources):
    rows = [x for x in sources if x['file'].startswith(name + '/')]
    for row in rows:
        with (raw / row['file']).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                raise ValueError('Source checksum mismatch: ' + row['file'])
    paths = {Path(x['file']).name: raw / x['file'] for x in rows}
    images, points, topology, valid = [], [], [], []
    for frame in [0, 10]:
        im = sitk.ReadImage(str(paths[f'frame{frame}.mhd']))
        p, t = mesh(paths[f'simu___{frame}.vtk'])
        ix = np.array([im.TransformPhysicalPointToContinuousIndex(tuple(v)) for v in p])
        inside = np.all((ix >= 0) & (ix <= np.array(im.GetSize()) - 1), axis=1)
        support = maximum_filter(sitk.GetArrayFromImage(im), size=3) > 0
        ij = np.rint(np.clip(ix, 0, np.array(im.GetSize()) - 1)).astype(int)
        inside &= support[ij[:, 2], ij[:, 1], ij[:, 0]]
        images.append(im); points.append(p); topology.append(t); valid.append(inside)
    if len(points[0]) != len(points[1]) or topology[0] != topology[1]:
        raise ValueError('Mesh vertex indexing/topology differs between frames')
    indices = np.flatnonzero(valid[0] & valid[1])
    if len(indices) < 100:
        raise ValueError('Insufficient mesh nodes visible in both source volumes')
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, image, p in zip(('fixed', 'moving'), images, points):
        sitk.WriteImage(image, str(folder / f'{side}.nii.gz'), True)
        # Layout stores physical coordinates: source mesh axes are Cartesian mm.
        np.savetxt(folder / f'{side}_points.txt', p[indices], fmt='%.9g')
    report = {'scenario': name, 'frames': [0, 10], 'mesh_vertices': len(points[0]),
              'retained_zero_based_vertex_ids': indices.tolist(),
              'selection': 'Inside both header grids and a nonzero 3x3x3 B-mode neighborhood in both frames.',
              'mean_displacement_mm': float(np.linalg.norm(points[0][indices]-points[1][indices], axis=1).mean())}
    (folder / 'provenance.json').write_text(json.dumps(report, indent=1) + '\n')
    print(name, len(indices), 'mesh correspondences', flush=True)


if __name__ == '__main__':
    here = Path(__file__).parent
    info = json.loads((here / 'dataset.json').read_text())
    if sys.argv[2] == '--pool':
        print('\n'.join(info['cases']))
    else:
        sources = json.loads((here / 'source_checksums.json').read_text())
        for name in sys.argv[3:] or info['cases']:
            if name not in info['cases']:
                raise ValueError('Unknown simulation scenario')
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), name, sources)
