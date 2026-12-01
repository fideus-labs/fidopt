"""Synthetic cardiac cine MRI (Inria Epione): one folder a volunteer, frames 0 and 10 of its healthy simulation and the
model's mesh nodes inside both images.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the provider's 15 volunteers, v1 to v16 without v3, as source_checksums.json lists them. A volunteer's four
VTK files (two images, two meshes) are downloaded from
www-sop.inria.fr/asclepios/data/STRAUS/SyntheticMRI/vN/SyntheticData/Healthy/ to RAW/vN/ when they are not there, and
checked against the SHA-256 source_checksums.json pins. Needs requests.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session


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
        path = raw / row['file']
        if not path.exists():
            reply = _session().get(row['url'], timeout=600)
            reply.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(reply.content)
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                raise ValueError('Source checksum mismatch: ' + row['file'])
    paths = {Path(x['file']).name: raw / x['file'] for x in rows}
    images, points, topology, valid = [], [], [], []
    for frame in [0, 10]:
        im = sitk.ReadImage(str(paths[f'imageSYNTH_{frame:03}.vtk']))
        p, t = mesh(paths[f'meshSYNTH_{frame:03}.vtk'])
        ix = np.array([im.TransformPhysicalPointToContinuousIndex(tuple(v)) for v in p])
        inside = np.all((ix >= 0) & (ix <= np.array(im.GetSize()) - 1), axis=1)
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
              'selection': 'Inside both source image header grids.',
              'mean_displacement_mm': float(np.linalg.norm(points[0][indices]-points[1][indices], axis=1).mean())}
    (folder / 'provenance.json').write_text(json.dumps(report, indent=1) + '\n')
    print(name, len(indices), 'mesh correspondences', flush=True)


if __name__ == '__main__':
    here = Path(__file__).parent
    info = json.loads((here / 'dataset.json').read_text())
    sources = json.loads((here / 'source_checksums.json').read_text())
    volunteers = {x['file'].split('/')[0] for x in sources}
    if sys.argv[1] == '--pool':
        for name in volunteers:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        for name in sys.argv[3:] or info['cases'] + info['development']:
            if name not in volunteers:
                raise ValueError('Unknown volunteer')
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), name, sources)
