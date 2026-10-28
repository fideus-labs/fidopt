"""python prepare.py RAW OUT [CASE ...]. RAW retains the eighteen source filenames from Zenodo 16396."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

def points(path,modality):
 text=path.read_text()
 if '# CoordinateSystem = 0' not in text:raise ValueError('Expected source RAS FCSV')
 result={}
 for row in csv.reader(line for line in text.splitlines() if line and not line.startswith('#')):
  name=row[11].split('-'+modality+'-',1)[1]
  if name in result:raise ValueError('Duplicate anatomical point name')
  result[name]=np.array(list(map(float,row[1:4])))*[-1,-1,1]
 return result

if __name__=='__main__':
 here=Path(__file__).parent;d=json.loads((here/'dataset.json').read_text());raw=Path(sys.argv[1])
 if sys.argv[2]=='--pool':print('\n'.join(d['cases']));raise SystemExit
 out=Path(sys.argv[2]);checks=json.loads((here/'source_checksums.json').read_text())
 for c in sys.argv[3:] or d['cases']:
  if c not in d['cases']:raise ValueError('Unknown patient')
  for row in checks:
   if row['file'].startswith(c+'-') or row['file'].startswith(c+'_'):
    if hashlib.file_digest((raw/row['file']).open('rb'),'sha256').hexdigest()!=row['sha256']:raise ValueError('Source checksum mismatch')
  coordinates=[points(raw/f'{c}-{mod}-fiducials.fcsv',mod) for mod in ['MR','US']];names=sorted(set(coordinates[0])&set(coordinates[1]));assert len(names)>=3;folder=out/c;folder.mkdir(parents=True,exist_ok=True)
  for side,stem,pts in [('fixed',c+'-MR',coordinates[0]),('moving',c+'_US_resampled',coordinates[1])]:
   image=sitk.ReadImage(str(raw/f'{stem}.nrrd'));labels=sitk.ReadImage(str(raw/f'{stem}-label.nrrd'))
   if not image.IsSameImageGeometryAs(labels):raise ValueError('Label geometry mismatch')
   if set(np.unique(sitk.GetArrayFromImage(labels)))!={0,1}:raise ValueError('Unexpected prostate IDs')
   pairs=np.array([pts[n] for n in names]);ix=np.array([image.TransformPhysicalPointToContinuousIndex(tuple(v)) for v in pairs]);assert np.all((ix>=0)&(ix<=np.array(image.GetSize())-1))
   sitk.WriteImage(image,str(folder/f'{side}.nii.gz'),True);sitk.WriteImage(labels,str(folder/f'{side}_labels.nii.gz'),True);np.savetxt(folder/f'{side}_points.txt',pairs,fmt='%.17g')
  (folder/'provenance.json').write_text(json.dumps({'case':c,'landmark_names_in_order':names,'source_coordinates':'RAS millimetres','output_coordinates':'LPS millimetres'},indent=1)+'\n');print(c,names,flush=True)
