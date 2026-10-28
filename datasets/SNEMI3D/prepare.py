"""python prepare.py RAW OUT [CASE ...]. Extract image/{train,test}-input.tif from Zenodo 7142003 snemi.zip to RAW. The corpus builder adds the known deformation."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import SimpleITK as sitk

if __name__=='__main__':
 here=Path(__file__).parent;info=json.loads((here/'dataset.json').read_text());raw,out=map(Path,sys.argv[1:3]);names=sys.argv[3:] or info['cases']+info['development']
 if str(out)=='--pool':
  print('\n'.join(f'test_z{i:03}' for i in range(100)));raise SystemExit
 arrays={}
 for row in json.loads((here/'source_checksums.json').read_text()):
  f=raw/row['file']
  if hashlib.file_digest(f.open('rb'),'sha256').hexdigest()!=row['sha256']:raise ValueError('Source checksum mismatch')
  a=sitk.GetArrayFromImage(sitk.ReadImage(str(f)))
  if a.shape!=(100,1024,1024) or a.dtype!=np.uint8:raise ValueError('Unexpected source stack')
  arrays[row['file'].split('-')[0]]=a
 for name in names:
  if name not in info['cases']+info['development']:raise ValueError('Unknown selected section')
  split,index=name.split('_z');a=arrays[split][int(index)];im=sitk.GetImageFromArray(a);folder=out/name;folder.mkdir(parents=True,exist_ok=True)
  for side in ['fixed','moving']:sitk.WriteImage(im,str(folder/f'{side}.nii.gz'),True)
  seed=int.from_bytes(hashlib.sha256(f'2026:SNEMI3D:{name}:points'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed);points=rng.uniform(20,1003,size=(100,2));np.savetxt(folder/'landmarks.csv',points,delimiter=',',fmt='%.17g');print(name,flush=True)
