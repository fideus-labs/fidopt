"""CLEM-Reg: one folder a specimen, its Airyscan volume from BioStudies and its electron microscopy volume from EMPIAR.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the two specimens. Requires czifile>=2026.8.16, tifffile, imagecodecs, NumPy, SimpleITK and requests. RAW
holds pinned CZI/TIFF images and the original BigWarp CSVs (source_checksums.json), each downloaded whole when it is not
there (3.8 GB in all) and checked against its SHA-256. Every active landmark pair is written; the starting transform is
computed by fidopt build from the intensities (dataset.json, "alignment"), not from the points."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fetch import _session

CASES={'S-BSST707':'10819','S-BSST1075':'11537'}
BIOSTUDIES='https://www.ebi.ac.uk/biostudies/files/'
LANDMARKS={'S-BSST707':'EM04468_2_8T_landmarks_4%20local.csv','S-BSST1075':'landmarks.csv'}  # the CSVs on BioStudies

def download(path,url):
 part=path.with_name(path.name+'.part');path.parent.mkdir(parents=True,exist_ok=True)
 with _session().get(url,stream=True,timeout=600) as reply,part.open('wb') as out:
  reply.raise_for_status()
  for chunk in reply.iter_content(1<<24):out.write(chunk)
 part.replace(path)

def prepare(raw,out,name,here):
 import czifile,tifffile
 checks={x['file']:x for x in json.loads((here/'source_checksums.json').read_text())};files=[name+'.czi','EMPIAR-'+CASES[name]+'.tif',name+'-landmarks.csv']
 for file in files:
  path=raw/file
  if not path.exists():download(path,checks[file].get('url') or BIOSTUDIES+name+'/'+LANDMARKS[name])
  if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=checks[file]['sha256']:raise ValueError('Source checksum mismatch: '+file)
 rows=list(csv.reader((raw/files[2]).open()));active=[row for row in rows if row[1].lower()=='true'];coords=np.array([[float(v) for v in row[2:8]] for row in active]);assert np.isfinite(coords).all();moving,fixed=coords[:,:3],coords[:,3:]
 # BigWarp serializes moving xyz followed by target xyz in calibrated image coordinates.
 with czifile.CziFile(raw/files[0]) as z:
  if len(z.scenes)!=1:raise ValueError('Expected one microscopy scene')
  scene=z.scenes[0]
  if scene.dims!=('C','Z','Y','X') or any(scene.coord_units[k]!='meter' for k in ['X','Y','Z']):raise ValueError('Unexpected CZI axes or physical units')
  channels=list(scene.channels);selected=[i for i,k in enumerate(channels) if 'mitotracker' in str(scene.channels[k]).lower()]
  if len(selected)!=1:raise ValueError('MitoTracker channel is ambiguous')
  lm=z.asarray(C=selected[0],maxworkers=2);lmspacing=np.array([scene.coord_scales[k]*1e6 for k in ['X','Y','Z']]);channel=channels[selected[0]]
  # Bio-Formats Calibrator creates a fresh ImageJ Calibration with zero origin.
  # CZI tile starts describe storage positions, not the ImagePlus landmark origin.
  starts=tuple(scene.start);expected=(0,0,12,12) if name=='S-BSST1075' else (0,0,0,0)
  if starts!=expected:raise ValueError('Unexpected pinned CZI storage start')
  lm_offsets={k:float(scene.coord_offsets.get(k,0))*1e6 for k in ['X','Y','Z']}
 with tifffile.TiffFile(raw/files[1]) as t:
  if t.series[0].axes!='ZYX':raise ValueError('Expected EM z,y,x stack')
  meta=t.imagej_metadata or {};unit=str(meta.get('unit','')).replace('\\u00B5','µ').replace('\\\\u00B5','µ')
  if unit not in ['µm','um','micron','microns']:raise ValueError('Unrecognized calibrated ImageJ unit: '+unit)
  tags=t.pages[0].tags;emspacing=np.array([tags[k].value[1]/tags[k].value[0] for k in ['XResolution','YResolution']]+[float(meta['spacing'])]);origin=-np.array([float(meta.get(k,0)) for k in ['xorigin','yorigin','zorigin']])*emspacing
  if np.any(origin):raise ValueError('Nonzero ImageJ origin needs explicit coordinate validation')
  em=t.asarray()
 for a,points,spacing in [(lm,moving,lmspacing),(em,fixed,emspacing)]:
  ix=points/spacing
  if not np.all((ix>=0)&(ix<=np.array(a.shape[::-1])-1)):raise ValueError('Active landmarks leave the calibrated image grid')
 scored=np.arange(len(active))
 folder=out/name;folder.mkdir(parents=True,exist_ok=True)
 for side,array,spacing,points in [('fixed',em,emspacing,fixed),('moving',lm,lmspacing,moving)]:
  image=sitk.GetImageFromArray(array);image.SetSpacing(spacing.tolist());sitk.WriteImage(image,str(folder/f'{side}.mha'),False);np.savetxt(folder/f'{side}_points.txt',points[scored],fmt='%.17g')
 info={'case':name,'empiar':CASES[name],'mitotracker_channel':channel,'lm_spacing_um':lmspacing.tolist(),'czi_storage_offsets_um':lm_offsets,'landmark_origin':'ImageJ local zero origin (Bio-Formats Calibrator); storage offsets are not stage coordinates','em_spacing_um':emspacing.tolist(),'total_csv_rows':len(rows),'active_landmarks':len(active),'inactive_source_names':[row[0] for row in rows if row[1].lower()!='true'],'scored_names':[active[i][0] for i in scored]}
 (folder/'provenance.json').write_text(json.dumps(info,indent=1)+'\n');print(name,len(scored),'landmark pairs',flush=True)

if __name__=='__main__':
 here=Path(__file__).parent
 if sys.argv[1]=='--pool':
  for name in CASES:(Path(sys.argv[2])/name).mkdir(parents=True,exist_ok=True)
  raise SystemExit
 info=json.loads((here/'dataset.json').read_text())
 for name in sys.argv[3:] or info['cases']+info['development']:
  if name not in CASES:raise ValueError('Unknown microscopy pair')
  prepare(Path(sys.argv[1]),Path(sys.argv[2]),name,here)
