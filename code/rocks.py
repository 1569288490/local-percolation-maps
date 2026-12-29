from zipfile import ZipFile
import gzip,hashlib,time,json,re,csv,io
from pathlib import Path
import numpy as np
from data import inputs,layout
from run import sha
h={2007:'2c4bde49b3b21177fbb1183d2ee25734cc44a9cf7e4bc74adb6b14e5d3c84308',2015:'dc654580070a76fd1ff4cfaf923cb0ea061718aa58b1c0ad5ae019fd61317f19'}
rocks=['C1','C2']+['S'+str(k) for k in range(1,10)]+['Doddington','Estaillades','Ketton']
def get(name,n=128):
 yr=2007 if name in rocks[:11] else 2015
 z=Path('ImagesICPSC'+str(yr)+'.zip')
 assert sha(z)==h[yr];start=time.perf_counter()
 with ZipFile(z) as f:
  ids=[k for k in f.namelist() if k.endswith('.mhd') and k.split('/')[-1].split('_')[0].split('.')[0]==name]
  key,=ids
  head=f.read(key).decode('latin1')
  side=list(map(int,re.search('DimSize *=\\s*(\\d+\\s+\\d+\\s+\\d+)',head)[1].split()))
  assert len(set(side))==1 and 'MET_UCHAR' in head
  N=side[0];a=(N-n)//2;assert a>=0
  voxel=float(re.search(r'Element(?:Size|Spacing)\s*=\s*([\d.]+)',head)[1])
  ref=.132 if name=='Ketton' else float(re.search(r'Porosity\(%\)\s*([\d.]+)' if yr==2007 else r'effPorosity\s*=\s*([\d.]+)',head)[1])/(100 if yr==2007 else 1)
  raw=f.read(key[:-4]+'.raw.gz')
  out=np.empty((n,n,n),bool);zero=0;freq={}
  hh=hashlib.sha256()
  with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g:
   for y in range(0,N,10):
    b=g.read(10*N*N);hh.update(b)
    ar=np.frombuffer(b,'u1').reshape(10,N,N)
    zero+=b.count(b'\0')
    assert ar.max()<=1
    l,r=max(a,y),min(a+n,y+10)
    if l<r:out[l-a:r-a]=ar[l-y:r-y,a:a+n,a:a+n]==0
   assert g.read(1)==b''
 frac=zero/N**3
 print(name,N,voxel,round(ref,6),round(frac,6),round(out.mean(),6),flush=True)
 assert abs(frac-ref)<.02,(name,frac,ref)
 return out,dict(i=name,year=yr,rock='carbonate' if name in ('C1','C2','Estaillades','Ketton') else 'sandstone',file=key,N=N,voxel_um=voxel,lo=a,hi=a+n,reported=ref,zero_fraction=frac,phi=out.mean(),source=hh.hexdigest(),raw=hashlib.sha256(out.tobytes()).hexdigest(),decode_s=time.perf_counter()-start)
def main():
 meta=[]
 for name in rocks:
  x,m=get(name);p=time.perf_counter()
  for ax in range(3):np.packbits(x.transpose(layout(ax)),axis=2).tofile(inputs(name,len(x),ax))
  m.update(pack_s=time.perf_counter()-p)
  for ax in range(3):m['ax'+str(ax)]=sha(inputs(name,len(x),ax))
  meta.append(m)
 assert len({t['raw'] for t in meta})==len(rocks)==len({t['source'] for t in meta})
 with open('input.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=meta[0]);w.writeheader();w.writerows(meta)
if __name__=='__main__':main()
