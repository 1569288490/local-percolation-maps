"""Independent raw-data checks. Prepares point references and checks packed storage without calling the solver."""
import csv,gzip,zipfile,hashlib,sys,io
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

import cc3d
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(meta):
 name=meta['i'];N=int(meta['N']);lo=int(meta['lo']);hi=int(meta['hi'])
 with zipfile.ZipFile('ImagesICPSC'+meta['year']+'.zip') as f:
  with gzip.GzipFile(fileobj=io.BytesIO(f.read(meta['file'].replace('.mhd','.raw.gz')))) as g:
   g.seek(lo*N*N)
   block=np.frombuffer(g.read((hi-lo)*N*N),'u1').reshape(hi-lo,N,N)
 x=(block[:,lo:hi,lo:hi]==0)
 assert sha(x.tobytes())==meta['raw']
 return x
def grosmont():
 p=Path('grosmont-vsg.gz')

 assert sha(p.read_bytes())=='20b8b8f69739f91609929b536065d312195151d2f4ef7480ff18ca52f6da7fe2'
 x=np.empty((512,512,512),bool)
 with gzip.open(p,'rb') as f:
  for z in range(0,512,16):x[z:z+16]=np.frombuffer(f.read(16*1024**2),'u1').reshape(16,1024,1024)[:,:512,:512]==0
 return x
def checkinputs(i,x):
 for ax,perm in enumerate(((2,1,0),(0,2,1),(1,0,2))):
  p=Path(f'source_{i}_{len(x)}_{ax}.bin')
  assert np.packbits(x.transpose(perm),axis=-1).tobytes()==p.read_bytes()
def reference(x,p,w):
 a,b,c=p
 u=x[a:a+w,b:b+w,c:c+w]
 lab,num=ndi.label(u,structure=ndi.generate_binary_structure(3,1))
 ans=[]
 for d in range(3):
  left=lab.take(0,d);right=lab.take(-1,d)
  f=np.zeros(num+1,bool);f[left]=True;f[0]=False
  ans.append(int(np.any(f[right])))
 return ans
def point(i,x,writer):
 n=len(x);rng=np.random.default_rng(1919201+sum(map(ord,str(i))))
 for w in range(32,65,4):
  q=n+1-w
  corners={(a,b,c) for a in (0,q-1) for b in (0,q-1) for c in (0,q-1)}
  spots={tuple(p) for p in rng.integers(0,q,(24,3))}|corners
  for k in range(48,q,48):
   for b in [k-1,k]:
    for d in range(3):
     p=[q//2]*3;p[d]=b;spots.add(tuple(p))
  for p in sorted(spots):writer.writerow([i,n,w,*p,*reference(x,p,w)])
def prism(i,x,writer):
 # cc3d 3-D six-neighbour labels on a full column. No project graph functions.
 rng=np.random.default_rng(1996);n=len(x)
 for ax,perm in enumerate(((2,1,0),(0,2,1),(1,0,2))):
  v=x.transpose(perm)
  for w in range(32,65,4):
   q=n+1-w
   pairs=[(0,0),(q-1,q-1)]+list(map(tuple,rng.integers(0,q,(14,2))))
   for y,b in pairs:
    a=np.ascontiguousarray(v[y:y+w,b:b+w,:])
    lab,k=cc3d.connected_components(a,connectivity=6,binary_image=True,return_N=True,out_dtype=np.uint32)
    # Compare endpoints for all offsets using first/last slices reached by each label.
    bounds=ndi.find_objects(lab,max_label=k)
    vec=np.zeros(q,'u1')
    for sl in bounds:
     if sl is None:continue
     z=sl[2];vec[z.start:max(z.start,z.stop-w+1)]=1
    writer.writerow([i,n,w,ax,y,b,q,np.packbits(vec).tobytes().hex()])
def main():
 with open('points.csv','w',newline='') as f,open('prisms.csv','w',newline='') as g:
  w=csv.writer(f);w.writerow('i n w a b c axis0 axis1 axis2'.split())
  r=csv.writer(g);r.writerow('i n w axis y x length bits'.split())
  for meta in csv.DictReader(open('input.csv')):
   i=meta['i'];x=raw(meta);checkinputs(i,x);point(i,x,w);print(i,flush=True)
  x=grosmont();checkinputs(2,x);point(2,x,w);prism(2,x,r)
if __name__=='__main__':main()
