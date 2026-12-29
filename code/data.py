import gzip,hashlib,psutil,numpy as np,sys,json
from prepare import rocks,hashes
from pathlib import Path
from time import perf_counter as now
def inputs(i,n,axis):
 return Path(f'source_{i}_{n}_{axis}.bin')
def source(i):
 p=Path(rocks[i]+'.gz')

 return p
def layout(axis):return ((axis+2)%3,(axis+1)%3,axis) # y,x,z
def memory():
 m=psutil.Process().memory_info()
 return [(round(getattr(m,key)/1048576,3) if hasattr(m,key) else None) for key in ('rss','peak_wset','peak_pagefile')]
def make(i,n):
 t=now();p=source(i);hh=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):hh.update(chunk)
 assert hh.hexdigest()==hashes[i]
 side=1024 if i else 288
 assert n%16==0 and n<=side
 arrays=[np.empty((n,n,n//8),np.uint8) for _ in range(3)]
 count=0;rawhash=hashlib.sha256()
 with gzip.open(p,'rb') as f:
  for k in range(0,n,16):
   raw=np.frombuffer(f.read(16*side*side),'u1').reshape(16,side,side)[:,:n,:n]
   assert raw.max()<=1
   a=raw==0;count+=int(a.sum());rawhash.update(a.tobytes())
   for ax in range(3):
    d=layout(ax).index(0);index=[slice(None)]*3;div=8 if d==2 else 1
    index[d]=slice(k//div,(k+16)//div)
    arrays[ax][tuple(index)]=np.packbits(a.transpose(layout(ax)),axis=-1)
 inp=[]
 for ax,z in enumerate(arrays):
  z.tofile(inputs(i,n,ax));inp.append(hashlib.sha256(z).hexdigest())
 print(json.dumps(dict(i=i,n=n,porosity=count/n**3,raw=rawhash.hexdigest(),hashes=inp,seconds=now()-t,memory=memory())),flush=True)
if __name__=='__main__':make(*map(int,sys.argv[1:]))
