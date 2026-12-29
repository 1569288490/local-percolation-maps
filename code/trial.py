from pathlib import Path
import sys,hashlib,random,csv,json,gc,time
import numpy as np
from scipy import ndimage as ndi
import benchmark as bm
r=bm.r
from data import layout
modes=['base','minus','plus','erode','dilate']
def old(i):
 row=next(t for t in bm.f('input') if t['i']==i)
 p=bm.load(i,128,2)
 assert r.sha(p)==row['ax2']
 return np.unpackbits(np.fromfile(p,'u1')).reshape(128,128,128).transpose(1,0,2).copy().astype(bool)
def perturb(x,i,kind):
 if kind=='base':return x
 add=kind in ['plus','dilate']
 region=x if add else ~x
 band=ndi.binary_dilation(region,structure=ndi.generate_binary_structure(3,1),border_value=0)&~region
 ids=np.flatnonzero(band)
 if kind in ['plus','minus']:
  rng=np.random.default_rng(int(hashlib.sha256(('v24:'+i+kind).encode()).hexdigest()[:12],16))
  ids=rng.choice(ids,min(len(ids),round(x.sum()*.05)),replace=False)
 y=x.copy();y.flat[ids]=add
 return y
def check(x,gs):
 rng=np.random.default_rng(2408);flags=[]
 for w in r.modes(9):
  q=129-w
  for pt in [[0]*3,[q-1]*3,[q//2]*3,*rng.integers(0,q,(5,3))]:
   v=x[tuple(slice(j,j+w)for j in pt)]
   lab,k=ndi.label(v,structure=ndi.generate_binary_structure(3,1))
   for d in range(3):
    z=np.swapaxes(lab,d,0)
    value=bool(np.any(np.intersect1d(z[0],z[-1])))
    assert value==gs[d,w][tuple(pt[j]for j in layout(d))],(pt,d,w)
    flags.append(value)
 return ''.join(str(int(b))for b in flags)
def main():
 root=Path('maps');root.mkdir(exist_ok=True)
 scope=sys.argv[1];names=[t['i'] for t in bm.f('input')] if scope=='old' else sys.argv[2:]
 ref={(t['i'],t['axis']+'_'+t['w']):t['sha256']for t in bm.f('maps19') if t['n']=='128'}
 cases=[(i,k)for i in names for k in (modes if scope=='old' else ['base'])]
 random.Random(2411).shuffle(cases)
 for m in ['J*','X*']:r.warm(m,None)
 for i,k in cases:
  tag=i+'_'+k;out=root/(tag+'.json')
  if out.exists():continue
  a=old(i) if scope=='old' else np.load('source_'+i+'.npy').astype(bool)
  assert a.shape==(128,128,128)
  x=perturb(a,i,k)
  inputs=[]
  for d in range(3):
   p=bm.original('temp',128,d)
   np.packbits(x.transpose(layout(d)),axis=-1).tofile(p)
   inputs.append(r.sha(p))
  order=['J*','X*']
  if int(hashlib.sha256(tag.encode()).hexdigest()[:4],16)%2:order.reverse()
  timings=[];checks=None;bands=None
  for rep in [-1,0,1,2,3]:
   for m in order[::1 if rep in [-1,0,2] else -1]:
    gc.collect();v=r.run('temp',128,9,m,None)
    if checks==None:checks=v['checks'];bands=v['bands']
    assert checks==v['checks'] and bands==v['bands'] and len(checks)==27
    if scope=='old' and k=='base':assert all(ref[i,f]==h for f,h in checks.items())
    timings.append([rep,m,v['sec']])
  assert len(bm.m.one_line.signatures)==1
  g={}
  for d in range(3):
   for w in r.modes(9):
    p=r.file('temp',128,'J*',d,w);b=p.read_bytes()
    (root/f'{tag}_{d}_{w}.bits').write_bytes(b)
    q=129-w;tmp=np.unpackbits(np.frombuffer(b,'u1').reshape(q,q,-1),axis=-1)
    assert not tmp[:,:,q:].any()
    g[d,w]=tmp[:,:,:q]
  flags=check(x,g)
  rec=dict(sample=i,scope=scope,condition=k,inputs=inputs,hashes=checks,bands=bands,times=timings,flags=flags,phi=int(x.sum()),changed=int((a!=x).sum()))
  out.write_text(json.dumps(rec))
  print(time.ctime(),tag,flush=True)
if __name__=='__main__':main()
