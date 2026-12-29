from trial import *
from measure import load
from concurrent.futures import ProcessPoolExecutor
def test(i):
 out=Path('fields')/(i+'.json')
 if out.exists():return i
 rec=[]
 a=old(i);_,g0=load(i,'base')
 for k in ['minus','plus']:
  pool=np.flatnonzero(perturb(a,i,'erode' if k=='minus' else 'dilate')!=a)
  count=min(len(pool),round(a.sum()*.05))
  for rep in range(5):
   seed=int(hashlib.sha256(f'v24-field:{i}:{k}:{rep}'.encode()).hexdigest()[:12],16)
   noise=np.random.default_rng(seed).standard_normal(a.shape)
   for mode in ['iid','smooth']:
    u=noise if mode=='iid' else ndi.gaussian_filter(noise,sigma=2,mode='reflect',truncate=4)
    v=u.ravel()[pool]
    ids=pool[np.argpartition(v,-count)[-count:]]
    x=a.copy();x.flat[ids]=(k=='plus');assert np.count_nonzero(x!=a)==count
    g={}
    for d in range(3):np.packbits(x.transpose(layout(d)),axis=-1).tofile(bm.original('sim'+i,128,d))
    r.file=lambda _,n,name,d,w:bm.outfile(i,n,'field',d,w)
    y=r.run('sim'+i,128,9,'X*',None)
    for d,w in g0:
     q=129-w
     raw=np.fromfile(r.file(i,128,'X*',d,w),'u1').reshape(q,q,-1)
     z=np.unpackbits(raw,axis=2)
     assert not z[:,:,q:].any()
     g[d,w]=z[:,:,:q].astype(bool)
    loss=sum(np.count_nonzero(g0[h]&~g[h])for h in g)
    gain=sum(np.count_nonzero(~g0[h]&g[h])for h in g)
    assert (loss==0 if k=='plus' else gain==0)
    rec.append(dict(sample=i,side=k,rep=rep,pattern=mode,seed=seed,count=count,flips=gain+loss,mask=hashlib.sha256(x.tobytes()).hexdigest(),hashes=y['checks'],flags=check(x,g)))
 out.write_text(json.dumps(rec))
 return i
if __name__=='__main__':
 Path('fields').mkdir(exist_ok=True)
 with ProcessPoolExecutor(max_workers=4)as pool:
  for i in pool.map(test,[s['i']for s in bm.f('input')]):print(i,flush=True)


