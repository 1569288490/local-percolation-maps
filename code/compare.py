import numpy as np,sys,gc,hashlib,json,csv,itertools,random
from pathlib import Path
from time import perf_counter as now
from outside import direct,column,ccanswer,psanswer
import porespy as ps
from importlib.metadata import version
root=Path('.')
methods=['PS','Cube','Column','CCseed','TX','TJ','AX']
def table(f):return list(csv.DictReader(open(root/f)))
def names():return [r['i'] for r in table('input.csv')]
def load(p):return [json.loads(t) for t in Path(p).read_text().splitlines()] if Path(p).exists() else []
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(i,n,d):return (Path('.') if n==32 else root)/f'source_{i}_{n}_{d}.bin'
def src(i,n,d):return np.fromfile(fp(i,n,d),'u1').reshape(n,n,n//8)
def raw(i,n):return np.unpackbits(src(i,n,2),axis=-1).transpose(1,0,2).astype(bool,order='C')
def path(i,n,m,d,w):return Path(f"v20_{i}_{n}_{m}_{d}_{w}.bin")
def bfs(a):
 res=[]
 for d in range(3):
  v=a.swapaxes(d,0);seen=set();todo=[(0,x,y) for x,y in np.argwhere(v[0])]
  while todo:
   p=todo.pop()
   if p in seen:continue
   seen.add(p)
   if p[0]==len(v)-1:break
   for k in range(3):
    for delta in (-1,1):
     z=list(p);z[k]+=delta
     if 0<=z[k]<v.shape[k] and v[tuple(z)]:todo.append(tuple(z))
  res.append(int(any(p[0]==len(v)-1 for p in seen)))
 return res
def screen():
 assert ps.__version__=='3.0.2' and version('connected-components-3d')=='4.1.1'
 cases={str(j):np.unpackbits(np.uint8(j)).reshape(2,2,2).astype(bool) for j in range(256)}
 for d in range(3):
  x=np.zeros((5,5,5),bool);x[1,2,:2]=1;x[1,2,3:]=1;x[0,2,1:4]=1
  cases['bypass'+str(d)]=x.swapaxes(2,d)
  cases['cut'+str(d)]=x[1:].swapaxes(2,d)
  cases['line'+str(d)]=np.pad(np.ones((1,1,5),bool),((2,2),(2,2),(0,0))).swapaxes(2,d)
 diag=np.zeros((4,)*3,bool);diag[range(4),range(4),range(4)]=1
 cases['corner']=diag
 with open('semantics.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['case','BFS','PoreSpy','cc3d'])
  for name,a in cases.items():
   values=[''.join(str(int(t)) for t in fn(a)) for fn in (bfs,psanswer,ccanswer)]
   w.writerow([name,*values]);assert len(set(values))==1,(name,values)
 print('screen',len(cases),flush=True)
def produce(i,n,m,ws,execute=None,lab=None):
 gc.collect();start=now()
 paths={(d,w):path(i,n,m,d,w) for d in range(3) for w in ws}
 f={k:p.open('wb') for k,p in paths.items()};counts=dict.fromkeys(f,0)
 def send(d,w,y,t):
  k=d,w
  assert counts[k]==y and t.shape==(n+1-w,(n+8-w)//8)
  counts[k]+=1;f[k].write(t)
 if m=='Column':column(lambda d:src(i,n,d),ws,send)
 elif m in ('PS','Cube'):direct(lambda d:src(i,n,d),ws,send,psanswer if m=='PS' else ccanswer)
 else:
  for d in range(3):
   a=src(i,n,d)
   for y in range(0,n+1-min(ws),48):
    use=[w for w in ws if w+y<=n]
    execute(a[y:y+47+max(use)],use,min(48,n+1-y-min(use)),lambda w,p,t:send(d,w,y+p,t),m,lab)
 for (d,w),h in f.items():h.close();assert counts[d,w]==n+1-w
 dt=now()-start
 return dict(i=i,n=n,m=m,sec=dt,checks={f'{d}_{w}':sha(p) for (d,w),p in paths.items()})
def log(a,rep,file):
 a.update(rep=rep)
 with open(file,'a') as f:f.write(json.dumps(a)+'\n')
 print(a['n'],a['i'],a['m'],rep,round(a['sec'],4),flush=True)
def full():

 import run
 lab=run.library('CCseed')
 big=list(range(32,65,4));small=list(range(16,33,2))
 for i in names():
  x=raw(i,128)[48:80,48:80,48:80]
  for d in range(3):np.packbits(x.transpose((d+2)%3,(d+1)%3,d),axis=2).tofile(fp(i,32,d))
 for m in methods:produce('C1',32,m,[31,32],run.execute,lab)
 for i in ['S2','Estaillades']:
  if any(t['i']==i for t in load('columns.jsonl')):continue
  print('128 start',i,flush=True)
  a=produce(i,128,'Column',big)
  assert a['checks']=={r['axis']+'_'+r['w']:r['sha256'] for r in table('maps19.csv') if r['i']==i}
  log(a,0,'columns.jsonl')
 done={(a['i'],a['m'],a['rep']) for a in load('mini.jsonl')}
 rng=random.Random(2020)
 for i in names():
  order=methods.copy();rng.shuffle(order)
  ref=next((r['checks'] for r in load('mini.jsonl') if r['i']==i),None)
  for rep in [0,1]:
   for m in order[::1 if rep==0 else -1]:
    if (i,m,rep) in done:continue
    a=produce(i,32,m,small,run.execute,lab)
    if ref is None:ref=a['checks']
    assert a['checks']==ref,(i,m,rep)
    log(a,rep,'mini.jsonl')
def samples():
 with open('points20.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('i n w a b c PS'.split())
  for file in ('points.csv','extra_points.csv'):
   for (i,n),items in itertools.groupby(table(file),lambda t:(t['i'],int(t['n']))):
    x=raw(i,n)
    for p in items:
     b=int(p['w']);q=[int(p[t]) for t in 'abc']
     v=np.ascontiguousarray(x[tuple(slice(y,y+b) for y in q)])
     ans=''.join(str(int(k)) for k in psanswer(v))
     assert ans==''.join(p['axis'+str(d)] for d in range(3)),(i,q,b)
     w.writerow([i,n,b,*q,ans])
    print('sampled',i,n,flush=True)
if __name__=='__main__':
 screen();full()
 if '--large-samples' in sys.argv:samples()
