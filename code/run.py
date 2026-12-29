import sys,os,json,hashlib,gc,subprocess,time
from guard import auto
from seed import *
from data import inputs,layout,memory,Path,now
from external import library
def modes(k):return {1:[32],3:[32,48,64],5:[32,40,48,56,64],9:list(range(32,65,4)),0:[48]}[k]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hybrid(a,ws,limit,send,label):
 Y,n,_=a.shape;w=ws[0];wa=np.array(ws,np.int64)
 raw=np.ascontiguousarray(np.unpackbits(a,axis=2).transpose(1,0,2))
 batch=np.zeros((n,w+1,n),np.uint8)
 P,L,R,H,S=scan(a);ptr,e,F=pairs(P,L,R,Y)
 C=max(256,len(L)//8+S);B=max(256,len(L)//8+2*S+F)
 W=None;out=np.empty((len(wa),n-w+1,n-w+1),np.uint8);retry=0
 for y in range(limit):
  batch[:,:w,:]=raw[:,y:y+w,:]
  lab,K=label(batch.reshape(-1,n),4)
  while True:
   if W is None:W=tightwork(n,Y,n,P,L,ptr,e,H,S,F,True,C,B)
   code=line_seed(lab,K,y,n,Y,n,wa,True,P,L,R,ptr,e,W,out)
   if not code:break
   W=None;retry+=1
   if code==1:C*=2
   elif code==2:B*=2
   else:raise ValueError(code)
  del lab
  for k,s in enumerate(ws):
   if y+s<=Y:send(s,y,np.packbits(out[k,:n-s+1,:n-s+1],axis=1))
 return [len(L),len(e),C,B,retry]
def execute(a,ws,limit,send,m,lab):
 t=[]
 if m=='CCseed':v=hybrid(a,ws,limit,send,lab)
 elif m=='AX':v=auto(a,ws,limit,True,send,trace=t)
 else:
  assert m in ('TX','TJ')
  v=tight(a,ws,limit,m=='TX',send)
 return [v,t]
def warm(m,lab):
 for p in (0,.2):
  a=np.packbits(np.random.default_rng(191).random((64,64,64))<p,axis=2)
  execute(a,[32,48,64],16,lambda *a:None,m,lab)
def file(i,n,m,ax,w):return Path(f'map_{i}_{n}_{m}_{ax}_{w}.bits')
def run(i,n,k,m,lab):
 ws=modes(k);checks={};stats=[];start=now()
 for ax in range(3):
  paths={w:file(i,n,m,ax,w) for w in ws}
  dest={w:p.open('wb') for w,p in paths.items()}
  cnt={w:0 for w in ws}
  with inputs(i,n,ax).open('rb') as f:
   for y0 in range(0,n+1-ws[0],48):
    use=[w for w in ws if w+y0<=n];stop=min(n,y0+47+use[-1])
    f.seek(y0*n*n//8)
    a=np.fromfile(f,'u1',(stop-y0)*n*n//8).reshape(stop-y0,n,-1)
    def send(w,y,v):
     assert y0+y==cnt[w] and v.shape==(n+1-w,(n+8-w)//8)
     dest[w].write(v);cnt[w]+=1
    stats.append(execute(a,use,min(48,n+1-y0-ws[0]),send,m,lab));del a
  for w,f in dest.items():f.close();assert cnt[w]==n+1-w
 dt=now()-start;peak=memory()
 for ax in range(3):
  for w in ws:checks[f'{ax}_{w}']=sha(file(i,n,m,ax,w))
 return dict(i=i,n=n,k=k,m=m,sec=dt,peak=peak,checks=checks,bands=stats)
def rows(fn):return [json.loads(t) for t in Path(fn).read_text().splitlines()] if Path(fn).exists() else []
def log(fn,r):
 with open(fn,'a') as f:f.write(json.dumps(r)+'\n')
 print(r['i'],r['n'],r['k'],r['m'],r['rep'],round(r['sec'],5),r['peak'][1:],flush=True)
def main():
 if len(sys.argv)>1:
  m=sys.argv[1];lab=library(m) if m=='CCseed' else None
  warm(m,lab);gc.collect();base=memory()
  a=run(2,512,9,m,lab);a['base']=base;print(json.dumps(a));return
 old={0:{'checks':rows('../records/scale.jsonl')[0]['checks']}}
 done={(a['m'],a['rep']) for a in rows('scale.jsonl')}
 for rep in range(2):
  for m in ['CCseed','TJ','AX','TX'][::1 if not rep else -1]:
   if (m,rep) in done:continue
   print('Start',m,rep,time.ctime(),flush=True)
   a=json.loads(subprocess.check_output([sys.executable,'run.py',m]))
   assert all(a['checks']==r['checks'] for r in old.values())
   a['rep']=rep;log('scale.jsonl',a)
if __name__=='__main__':main()
