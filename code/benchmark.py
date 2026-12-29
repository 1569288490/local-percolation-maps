import run as r,matched as m,csv,random,sys,gc,json,hashlib,platform,numba
from pathlib import Path
import numpy as np
def f(n):return list(csv.DictReader(open(n+'.csv')))
def inp(i,n,a):
 p=r.inputs(i,n,a)
 return p
# Use the existing input layout but write only in this directory.
original=r.inputs
def load(i,n,a):
 p=original(i,n,a)
 return p
r.inputs=load
old=r.execute
def call(a,ws,limit,send,name,label):
 if name in ('J*','X*'):return [m.control(a,ws,limit,name=='X*',send),[]]
 return old(a,ws,limit,send,name,label)
r.execute=call
outfile=r.file
r.file=lambda i,n,name,ax,w:outfile('latest',n,'result',ax,w)
def main():
 meta=f('input');rng=random.Random(2201);rng.shuffle(meta)
 checks={(t['i'],t['axis']+'_'+t['w']):t['sha256'] for t in f('maps19') if int(t['n'])==128}
 for a in meta:
  for d in range(3):assert a['ax'+str(d)]==r.sha(load(a['i'],128,d))
 names=['J*','X*','TJ','TX']
 for n in names:r.warm(n,None)
 assert len(m.one_line.signatures)==1
 print(sys.version,platform.platform(),np.__version__,numba.__version__,m.one_line.signatures,flush=True)
 def go(i,n):
  u=r.run(i,128,9,n,None)
  assert len(u['checks'])==27 and all(checks[i,k]==v for k,v in u['checks'].items())
  return u
 for a in meta:
  i=a['i'];order=names[:];rng.shuffle(order)
  for rep in [-1,0,1,2,3]:
   for j,n in enumerate(order[max(rep,0):]+order[:max(rep,0)]):
    gc.collect()
    u=go(i,n);u.update(rep=rep,position=j)
    with open('matched.jsonl','a') as g:g.write(json.dumps(u)+'\n')
  print(i,flush=True)
if __name__=='__main__':main()
