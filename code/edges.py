"""Untimed tracing. Add a single count to both kernels and check unique edges after each width."""
from pathlib import Path
s=Path('tight.py').read_text()
s=s[s.index('@jit\ndef line_x'):s.index('def tight(a,')]
assert s.count('  prevw=w')==2 and s.count('S,out):')==2
s=s.replace('S,out):','S,out,recorded):').replace('  prevw=w','  recorded[k]=b\n  prevw=w')
Path('instrumented.py').write_text('from tight import *\n'+s)
import instrumented as it
from run import *
from rocks import rocks
import csv
def process(a,ws,limit,X):
 Y,N,_=a.shape
 P,L,R,H,S=scan(a);ptr,e,F=pairs(P,L,R,Y)
 C=max(256,len(L)//8+S);B=max(256,len(L)//8+2*S+F)
 W=None;wa=np.array(ws,np.int64)
 out=np.empty((len(ws),N-ws[0]+1,N-ws[0]+1),np.uint8)
 cross=(ptr[:,2]-ptr[:,1]).reshape(N,Y).sum(axis=0)
 c=np.r_[0,cross.cumsum()]
 counts=np.zeros((len(ws),6),dtype='i8')
 for y in range(limit):
  row=np.zeros(len(ws),'i8')
  while True:
   if W is None:W=tightwork(N,Y,N,P,L,ptr,e,H,S,F,X,C,B)
   code=(it.line_x if X else it.line_j)(y,N,Y,N,wa,X,P,L,R,ptr,e,W,out,row)
   if not code:break
   W=None
   if code==1:C*=2
   elif code==2:B*=2
   else:raise ValueError(code)
  prev=0;raw=0
  for j,w in enumerate(ws):
   if y+w>Y:break
   t=c[y+w]-c[y]
   assert 0<=row[j]<=t and 0<=prev<=raw<=t
   counts[j]+=[1,t,prev,t-raw,t-raw+prev,row[j]]
   prev=row[j];raw=t
 return counts
def main():
 with open('edge_counts.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('i k width origins raw_J old_unique added_raw total_X final_unique'.split())
  for i in rocks:
   for k in (1,3,5,9):
    ws=modes(k);cnt=np.zeros((k,6),dtype='i8')
    for ax in range(3):
     x=np.fromfile(inputs(i,128,ax),'u1').reshape(128,128,16)
     for y in range(0,97,48):
      use=[s for s in ws if y+s<=128]
      a=x[y:y+47+use[-1]]
      j,z=[process(a,use,min(48,97-y),mode) for mode in (False,True)]
      assert np.array_equal(j,z)
      cnt[:len(use)]+=z
    for s,v in zip(ws,cnt):
     assert v[0]==3*(129-s)
     w.writerow([i,k,s,*v])
   print(i,flush=True)
if __name__=='__main__':main()
