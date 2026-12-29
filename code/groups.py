from run import *
from rocks import rocks
from random import Random
# Same nine widths. Reset the cross-scale state at each group boundary.
def grouped(a,ws,limit,send,g):
 Y,N,Q=a.shape;Z=Q*8
 P,L,R,H,S=scan(a);ptr,e,F=pairs(P,L,R,Y)
 C=max(256,len(L)//8+S);B=max(256,len(L)//8+2*S+F)
 W=None;retry=0
 out=np.empty((len(ws),N-ws[0]+1,Z-ws[0]+1),np.uint8)
 batches=[np.array(ws[k:k+g],np.int64) for k in range(0,len(ws),g)]
 for y in range(limit):
  for wa in batches:
   if y+wa[0]>Y:break
   while True:
    if W is None:W=tightwork(N,Y,Z,P,L,ptr,e,H,S,F,True,C,B)
    code=line_x(y,N,Y,Z,wa,True,P,L,R,ptr,e,W,out)
    if code==0:break
    W=None;retry+=1
    if code==1:C*=2
    elif code==2:B*=2
    else:raise ValueError(code)
   for k,w in enumerate(wa):
    if y+w>Y:break
    send(int(w),y,np.packbits(out[k,:N-w+1,:Z-w+1],axis=1))
 return [[len(L),len(e),C,B,retry],[]]
def main():
 import run as core
 core.execute=lambda a,ws,limit,send,m,lab:grouped(a,ws,limit,send,int(m[1:]))
 ref={a['i']:a['checks'] for a in rows('confirm.jsonl') if a['k']==9}
 assert len(ref)==14
 fn='groups.jsonl';done={(a['i'],a['m'],a['rep']) for a in rows(fn)}
 rng=Random(19193);seq=rocks.copy();rng.shuffle(seq)
 for i in seq:
  order=['G1','G3','G9'];rng.shuffle(order)
  if all((i,m,r) in done for m in order for r in range(3)):continue
  for m in order:assert run(i,128,9,m,None)['checks']==ref[i]
  for rep in range(3):
   for j,m in enumerate(order[rep:]+order[:rep]):
    if (i,m,rep) in done:continue
    gc.collect();a=run(i,128,9,m,None);a.update(rep=rep,position=j)
    assert a['checks']==ref[i];log(fn,a)
if __name__=='__main__':main()
