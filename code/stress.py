import numpy as np,csv,hashlib,json
from numba import njit
from pathlib import Path
import guard,tight,forest,matched
@njit(cache=True)
def oracle(a,w):
 # explicit BFS in each cube, input order (y,x,z)
 n=len(a);m=n-w+1;out=np.zeros((m,m,m),'u1')
 seen=np.zeros(a.shape,np.int32);queue=np.empty((w**3,3),np.int32);epoch=0
 for y in range(m):
  for x in range(m):
   for z in range(m):
    tail=0;epoch+=1
    for j in range(y,y+w):
     for i in range(x,x+w):
      if a[j,i,z]:
       seen[j,i,z]=epoch;queue[tail,0]=j;queue[tail,1]=i;queue[tail,2]=z;tail+=1
    head=0
    while head<tail:
     j,i,k=queue[head,0],queue[head,1],queue[head,2];head+=1
     if k==z+w-1:out[y,x,z]=1;break
     for d in range(6):
      b=j+(d==0)-(d==1);c=i+(d==2)-(d==3);e=k+(d==4)-(d==5)
      if b<y or c<x or e<z or b>=y+w or c>=x+w or e>=z+w:continue
      if a[b,c,e] and seen[b,c,e]!=epoch:
       seen[b,c,e]=epoch;queue[tail,0]=b;queue[tail,1]=c;queue[tail,2]=e;tail+=1
 return out
def cases():
 for i in range(256):
  a=np.zeros((8,)*3,np.uint8)
  a[2:4,3:5,4:6]=np.unpackbits(np.uint8(i)).reshape(2,2,2)
  yield 'embed'+str(i),a
 for n in (8,16,24):
  j,i,k=np.indices((n,)*3)
  for tag,a in [('empty',j<0),('solid',j>=0),('chess',(j+i+k)%2==0),('stripe',(j+k)%2==0),('cycle',np.where(i%2==0,j%2==0,k%2==0)),('diag',j==k),('link',(j==k)|(k==n//2)),('late',((j+k)%2==0)&(j>=n//2))]:
   yield tag+str(n),a.astype('u1')
  for s,p in enumerate([.07,.27,.34,.65]):
   yield 'random'+str(n)+'_'+str(s),(np.random.default_rng(2203+n*10+s).random(j.shape)<p).astype('u1')
def run(a,ws,method,ref):
 n=len(a);p=np.packbits(a,axis=2)
 calls=[];alloc=[];writes={w:[] for w in ws}
 def send(w,y,b):
  assert len(writes[w])==y
  assert np.array_equal(b,ref[w][y]),(w,y,method)
  writes[w].append(y)
 if method in ['X*','J*','F']:
  if method=='F':forest.forest(p,ws,n,True,send)
  else:matched.control(p,ws,n,method=='X*',send)
 else:
  mod=guard if method=='AX' else tight
  orig=mod.tightwork;lj=mod.line_j;lx=mod.line_x
  def allocfn(X,Y,Z,P,L,ptr,e,H,S,F,use,C,B):
   a1=orig(X,Y,Z,P,L,ptr,e,H,S,F,use,C,B)
   d=sum(v.nbytes for v in a1)
   w0=4*(4*(X+1)+7*C+Z)
   j=w0+4*(4*S+3*B+len(L));x=w0+4*(5*S+5*B+X*H)
   assert d==(x if use else j)
   if method=='AX':assert d==min(x,j)
   alloc.append([C,B,int(use),d])
   return a1
  def wrapper(f):
   def call(*a):
    status=f(*a);calls.append([int(a[0]),int(status)])
    return status
   return call
  mod.tightwork=allocfn;mod.line_x=wrapper(lx);mod.line_j=wrapper(lj)
  try:
   f=mod.auto if method=='AX' else mod.tight
   f(p,ws,n,method!='TJ',send)
  finally:mod.tightwork=orig;mod.line_x=lx;mod.line_j=lj
 assert all(len(writes[w])==n-w+1 for w in ws)
 return calls,alloc
def main():
 with open('stress.jsonl','w') as f:
  for tag,v in cases():
   n=len(v);ws=list(range(1,9)) if n==8 else [1,2,3,5,8,9,n-1,n]
   for d in range(3):
    a=np.ascontiguousarray(v.transpose((d+2)%3,(d+1)%3,d))
    ref={w:np.packbits(oracle(a,w),axis=2)for w in ws}
    res={m:run(a,ws,m,ref) for m in ['TX','TJ','AX','F','J*','X*']}
    c,x=res['TX'];j=res['TJ'][1];u=res['AX'][1]
    assert all(res[m][0]==c and [t[:2]for t in res[m][1]]==[t[:2]for t in x] for m in ('TJ','AX'))
    assert u[-1][3]==min(x[-1][3],j[-1][3]) and len(u)<=9
    assert all(t[2]>=s[2]for t,s in zip(u,u[1:]))
    assert sum(k==1 for y,k in c)<=3 and sum(k==2 for y,k in c)<=5
    f.write(json.dumps(dict(case=tag,d=d,n=n,ws=ws,outputs=sum((n+1-w)**3 for w in ws),calls=c,tx=x,tj=j,ax=u,bfs=hashlib.sha256(b''.join(h.tobytes() for h in ref.values())).hexdigest()))+'\n')
 print('stress passed')
if __name__=='__main__':main()
