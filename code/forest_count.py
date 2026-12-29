from tight import *
@jit
def line_count(y,X,Y,Z,ws,reuse,P,L,R,ptr,e,S,out,cnt):
 reuse=True
 st,et,low,high,edges,heads,links,uf,ids,border,remap,h=S
 q=heads[0];t=heads[1];u2=heads[2]
 p=uf[0];l=uf[1];r=uf[2]
 size=len(p)
 prevw=0
 for k in range(len(ws)):
  w=ws[k]
  if y+w>Y:break
  a=k%2;o=1-a
  edge=edges[a if reuse else 0]
  oldedge=edges[o if reuse else 0]
  n=0;b=0;otheroff=0
  past=0
  for x in range(X):
   idx=remap[x%2];last=remap[1-x%2]
   i=x*Y+y;lo=P[i];mid=P[i+prevw];end=P[i+w]
   oldstart=st[o,x] if prevw else 0
   c=st[o,x+1]-oldstart if prevw else 0
   # Rebuild only one slice of the forest. Earlier components are virtual roots.
   for j in range(c):
    p[j]=-1;l[j]=low[o,oldstart+j];r[j]=high[o,oldstart+j]
   for j in range(mid,end):
    z=c+j-mid;p[z]=-1;l[z]=L[j];r[z]=R[j]
   # Last old row touches the first new one, other added contacts are local.
   if prevw:
    row=i+prevw
    for j in range(ptr[row,0],ptr[row,1]):
     v=border[x,e[j,1]] if reuse else ids[P[row-1]+e[j,1]]-oldstart
     merge(p,l,r,c+e[j,0],v)
   for row in range(i+prevw+1,i+w):
    d1=c+P[row]-mid;d2=c+P[row-1]-mid
    for j in range(ptr[row,0],ptr[row,1]):merge(p,l,r,d1+e[j,0],d2+e[j,1])
   if n+c+end-mid>len(q):return 1
   start=n
   for j in range(c+end-mid):
    if p[j]<0:
     idx[j]=n;low[a,n]=l[j];high[a,n]=r[j];n+=1
   st[a,x+1]=n
   for j in range(c+end-mid):
    if p[j]>=0:idx[j]=idx[root(p,j)]
   if reuse:
    off=c-mid
    for j in range(P[i+w-1],end):border[x,j-P[i+w-1]]=idx[c+j-mid]-start
   else:
    off=0
    for j in range(lo,mid):ids[j]=idx[ids[j]-oldstart]
    for j in range(mid,end):ids[j]=idx[c+j-mid]
   if x>0:
    t[start:n]=-1
    u2[st[a,x-1]:n]=-1
    if b+ptr[i+w-1,2]-ptr[i,0]>len(links):return 2
    if reuse and prevw:
     other=st[o,x-1]
     for j in range(et[o,x],et[o,x+1]):
      u=idx[oldedge[j,0]-oldstart];v=last[oldedge[j,1]-other]
      if t[u]!=v:
       t[u]=v
       ru=root(u2,u);rv=root(u2,v)
       if ru!=rv:
        if u2[ru]>u2[rv]:ru,rv=rv,ru
        u2[ru]+=u2[rv];u2[rv]=ru
        edge[b,0]=u;edge[b,1]=v;b+=1
    for row in range(i+prevw if reuse else i,i+w):
     d1=off+P[row];d2=otheroff+P[row-Y]
     for j in range(ptr[row,1],ptr[row,2]):
      u=idx[d1+e[j,0]];v=last[d2+e[j,1]]
      if t[u]!=v:
       t[u]=v
       ru=root(u2,u);rv=root(u2,v)
       if ru!=rv:
        if u2[ru]>u2[rv]:ru,rv=rv,ru
        u2[ru]+=u2[rv];u2[rv]=ru
        edge[b,0]=u;edge[b,1]=v;b+=1
   otheroff=off
   et[a,x+1]=b
  cnt[k]=b
  prevw=w
  two(out[k,:X-w+1,:Z-w+1],st[a],et[a],edge,low[a],high[a],q,t,u2,w,w,h)
 return 0

def count(a,ws,limit,reuse,send):
 Y,X,B=a.shape;Z=B*8
 assert X==Z and Z<=65535 and Y*X*Z<1000000000 and list(ws)==sorted(set(ws)) and 0<ws[0]<=ws[-1]<=min(X,Y)
 P,L,R,mrow,mslice=scan(a);ptr,e,mface=pairs(P,L,R,Y)
 cap=max(256,len(L)//8+mslice);ecap=max(256,len(L)//8+2*mslice+mface)
 out=np.empty((len(ws),X-ws[0]+1,Z-ws[0]+1),np.uint8)
 wa=np.array(ws,np.int64)
 S=None;retry=0
 total=0
 for y in range(limit):
  cnt=np.zeros(len(ws),np.int64)
  while True:
   if S is None:S=tightwork(X,Y,Z,P,L,ptr,e,mrow,mslice,mface,reuse,cap,ecap)
   code=line_count(y,X,Y,Z,wa,reuse,P,L,R,ptr,e,S,out,cnt)
   if not code:break
   S=None;retry+=1
   if code==1:cap*=2
   else:ecap*=2
   assert retry<32
  total+=int(cnt.sum())
  for k,w in enumerate(ws):
   if y+w>Y:break
   send(w,y,np.packbits(out[k,:X-w+1,:Z-w+1],axis=1))
 return [total,len(L),len(e),cap,ecap,retry,sum(v.nbytes for v in (a,P,L,R,ptr,e,out,*S))]
