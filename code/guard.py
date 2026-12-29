"""Per-band guard for the explicit graph work arrays. Output buffers and solver scratch are common."""
from tight import scan,pairs,tightwork,line_x,line_j,np
def savings(R,S,H,X,B):
 return 4*(R-S-X*H-2*B)
def auto(a,ws,limit,reuse,send,trace=None):
 Y,X,B=a.shape;Z=B*8
 assert X==Z and Z<=65535 and Y*X*Z<1000000000 and list(ws)==sorted(set(ws)) and 0<ws[0]<=ws[-1]<=min(X,Y)
 P,L,R,mrow,mslice=scan(a);ptr,e,mface=pairs(P,L,R,Y)
 cap=max(256,len(L)//8+mslice);ecap=max(256,len(L)//8+2*mslice+mface)
 out=np.empty((len(ws),X-ws[0]+1,Z-ws[0]+1),np.uint8)
 wa=np.array(ws,np.int64)
 S=None;retry=0
 for y in range(limit):
  while True:
   if S is None:
    gain=savings(len(L),mslice,mrow,X,ecap)
    use=bool(reuse and gain>0)
    S=tightwork(X,Y,Z,P,L,ptr,e,mrow,mslice,mface,use,cap,ecap)
    if trace is not None:trace.append((y,use,gain,cap,ecap))
   code=(line_x if use else line_j)(y,X,Y,Z,wa,use,P,L,R,ptr,e,S,out)
   if not code:break
   # No pixels from this origin are committed until the full line succeeds.
   S=None;retry+=1
   if code==1:cap*=2
   else:ecap*=2
   assert retry<32
  for k,w in enumerate(ws):
   if y+w>Y:break
   send(w,y,np.packbits(out[k,:X-w+1,:Z-w+1],axis=1))
 return [len(L),len(e),cap,ecap,retry,sum(v.nbytes for v in (a,P,L,R,ptr,e,out,*S))]
