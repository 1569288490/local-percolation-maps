from pathlib import Path
import csv,zipfile,hashlib,io,numpy as np
z=zipfile.ZipFile('../records/decisions.zip')
def table(k):return list(csv.DictReader(open('../records/'+k+'.csv')))
meta={(r['i'],int(r['n']),int(r['axis']),int(r['w'])):r for k in ['maps19','extra_maps'] for r in table(k)}
def grid(i,n,d,w):
 r=meta[i,n,d,w];q=n+1-w
 b=z.read(f'{i}_base_{d}_{w}.bits' if n==128 else f'map_{i}_{n}_AX_{d}_{w}.bits')
 assert hashlib.sha256(b).hexdigest()==r['sha256']
 a=np.unpackbits(np.frombuffer(b,np.uint8).reshape(q,q,-1),axis=-1)
 assert not a[:,:,q:].any() and int(a.sum())==int(r['hits'])
 return a[:,:,:q]
def count(a,b):
 # direct classification in slabs, with independent marginal checks
 t=np.zeros(4,dtype=np.int64)
 for i in range(0,len(b),8):
  x=a[i:i+8];y=b[i:i+8]
  t+=np.bincount((2*x+y).ravel(),minlength=4)
 assert t.sum()==b.size and t[2]+t[3]==a.sum() and t[1]+t[3]==b.sum()
 assert np.count_nonzero(a!=b)==t[1]+t[2]
 return t
if __name__=='__main__':
 results=[]
 for i,n in dict.fromkeys(k[:2] for k in meta):
  q=n-63
  totals=np.zeros((2,4),np.int64)
  for d in range(3):
   a,b=grid(i,n,d,32),grid(i,n,d,64)
   for j,h in enumerate((0,16)):
    s=slice(h,h+q)
    totals[j]+=count(a[s,s,s],b)
   del a,b
  for k,t in zip(['origin','center'],totals):
   N,g,l=t.sum(),t[1],t[2]
   assert N==3*q**3
   results.append(dict(sample='Grosmont' if i=='2' else i,n=n,anchor=k,pairs=N,n00=t[0],n01=g,n10=l,n11=t[3],gross_pct=100*(g+l)/N,abs_net_pp=100*abs(g-l)/N,cancelled_pp=200*min(g,l)/N))
 assert len(results)==36
 with open('pairs.csv','w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
 for k in ['origin','center']:
  a=[r for r in results if r['anchor']==k and r['n']==128]
  print(k,len(a),sum(t['n10']>0 and t['n01']>0 for t in a))
  for m in ('gross_pct','abs_net_pp','cancelled_pp'):
   print(m,np.percentile([r[m] for r in a],[0,50,100]))
  for t in results:
   if t['anchor']==k and (t['n']>128 or t['sample']=='C1'):print(t['sample'],t['n'],*[round(v,3) for v in list(t.values())[-3:]])
