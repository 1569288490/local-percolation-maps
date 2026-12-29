import csv,json,hashlib,statistics,sys
from pathlib import Path
import numpy as np
import zipfile
zdata=zipfile.ZipFile('../records/decisions.zip')
base=Path('../records/maps')
def digest(a):return hashlib.sha256(a).hexdigest()
def load(i,k):
 tag=i+'_'+k;t=json.loads((base/(tag+'.json')).read_text())
 assert (t['sample'],t['condition'])==(i,k) and len(t['flags'])==216
 m={}
 for d in range(3):
  for w in range(32,65,4):
   q=129-w
   y=zdata.read(f'{tag}_{d}_{w}.bits')
   assert digest(y)==t['hashes'][f'{d}_{w}']
   z=np.unpackbits(np.frombuffer(y,np.uint8).reshape(q,q,-1),axis=2)
   assert not z[:,:,q:].any()
   m[d,w]=z[:,:,:q].astype(bool)
 assert len(t['times'])==10
 for rep in range(-1,4):assert sorted(n for a,n,b in t['times']if a==rep)==['J*','X*']
 return t,m
def dist(x):
 return ', '.join('%.3f'%v for v in np.percentile(x,[50,0,100]))
def main():
 ss=[]
 for p in sorted(base.glob('*_base.json')):
  i=p.stem[:-5]
  orig,g0=load(i,'base')
  for k in (['base','minus','plus','erode','dilate'] if orig['scope']=='old' else ['base']):
   t,g=load(i,k);N=sum(a.size for a in g.values());assert N==15048747
   gain=sum(np.count_nonzero(g[h]&~g0[h])for h in g)
   loss=sum(np.count_nonzero(g0[h]&~g[h])for h in g)
   hits=sum(int(x.sum())for x in g.values())
   assert gain-loss==hits-sum(int(x.sum())for x in g0.values())
   assert t['changed']==abs(t['phi']-orig['phi'])
   if k in ['minus','erode']:assert gain==0
   if k in ['plus','dilate']:assert loss==0
   gh=lh=0
   for d in range(3):
    a=g[d,32][16:81,16:81,16:81];b=g[d,64]
    gh+=np.count_nonzero(~a&b);lh+=np.count_nonzero(a&~b)
   med=lambda m:statistics.median(s for rep,n,s in t['times'] if n==m and rep>=0)
   j=med('J*');x=med('X*')
   ss.append(dict(sample=i,source=t['scope'],condition=k,pores=t['phi'],voxels_changed=t['changed'],phi_pct=100*t['phi']/128**3,vox_pct=100*t['changed']/128**3,N=N,hits=hits,span_pct=100*hits/N,gain=gain,loss=loss,flip_pct=100*(gain+loss)/N,center_gain=gh,center_loss=lh,center_pct=100*(gh+lh)/823875,J_s=j,X_s=x,saved_pct=100*(1-x/j),checks=len(t['flags'])))
 with open('results24.csv','w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(ss[0]));w.writeheader();w.writerows(ss)
 for k in ['base','minus','plus','erode','dilate','new']:
  a=[t for t in ss if (t['condition']if t['source']=='old'else 'new')==k]
  if not a:continue
  print(k,len(a),sum(t['saved_pct']>0 for t in a),'positive')
  for key in ('phi_pct','vox_pct','span_pct','flip_pct','center_pct','saved_pct'):print(key,dist([t[key]for t in a]))
  if k=='new':print(*[[t['sample']]+[round(t[key],4)for key in ('phi_pct','span_pct','center_pct','J_s','X_s','saved_pct')]for t in a],sep='\n')
 print(len(ss),sum(t['checks']for t in ss))
if __name__=='__main__':main()
