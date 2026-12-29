from pathlib import Path
import csv,json,statistics as st
def main():
 t=list(csv.DictReader(open('results24.csv')))
 ss=[]
 for p in sorted(Path('fields').glob('*.json')):
  y=json.loads(p.read_text())
  assert len(y)==20 and all(len(q['flags'])==216 and len(q['hashes'])==27 for q in y)
  for k in ['minus','plus']:
   count=int(next(z for z in t if z['sample']==p.stem and z['condition']==k)['voxels_changed'])
   u=[q for q in y if q['side']==k]
   assert all(q['count']==count for q in u)
   a,b=[[100*q['flips']/15048747 for q in u if q['pattern']==v]for v in ['iid','smooth']]
   assert len(a)==len(b)==5
   x,z=st.median(a),st.median(b)
   ss.append(dict(sample=p.stem,side=k,changed=count,iid_median=x,smooth_median=z,diff_pp=z-x,iid_min=min(a),iid_max=max(a),smooth_min=min(b),smooth_max=max(b)))
 with open('field24.csv','w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(ss[0]));w.writeheader();w.writerows(ss)
 assert len(ss)==28
 for k in ['minus','plus']:
  b=[u for u in ss if u['side']==k]
  print(k)
  for col in ['iid_median','smooth_median','diff_pp']:
   a=[u[col]for u in b]
   print(col,st.median(a),min(a),max(a),sum(x>0 for x in a))
  print('exceptions',[(u['sample'],round(u['diff_pp'],3)) for u in b if u['diff_pp']<=0])
if __name__=='__main__':main()
