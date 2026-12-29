from pathlib import Path
import concurrent.futures as cf,json,hashlib,re,subprocess,sys,time
import numpy as np
names=['BanderaBrown','BanderaGray','CastleGate','Kirby','Leopard','Parker']
base='https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-317'
def hs(b):return hashlib.sha256(b).hexdigest()
def get(name):
 x=next(t for t in json.load(open('drp.response'))['distribution'] if t['name']==name+'_2d25um_binary.raw')
 url=x['contentUrl'].replace(base+'/files/','https://web.corral.tacc.utexas.edu/digitalporousmedia/DRP-317/')
 start=436;end=564
 width=int(sys.argv[1])if len(sys.argv)>1 else 128
 parts={};headers=[]
 for lo in range(start,end,width):
  hi=min(end,lo+width)
  spans=','.join(str(1000000*k+436436)+'-'+str(1000000*k+563563)for k in range(lo,hi))
  prefix=f'{name}-{lo}-{hi}'
  head=Path(prefix+'.header');path=Path(prefix+'.response')
  for retry in range(4):
   if not (path.exists() and head.exists() and 'Content-Length: '+str(path.stat().st_size)+'\n' in head.read_text() and '206 Partial' in head.read_text()):
    a=subprocess.run(['curl.exe'if sys.platform=='win32'else 'curl','-fsS','--connect-timeout','95','--max-time','650','--range',spans,'--max-filesize',str((hi-lo)*127380),'-D',str(head),'-o',str(path),url],capture_output=True)
    if a.returncode:
     print(name,lo,a.returncode,a.stderr[:115],flush=True)
     if a.returncode==63:return
     continue
   h=head.read_text();b=path.read_bytes()
   if '206 Partial' not in h:raise ValueError(h[:120])
   assert int(re.search('Content-Length: ([0-9]+)',h)[1])==len(b)
   bd=re.search(r'boundary=(\S+)',h)[1].encode()
   included=[]
   for r in b.split(b'--'+bd)[1:-1]:
    v,c=r.split(b'\r\n\r\n',1)
    a,z=map(int,re.search(rb'Content-Range: bytes (\d+)-(\d+)/1000000000',v).groups())
    k=a//1000000
    assert c[-2:]==b'\r\n' and a==k*1000000+436436 and z==a+127127 and len(c)==127130
    parts[k]=np.frombuffer(c[:-2],'u1')[np.arange(128)[:,None]*1000+np.arange(128)].copy()
    included.append(k)
   assert included==list(range(lo,hi)),included
   headers.append(dict(lower=lo,upper=hi,etag=re.search(r'ETag: (.+)',h)[1],transport_sha256=hs(b)))
   print(time.ctime(),name,lo,hi,'ok',flush=True);break
 assert sorted(parts)==list(range(436,564))
 raw=np.stack([parts[k]for k in sorted(parts)])
 assert set(np.unique(raw))=={0,1}
 assert len(set(h['etag']for h in headers))==1
 source=Path('source_'+name+'.npy')
 np.save(source,raw==0)
 Path('provenance_'+name+'.json').write_text(json.dumps(dict(source=x['contentUrl'],url=url,volume_sha256_from_catalog=x['sha256'],crop_sha256=hs(raw.tobytes()),per_plane=[hs(p.tobytes())for p in raw],chunks=headers),indent=2))
if __name__=='__main__':
 if not Path('drp.response').exists():subprocess.run(['curl.exe'if sys.platform=='win32'else 'curl','-fsSL',base+'/croissant.json','-o','drp.response'],check=True)
 with cf.ThreadPoolExecutor(6)as pool:list(pool.map(get,sys.argv[2:]or names))
