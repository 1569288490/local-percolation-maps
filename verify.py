"""Verify integrity of all distributed files against SHA256SUMS."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
rows=(root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
for s in rows:
 h,name=s.split('  ',1)
 p=(root/name).resolve()
 if root not in p.parents or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
  raise ValueError(name)
print(len(rows),'files verified')
