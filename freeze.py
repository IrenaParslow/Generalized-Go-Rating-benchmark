"""Package explicit files and commit the exact bytes before receiving the hidden inputs."""
import sys,zipfile
from pathlib import Path
from kit import HERE,verify,sha,read,model,predict
verify()
items=['model.py']+(sys.argv[1:] or ['weights.npz'])
if len(set(items))!=len(items):raise ValueError('Repeated file')
for n in items:
    if Path(n).name!=n or n.startswith('.') or '/' in n or '\\' in n or (HERE/n).is_symlink():
        raise ValueError('Use plain file names beside model.py')
dst=HERE/'frozen.zip'
with zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for n in sorted(items):
        z.writestr(zipfile.ZipInfo(n,(2026,1,1,0,0,0)),(HERE/n).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
h=sha(dst)
track,fn,use=model(dst,h)
seen=set()
for k,m,x in read(ownership=use):
    if track=='router' and m=='fox' or m in seen:continue
    if predict(fn,track,m,x)!=predict(fn,track,m,x):raise ValueError('Nondeterministic prediction')
    seen.add(m)
print('Track',track)
print('Send the operator frozen.zip and record this SHA-256 before part 2')
print(h)
