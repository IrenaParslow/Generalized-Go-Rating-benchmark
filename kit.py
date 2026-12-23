"""Portable CPU table reader and reviewed-code runner. This is not a sandbox."""
from pathlib import Path
import csv,hashlib,json,lzma,math,zipfile
import numpy as np
HERE=Path(__file__).resolve().parent

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify():
    manifest=json.loads((HERE/'manifest.json').read_text())
    for name,want in manifest['sha256'].items():
        if name in ('model.py','train.py'):continue
        if sha(HERE/name)!=want:raise ValueError('File changed: '+name)
    return manifest['release']

def read(ownership=False):
    """Yield (opaque case, mode, dict of scalar arrays and optional ownership inputs) in storage order."""
    with (HERE/'cases.csv').open(newline='') as f:order=list(csv.DictReader(f))
    spec=json.loads((HERE/'schema.json').read_text())
    for mode in ('fox','open'):
        cases=[r['case'] for r in order if r['mode']==mode]
        raw=lzma.open(HERE/(mode+'.xz'),'rb').read()
        lengths=np.frombuffer(raw,'<u2',len(cases))
        fields=spec[mode]
        a=np.frombuffer(raw,np.uint8,offset=len(cases)*2).reshape(2,-1).T.copy().view('<i2')
        a=a.reshape(len(fields),int(lengths.sum())).astype(np.float32)
        a/=np.asarray(spec['scales'][mode],dtype=np.float32)[:,None]
        if mode=='open' and not np.all(lengths==48):raise ValueError('Wrong coverage')
        if ownership:
            from ownership import read_ownership,chunk
            maps=read_ownership(mode,int(lengths.sum()))
        start=0
        for k,size in zip(cases,lengths.tolist()):
            data={name:row[start:start+size].copy() for name,row in zip(fields,a)}
            if ownership:data.update(chunk(maps,start,size))
            yield k,mode,data
            start+=size

def model(path,expected):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected.lower():raise ValueError('Frozen model hash mismatch')
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        if len(set(names))!=len(names) or 'model.py' not in names:raise ValueError('Invalid submission')
        files={n:z.read(n) for n in names}
    ns={'__name__':'contest_entry'}
    exec(compile(files.pop('model.py'),'model.py','exec'),ns)
    track=ns.get('TRACK','full')
    if track not in ['full','router']:raise ValueError('Unknown track')
    use=ns.get('OWNERSHIP',False)
    if type(use) is not bool:raise ValueError('OWNERSHIP must be True or False')
    return track,ns['load'](files),use

def predict(fn,track,mode,x):
    result=fn(mode,{k:a.copy() for k,a in x.items()})
    if track=='full':elo,p=map(float,result)
    else:elo,p=0.,float(result)
    if not math.isfinite(elo) or not 0<=p<=1 or (mode=='fox' and p!=0):
        raise ValueError('Invalid Elo or probability')
    if mode=='fox':
        from fox_grade import snap
        elo=float(snap(elo))
    return elo,p
