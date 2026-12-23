"""Decode the fixed ownership observations, without weights, source IDs or labels."""
from pathlib import Path
import lzma
import numpy as np

ROOT=Path(__file__).resolve().parent
FIELDS=('ownership_local','ownership_local_after','ownership_delta','ownership_motion','ownership_settling')
SCALES=(16,16,2,2,2)
def read_ownership(mode,n):
    if mode not in ('open','fox'):raise ValueError('Unexpected mode')
    z=lzma.decompress((ROOT/('ownership_'+mode+'.xz')).read_bytes())
    if len(z)!=n*(361+2*len(FIELDS)):raise ValueError('Wrong number of ownership rows')
    maps=np.frombuffer(z,dtype='i1',count=n*361).reshape(n,19,19)
    extra=np.frombuffer(z,dtype='<i2',offset=n*361).reshape(n,len(FIELDS))
    if maps.min() < -16 or maps.max()>16:raise ValueError('Invalid map')
    if (np.abs(extra[:,:2].astype('i4'))>16).any():raise ValueError('Invalid neighbourhood')
    if np.any(extra[:,3]<0) or np.any(extra[:,3]>722):raise ValueError('Invalid motion')
    if (np.abs(extra[:,[2,4]].astype('i4'))>extra[:,3:4]+1).any():raise ValueError('Inconsistent changes')
    return maps,extra

def chunk(pair,start,n):
    maps,extra=pair
    values={'ownership':maps[start:start+n].astype('f4')/np.float32(16.)}
    for k,field in enumerate(FIELDS):
        values[field]=extra[start:start+n,k].astype('f4')/np.float32(SCALES[k])
    return values
