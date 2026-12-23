"""Starter. Replace freely and freeze this file with the final weights."""
import numpy as np
import io
TRACK='full'
OWNERSHIP=True

def features(x):
    v=[]
    for name,a in x.items():
        if not name.startswith('ownership'):v.extend([a.mean(),a.std()])
    if globals().get('OWNERSHIP',False):
        field=x['ownership']
        local=x['ownership_local']
        shift=x['ownership_local_after']-local
        motion=x['ownership_motion']
        net=x['ownership_delta']
        settle=x['ownership_settling']
        tough=np.tanh(x['loss100']/3.)
        # Price paid conditional on a board change, and an interaction
        # with the uncertainty visible before the chosen move.
        unsettled=(1.-np.abs(field)).mean(axis=(1,2))
        for a in [shift,net/(1+motion),settle/(1+motion),tough*shift,
                  tough*motion/(1+motion),tough*(1.-abs(local)),tough*unsettled]:
            v.extend([a.mean(),a.std()])
    return np.array(v,dtype=float)

def load(files):
    with np.load(io.BytesIO(files['weights.npz']),allow_pickle=False) as f:w=dict(f)
    def predict(mode,x):
        z=(features(x)-w[mode+'_mu'])/w[mode+'_sd']
        z=np.r_[1.,z]
        if mode=='fox':return float(z@w['fox_elo']),0.
        p=1/(1+np.exp(-np.clip(z@w['classifier'],-40,40)))
        return float(z@w['human']*(1-p)+z@w['engine']*p),float(p)
    return predict
