"""Whole-game and player-disjoint validation before the final full fit."""
import io,os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from kit import HERE,read,verify
import model
from model import features
OWNERSHIP=getattr(model,'OWNERSHIP',False)
from splits import splits
from score import evaluate
from threadpoolctl import threadpool_limits

def weights(x,t):
    center=x.mean(0)
    sd=x.std(0).clip(1e-6)
    z=(x-center)/sd
    def fit(rows):
        reg=Ridge(alpha=40).fit(z[rows],t.elo.to_numpy()[rows])
        return np.r_[reg.intercept_,reg.coef_]
    if t['mode'].iat[0]=='fox':
        return dict(fox_mu=center,fox_sd=sd,fox_elo=fit(np.ones(len(t),bool)))
    bot=(t.kind=='bot').to_numpy()
    c=LogisticRegression(C=.25,max_iter=600).fit(z,bot)
    return dict(open_mu=center,open_sd=sd,classifier=np.r_[c.intercept_,c.coef_.ravel()],human=fit(~bot),engine=fit(bot))

def main():
    verify()
    t=pd.read_csv(HERE/'labels.csv').set_index('case',drop=False)
    bank={case:features(x) for case,mode,x in read(ownership=OWNERSHIP)}
    out={False:[],True:[]}
    fitted={}
    for mode,g in t.groupby('mode'):
        x=np.stack([bank[k] for k in g.index])
        for strict,train,v in ((s,a,b) for s in (False,True) for a,b in splits(g,s)):
            w=weights(x[train],g[train])
            z=(x[v]-w[mode+'_mu'])/w[mode+'_sd']
            z=np.column_stack((np.ones(v.sum()),z))
            if mode=='open':
                p=1/(1+np.exp(-np.clip(z@w['classifier'],-40,40)))
                h=(1-p)*(z@w['human'])+p*(z@w['engine'])
            else:p=np.zeros(len(z));h=z@w['fox_elo']
            out[strict].append(pd.DataFrame(dict(case=g.index[v],estimate=h,p_bot=p)))
        fitted.update(weights(x,g))
    for strict,pieces in out.items():
        r=evaluate(t.reset_index(drop=True),pd.concat(pieces))
        print('Disjoint identities' if strict else 'Game folds',r['total'])
        print('Fox',r['metrics']['fox'])
        for name in ('dan','kyu'):
            print(name,r['metrics'][name])
        print('Errors by group', {k:(v['errors'],v['n']) for k,v in r['metrics']['detector'].items()})
    np.savez_compressed(HERE/'weights.npz',**fitted)
if __name__=='__main__':
    with threadpool_limits(1):main()
