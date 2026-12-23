"""GoRank 6.2 individual attribution layer. Leave every frozen component and threshold as published."""
import numpy as np
import pandas as pd
def credit(g,z):
    """True and predicted signed Black-minus-White gaps. Caller enforces >=100 eligibility."""
    g,z=np.asarray(g,float),np.asarray(z,float)
    if not (np.isfinite(g).all() and np.isfinite(z).all()) or (abs(g)<100).any() or g.shape!=z.shape:
        raise ValueError('Expected aligned finite eligible gaps')
    return np.maximum(0.,1.-np.abs(z-g)/np.abs(g))
def assess(frame):
    a=frame.pivot(index='game_id',columns='side',values=['elo','estimate'])
    if not {'B','W'}<=set(frame.side) or a.isna().any().any():raise ValueError('Incomplete pair')
    g=(a.elo.B-a.elo.W).to_numpy()
    z=(a.estimate.B-a.estimate.W).to_numpy()
    use=abs(g)>=100
    if not use.any():raise ValueError('No eligible game')
    g,z=g[use],z[use]
    q=credit(g,z)
    return dict(n=int(len(g)),accuracy=float(np.mean((g*z>0)+.5*(z==0))),
                mean_credit=float(q.mean()),overshoots=int((z/g>1+1e-12).sum()),
                recovery=float(np.dot(np.sign(g),z)/abs(g).sum()),gap_mae=float(abs(z-g).mean()))
def apply(base,truth,pred):
    """base is the unrounded six-component score. Pass the very same primary rows and estimates."""
    if not np.isfinite(base) or not 0<=base<=100.000001:raise ValueError('Invalid base score')
    if set(truth.case)!=set(pred.case):raise ValueError('Case mismatch')
    d=truth[['case','kind','game_id','side','elo']].merge(pred[['case','estimate']],on='case',validate='one_to_one')
    if not np.isfinite(d[['elo','estimate']].to_numpy(float)).all():raise ValueError('Invalid numbers')
    groups={k:assess(d[d.kind==k]) for k in ['pro','bot']}
    quality=.5*(groups['pro']['mean_credit']+groups['bot']['mean_credit'])
    factor=1-.10*(1-quality)
    return dict(base=base,pair_credit=quality,factor=factor,adjusted=base*factor,**groups)
def selftest():
    g=np.full(10,200.)
    v=np.array([-1,0,.25,.5,.75,1,1.25,1.5,1.75,2])
    np.testing.assert_allclose(credit(g,g*v),[0,0,.25,.5,.75,1,.75,.5,.25,0])
    np.testing.assert_array_equal(credit(-g,-g*v),credit(g,g*v))
    assert credit(g[:2],g[:2]*[.5,1.5]).mean()==.5
    for scale,want in [(1,40.),(0,36.),(-1,36.),(1.5,38.),(.5,38.)]:
        x=pd.DataFrame({'case':list(range(8)),'game_id':np.repeat([0,1,2,3],2),'side':['B','W']*4,
          'kind':['pro']*4+['bot']*2+['fox']*2,'elo':[100,0,0,99,0,200,42,42]})
        y=x[['case']].assign(estimate=x.elo*scale+37.)
        r=apply(40,x,y)
        assert abs(r['adjusted']-want)<1e-8 and r['pro']['n']==1
if __name__=='__main__':selftest()
