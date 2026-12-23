"""GoRank 6.4 Ownership. Labels, grouping keys and game membership stay with the operator."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
from fox_grade import FOX, MID
import fox_score
SPREAD = {'pro':(300,150),'bot':(900,220),'kyu':(400,130),'dan':(350,115)}
WEIGHTS = {'pro':.30,'fox':.25,'bot':.15,'tail':.10,'ordering':.10,'detection':.10}
TAIL = {'pro':3700,'bot':6200}


def combine(values,weights):
    return float(np.exp(np.average(np.log(np.maximum(values,5)),weights=weights)))


def rise(x):
    return float(100*np.expm1(np.clip(x,0,1))/np.expm1(1))


def close(value,zero,goal):
    return rise(-np.log(max((value-goal)/(zero-goal),1e-10))/np.log(20))


def points_r(r,goal):
    def info(v):
        return -.5*np.log1p(-np.clip(v,0,.99999)**2)
    return rise((info(r)-info(.5))/(info(goal)-info(.5)))


def weights(d):
    # Each nonempty band, each identity within band and each appearance within identity.
    occurrences=d.groupby(['band','player']).case.transform('size')
    players=d.groupby('band').player.transform('nunique')
    w=1/(occurrences*players)
    return (w/w.sum()).to_numpy()


def fitted_slope(d):
    y,h,w=d.elo.to_numpy(),d.estimate.to_numpy(),weights(d)
    a,b=y-w@y,h-w@h
    cov=w@(a*b)
    var_y=w@(a*a)
    var_h=w@(b*b)
    return float(cov/var_y) if var_y else 0.,float(cov/np.sqrt(var_y*var_h)) if var_y*var_h>1e-12 else 0.


def accuracy(d,group):
    w=weights(d)
    y=d.elo.to_numpy()
    raw=d.estimate.to_numpy()
    views=[raw,d.adjusted.to_numpy()]
    rms=lambda h: float(np.sqrt(w@((h-y)**2)))
    s0,s1=SPREAD[group]
    rmse=max(map(rms,views))
    record=dict(n=len(d),raw_rmse=rms(raw),rmse=rmse,bias=float(w@(raw-y)))
    hits=[]
    if group not in ('pro','bot'):
        raise ValueError('Use fox_score for ranked sides')
    for k in ([90,270] if group=='pro' else [100,300,500]):
        rates=[float(w@(np.abs(h-y)<=k)) for h in views]
        record[f'within_{k}']=rates[0]
        hits.append(close(min(rates),2*ndtr(k/s0)-1,2*ndtr(k/s1)-1))
    return record,close(rmse,s0,s1),float(np.mean(hits))


def detection(d):
    masks={'fox':d.kind.eq('fox'),'pro':d.kind.eq('pro') & d.elo.lt(3600),
           'elite':d.kind.eq('pro') & d.elo.ge(3600),'weak':d.kind.eq('bot') & d.elo.lt(4000),
           'strong':d.kind.eq('bot') & d.elo.ge(4000)}
    stats={}
    for name,mask in masks.items():
        g=d[mask]
        if g.empty: raise ValueError(f'Missing detection group {name}')
        p=g.p_bot.to_numpy()
        y=g.kind.eq('bot').to_numpy()
        w=weights(g)
        miss=(p>=.5)!=y
        stats[name]=dict(errors=int(sum(miss)),n=len(g),rate=float(miss.mean()),
                         weighted=float(w@miss),brier=float(w@((p-y)**2)))
    # Equal human and bot mass. Give weak bots a full quarter of the detection objective.
    weight=[1/6,1/6,1/6,1/4,1/4]
    err,brier=[np.average([s[k] for s in stats.values()],weights=weight) for k in ['weighted','brier']]
    return stats,100*(.75*max(0,1-2*err)+.25*max(0,1-4*brier))


def legacy_evaluate(truth,pred):
    return _base(truth,fox_score.canonical(truth,pred))


def _base(truth,pred):
    d=truth.merge(pred,on='case',validate='one_to_one')
    d['band']=np.select([d.kind=='fox',d.kind=='pro'],[d.grade,(d.elo//100).clip(26,38)],d.elo//500)
    parts={}
    metrics={}
    tail=[]
    for source in ['pro','fox','bot']:
        g=d[d.kind==source].copy()
        if source=='fox':
            parts[source], reports = fox_score.component(g,weights,fitted_slope,points_r,combine)
            metrics.update(reports)
            continue
        slope,r=fitted_slope(g)
        w=weights(g)
        g['adjusted']=w@g.elo+(g.estimate-w@g.estimate)/max(slope,.05)
        metrics[source]=dict(slope=slope,r=r)
        rp=points_r(r,.92 if source=='pro' else .985)
        report,rm,hits=accuracy(g,source)
        metrics[source].update(report)
        if source=='pro':
            ends=[]
            for label,sub in [('low',g[g.elo<3000]),('high',g[g.elo>=3600])]:
                if sub.empty:raise ValueError(f'Missing pro {label} end')
                errors=[float(weights(sub)@(sub[k]-sub.elo)) for k in ('estimate','adjusted')]
                metrics['pro'][label+'_bias']=errors[0]
                ends.append(max(map(abs,errors)))
            end_points=rise((120-np.sqrt(np.mean(np.square(ends))))/100)
            parts[source]=combine([rp,rm,hits,end_points],[.35,.30,.20,.15])
        else:
            parts[source]=combine([rp,rm,hits],[.25,.45,.30])
        z=g[g.elo>=TAIL[source]]
        if z.empty:raise ValueError(f'Missing {source} tail')
        miss=float(np.sqrt(z.assign(e=(z.estimate-z.elo)**2).groupby('player').e.mean().mean()))
        metrics[source]['tail']=dict(n=len(z),players=z.player.nunique(),rmse=miss)
        tail.append(100*max(0,1-miss/SPREAD[source][0]))
    parts['tail']=float(np.mean(tail))
    rates=[]
    for source in ['pro','bot']:
        h=d[d.kind==source].pivot(index='game_id',columns='side',values=['estimate','elo'])
        gap=h.elo.B-h.elo.W
        pred_gap=h.estimate.B-h.estimate.W
        use=gap.abs()>=100
        if not use.any():raise ValueError('Missing ordering cases')
        correct=(gap[use]*pred_gap[use]>0).astype(float)+.5*(pred_gap[use]==0)
        rates.append(float(correct.mean()))
        metrics[source]['ordering']=dict(n=int(use.sum()),accuracy=rates[-1],gap_mae=float((pred_gap-gap).abs().mean()))
    parts['ordering']=max(0.,200*np.mean(rates)-100)
    metrics['detector'],parts['detection']=detection(d)
    total=combine([parts[k] for k in WEIGHTS],list(WEIGHTS.values()))
    return dict(total=total,parts=parts,metrics=metrics)



def evaluate(truth,pred):
    """Official 6.4 score. One canonical Fox grade for every metric."""
    from pair_layer import apply
    pred=fox_score.canonical(truth,pred)
    report=_base(truth,pred)
    q=apply(report['total'],truth,pred)
    m=truth[['case','kind','elo']].merge(pred,on='case',validate='one_to_one')
    rmse={k:float(np.sqrt(np.mean((a.estimate-a.elo)**2))) for k,a in m.groupby('kind')}
    rmse['all']=float(np.sqrt(np.mean((m.estimate-m.elo)**2)))
    report.update(base=report['total'],pair=q,total=q['adjusted'],unweighted_raw_rmse=rmse)
    return report
