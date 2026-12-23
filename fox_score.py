"""Fox component for GoRank 6.4. No label-dependent transformations of predictions."""
import numpy as np
from fox_grade import FOX, MID, snap, anchor


def canonical(truth, pred):
    if (set(pred.columns) != {'case','estimate','p_bot'} or not pred.case.is_unique
            or not truth.case.is_unique or set(truth.case) != set(pred.case)):
        raise ValueError('Supply exactly one estimate and p_bot per case')
    result = pred.copy()
    for k in ['estimate','p_bot']:
        result[k] = result[k].astype(float)
        if not np.isfinite(result[k]).all():
            raise ValueError('Nonfinite prediction')
    if not result.p_bot.between(0,1).all():
        raise ValueError('Invalid probability')
    fox = truth[truth.kind.eq('fox')]
    mask = result.case.isin(fox.case)
    if not result.loc[mask,'p_bot'].eq(0.).all():
        raise ValueError('Fox requires p_bot=0')
    if not np.allclose(fox.elo,anchor(fox.grade),rtol=0,atol=1.e-6):
        raise ValueError('Fox reference grade and Elo disagree')
    result.loc[mask,'estimate'] = snap(result.loc[mask,'estimate'].to_numpy())
    return result


def scale_factor(k):
    """Distance from a unit slope in either direction costs equal points."""
    return float(max(0., 1.-abs(float(k)-1.)))


def group_report(g, name, weights):
    if g.empty:
        raise ValueError('Fox needs both dan and kyu cases')
    w = weights(g)
    h = g.estimate.to_numpy()
    y = anchor(g.grade)
    distance = abs(np.searchsorted(MID,h)-g.grade.to_numpy()-17)
    delta = h-y
    rms = float(np.sqrt(w @ (delta**2)))
    record = dict(n=len(g), games=int(g.game_id.nunique()), raw_rmse=rms, rmse=rms,
                  bias=float(w@delta), unweighted_rmse=float(np.sqrt(np.mean(delta**2))))
    for width in ((0,1) if name=='dan' else (0,1,2,4)):
        hit = distance <= width
        record[f'within_{width}'] = float(np.clip(w @ hit,0.,1.))
        record[f'count_{width}'] = int(hit.sum())
        record[f'unweighted_{width}'] = float(hit.mean())
    # Old target errors serve as half-credit scales. No finite error plateau.
    scale = 130. if name=='kyu' else 115.
    record['rmse_points'] = 100./(1.+(rms/scale)**2)
    record['exact_points'] = 100.*record['within_0']
    return record


def component(g, weights, fitted_slope, points_r, combine):
    k,r = fitted_slope(g)
    reports = {n:group_report(part,n,weights) for n,part in
               [('kyu',g[g.grade<=0]),('dan',g[g.grade>0])]}
    def pool(key):
        return float((.60*np.sqrt(reports['kyu'][key])+.40*np.sqrt(reports['dan'][key]))**2)
    points = [float(points_r(r,.985)),pool('rmse_points'),pool('exact_points')]
    before = min(100.,combine(points,[.30,.20,.50]))
    factor = scale_factor(k)
    after = float(before*factor)
    delta = g.estimate.to_numpy()-anchor(g.grade)
    reports['fox'] = dict(n=len(g),games=int(g.game_id.nunique()),slope=k,r=r,
        rmse=float(np.sqrt(weights(g)@(delta**2))),
        unweighted_rmse=float(np.sqrt(np.mean(delta**2))),
        correlation_points=points[0],rmse_points=points[1],exact_points=points[2],
        before_scale=before,scale_factor=factor,scale_deduction=before-after,points=after)
    return after,reports
