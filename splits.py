"""Auditable development partitions. Apply separately within each mode."""
import hashlib
import numpy as np
def splits(t,strict=True):
    """Yield Boolean train and test masks in the given row order, without splitting a game."""
    if t['mode'].nunique()!=1 or not t.groupby('game_id').size().eq(2).all():
        raise ValueError('Use a whole, single mode')
    game=t.game_id
    if not t.groupby('game_id').fold.nunique().eq(1).all():raise ValueError('Inconsistent game folds')
    if not strict:
        for k in sorted(t.fold.unique()):
            test=t.fold.eq(k).to_numpy()
            yield ~test,test
        return
    g=t.player.map(lambda p:int(hashlib.sha256(p.encode()).hexdigest()[:8],16)%5)
    lo=g.groupby(game).transform('min')
    hi=g.groupby(game).transform('max')
    coverage=np.zeros(len(t),int)
    for a,b in sorted(set(zip(lo,hi))):
        test=(lo.eq(a)&hi.eq(b)).to_numpy()
        train=(~lo.isin([a,b])&~hi.isin([a,b])).to_numpy()
        if set(game[train])&set(game[test]) or set(t.player[train])&set(t.player[test]):
            raise ValueError('Leak between folds')
        coverage+=test
        yield train,test
    if not (coverage==1).all():raise ValueError('Incomplete folds')
