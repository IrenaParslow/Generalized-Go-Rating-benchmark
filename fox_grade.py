"""Single grade interface. This module is identical in all three packages."""
import numpy as np

FOX = np.array([-390.3,-322.4,-247.4,-175,-108,-37,44.8,120.8,197.4,270.5,376.6,475.9,575.7,
                672.5,762.3,854.4,953.5,1073.5,1200,1332,1456.6,1621.3,1751.8,1897,2027.5,2195,2424.1])+449
MID = np.round((FOX[:-1]+FOX[1:])/2., 2)
FOX.setflags(write=False)
MID.setflags(write=False)


def snap(elo):
    """Map finite Elo to one grade anchor. Exact decimal midpoint ties go to the weaker grade."""
    x = np.asarray(elo, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError('Fox estimates must be finite Elo')
    return FOX[np.searchsorted(MID, x, side='left')]


def anchor(grade):
    """Grade codes run from -17 (18k) through 0 (1k) to 9 (9d)."""
    g = np.asarray(grade, dtype=float)
    if not np.isin(g, np.arange(-17,10)).all():
        raise ValueError('Fox grade must be an integer from -17 through 9')
    return FOX[g.astype(int)+17]
