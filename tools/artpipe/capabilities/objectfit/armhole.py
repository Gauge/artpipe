"""Smooth skin weights across a sewn upper sleeve, independently of UV seams."""
from itertools import product
import numpy as np


def blend(points, weights, arms, limit):
    # Upper-arm donors locate the sleeve. Limit the operation to its chest seam.
    arm = weights[:,arms].sum(axis=1)
    upper = points[arm>.3]
    if not len(upper):
        return
    pitch = .012
    near = np.where(((points >= upper.min(axis=0)-.065) &
                     (points <= upper.max(axis=0)+.065)).all(axis=1))[0]
    pos = (points[near]-points[near].min(axis=0))/pitch+1
    cell = np.floor(pos).astype(int)
    field = np.zeros((*tuple(cell.max(axis=0)+3),weights.shape[1]),np.float32)
    np.add.at(field,tuple(np.rint(pos).astype(int).T),weights[near])
    # Separable heat kernel, sigma 24 mm. The 95% width is about a hand.
    for axis in range(3):
        view = field.swapaxes(0,axis)
        for _ in range(8):
            view[1:-1] = .25*(view[2:]+view[:-2])+.5*view[1:-1]
    solved = np.zeros_like(weights[near])
    for delta in product((0,1), repeat=3):
        coeff = np.prod(1.-abs(pos-cell-delta),axis=1)
        solved += field[tuple((cell+delta).T)]*coeff[:,None]
    solved /= np.maximum(1e-8,solved.sum(axis=1,keepdims=True))
    fraction = solved[:,arms].sum(axis=1)
    mix = np.clip(np.minimum(fraction,1.-fraction)*20,0,1)
    for local in np.flatnonzero(mix>.001):
        i = near[local]
        row = weights[i]+mix[local]*(solved[local]-weights[i])
        if len(row)>limit:
            threshold = np.partition(row, -limit-1)[-limit-1]
            row = np.maximum(row - threshold, 0.) if row.max()>threshold else row
            row[np.argsort(row)[:-limit]] = 0
        yield i, row/row.sum()
