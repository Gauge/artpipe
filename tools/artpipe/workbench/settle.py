"""Give every triangle one name: what the pictures say, against a border that is short and follows the seams."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

WHOLE = 1 << 20           # fixed-point units of the largest single cost


def cut(source, sink, pairs, weight):
    """Which things stay with the source in the cheapest cut. `source` is paid by a thing on the sink side, `sink` by one on
    the source side, and `weight` by a pair (a, b) with a at the source and b at the sink."""
    count = len(source)
    low = np.minimum(source, sink)
    source, sink = source - low, sink - low
    peak = max(float(source.max(initial=0)), float(sink.max(initial=0)), float(weight.max(initial=0)), 1e-12)
    fixed = lambda value: np.rint(value / peak * WHOLE).astype(np.int64)
    everyone = np.arange(count)
    rows = np.concatenate((np.full(count, count), everyone, pairs[:, 0]))
    columns = np.concatenate((everyone, np.full(count, count + 1), pairs[:, 1]))
    value = np.concatenate((fixed(source), fixed(sink), fixed(weight)))
    used = value > 0
    graph = coo_matrix((value[used], (rows[used], columns[used])), shape=(count + 2, count + 2)).tocsr()
    graph.data = np.minimum(graph.data, 2**30).astype(np.int32)
    rest = graph - maximum_flow(graph, count, count + 1).flow
    rest.data = np.maximum(rest.data, 0)
    rest.eliminate_zeros()
    near = np.zeros(count + 2, bool)
    near[breadth_first_order(rest, count, return_predecessors=False)] = True
    return near[:count]


def settle(cost, pairs, weight, rounds=4):
    """Labels with the least sum of `cost` (things, labels) and `weight` of each pair with two labels. In each step one
    label takes all things for which that pays (alpha expansion)."""
    everyone, (a, b) = np.arange(len(cost)), pairs.T
    label = cost.argmin(1)
    total = lambda own: cost[everyone, own].sum() + weight[own[a] != own[b]].sum()
    best = total(label)
    for _ in range(rounds):
        before = best
        for grown in range(cost.shape[1]):
            # With 0 for keep and 1 for take, a pair costs A + (C-A) x_a - C x_b + (B+C-A) (1-x_a) x_b.
            kept_both = weight * (label[a] != label[b])
            b_takes, a_takes = weight * (label[a] != grown), weight * (label[b] != grown)
            extra = np.bincount(a, a_takes - kept_both, len(cost)) - np.bincount(b, a_takes, len(cost))
            take, keep = cost[:, grown] + extra, cost[everyone, label]
            taken = cut(keep, take, np.column_stack((b, a)), np.maximum(b_takes + a_takes - kept_both, 0))
            trial = np.where(taken, grown, label)
            value = total(trial)
            if value < best * (1 - 1e-9):
                best, label = value, trial
        if best >= before * (1 - 1e-5):
            break
    return label
