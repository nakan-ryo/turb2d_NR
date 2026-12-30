"""Local nonnegative repair for uniform raster control volumes."""
import numpy as np


def _repair(tc, q, index):
    ids = tc.wet_pwet_nodes
    bad = ids[q[ids] < 0.]
    if not bad.size:
        return
    deficit = -q[bad]
    q[bad] = 0.
    neighbors = np.column_stack([side[bad] for side in tc._correction_neighbors()])
    valid = (neighbors >= 0) & (tc.grid.status_at_node[neighbors] == 0)
    if not tc.terrain_barrier:
        valid &= np.isin(neighbors, ids)
    weight = np.where(valid, np.maximum(q[neighbors], 0.), 0.)
    total = weight.sum(axis=1)
    request = weight * np.divide(deficit, total, out=np.zeros_like(total),
                                 where=total > 0)[:, None]
    mask = request > 0
    donor, inv = np.unique(neighbors[mask], return_inverse=True)
    # Sum simultaneous requests before debiting a shared neighbor.
    demand = np.bincount(inv.ravel(), weights=request[mask], minlength=len(donor))
    debit = np.minimum(q[donor], demand)
    q[donor] -= debit
    missing = max(0., deficit.sum() - debit.sum())
    tc.correction_residual[index] += missing * tc.grid.dx * tc.grid.dy


def correct(tc):
    """Repair grains first. Salt is transported but does not displace water."""
    for k, q in enumerate(tc.Ch_i_temp, 1):
        _repair(tc, q, k)
    h = tc.h_temp
    if tc.negative_correction == "redistribute":
        _repair(tc, h, 0)
        return
    ids = tc.wet_pwet_nodes
    # Restrict the common no-deficit path to active cells.
    solid = np.zeros(ids.size)
    for q in tc.Ch_i_temp[:tc.nsed]:
        solid += q[ids]
    if np.any(h[ids] < solid):
        carrier = np.zeros_like(h)
        carrier[ids] = h[ids] - solid
        _repair(tc, carrier, 0)
        h[ids] = solid + carrier[ids]
