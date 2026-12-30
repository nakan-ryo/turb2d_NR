"""Experimental conservative scalar transport on Landlab raster faces."""
import numpy as np
from .wetdry import blocked_front_links

LIMITERS = ("mc", "minmod", "vanleer", "superbee")


def slope(a, b, limiter):
    """Signed limited cell increment from backward/forward differences."""
    x, y = np.abs(a), np.abs(b)
    if limiter == "mc":
        s = np.minimum(2*np.minimum(x, y), .5*(x+y))
    elif limiter == "minmod":
        s = np.minimum(x, y)
    elif limiter == "vanleer":
        s = np.divide(2*x*y, x+y, out=np.zeros_like(x), where=x+y > 0)
    elif limiter == "superbee":
        s = np.maximum(np.minimum(2*x, y), np.minimum(x, 2*y))
    else:
        raise ValueError(limiter)
    return np.where(np.signbit(a) == np.signbit(b), np.copysign(s, a), 0.)


def transport(tc):
    """Normal Hancock predictor, unsplit flux balance, fixed boundary reservoirs."""
    g = tc.grid
    # A boolean face mask both deduplicates links and guards the upstream stencil.
    opened = np.zeros(len(g.nodes_at_link)+1, dtype=bool)
    opened[tc.wet_pwet_links] = True
    for blocked in blocked_front_links(tc):
        opened[blocked] = False
    f = np.flatnonzero(opened)
    closed = g.status_at_node == g.BC_NODE_IS_CLOSED
    a, b = g.nodes_at_link[f].T
    opened[f[closed[a] | closed[b]]] = False
    f = f[opened[f]]
    a, b = g.nodes_at_link[f].T
    horizontal = g.links_at_node[a, 0] == f
    u = np.where(horizontal, tc.u_temp[f], tc.v_temp[f])
    d = np.where(u >= 0, a, b)
    r = np.where(u >= 0, b, a)
    c = np.minimum(1., np.abs(u)*tc.dt_local/np.where(horizontal, g.dx, g.dy))
    # E,N,W,S raster order. Missing links (-1) map to the false sentinel.
    direction = (~horizontal).astype(np.int8) + 2*(u >= 0)
    back = g.links_at_node[d, direction]
    up = np.where(opened[back], g.adjacent_nodes_at_node[d, direction], d)
    predictor = .5*(1.-c)
    core = tc.core_nodes
    n = g.number_of_nodes

    def advance(q):
        base = q[d]
        inc = slope(base-q[up], q[r]-base, tc.muscl_limiter)
        flux = c*np.maximum(0., base+predictor*inc)
        outgoing = np.bincount(d, weights=flux, minlength=n)
        limited = core[outgoing[core] > q[core]]
        if limited.size:
            factor = np.ones(n)
            factor[limited] = np.maximum(q[limited], 0.) / outgoing[limited]
            flux *= factor[d]
            outgoing[limited] = np.maximum(q[limited], 0.)
        incoming = np.bincount(r, weights=flux, minlength=n)
        q[core] = q[core]-outgoing[core]+incoming[core]

    # Transport carrier and grains separately. Their sum defines the mixture
    # flux, keeping each constituent nonnegative without storing faces x grains.
    h = tc.h_temp
    grains = tc.Ch_i_temp[:tc.nsed]
    carrier = h-grains.sum(axis=0)
    if np.any(carrier[core] < -1.e-12):
        raise ValueError("MUSCL requires total sediment volume <= flow volume")
    np.maximum(carrier, 0., out=carrier)
    advance(carrier)
    for q in tc.Ch_i_temp:
        advance(q)
    tc.Ch_temp[:] = tc.Ch_i_temp.sum(axis=0)
    solid = tc.Ch_temp if not tc.salt else grains.sum(axis=0)
    h[core] = carrier[core]+solid[core]
