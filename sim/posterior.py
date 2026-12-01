"""Sound as evidence for map hypotheses. Self-contained (numpy, scipy): the same file runs in the simulation
(eval_search_gs.py methods gpost and mpost) and on the robot (nlos_search).
Library, no script; the entry point is choose_frontier_post. The method cpost of eval_search_gs.py does not call this
file: its observation model (hearing probability, class-dependent error) and its arrival rule are in
eval_search_gs.post_decide.

Model: the map hypotheses come from the map completion model (samples of the unobserved cells given the SLAM map,
no sound). For one hypothesis and a source in cell c, the first sound at a listening point arrives along the first
segment of the shortest path from the listening point to c through the believed free space (the wave-validated
surrogate of surrogate.py). The direction heard there (peak of the first-arrival spectrum) has the error model
wrapped normal BEAR_SIGMA plus a uniform share BEAR_EPS.

  log L_k(c) = sum over listening points of log p(heard direction | source in c, hypothesis k)   (every cell c)
  evidence   E_k = mean of L_k(c) over the candidate cells of hypothesis k (uniform prior of the source over its
               unobserved traversable cells connected to the robot): the source is integrated out
  weights    w_k = E_k / sum E_k;  posterior of the source p(c | k) proportional to L_k(c) on the candidates

Unlike generative:pfw (the robot's core.choose_frontier), where each hypothesis carries a single source point (the
peak of a network output) and is weighted by the likelihood at that point only, the source is integrated over all
candidate cells.

Level term (optional, obs_lv): the level heard at the listening points adds the range the direction lacks. Level
model fitted on the wave simulation (40 new maps): level = source level - a 10 log10(path length)
- b [no line of sight] - e (path length behind the first corner, m), residual LEVEL["sigma"] dB, correlated between
listening points (exp(-distance / LEVEL["corr_m"])). The source level is unknown: a flat offset is integrated out, so
only the level differences between listening points count (at least two usable levels are needed).
The values of LEVEL are those of the 2D simulation; a real building needs its own fit.

Decision: frontier of least expected travel, expectation over n_goals (hypothesis, source cell) pairs drawn from
the joint posterior (systematic resampling over the hypotheses, cells drawn within each).

All directions for the cells of one hypothesis at once: Dijkstra from the listening points with predecessors; the
cell seen from the listening point that lies last on the path to c (its direction is the first segment) is found by
pointer jumping on the predecessor tree; visibility by ray casting on the believed free space.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

BEAR_SIGMA, BEAR_EPS = np.radians(26.5), 0.31     # bearing error model
CELL = 0.2                                        # meters per cell
# whole-response level, model M4 (2D wave simulation, 150-700 Hz): dB per 10 log10(m), dB without
# line of sight, dB per meter behind the first corner; residual std (dB) and its correlation length (m)
LEVEL = dict(a=1.02, b=0.01, e=0.64, sigma=2.69, corr_m=1.6)
K3, K5 = np.ones((3, 3), bool), np.ones((5, 5), bool)
_RAYS = {}


def grid_graph(trav):
    """Sparse 8-connected graph of the True cells of trav (copy of gen_data.grid_graph: the file is self-contained)."""
    n, m = trav.shape
    idx = np.arange(n * m).reshape(n, m)
    rows, cols, w = [], [], []

    def sl(d, size):
        return (slice(0, size - d), slice(d, size)) if d >= 0 else (slice(-d, size), slice(0, size + d))

    for dy, dx, c in [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)]:
        ra, rb = sl(dy, n)
        ca, cb = sl(dx, m)
        ia, ib = idx[ra, ca], idx[rb, cb]
        ok = trav[ra, ca] & trav[rb, cb]
        rows.append(ia[ok])
        cols.append(ib[ok])
        w.append(np.full(ok.sum(), c, np.float32))
    r, c_, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    return csr_matrix((w, (r, c_)), shape=(n * m, n * m))


def wrap(a):
    """Angle wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def visible_from(free, stations):
    """[S, n, m] bool: free cells in line of sight of each station (y, x). 720 rays sampled every cell; the gaps
    between far rays are closed by one dilation inside the free space."""
    n, m = free.shape
    if (n, m) not in _RAYS:
        ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        steps = np.arange(1.0, np.hypot(n, m) + 1.0)
        _RAYS[(n, m)] = (np.outer(np.sin(ang), steps), np.outer(np.cos(ang), steps))
    DY, DX = _RAYS[(n, m)]
    out = np.zeros((len(stations), n, m), bool)
    for i, (y, x) in enumerate(stations):
        yy, xx = np.rint(y + DY).astype(np.int32), np.rint(x + DX).astype(np.int32)
        inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < m)
        yc, xc = np.clip(yy, 0, n - 1), np.clip(xx, 0, m - 1)
        seen = np.cumsum(~free[yc, xc] | ~inb, axis=1) == 0
        out[i, yc[seen], xc[seen]] = True
        out[i, y, x] = True
        out[i] = ndimage.binary_dilation(out[i], structure=K3) & free
        out[i, y, x] = True
    return out


def station_fields(graph, btrav, bfree, stations):
    """For each station (y, x) and a source in every cell [S, n, m]:
      phi    direction of the first sound at the station (radians, atan2(d row, d col)); nan where there is none
             (cell not connected, closer than one cell, station outside the traversable space by more than 2 cells)
      dist   length of the shortest path (cells; inf where not connected)
      dfirst length of its first segment, from the station to the last cell of the path it sees (cells)
      los    the cell is seen from the station."""
    n, m = btrav.shape
    S = len(stations)
    phi = np.full((S, n, m), np.nan, np.float32)
    dist_o = np.full((S, n, m), np.inf, np.float32)
    dfirst = np.zeros((S, n, m), np.float32)
    los = np.zeros((S, n, m), bool)
    ty, tx = np.where(btrav)
    if len(ty) == 0 or not stations:
        return phi, dist_o, dfirst, los
    roots = []
    for (y, x) in stations:
        if btrav[y, x]:
            roots.append(y * m + x)
        else:
            j = int(np.argmin((ty - y) ** 2 + (tx - x) ** 2))
            roots.append(int(ty[j]) * m + int(tx[j]) if (ty[j] - y) ** 2 + (tx[j] - x) ** 2 <= 8 else -1)
    ok = [i for i, r in enumerate(roots) if r >= 0]
    if not ok:
        return phi, dist_o, dfirst, los
    root = np.array([roots[i] for i in ok])
    dist, pred = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
    vis = visible_from(bfree, [stations[i] for i in ok]).reshape(len(ok), -1)
    vis[np.arange(len(ok)), root] = True
    idx = np.broadcast_to(np.arange(n * m), pred.shape)
    f = np.where(vis | (pred < 0), idx, pred)          # one step towards the station unless the cell is seen from it
    for _ in range(16):                                # pointer jumping: 2^16 steps cover any path on the grid
        f2 = np.take_along_axis(f, f, 1)
        if np.array_equal(f2, f):
            break
        f = f2
    sy = np.array([stations[i][0] for i in ok], np.float32)[:, None]
    sx = np.array([stations[i][1] for i in ok], np.float32)[:, None]
    ang = np.arctan2(f // m - sy, f % m - sx).astype(np.float32)
    ang[~np.isfinite(dist) | (dist < 1) | (f == root[:, None])] = np.nan
    phi[ok] = ang.reshape(len(ok), n, m)
    dist_o[ok] = dist.reshape(len(ok), n, m)
    dfirst[ok] = np.where(np.isfinite(dist), np.take_along_axis(dist, f, 1), 0.0).reshape(len(ok), n, m)
    los[ok] = (vis & np.isfinite(dist)).reshape(len(ok), n, m)
    return phi, dist_o, dfirst, los


def bearing_fields(graph, btrav, bfree, stations):
    """phi of station_fields."""
    return station_fields(graph, btrav, bfree, stations)[0]


def loglik_field(phi, thetas, sigma=BEAR_SIGMA, eps=BEAR_EPS):
    """[n, m]: log-likelihood of the heard directions thetas [S] for a source in every cell (phi of bearing_fields)."""
    floor = eps / (2 * np.pi)
    e = wrap(np.asarray(thetas, np.float32)[:, None, None] - phi)
    p = floor + (1 - eps) * np.exp(-0.5 * (e / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return np.log(np.where(np.isnan(phi), floor, p)).sum(0)


def level_loglik(dist, dfirst, los, stations, levels, par=LEVEL, cell=CELL):
    """[n, m]: log-likelihood (up to a constant that is the same for every cell and hypothesis) of the levels (dB,
    any common reference) heard at the stations (y, x), for a source in every cell; dist, dfirst, los [S, n, m] of
    station_fields. Flat offset (source level) integrated out; residuals correlated between stations by distance."""
    S = len(stations)
    d_m = np.maximum(dist, 1.0) * cell
    pl = -(par["a"] * 10 * np.log10(d_m) + par["b"] * (~los) + par["e"] * np.maximum(dist - dfirst, 0.0) * cell)
    ok = np.isfinite(dist).all(0)
    r = np.where(ok, np.asarray(levels, np.float64)[:, None, None] - np.where(ok, pl, 0.0), 0.0)
    xy = np.asarray(stations, np.float64) * cell
    sep = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    cov = par["sigma"] ** 2 * (np.exp(-sep / par["corr_m"]) + 1e-3 * np.eye(S))
    ci = np.linalg.inv(cov)
    one = ci.sum(1)
    A = ci - np.outer(one, one) / one.sum()            # the offset projected out
    q = np.einsum("icd,ij,jcd->cd", r, A, r)
    cap = 3.0 * (S - 1) + 12.0                         # cells the levels contradict: all equally unlikely
    return -0.5 * np.where(ok, np.minimum(q, cap), cap)


def hypothesis(of, oo, free_k, obs_dirs, kt, pos, blocked=None, sigma=BEAR_SIGMA, eps=BEAR_EPS, obs_lv=None,
               level=LEVEL):
    """One map hypothesis (free_k [n, m] bool: its free cells; only the unobserved ones are used) under the heard
    directions obs_dirs [(y, x, theta), ...] and, with obs_lv (one level in dB or None per entry of obs_dirs), the
    heard levels. Returns dict: bfree, btrav, graph, log_e (log evidence, -inf without candidate cells), post [n, m]
    (posterior of the source, None without candidates), mode (its peak cell)."""
    unknown = ~of & ~oo
    bfree = of | (unknown & free_k)
    btrav = ndimage.binary_erosion(bfree, structure=K3) | kt
    if blocked is not None:
        btrav &= ~blocked
    graph = grid_graph(btrav)
    out = dict(bfree=bfree, btrav=btrav, graph=graph, log_e=-np.inf, post=None, mode=None)
    lab, _ = ndimage.label(btrav, structure=K3)
    here = lab[pos]
    if here == 0:
        ty, tx = np.where(btrav)
        if len(ty) == 0:
            return out
        j = int(np.argmin((ty - pos[0]) ** 2 + (tx - pos[1]) ** 2))
        here = lab[ty[j], tx[j]]
    cand = unknown & (lab == here)
    if not cand.any():
        return out
    if obs_dirs:
        st = [(int(y), int(x)) for y, x, _ in obs_dirs]
        phi, dist, dfirst, los = station_fields(graph, btrav, bfree, st)
        ll = loglik_field(phi, [th for _, _, th in obs_dirs], sigma, eps)
        use = [i for i, v in enumerate(obs_lv or []) if v is not None and np.isfinite(dist[i]).any()]
        if len(use) >= 2:
            ll = ll + level_loglik(dist[use], dfirst[use], los[use], [st[i] for i in use],
                                   [obs_lv[i] for i in use], level)
    else:
        ll = np.zeros(of.shape, np.float32)
    llc = ll[cand].astype(np.float64)
    mx = llc.max()
    pc = np.exp(llc - mx)
    out["log_e"] = float(mx + np.log(pc.mean()))
    post = np.zeros(of.shape)
    post[cand] = pc / pc.sum()
    out["post"] = post
    out["mode"] = tuple(int(v) for v in np.unravel_index(int(np.argmax(ndimage.gaussian_filter(post, 1.5))), post.shape))
    return out


def field_from(graph, btrav, cell):
    """Shortest-path distance (cells) from cell (y, x) on graph; inf outside btrav."""
    n, m = btrav.shape
    d = dijkstra(graph, directed=False, indices=cell[0] * m + cell[1]).reshape(n, m).astype(np.float32)
    d[~btrav] = np.inf
    return d


def choose_frontier_post(of, oo, pos, obs_dirs, free_samples, rng, n_goals=12, blocked=None,
                         sigma=BEAR_SIGMA, eps=BEAR_EPS, return_hyps=False, obs_lv=None, level=LEVEL):
    """Frontier of least expected travel to the source under the joint posterior of (map hypothesis, source cell).
    free_samples: [K, n, m] bool, free cells of the K hypotheses. rng: numpy Generator for the goal draws.
    obs_lv: heard levels (dB or None) aligned with obs_dirs, for the level term (None: directions only).
    Returns (target cell, distance field from the robot, info) or (None, d, info) when no frontier is left; info:
    weights [K], goals (posterior peak of every hypothesis, None without candidates), ess, n_frontier."""
    n, m = of.shape
    kt = ndimage.binary_erosion(of, structure=K3)
    if blocked is not None:
        kt &= ~blocked
    y, x = pos
    if not kt[y, x]:
        ys, xs = np.where(kt)
        if len(ys) == 0:
            return None, None, {"reason": "no traversable cells"}
        j = int(np.argmin((ys - y) ** 2 + (xs - x) ** 2))
        y, x = int(ys[j]), int(xs[j])
    d = field_from(grid_graph(kt), kt, (y, x))
    unknown = ~of & ~oo
    fr = kt & ndimage.binary_dilation(unknown, structure=K5) & np.isfinite(d) & (d >= 2)
    if not fr.any():
        return None, d, {"reason": "no frontier"}
    fy, fx = np.where(fr)
    hyps = [hypothesis(of, oo, fk, obs_dirs, kt, (y, x), blocked, sigma, eps, obs_lv, level) for fk in free_samples]
    log_e = np.array([h["log_e"] for h in hyps])
    info = {"n_frontier": int(len(fy)), "goals": [h["mode"] for h in hyps]}
    if not np.isfinite(log_e).any():                     # no hypothesis leaves room for the source: nearest frontier
        info.update(weights=[round(1.0 / len(hyps), 4)] * len(hyps), ess=float(len(hyps)), no_candidates=True)
        j = int(np.argmin(d[fy, fx]))
        return ((int(fy[j]), int(fx[j])), d, info) + ((hyps,) if return_hyps else ())
    w = np.exp(log_e - log_e[np.isfinite(log_e)].max())
    w /= w.sum()
    info.update(weights=[round(float(v), 4) for v in w], ess=float(1.0 / (w ** 2).sum()))
    counts = np.bincount(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n_goals)) / n_goals).clip(0, len(w) - 1),
                         minlength=len(w))
    tot = np.zeros(len(fy))
    for h, cnt in zip(hyps, counts):
        if cnt == 0:
            continue
        flat = rng.choice(n * m, size=int(cnt), p=h["post"].ravel())
        for c, k in zip(*np.unique(flat, return_counts=True)):
            g = (int(c) // m, int(c) % m)
            v = field_from(h["graph"], h["btrav"], g)[fy, fx]
            tot += k * np.where(np.isfinite(v), v, 2.0 * np.hypot(fy - g[0], fx - g[1]) + 20)
    j = int(np.argmin(d[fy, fx] + tot / n_goals))
    return ((int(fy[j]), int(fx[j])), d, info) + ((hyps,) if return_hyps else ())
