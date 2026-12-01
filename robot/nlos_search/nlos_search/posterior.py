"""Sound as evidence for map hypotheses: source posterior and frontier choice of the planner methods cpost and post.
Self-contained (numpy, scipy) so that the same code runs in the simulation (sim/posterior.py, eval_search_gs.py) and
on the robot (planner.py). Grid arrays [row(y), col(x)]; directions atan2(d row, d col) in rad.

choose_frontier_cpost (method cpost, the default of search_node; ported from eval_search_gs.py `cpost` / `upost`):
the reports of the acoustic model (heard with a direction / not heard) weight the map hypotheses; the source
posterior is their weighted mixture; the target is the frontier of least expected travel. With sight=False (the
node's default) the target becomes the posterior peak once enough of the posterior lies in known space, and arrival
is declared from the posterior mass near the robot.
choose_frontier_post (method post): the peak of the first-arrival spectrum as the observation, with the bearing
error model BEAR_SIGMA / BEAR_EPS.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

BEAR_SIGMA, BEAR_EPS = np.radians(26.5), 0.31     # bearing error model
K3, K5 = np.ones((3, 3), bool), np.ones((5, 5), bool)
_RAYS = {}


def grid_graph(trav):
    """Sparse 8-neighbor graph of the cells where trav is True (edge length 1 or sqrt(2) cells), as core.grid_graph."""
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
    """Angle (rad) wrapped to [-pi, pi)."""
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


def bearing_fields(graph, btrav, bfree, stations):
    """[S, n, m] float32: direction of the first sound at each station (y, x) for a source in every cell (radians,
    atan2(d row, d col)); nan where there is none (cell not connected, closer than one cell, station outside the
    traversable space by more than 2 cells). The first sound arrives along the first segment of the shortest path
    through the believed free space (the wave-validated surrogate of surrogate.py). All cells at once: Dijkstra from
    the stations with predecessors; the cell seen from the station that lies last on the path to c (its direction is
    the first segment) is found by pointer jumping on the predecessor tree; visibility by ray casting (visible_from)."""
    n, m = btrav.shape
    phi = np.full((len(stations), n, m), np.nan, np.float32)
    ty, tx = np.where(btrav)
    if len(ty) == 0 or not stations:
        return phi
    roots = []
    for (y, x) in stations:
        if btrav[y, x]:
            roots.append(y * m + x)
        else:
            j = int(np.argmin((ty - y) ** 2 + (tx - x) ** 2))
            roots.append(int(ty[j]) * m + int(tx[j]) if (ty[j] - y) ** 2 + (tx[j] - x) ** 2 <= 8 else -1)
    ok = [i for i, r in enumerate(roots) if r >= 0]
    if not ok:
        return phi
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
    return phi


def loglik_field(phi, thetas, sigma=BEAR_SIGMA, eps=BEAR_EPS):
    """[n, m]: log-likelihood of the heard directions thetas [S] for a source in every cell (phi of bearing_fields)."""
    floor = eps / (2 * np.pi)
    e = wrap(np.asarray(thetas, np.float32)[:, None, None] - phi)
    p = floor + (1 - eps) * np.exp(-0.5 * (e / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return np.log(np.where(np.isnan(phi), floor, p)).sum(0)


def hypothesis(of, oo, free_k, obs_dirs, kt, pos, blocked=None, sigma=BEAR_SIGMA, eps=BEAR_EPS):
    """One map hypothesis (free_k [n, m] bool: its free cells; only the unobserved ones are used) under the heard
    directions obs_dirs [(y, x, theta), ...] (method post). kt: known traversable cells, kept traversable in every
    hypothesis. Returns dict: bfree, btrav, graph, log_e (log evidence, -inf without
    candidate cells), post [n, m] (posterior of the source, None without candidates), mode (its peak cell)."""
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
        phi = bearing_fields(graph, btrav, bfree, [(int(y), int(x)) for y, x, _ in obs_dirs])
        ll = loglik_field(phi, [th for _, _, th in obs_dirs], sigma, eps)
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
    """Shortest-path distance (cells) from cell over graph; inf outside btrav."""
    n, m = btrav.shape
    d = dijkstra(graph, directed=False, indices=cell[0] * m + cell[1]).reshape(n, m).astype(np.float32)
    d[~btrav] = np.inf
    return d


def choose_frontier_post(of, oo, pos, obs_dirs, free_samples, rng, n_goals=12, blocked=None,
                         sigma=BEAR_SIGMA, eps=BEAR_EPS, return_hyps=False):
    """Method post: frontier of least expected travel to the source under the joint posterior of (map hypothesis,
    source cell), with the heard directions obs_dirs [(y, x, theta)] as the observation.

    Model: for one hypothesis k and a source in cell c, the direction heard at a listening point (peak of the
    first-arrival spectrum) is the first segment of the shortest path to c (bearing_fields), with the error model
    wrapped normal BEAR_SIGMA plus a uniform share BEAR_EPS.
      log L_k(c) = sum over listening points of log p(heard direction | source in c, hypothesis k)   (every cell c)
      evidence   E_k = mean of L_k(c) over the candidate cells of hypothesis k (uniform prior of the source over its
                   unobserved traversable cells connected to the robot): the source is integrated out
      weights    w_k = E_k / sum E_k;  posterior of the source p(c | k) proportional to L_k(c) on the candidates
    This differs from generative:pfw (core.choose_frontier), where each hypothesis carries a single source point
    (the peak of a network output) and is weighted by the likelihood at that point only.
    Decision: expectation over n_goals (hypothesis, source cell) pairs drawn from the joint posterior (systematic
    resampling over the hypotheses, cells drawn within each).

    free_samples: [K, n, m] bool, free cells of the K hypotheses. rng: numpy Generator for the goal draws.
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
    hyps = [hypothesis(of, oo, fk, obs_dirs, kt, (y, x), blocked, sigma, eps) for fk in free_samples]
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


# ---- reports of the acoustic model: method cpost, in use (eval_search_gs.py `cpost` / `upost`) ---------------------
class ObsModel:
    """Measured behavior of the acoustic model (am_joint.py errmodel -> obs_model.npz): dens [2, 36] density of the
    deviation of the reported direction per rad, by path class (0 in line of sight, 1 not) in 5 degree bins; ph
    [2, 2, L + 1] probability of hearing by (another sound present, class, length bin); len_edges [L] meters; p_silent
    share of listens during which the source is quiet. out: share of reports from any direction."""

    def __init__(self, fn, out=0.05):
        z = np.load(fn)
        self.kern = (1 - out) * z["dens"] + out / (2 * np.pi)
        self.ph, self.len_edges, self.p_silent = z["ph"], z["len_edges"], float(z["p_silent"])


def visible_set(free, ry, rx):
    """Free cells in line of sight of (ry, rx) (score_openings.visible_set of the simulation)."""
    ys, xs = np.nonzero(free)
    n = np.maximum(np.abs(ys - ry), np.abs(xs - rx)) * 2 + 1
    t = np.minimum(np.arange(int(n.max()))[None, :] / np.maximum(n[:, None] - 1, 1), 1.0)
    ok = free[np.round(ry + (ys[:, None] - ry) * t).astype(int), np.round(rx + (xs[:, None] - rx) * t).astype(int)].all(1)
    V = np.zeros_like(free)
    V[ys[ok], xs[ok]] = True
    return V


# eval_search_gs.py NOSIGHT [DESIGN]: APPROACH, ARRIVE shares (of the goal draws or of the posterior); ARRIVE_R,
# REACH cells (planner.py uses REACH = 1 m as its default arrival radius for arr="mass")
APPROACH, ARRIVE, ARRIVE_R, REACH = 0.5, 2 / 3, 10, 5


def choose_frontier_cpost(of, oo, pos, reports, other, free_samples, rng, om, n_goals=12, blocked=None, cell_m=0.2,
                          sight=True, arr="draws", arr_r=ARRIVE_R, arr_p=0.5):
    """Method cpost (in use): frontier of least expected travel under the joint posterior of (map hypothesis, source
    cell), with what the acoustic model reported at the listening points as the observation.
    reports [((y, x), +1 heard / -1 listened and not heard, direction rad or None)]: one entry per listen, in order
    (two listens at the same cell are two entries); other: another sound is present; free_samples [K, n, m] bool
    (free cells of the K map hypotheses) or None (`upost`: one hypothesis in which every cell not seen as occupied is
    free); om: ObsModel; cell_m: meters per cell (path lengths for om).
    For a source in cell c of a hypothesis the sound reaches a listening point along the shortest path through the
    believed free space; the reported direction is the bearing of the last cell of that path the listening point sees.
    Its likelihood and the probability of hearing depend on whether c is in line of sight and on the path length (om).
    sight=True: the source is recognized once its cell is seen (the simulation's assumption), so seen cells are no
    candidates. sight=False (no recognition, eval_search_gs.py NOSIGHT): seen cells stay candidates; when at least
    APPROACH of the goal draws lie in the known reachable space the target is their medoid instead of a frontier
    (info["approach"]), and when the robot is within REACH of it with at least ARRIVE of the draws within ARRIVE_R the
    search ends (target None, info["arrived"]). arr="mass": the same two decisions from the posterior itself: the
    search ends when the probability that the source is within arr_r cells of the robot is arr_p or more
    (info["p_near"]); the target is the peak of the posterior (smoothed, 1.5 cells) among the known reachable cells
    when APPROACH of the posterior lies there (info["p_known"]). search_node uses sight=False, arr="mass", arr_r 1 m,
    arr_p 0.8 by default.
    Returns (target cell, distance field from the robot, info) or (None, d, info) without a frontier; info: weights,
    goals (posterior peak per hypothesis), ess, n_frontier, mass (posterior of the source [n, m], hypotheses mixed)."""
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
    if not fr.any() and sight:
        return None, d, {"reason": "no frontier"}
    fy, fx = np.where(fr)
    if free_samples is None:
        free_samples = np.ones((1, n, m), bool)
    ko, idx = (1 if other else 0), np.arange(n * m)
    hyps = []
    for fk in free_samples:
        bfree = of | (unknown & fk)
        btrav = ndimage.binary_erosion(bfree, structure=K3) | kt
        if blocked is not None:
            btrav &= ~blocked
        gt, ga = grid_graph(btrav), grid_graph(bfree)        # robot paths (eroded) / sound paths (believed free)
        # candidate source cells: believed traversable and reachable from the robot (sight=True: not yet observed)
        cand = (btrav if not sight else btrav & ~of).ravel() & np.isfinite(dijkstra(gt, directed=False, indices=y * m + x))
        if not cand.any():
            hyps.append(None)
            continue
        ll = np.zeros(n * m)                                 # log-likelihood of all reports, source in every cell
        for (sy, sx), h, th in reports:
            dist, pred = dijkstra(ga, directed=False, indices=sy * m + sx, return_predecessors=True)
            vis = visible_set(bfree, sy, sx).ravel()
            fp = np.where(vis | (pred < 0), idx, pred)
            for _ in range(12):                              # last cell of the path that the listening point sees
                fp = fp[fp]
            ok = np.isfinite(dist) & vis[fp]
            cls = (~vis).astype(int)                         # path class: 0 in line of sight, 1 not
            # probability of hearing a source in each cell (another sound present, path class, path length in m)
            ph = om.ph[ko, cls, np.digitize(dist * cell_m, om.len_edges)] * (1 - om.p_silent)
            if h > 0:
                dev = np.abs((th - np.arctan2(fp // m - sy, fp % m - sx) + np.pi) % (2 * np.pi) - np.pi)
                b = np.minimum((np.degrees(dev) / 5).astype(int), 35)
                kd = np.where(cls == 0, om.kern[0][b], om.kern[1][b])
                kd = np.where(idx == sy * m + sx, 1 / (2 * np.pi), kd)    # source in the listening cell: no direction
                ll += np.where(ok, np.log(ph) + np.log(kd), np.log(1e-6))
            else:
                ll += np.where(ok, np.log(1 - ph), 0.0)
        mx = ll[cand].max()
        L = np.where(cand, np.exp(ll - mx), 0.0)
        hyps.append((mx + np.log(L[cand].mean()), L / L.sum(), gt))
    ok_h = [k for k, h in enumerate(hyps) if h is not None]
    info = {"n_frontier": int(len(fy)), "goals": [None] * len(hyps)}
    if not ok_h:                                             # no hypothesis leaves room for the source: nearest frontier
        info.update(weights=[round(1.0 / len(hyps), 4)] * len(hyps), ess=float(len(hyps)), no_candidates=True)
        if not len(fy):
            return None, d, dict(info, reason="no frontier")
        j = int(np.argmin(d[fy, fx]))
        return (int(fy[j]), int(fx[j])), d, info
    le = np.array([hyps[k][0] for k in ok_h])
    w = np.exp(le - le.max())
    w /= w.sum()
    tot, draws = np.zeros(len(fy)), []
    for k in rng.choice(len(ok_h), size=n_goals, p=w):
        post, gt = hyps[ok_h[k]][1], hyps[ok_h[k]][2]
        c = int(rng.choice(n * m, p=post))
        draws.append((c // m, c % m))
        dg = dijkstra(gt, directed=False, indices=c).reshape(n, m)[fy, fx]
        tot += np.where(np.isfinite(dg), dg, 2.0 * np.hypot(fy - c // m, fx - c % m) + 20)
    wf = np.zeros(len(hyps))
    wf[ok_h] = w
    mass = sum(wk * hyps[k][1] for wk, k in zip(w, ok_h)).reshape(n, m)
    for k in ok_h:
        pk = ndimage.gaussian_filter(hyps[k][1].reshape(n, m), 1.5)
        info["goals"][k] = tuple(int(v) for v in np.unravel_index(int(np.argmax(pk)), pk.shape))
    info.update(weights=[round(float(v), 4) for v in wf], ess=float(1.0 / (w ** 2).sum()), mass=mass)
    if not sight and arr == "mass":
        mf = mass.ravel()
        p_near = float(mf[np.hypot(idx // m - y, idx % m - x) <= arr_r].sum())
        p_known = float(mf[np.isfinite(d).ravel()].sum())
        info.update(p_near=round(p_near, 3), p_known=round(p_known, 3))
        if p_near >= arr_p:
            return None, d, dict(info, arrived=True, reason="arrived at the source")
        if p_known >= APPROACH:
            sm = ndimage.gaussian_filter(mass, 1.5) * np.isfinite(d)
            c = np.unravel_index(int(np.argmax(sm)), sm.shape)
            return (int(c[0]), int(c[1])), d, dict(info, approach=True)
        if not len(fy):
            return None, d, dict(info, reason="no frontier")
    elif not sight:
        dr = np.array(draws)
        kn = np.isfinite(d[dr[:, 0], dr[:, 1]])
        info["known_share"] = round(float(kn.mean()), 2)
        if kn.mean() >= APPROACH:
            q = dr[kn]
            med = q[int(np.argmin(np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1]).sum(1)))]
            near = float(np.mean(np.hypot(dr[:, 0] - y, dr[:, 1] - x) <= ARRIVE_R))
            info.update(approach=True, near_share=round(near, 2))
            if np.hypot(med[0] - y, med[1] - x) <= REACH and near >= ARRIVE:
                return None, d, dict(info, arrived=True, reason="arrived at the source")
            return (int(med[0]), int(med[1])), d, info
        if not len(fy):
            return None, d, dict(info, reason="no frontier")
    j = int(np.argmin(d[fy, fx] + tot / n_goals))
    return (int(fy[j]), int(fx[j])), d, info
