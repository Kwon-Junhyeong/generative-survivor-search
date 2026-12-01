"""Grid search computations ported from the simulation (sim/: common.py, gen_data.py, surrogate.py, gen_data_gs.py),
copied without changes in behavior so that the robot runs what was evaluated.
Robot additions (not in the simulation): the `blocked` cells of failed goals (argument None = as simulated),
disk_mask, and map_change, the test for deciding again while moving (search_node).
The method in use (cpost, posterior.py) needs only the constants, waypoint, disk_mask and map_change from here; the
frontier rules and model inputs (choose_frontier*, fan, condition, condition_gs) serve the older planner methods.

Grid: N x N cells of CELL meters, arrays [row(y), col(x)]; angles atan2(d_row, d_col). On the robot the grid is
a window of the SLAM map with row = +y and col = +x of the map frame (row 0 = lowest y), so grid angles are map-frame
angles.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

N = 128             # cells per side (common.N)
CELL = 0.2          # meters per cell (common.CELL)
K_BINS = 24         # direction bins (common.K_BINS)
MOVE = 15           # cells moved before the next decision (3 m)
FAN_WINDOW = 12     # stops whose fans are averaged
BEAR_SIGMA, BEAR_EPS = np.radians(26.5), 0.31     # bearing error model
K3, K5 = np.ones((3, 3), bool), np.ones((5, 5), bool)
_NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
       (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]
_YY, _XX = np.mgrid[0:N, 0:N].astype(np.float32)


# ---------------------------------------------------------------------------------------------- common.py
def descend(dist, y, x, max_len=4000):
    """Follow the distance field downhill from (y, x) to a seed; returns list of cells incl. start."""
    n, m = dist.shape
    path = [(y, x)]
    if not np.isfinite(dist[y, x]):
        return path
    while dist[y, x] > 0 and len(path) < max_len:
        by, bx, bv = y, x, dist[y, x]
        for dy, dx, _ in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < n and 0 <= xx < m and dist[yy, xx] < bv:
                by, bx, bv = yy, xx, dist[yy, xx]
        if (by, bx) == (y, x):
            break
        y, x = by, bx
        path.append((y, x))
    return path


def fan(hist, ry, rx):
    """Project a direction histogram hist[K] measured at (ry, rx) onto the grid as a bearing likelihood."""
    ang = np.arctan2(_YY - ry, _XX - rx)
    f = (ang % (2 * np.pi)) / (2 * np.pi) * K_BINS - 0.5
    i0 = np.floor(f).astype(np.int32)
    w = f - i0
    out = hist[i0 % K_BINS] * (1 - w) + hist[(i0 + 1) % K_BINS] * w
    out[int(ry), int(rx)] = hist.max()
    return out.astype(np.float32)


# ---------------------------------------------------------------------------------------------- gen_data.py
def grid_graph(trav):
    """Sparse 8-neighbor graph of the cells where trav is True (edge length 1 or sqrt(2) cells)."""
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
        rows.append(ia[ok]); cols.append(ib[ok]); w.append(np.full(ok.sum(), c, np.float32))
    r, c_, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    return csr_matrix((w, (r, c_)), shape=(n * m, n * m))


# ---------------------------------------------------------------------------------------------- surrogate.py
def wrap(a):
    """Angle (rad) wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def visible(free, a, b):
    """True if the straight segment from cell a to cell b (row, col) passes only through free cells."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    ys = np.round(np.linspace(a[0], b[0], n)).astype(int)
    xs = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return bool(free[ys, xs].all())


def peak_dir(h):
    """Circular-mean direction of the three bins around the peak of an angular spectrum (radians)."""
    k = int(np.argmax(h))
    idx = np.arange(k - 1, k + 2) % len(h)
    ang = (idx + 0.5) / len(h) * 2 * np.pi
    return np.arctan2((h[idx] * np.sin(ang)).sum(), (h[idx] * np.cos(ang)).sum())


# ---------------------------------------------------------------------------------------------- frontier rules
def dist_from(trav, y, x):
    """Shortest-path distance (cells) from (y, x) through the traversable cells; inf elsewhere."""
    d = dijkstra(grid_graph(trav), directed=False, indices=y * N + x).reshape(N, N).astype(np.float32)
    d[~trav] = np.inf
    return d


def goal_field(kt, bfree, g, blocked=None):
    """Distance field (cells) from the believed goal g through the believed free space (None if g is far from it).
    blocked: cells where the robot failed to pass (robot addition, None in the simulation)."""
    btrav = ndimage.binary_erosion(bfree, structure=K3) | kt
    if blocked is not None:
        btrav &= ~blocked
    by, bx = np.where(btrav)
    if len(by) == 0:
        return None
    j = int(np.argmin((by - g[0]) ** 2 + (bx - g[1]) ** 2))
    if (by[j] - g[0]) ** 2 + (bx[j] - g[1]) ** 2 <= 36:
        return dist_from(btrav, int(by[j]), int(bx[j]))
    return None


def cost_from_field(dg, fy, fx, g):
    """Travel (cells) from the frontier cells (fy, fx) to the goal g; 2 x straight distance + 20 where dg is None
    or inf."""
    euclid = np.hypot(fy - g[0], fx - g[1])
    if dg is None:
        return 2.0 * euclid + 20
    v = dg[fy, fx]
    return np.where(np.isfinite(v), v, 2.0 * euclid + 20)


def bearing_loglik(obs_dirs, bfree, dg):
    """Log-likelihood of the directions heard at the remembered stops under one map hypothesis.
    Predicted direction at a stop = first segment of the shortest believed path from the stop to the source."""
    floor = BEAR_EPS / (2 * np.pi)
    ll = 0.0
    for (y, x, th) in obs_dirs:
        p = floor
        if dg is not None and np.isfinite(dg[y, x]) and dg[y, x] >= 1:
            path = descend(dg, y, x)
            pred = None
            for j in range(len(path) - 1, 0, -1):
                if j == 1 or visible(bfree, path[0], path[j]):
                    pred = np.arctan2(path[j][0] - y, path[j][1] - x)
                    break
            if pred is not None:
                e = wrap(th - pred)
                p += (1 - BEAR_EPS) * np.exp(-0.5 * (e / BEAR_SIGMA) ** 2) / (BEAR_SIGMA * np.sqrt(2 * np.pi))
        ll += np.log(p)
    return ll


def condition(of, oo, fans, pos):
    """Input [5, N, N] of the earlier "fan" model (planner kind "fan"): observed free, observed occupied, mean early
    fan, mean full fan, robot blob (Gaussian, sigma 1.5 cells, at pos)."""
    z = np.zeros((N, N), np.float32)
    fe = np.round(np.mean([f[0] for f in fans], 0) * 255) / 255 if fans else z
    ff = np.round(np.mean([f[1] for f in fans], 0) * 255) / 255 if fans else z
    rb = np.exp(-((_YY - pos[0]) ** 2 + (_XX - pos[1]) ** 2) / (2 * 1.5 ** 2))
    return np.stack([of, oo, fe, ff, rb]).astype(np.float32)


def traversable(of, blocked=None):
    """Known traversable cells: observed free space eroded by one cell, minus the cells where the robot failed to
    pass (blocked, robot addition; None reproduces the simulation)."""
    kt = ndimage.binary_erosion(of, structure=K3)
    return kt if blocked is None else kt & ~blocked


def choose_frontier(of, oo, pos, obs_dirs, samples=None, weighted=True, blocked=None, source_anywhere=False):
    """Frontier of least (weighted) expected travel to the source, method generative:pfw (weighted=True) or :pf
    (equal weights); without samples: nearest frontier. Planner methods pfw, pf, frontier and gs (gs: equal weights,
    source_anywhere=True). samples [S, 2, N, N] in [-1, 1]: channel 0
    occupancy (< 0 free), channel 1 source field; each hypothesis's goal is the peak of its smoothed source field.
    blocked: cells removed from every path, the robot's and the hypotheses' (failed goals; None as simulated).
    Returns (target cell, distance field from the robot, info dict) or (None, d, info) when nothing is left."""
    kt = traversable(of, blocked)
    y, x = pos
    if not kt[y, x]:                                   # robot cell eroded away next to a wall: nearest known cell
        ys, xs = np.where(kt)
        if len(ys) == 0:
            return None, None, {"reason": "no traversable cells"}
        j = int(np.argmin((ys - y) ** 2 + (xs - x) ** 2))
        y, x = int(ys[j]), int(xs[j])
    d = dist_from(kt, y, x)
    unknown = ~of & ~oo
    fr = kt & ndimage.binary_dilation(unknown, structure=K5) & np.isfinite(d) & (d >= 2)
    if not fr.any():
        return None, d, {"reason": "no frontier"}
    fy, fx = np.where(fr)
    info = {"n_frontier": int(len(fy))}
    if samples is None:
        cost = d[fy, fx]
    else:
        costs, ll, goals = [], [], []
        for smp in samples:                            # [2, N, N] in [-1, 1]
            ps = ndimage.gaussian_filter((smp[1] + 1) / 2, 1.5)
            if not source_anywhere:                    # pfw / pf: the source lies in unknown space
                ps[~unknown] = 0
            g = np.unravel_index(int(np.argmax(ps)), ps.shape)
            bfree = of | (unknown & (smp[0] < 0))
            dg = goal_field(kt, bfree, g, blocked)
            costs.append(cost_from_field(dg, fy, fx, g))
            ll.append(bearing_loglik(obs_dirs, bfree, dg) if weighted else 0.0)
            goals.append((int(g[0]), int(g[1])))
        ll = np.array(ll, float)
        w = np.exp(ll - ll.max())
        w /= w.sum()
        cost = d[fy, fx] + sum(wk * ck for wk, ck in zip(w, costs))
        info.update(weights=[round(float(v), 4) for v in w], goals=goals)
    j = int(np.argmin(cost))
    return (int(fy[j]), int(fx[j])), d, info


def choose_frontier_doa(of, oo, pos, hist, blocked=None):
    """Bearing-following rule (planner method doa): the frontier best aligned with the current early-arrival
    histogram (map frame, K_BINS bins), with a small travel penalty. Without a heard direction yet (hist None) all
    bins are equal, which leaves the nearest frontier. Same frontier set and distance field as choose_frontier."""
    kt = traversable(of, blocked)
    y, x = pos
    if not kt[y, x]:
        ys, xs = np.where(kt)
        if len(ys) == 0:
            return None, None, {"reason": "no traversable cells"}
        j = int(np.argmin((ys - y) ** 2 + (xs - x) ** 2))
        y, x = int(ys[j]), int(xs[j])
    d = dist_from(kt, y, x)
    unknown = ~of & ~oo
    fr = kt & ndimage.binary_dilation(unknown, structure=K5) & np.isfinite(d) & (d >= 2)
    if not fr.any():
        return None, d, {"reason": "no frontier"}
    fy, fx = np.where(fr)
    h = np.zeros(K_BINS, np.float32) if hist is None else np.asarray(hist, np.float32)
    ang = np.arctan2(fy - y, fx - x) % (2 * np.pi)
    k = np.clip((ang / (2 * np.pi) * K_BINS).astype(int), 0, K_BINS - 1)
    cost = -(h[k] - 0.004 * d[fy, fx])
    j = int(np.argmin(cost))
    return (int(fy[j]), int(fx[j])), d, {"n_frontier": int(len(fy))}


def waypoint(d, target, move=MOVE):
    """Cell reached after `move` cells along the shortest known path to target (the simulation moves 3 m)."""
    path = descend(d, target[0], target[1])[::-1]
    return path[min(move, len(path) - 1)], path


# ---------------------------------------------------------------------------------------------- robot additions
def disk_mask(cells, radius):
    """N x N mask of the cells within `radius` cells of any of `cells` [(row, col), ...]."""
    m = np.zeros((N, N), bool)
    for (cy, cx) in cells:
        m |= (_YY - cy) ** 2 + (_XX - cx) ** 2 <= radius ** 2
    return m


def map_change(known0, of, oo, target, wp, min_new, dead_end_r=8):
    """Reason to decide again while moving, or None: the target turned out to be a wall, or a dead end (no
    frontier left within dead_end_r cells of it; a frontier that only recedes as the robot comes nearer does
    not count), a wall has appeared next to the waypoint, or the map has `min_new` cells that were unknown at the
    decision (known0: observed cells then)."""
    unknown = ~of & ~oo
    ty, tx = target
    if oo[ty, tx]:
        return "target is a wall"
    fr = ndimage.binary_erosion(of, structure=K3) & ndimage.binary_dilation(unknown, structure=K5)
    win = fr[max(ty - dead_end_r, 0):ty + dead_end_r + 1, max(tx - dead_end_r, 0):tx + dead_end_r + 1]
    if not win.any():
        return "target area is a dead end"
    wy, wx = wp
    if oo[max(wy - 1, 0):wy + 2, max(wx - 1, 0):wx + 2].any():
        return "wall found near the waypoint"
    new = int(((of | oo) & ~known0).sum())
    if new >= min_new:
        return "newly seen area %.1f m²" % (new * CELL * CELL)
    return None


# ---- generator conditioned on what was heard (sim/gen_data_gs.py, model_gs.py; planner method gs only) -------
MAX_STOPS = 14       # listening points kept (gen_data_gs.MAX_STOPS); also the length of the cpost report list
# likelihood of a deviation between the heard and the predicted arrival direction, per 5 degrees (measured on the
# acoustic model s2, sim/am_joint.py errmodel; floor 0.05 for outliers)
LIKE = np.array([1.0, 0.766, 0.529, 0.383, 0.271, 0.188, 0.148, 0.132, 0.118, 0.099, 0.08, 0.062, 0.05, 0.056, 0.064,
                 0.062, 0.062, 0.055] + [0.05] * 18)


def visible_set(free, ry, rx):
    """Free cells in line of sight of (ry, rx) (visible() for all cells at once)."""
    ys, xs = np.nonzero(free)
    n = np.maximum(np.abs(ys - ry), np.abs(xs - rx)) * 2 + 1
    t = np.minimum(np.arange(int(n.max()))[None, :] / np.maximum(n[:, None] - 1, 1), 1.0)
    ok = free[np.round(ry + (ys[:, None] - ry) * t).astype(int), np.round(rx + (xs[:, None] - rx) * t).astype(int)].all(1)
    V = np.zeros_like(free)
    V[ys[ok], xs[ok]] = True
    return V


def arrival_bearing(known_free, graph, y, x):
    """For every cell: the direction (rad, atan2(dy, dx)) in which a sound from that cell reaches (y, x) through the
    known free space (bearing of the first cell of the shortest known path that (y, x) does not see), and whether it
    is defined."""
    dist, pred = dijkstra(graph, directed=False, indices=y * N + x, return_predecessors=True)
    vis = visible_set(known_free, y, x).ravel()
    f = np.where(vis | (pred < 0), np.arange(N * N), pred)
    for _ in range(12):
        f = f[f]
    ok = np.isfinite(dist) & vis[f] & (f != y * N + x)
    return np.arctan2(f // N - y, f % N - x).astype(np.float32), ok


def evidence(known_free, obs):
    """obs [(y, x, heard direction rad)] -> likelihood of every known free cell under the heard directions, peak 1
    (zeros when nothing was heard)."""
    obs = [o for o in obs if known_free[o[0], o[1]]]
    if not obs:
        return np.zeros((N, N), np.float32)
    graph = grid_graph(known_free)
    L = np.ones(N * N)
    for y, x, th in obs:
        b, ok = arrival_bearing(known_free, graph, y, x)
        dev = np.abs((th - b + np.pi) % (2 * np.pi) - np.pi)
        L *= np.where(ok, LIKE[np.minimum((np.degrees(dev) / 5).astype(int), 35)], LIKE.mean())
    L = L.reshape(N, N) * known_free
    return (np.round(255 * L / max(L.max(), 1e-30)) / 255).astype(np.float32)


def condition_gs(of, oo, obs_target, obs_other, stops):
    """Generator input [5, N, N]: observed free, observed occupied, evidence of the target sound, of another sound,
    listening points (+1 heard, -1 listened and not heard; 3 x 3 cells). stops: [((y, x), +1 or -1)]."""
    pos, neg = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    for (y, x), h in stops:
        (pos if h > 0 else neg)[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 1
    return np.stack([of, oo, evidence(of, obs_target), evidence(of, obs_other), pos - neg * (pos == 0)]).astype(np.float32)
