"""Geometric surrogate of the early-window (onset-gated) 4-microphone observation.

The wave simulation is replaced by a plane wave arriving from the first segment of the shortest free path
(taut path) to the source. Two quantities are drawn from a calibration table measured once on wave simulations,
conditioned on the path class (line of sight / number of bends, path length):
  * the deviation of the noise-free array bearing from the first-segment direction, and
  * the early-window level relative to the 1 m reference.
Deviations of consecutive stops are correlated through a Gaussian copula with coefficient RHO_STOP.
Additive noise is then applied exactly as in common.array_doa, and the same SRP-PHAT is evaluated.

The path geometry part (path_geometry, taut, visible) is shared more widely: it defines the direction labels of
am_joint.py and fa_ipd_proto.py (first segment of the taut shortest path) and the line of sight of score_openings.py
and the search code. Cells are 0.2 m map cells (row y, column x); directions are atan2(dy, dx) in rad.
"""
import math
import numpy as np
from common import C_SOUND, FREQS, MIC_OFF, K_BINS, CELL, srp_phat, descend

LOS_EDGES = np.array([0.0, 1.5, 3.0, 5.0, 8.0, 12.0, np.inf])           # path length (m), line of sight
NLOS_EDGES = np.array([0.0, 5.0, 10.0, 16.0, np.inf])                   # path length (m), per number of bends
MAX_BENDS = 4
MIN_ROWS = 50                 # a class with fewer calibration rows borrows a neighbor
LEVEL_OFFSET_DB = -2.0        # coherence loss of the real early window against a plane wave (fitted)
MIN_CELLS = 3                 # receivers closer than this path length (cells) are not calibrated
N_CLASS = (len(LOS_EDGES) - 1) + MAX_BENDS * (len(NLOS_EDGES) - 1)


# ----------------------------------------------------------------------------- path geometry
def wrap(a):
    """Angle (rad) wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def visible(free, a, b):
    """True when every cell on the straight line between cells a and b (sampled at half-cell steps) is free."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    ys = np.round(np.linspace(a[0], b[0], n)).astype(int)
    xs = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return bool(free[ys, xs].all())


def taut(free, path):
    """Pull a grid path taut: from each vertex jump to the farthest path cell in line of sight."""
    verts, cur = [path[0]], 0
    while cur < len(path) - 1:
        nxt = cur + 1
        for j in range(len(path) - 1, cur + 1, -1):
            if visible(free, path[cur], path[j]):
                nxt = j
                break
        verts.append(path[nxt])
        cur = nxt
    return verts


def path_geometry(free, dist, y, x, src):
    """Geometry of the shortest free path from receiver (y, x) to the source.
    dist: geodesic distance field from the source (cells). Returns dict(los, bends, length_m, turn_rad, ref_dir) or None
    (receiver unreachable or on the source cell); ref_dir = direction of the first segment (rad, atan2(dy, dx))."""
    if not np.isfinite(dist[y, x]) or dist[y, x] < 1:
        return None
    v = taut(free, descend(dist, y, x))
    seg = np.diff(np.array(v, float), axis=0)
    ang = np.arctan2(seg[:, 0], seg[:, 1])
    return dict(los=visible(free, (y, x), src), bends=len(v) - 2, length_m=float(np.hypot(seg[:, 0], seg[:, 1]).sum() * CELL),
                turn_rad=float(np.abs(wrap(np.diff(ang))).sum()) if len(ang) > 1 else 0.0, ref_dir=float(ang[0]))


def path_class(los, bends, length):
    """Integer class of a receiver: line of sight by length, otherwise by (bends, length)."""
    los, bends, length = np.asarray(los).astype(bool), np.asarray(bends).astype(int), np.asarray(length, float)
    c_los = np.clip(np.searchsorted(LOS_EDGES, length, side="right") - 1, 0, len(LOS_EDGES) - 2)
    nb = np.clip(bends, 1, MAX_BENDS) - 1
    c_nlos = (len(LOS_EDGES) - 1) + nb * (len(NLOS_EDGES) - 1) + \
        np.clip(np.searchsorted(NLOS_EDGES, length, side="right") - 1, 0, len(NLOS_EDGES) - 2)
    return np.where(los, c_los, c_nlos)


def peak_dir(h):
    """Circular-mean direction of the three bins around the peak of an angular spectrum (radians)."""
    k = int(np.argmax(h))
    idx = np.arange(k - 1, k + 2) % len(h)
    ang = (idx + 0.5) / len(h) * 2 * np.pi
    return np.arctan2((h[idx] * np.sin(ang)).sum(), (h[idx] * np.cos(ang)).sum())


# ----------------------------------------------------------------------------- calibration table
def _phi(z):
    """Standard normal distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


class Table:
    """Per path class, the measured pairs (noise-free bearing deviation, early level), sorted by deviation."""

    def __init__(self, los, bends, length, dev, level_db, rho=0.0):
        cls = path_class(los, bends, length)
        dev, level_db = np.asarray(dev, float), np.asarray(level_db, float)
        self.dev, self.lev = [], []
        for c in range(N_CLASS):
            d, l = dev[cls == c], level_db[cls == c]
            o = np.argsort(d)
            self.dev.append(d[o])
            self.lev.append(l[o])
        # a sparse class (e.g. four bends within 5 m) borrows the rows of the nearest length bin of the same group
        n_los, n_len = len(LOS_EDGES) - 1, len(NLOS_EDGES) - 1
        groups = [list(range(n_los))] + [list(range(n_los + b * n_len, n_los + (b + 1) * n_len)) for b in range(MAX_BENDS)]
        for grp in groups:
            full = [c for c in grp if len(self.dev[c]) >= MIN_ROWS]
            assert full, f"no path class of group {grp} has {MIN_ROWS} calibration rows"
            for c in grp:
                if len(self.dev[c]) < MIN_ROWS:
                    d = min(full, key=lambda f: abs(f - c))
                    self.dev[c], self.lev[c] = self.dev[d], self.lev[d]
        self.rho = float(rho)

    def rank(self, c, dev):
        """Quantile in (0, 1) of a deviation within class c."""
        return (np.searchsorted(self.dev[c], dev) + 0.5) / (len(self.dev[c]) + 1)

    def at(self, c, u):
        """(deviation, level incl. offset) at quantile u of class c."""
        i = min(int(u * len(self.dev[c])), len(self.dev[c]) - 1)
        return float(self.dev[c][i]), float(self.lev[c][i]) + LEVEL_OFFSET_DB

    def draw(self, rng, los, bends, length):
        """Independent draw for one receiver."""
        return self.at(int(path_class(los, bends, length)), rng.random())

    def draw_path(self, rng, geoms):
        """Correlated draws for consecutive stops. geoms: list of path_geometry dicts (None entries are skipped)."""
        out, z = [], None
        for g in geoms:
            e = rng.standard_normal()
            z = e if z is None else self.rho * z + math.sqrt(1.0 - self.rho ** 2) * e
            out.append(None if g is None else self.at(int(path_class(g["los"], g["bends"], g["length_m"])), _phi(z)))
        return out

    def save(self, path):
        np.savez(path, rho=self.rho, **{f"dev{c}": self.dev[c] for c in range(N_CLASS)},
                 **{f"lev{c}": self.lev[c] for c in range(N_CLASS)})

    @classmethod
    def load(cls, path):
        z, t = np.load(path), cls.__new__(cls)
        t.dev = [z[f"dev{c}"] for c in range(N_CLASS)]
        t.lev = [z[f"lev{c}"] for c in range(N_CLASS)]
        t.rho = float(z["rho"])
        return t


# ----------------------------------------------------------------------------- observation
def plane_wave(theta, level_db=0.0):
    """Unit-reference microphone spectra [F, 4] of a plane wave from bearing theta (same convention as srp_phat)."""
    u = np.array([np.sin(theta), np.cos(theta)])
    return 10 ** (level_db / 20) * np.exp(2j * np.pi * FREQS[:, None] * (MIC_OFF @ u)[None, :] / C_SOUND)


def surrogate_doa(theta_ref, dev, level_db, rng, snr_db=None, k_bins=K_BINS):
    """Angular spectrum [K] in [0, 1] of the surrogate early observation (one frame), cf. common.array_doa."""
    X = plane_wave(theta_ref + dev, level_db)[None]
    if snr_db is not None:
        sig = 10 ** (-snr_db / 20)                       # the reference magnitude is 1 here
        X = X + sig * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)
    s = srp_phat(X, k_bins)
    return ((s - s.min()) / max(s.max() - s.min(), 1e-12)).astype(np.float32)
