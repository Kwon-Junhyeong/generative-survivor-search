"""Shared utilities: map generation, LiDAR raycasting, geodesic distance, acoustic fan projection, SRP-PHAT.

Imported by almost every script of the folder. The map model and the search evaluation use gen_map, clearance,
lidar_scan, geodesic, descend and the constants below; the acoustic part (fan, srp_phat, array_doa, ...) serves the
scripts that work on simulated microphone spectra.
Grid convention: arrays are [row(y), col(x)], cell size CELL meters. occ==1 is solid, 0 is free.
Angles are atan2(dy, dx) in array coordinates (dy = row increase).
"""
import numpy as np
from scipy import ndimage

N = 128            # map cells per side
CELL = 0.2         # meters per cell  -> 25.6 m map
K_BINS = 24        # direction bins (15 deg)
LIDAR_RANGE = 10.0 # meters
STOP_SPACING = 5   # cells between observation stops (1 m)


# ----------------------------------------------------------------------------- map generation
def gen_map(rng, n=N, wmax=None):
    """Corridor-and-room floor plan. Returns uint8 occ[n,n] (1 solid). Corridors are 8 to 12 cells wide (1.6 to
    2.4 m); wmax (cells) widens the range to 8..wmax for wider building corridors (wmax=None keeps the original
    draws, so the seeds of the existing data sets give the same maps). Randomly transposed and flipped at the end;
    retried until the free share is between 0.18 and 0.60."""
    for _ in range(50):
        occ = np.ones((n, n), np.uint8)
        m = 3
        rects = []  # corridor rects (y0, y1, x0, x1, orient)

        wc = int(rng.integers(8, 13 if wmax is None else wmax + 1))
        y0 = int(rng.integers(32, n - 32 - wc))
        xa, xb = int(rng.integers(m, 18)), int(rng.integers(n - 18, n - m))
        occ[y0:y0 + wc, xa:xb] = 0
        rects.append((y0, y0 + wc, xa, xb, "h"))

        nb = int(rng.integers(2, 5))
        xs = []
        for _ in range(40):
            x = int(rng.integers(xa + 4, xb - (16 if wmax is None else wmax + 4)))
            if all(abs(x - q) >= (22 if wmax is None else wmax + 10) for q in xs):
                xs.append(x)
            if len(xs) == nb:
                break
        ends = []
        for x in xs:
            w = int(rng.integers(8, 12 if wmax is None else wmax + 1))
            kind = rng.choice(["up", "down", "both"], p=[0.3, 0.3, 0.4])
            yt, yb = y0, y0 + wc
            if kind in ("up", "both"):
                yt = int(rng.integers(m, max(m + 1, y0 - 16)))
            if kind in ("down", "both"):
                yb = int(rng.integers(min(n - m - 1, y0 + wc + 16), n - m))
            occ[yt:yb, x:x + w] = 0
            rects.append((yt, yb, x, x + w, "v"))
            ends.append((yt, yb, x, w))

        # optional secondary horizontal corridor joining two branches (makes a loop)
        if len(ends) >= 2 and rng.random() < 0.5:
            i, j = sorted(rng.choice(len(ends), 2, replace=False))
            a, b = ends[i], ends[j]
            w = int(rng.integers(8, 11 if wmax is None else wmax))
            cand = []
            if a[0] < y0 - 12 and b[0] < y0 - 12:
                cand.append(max(a[0], b[0]))
            if a[1] > y0 + wc + 12 and b[1] > y0 + wc + 12:
                cand.append(min(a[1], b[1]) - w)
            if cand:
                yy = int(rng.choice(cand))
                occ[yy:yy + w, a[2]:b[2] + b[3]] = 0
                rects.append((yy, yy + w, a[2], b[2] + b[3], "h"))

        # rooms attached to corridor sides through a door
        for _ in range(60):
            y0r, y1r, x0r, x1r, orient = rects[int(rng.integers(len(rects)))]
            rw, rd = int(rng.integers(14, 30)), int(rng.integers(14, 28))  # along, depth
            dw = int(rng.integers(4, 7))
            side = int(rng.integers(2))
            if orient == "h":
                if x1r - x0r < rw + 2:
                    continue
                xs0 = int(rng.integers(x0r, x1r - rw))
                ys0 = y0r - 1 - rd if side == 0 else y1r + 1
                box = (ys0, ys0 + rd, xs0, xs0 + rw)
                dpos = int(rng.integers(xs0 + 1, xs0 + rw - dw))
                door = (y0r - 1, y0r, dpos, dpos + dw) if side == 0 else (y1r, y1r + 1, dpos, dpos + dw)
            else:
                if y1r - y0r < rw + 2:
                    continue
                ys0 = int(rng.integers(y0r, y1r - rw))
                xs0 = x0r - 1 - rd if side == 0 else x1r + 1
                box = (ys0, ys0 + rw, xs0, xs0 + rd)
                dpos = int(rng.integers(ys0 + 1, ys0 + rw - dw))
                door = (dpos, dpos + dw, x0r - 1, x0r) if side == 0 else (dpos, dpos + dw, x1r, x1r + 1)
            a, b, c, d = box
            if a < m or c < m or b > n - m or d > n - m:
                continue
            if not occ[a - 1:b + 1, c - 1:d + 1].all():
                continue
            occ[a:b, c:d] = 0
            if rng.random() < 0.85:
                occ[door[0]:door[1], door[2]:door[3]] = 0

        # keep the largest connected free region
        lab, k = ndimage.label(occ == 0)
        if k == 0:
            continue
        sizes = ndimage.sum(occ == 0, lab, index=np.arange(1, k + 1))
        occ = np.where(lab == (1 + int(np.argmax(sizes))), 0, 1).astype(np.uint8)
        if rng.random() < 0.5:
            occ = occ.T.copy()
        if rng.random() < 0.5:
            occ = occ[::-1].copy()
        if rng.random() < 0.5:
            occ = occ[:, ::-1].copy()
        if 0.18 < (occ == 0).mean() < 0.60:
            return occ
    raise RuntimeError("map generation failed")


def clearance(occ):
    """Distance (cells) from each cell to the nearest solid cell."""
    return ndimage.distance_transform_edt(occ == 0)


# ----------------------------------------------------------------------------- LiDAR
_ANG = np.linspace(0, 2 * np.pi, 720, endpoint=False)
_STEPS = np.arange(0.5, LIDAR_RANGE / CELL + 0.5, 0.5)
_DY = np.outer(np.sin(_ANG), _STEPS)
_DX = np.outer(np.cos(_ANG), _STEPS)


def lidar_scan(occ, ry, rx, obs_free, obs_occ):
    """360-degree scan from cell (ry, rx); updates obs_free / obs_occ boolean maps in place.
    720 rays sampled every 0.5 cell up to LIDAR_RANGE; the first solid cell of a ray is marked occupied."""
    n = occ.shape[0]
    yy = np.rint(ry + _DY).astype(np.int32)
    xx = np.rint(rx + _DX).astype(np.int32)
    inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
    yyc, xxc = np.clip(yy, 0, n - 1), np.clip(xx, 0, n - 1)
    solid = (occ[yyc, xxc] == 1) | ~inb
    cs = np.cumsum(solid, axis=1)
    free_m = (cs == 0) & inb
    obs_free[yyc[free_m], xxc[free_m]] = True
    first = solid & (cs == 1) & inb
    obs_occ[yyc[first], xxc[first]] = True
    obs_free[ry, rx] = True


# ----------------------------------------------------------------------------- geodesic distance
_SQ2 = np.sqrt(2.0)
_NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
       (-1, -1, _SQ2), (-1, 1, _SQ2), (1, -1, _SQ2), (1, 1, _SQ2)]


def geodesic(trav, seeds, max_iter=600):
    """8-connected geodesic distance (cells) on a boolean traversable map from seed cells [(y,x),...]."""
    n, m = trav.shape
    d = np.full((n + 2, m + 2), np.inf, np.float32)
    t = np.zeros((n + 2, m + 2), bool)
    t[1:-1, 1:-1] = trav
    for (y, x) in seeds:
        if trav[y, x]:
            d[y + 1, x + 1] = 0.0
    for _ in range(max_iter):
        best = d.copy()
        for dy, dx, c in _NB:
            sh = d[1 + dy:n + 1 + dy, 1 + dx:m + 1 + dx] + c
            np.minimum(best[1:-1, 1:-1], sh, out=best[1:-1, 1:-1])
        best[~t] = np.inf
        if np.array_equal(best, d):
            break
        d = best
    return d[1:-1, 1:-1]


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


# ----------------------------------------------------------------------------- acoustic fan projection
_YY, _XX = np.mgrid[0:N, 0:N].astype(np.float32)


def fan(hist, ry, rx):
    """Project a direction histogram hist[K] measured at (ry, rx) onto the grid as a bearing likelihood."""
    ang = np.arctan2(_YY - ry, _XX - rx)
    f = (ang % (2 * np.pi)) / (2 * np.pi) * K_BINS - 0.5
    i0 = np.floor(f).astype(np.int32)
    w = f - i0
    out = hist[i0 % K_BINS] * (1 - w) + hist[(i0 + 1) % K_BINS] * w
    out[int(ry), int(rx)] = hist.max()
    return out.astype(np.float32)


def degrade_hist(h, rng, blur_bins=1.0, noise=0.05):
    """Mimic a small microphone array: circular angular blur plus a noise floor. h: [..., K] float."""
    k = np.arange(-3, 4)
    g = np.exp(-0.5 * (k / blur_bins) ** 2)
    g /= g.sum()
    out = np.zeros(h.shape, dtype=np.float32)
    for s, wgt in zip(k, g):
        out += wgt * np.roll(h, s, axis=-1)
    if rng is not None and noise > 0:
        out = out + noise * rng.random(out.shape).astype(np.float32) * out.max(axis=-1, keepdims=True)
    mx = out.max(axis=-1, keepdims=True)
    return out / np.maximum(mx, 1e-12)


# ----------------------------------------------------------------------------- microphone array (SRP-PHAT)
C_SOUND = 343.0
FREQS = np.array([150.0 + 50.0 * i for i in range(12)])           # must match fdtd.FREQS
MIC_OFF = np.array([(-0.05, 0.0), (0.05, 0.0), (0.0, -0.05), (0.0, 0.05)])   # (dy, dx) meters, order of fdtd._mics
_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def _steering(k_bins):
    """exp(-j 2 pi f ((r_i - r_j) . u(theta)) / c) for every bearing, frequency and microphone pair -> [K, F, P]."""
    th = (np.arange(k_bins) + 0.5) / k_bins * 2 * np.pi
    u = np.stack([np.sin(th), np.cos(th)], 1)                      # unit vector toward the source, (y, x)
    d = np.array([MIC_OFF[i] - MIC_OFF[j] for i, j in _PAIRS])    # [P, 2]
    tau = (u @ d.T) / C_SOUND                                      # [K, P]
    return np.exp(-2j * np.pi * FREQS[None, :, None] * tau[:, None, :])


_STEER = {K_BINS: _steering(K_BINS)}


def srp_phat(X, k_bins=K_BINS):
    """Steered response power with phase transform.
    X: complex [L, F, 4] microphone spectra of L frames (or [F, 4]). Returns the angular spectrum [K] (not normalized)."""
    if X.ndim == 2:
        X = X[None]
    if k_bins not in _STEER:
        _STEER[k_bins] = _steering(k_bins)
    Cij = np.stack([(X[:, :, i] * np.conj(X[:, :, j])).mean(0) for i, j in _PAIRS], 1)     # [F, P]
    Cij = Cij / np.maximum(np.abs(Cij), 1e-30)
    return np.real(_STEER[k_bins] * Cij[None]).sum((1, 2))


_TRIPLETS = [(0, 3, 1), (0, 4, 2), (1, 5, 2), (3, 5, 4)]   # pair indices (a, b, c): C_a C_b conj(C_c) closes 3 mics
CUE_NAMES = ("coherence", "closure", "srp_peak")


def array_cues(X, srp=None):
    """Signal-quality cues of microphone spectra X [L, F, 4], after the clean features of MorphArray
    TEST_5.17_revival/common.py (_closure_features):
      coherence  debiased magnitude-squared coherence (Carter), mean over pairs and frequencies
      closure    phase closure of the frame-summed cross-spectra over the four microphone triplets:
                 1 - coherence-weighted mean cos(phase), minus the finite-sample floor 1 / (2 n_eff), mean over triplets
      srp_peak   largest steered response of srp_phat over its maximum F * pairs (1 = one plane wave explains all)
    With one frame coherence is 1 and closure 0 identically (cross-spectra of a single snapshot are rank 1).
    srp: srp_phat(X) if already computed."""
    L = X.shape[0]
    C = np.stack([(X[:, :, i] * np.conj(X[:, :, j])).sum(0) for i, j in _PAIRS], 0)          # [P, F]
    Pw = (np.abs(X) ** 2).sum(0)                                                            # [F, 4]
    g2 = np.clip(np.abs(C) ** 2 / (np.stack([Pw[:, i] * Pw[:, j] for i, j in _PAIRS], 0) + 1e-30), 0.0, 1.0)
    w = np.clip((L * g2 - 1.0) / (L - 1.0), 0.0, None) if L > 1 else np.ones_like(g2)
    clo = 0.0
    for a, b, c in _TRIPLETS:
        phi = np.angle(C[a] * C[b] * np.conj(C[c]))
        wt = np.minimum(np.minimum(w[a], w[b]), w[c])
        sw = wt.sum() + 1e-20
        stat = 1.0 - (wt * np.cos(phi)).sum() / sw
        n_eff = sw ** 2 / ((wt ** 2).sum() + 1e-20)
        clo += max(stat - 1.0 / (2.0 * max(n_eff, 1.0)), 0.0)
    s = srp_phat(X) if srp is None else srp
    return np.array([w.mean(), clo / len(_TRIPLETS), s.max() / (len(FREQS) * len(_PAIRS))], np.float32)


def array_doa(H, ref, rng, snr_db=None, frames=16, k_bins=K_BINS):
    """Angular spectrum a 4-microphone array would measure at one position, normalized to [0, 1].
    H: complex [F, 4] transfer spectra (from the wave simulation). ref: [F] magnitude 1 m from the source.
    snr_db: signal-to-noise ratio at 1 m from the source (None = noise free); the noise floor is fixed, so the
            ratio falls with distance and occlusion exactly as the simulated level does.
    frames: number of averaged frames. frames >= 2 models a continuous random source (speech-like);
            frames == 1 models a single onset."""
    F_ = H.shape[0]
    if frames >= 2:
        S = (rng.standard_normal((frames, F_)) + 1j * rng.standard_normal((frames, F_))) / np.sqrt(2)
        X = H[None] * S[:, :, None]
    else:
        X = H[None].astype(np.complex128)
    if snr_db is not None:
        sig = ref * 10 ** (-snr_db / 20)
        X = X + sig[None, :, None] * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)
    s = srp_phat(X, k_bins)
    return ((s - s.min()) / max(s.max() - s.min(), 1e-12)).astype(np.float32)


# ----------------------------------------------------------------------------- receivers of the 2D-3D comparison
def compare_receivers(occ, src, s, per_sim=200):
    """Receiver cells of the 2D-versus-3D comparison: up to per_sim cells with clearance >= 1.5 cells, more than
    1 m from the source and with a free path to it, drawn with the seed [7, s] (s = simulation index). Returns
    (cells [(y, x), ...], geodesic distance field from the source)."""
    dist = geodesic(occ == 0, [src])
    yy, xx = np.mgrid[0:N, 0:N]
    cand = (clearance(occ) >= 1.5) & np.isfinite(dist) & (np.hypot(yy - src[0], xx - src[1]) > 5)
    ys, xs = np.where(cand)
    pick = np.random.default_rng([7, s]).choice(len(ys), min(per_sim, len(ys)), replace=False)
    return [(int(ys[i]), int(xs[i])) for i in pick], dist


def ring_cells(occ, src, n=8, r_cells=5):
    """Free cells r_cells (1 m) from the source in n evenly spaced directions (the 1 m reference of the time series)."""
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        y, x = int(round(src[0] + r_cells * np.sin(a))), int(round(src[1] + r_cells * np.cos(a)))
        if 0 <= y < occ.shape[0] and 0 <= x < occ.shape[1] and occ[y, x] == 0:
            out.append((y, x))
    return out
