"""Closed-loop search evaluation of all methods on the same episodes (the numbers of the thesis).

usage: [ENV=...] python3 eval_search_gs.py MODEL TAG [N_MAPS=60] [STARTS=4] [METHODS=frontier,ev,gs]
  MODEL  name in ../runs of the model_gs.py generator, loaded only for gs / gsmap / gpost (the run scripts pass gs_s2);
         mpost and cpost always load the map completion model ../runs/map_diff.pt (model_map.py, no sound)
  -> ../runs/search_gs_<TAG>.json (success and SPL per method, SPL differences of every pair with a 95 % interval
     from 5,000 bootstrap resamples) and ../runs/search_gs_<TAG>.npz, per method and episode: <m>_success, <m>_len
     and <m>_opt (path and shortest path, cells), <m>_spl, <m>_other (another sound present), <m>_decl (distance at the declared arrival,
     cells, nan without one) and <m>_log (cpost / upost / tpost, one row per decision: episode, listens, heard
     listens, effective number of hypotheses, usable hypotheses, posterior mass within 3 m of the true source)
The final runs use 60 test maps x 4 starts = 240 episodes (the arrival sweep: 30 validation maps x 4).

The loop: stop every 1 m (STOP_SPACING), lidar scan, choose a goal, move up to 3 m (MOVE) along
the known path; success = source cell seen and within 1 m (REACH), budget 3 x shortest path + 10 m, at most 80
decisions. The acoustic model is replaced by the observation model of gen_data_gs.py: at every listen it reports
heard / not heard and a direction, drawn from its measured behavior (ERRMODEL, am_joint.py errmodel).
Episodes (make_episodes): maps of gen_map drawn with seed EPSEED (corridors 1.6 to 2.4 m, every second map up to
4.0 m), a target on a uniform traversable cell, with probability P_OTHER a second sound, a start with a shortest path
of 6 m or more from which the source is not seen. Every method runs the same episodes with the same observation
draws (the draws depend on the stop, so they differ once the paths differ).

Methods (frontier, ev, upost, cpost and tpost are reported; cpost is the proposed method of the thesis;
gs, gsmap, gpost and mpost are not used by the final run scripts)
  frontier  nearest frontier (no sound)
  ev        bearing following without generation: the frontier with the largest target evidence near it, minus 0.004
            per cell of path (nearest frontier while nothing has been heard)
  gs        generator: S samples of (map, source field); cost of a frontier = known path to it + mean over the
            samples of the believed path from it to the sample's source (the `pf` rule of the robot's
            core.choose_frontier)
  gsmap     the same samples, but the source is ignored: the frontier with the most predicted free space behind it per
            cell of path (what the map alone gives; shows what the source field adds)
  gpost     the maps of the same samples, the source NOT taken from the network: for every map hypothesis the
            likelihood of the heard directions is computed for a source in every cell (shortest believed path), the
            hypotheses are weighted by their evidence and the goals are drawn from the joint posterior (posterior.py,
            the `post` method of the robot)
  mpost     the same computation on the maps of the map completion model without sound (../runs/map_diff.pt): no
            network ever sees the sound, it enters through the computation only
  cpost     S_SAMPLES = 8 map hypotheses (STEPS = 10 DDIM steps) of ../runs/map_diff.pt given the lidar map, with
            the observation model made conditional on what each hypothesis says about the path (post_decide below):
            the error distribution of the reported direction and the probability of hearing depend on whether the
            path is in line of sight and on its length (measured on the acoustic model), and a listen without a
            report multiplies in the probability of not hearing. The hypotheses are weighted by their evidence, the
            per-hypothesis source posteriors are mixed, and the robot goes to the frontier of least expected travel
  upost     the computation of cpost with one hypothesis without any map prior: every cell not seen as occupied is free
            (what the computation gives without a map generator)
  tpost     the computation of cpost with the true map as the only hypothesis: what a perfect map generator would give
            (the remaining loss is the observation noise and the one-step decision rule)

Environment variables (with the defaults every stress and option is off)
  variable  default                     meaning
  SWAP      0                           with another sound, at every listen the reports of the target and of the other
                                        sound are exchanged with probability p (the sound classifier names the wrong
                                        one; 1 - AUC of BEATs on separated signals = 0.23)
  RHO       0                           the deviation of a report repeats the one of the previous report of the same
                                        source with probability r while the path class stays (errors of neighboring
                                        listening points are not independent)
  ERRX      1                           every deviation is multiplied by f (the acoustic model is worse than measured)
  OUT       0.05                        share of reports from any direction assumed by the computation (cpost / upost /
                                        tpost)
  SPARSE    0                           1: the robot listens only where it stops to decide (end of every move, up to
                                        3 m), as the real robot does; the lidar still scans every 1 m
  NOSIGHT   0                           1: the robot does not recognize the source when it sees
                                        its cell (no camera): seen cells stay candidates, and the search ends only when
                                        the robot declares that it has arrived. Success: declared within REACH (1 m) of
                                        the source. At a goal without a declaration the robot listens again. Only
                                        cpost / upost / tpost can declare; the other methods cannot succeed.
  ARR       draws                       arrival rule under NOSIGHT. draws: from the 12 goal draws of the posterior,
                                        when at least APPROACH (0.5) of them lie in the known reachable space the robot
                                        goes to their medoid (instead of a frontier), and it declares arrival when it
                                        is within REACH of the medoid and at least ARRIVE (2/3) of the draws lie within
                                        ARR_R of the robot [DESIGN]. mass: arrival is declared when the posterior
                                        probability that the source is within ARR_R cells of the robot is ARR_P or
                                        more; otherwise the robot goes to the peak of the posterior (smoothed, 1.5
                                        cells) among the known reachable cells when APPROACH of the posterior lies there
  ARR_R     10                          radius of the arrival rule, cells of 0.2 m (the final rule: 5 = 1 m)
  ARR_P     0.5                         posterior mass required by ARR=mass (the final rule: 0.8, chosen on the
                                        validation maps)
  ERRMODEL  ../runs/am_s2_errmodel.npz  measured behavior of the acoustic model, used both for the reports of the
                                        episodes and for the tables of the computation (the final runs use
                                        ../runs/am_s2b_errmodel.npz)
  EPSEED    53000                       seed of the episodes (53000 = test seed of gen_data_gs.py; 52000 = validation,
                                        for choosing ARR_R and ARR_P)
  SHARD     unset                       i/n: run the episodes i, i + n, ... only (several processes side by side); the
                                        output tag gets the suffix _i
  TRACE     unset                       dir, with TRACE_EP=i,j,...: run only these episodes (indices of the full list)
                                        and store what the robot knew at every decision of cpost / upost / tpost ->
                                        dir/<TAG>_<method>_<i>.npz (occ, src, src2, start, path, stops, heard, obs; per
                                        decision: pos, observed free / occupied, posterior of the source, target)
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

import model_gs as M
import model_map as MM
import posterior as POST
from common import CELL, N, STOP_SPACING, clearance, descend, gen_map, geodesic, lidar_scan
from gen_data import grid_graph
from gen_data_gs import LEN_EDGES, MAX_STOPS, P_OTHER, P_SILENT, ErrModel, evidence
from scipy.sparse.csgraph import dijkstra
from score_openings import visible_set
from surrogate import path_geometry, visible

# move per decision (cells, 3 m), success radius (cells, 1 m), map hypotheses per decision, DDIM steps
MOVE, REACH, S_SAMPLES, STEPS = 15, 5, 8, 10
OM = None            # ObsModel, set in main
TRACE_IDS, TRACE_TAG = [], ""
SWAP, RHO, ERRX, OUT = (float(os.environ.get(k, v)) for k, v in (("SWAP", 0), ("RHO", 0), ("ERRX", 1), ("OUT", 0.05)))
SPARSE = os.environ.get("SPARSE", "0") == "1"
NOSIGHT = os.environ.get("NOSIGHT", "0") == "1"
APPROACH, ARRIVE = 0.5, 2 / 3          # NOSIGHT: share to approach the source estimate, share of draws to declare
ARR, ARR_P, ARRIVE_R = os.environ.get("ARR", "draws"), float(os.environ.get("ARR_P", 0.5)), int(os.environ.get("ARR_R", 10))
EPSEED = int(os.environ.get("EPSEED", 53000))
ERRMODEL = os.environ.get("ERRMODEL", "../runs/am_s2b_errmodel.npz")
TRACE = os.environ.get("TRACE")
K3, K5 = np.ones((3, 3), bool), np.ones((5, 5), bool)
dev = "cuda" if torch.cuda.is_available() else "cpu"


class ObsModel:
    """Likelihood of a report under a hypothesis (map, source cell): by path class (0 in line of sight, 1 not), length
    bin and whether another source sounds. From the same measurements as ErrModel.
    kern[c] [36]: density per rad of the deviation in 5 deg bins of |deviation|, mixed with OUT uniform outliers;
    ph [k, c, b]: probability of hearing (k 0 alone / 1 another sound, class c, length bin b), clipped to 0.02..0.98."""

    def __init__(s, fn):
        z = np.load(fn)
        nl, lb = z["cls"] > 0, np.digitize(z["length"], LEN_EDGES)
        s.kern, s.ph = [], np.zeros((2, 2, len(LEN_EDGES) + 1))
        for c, m in ((0, ~nl), (1, nl)):
            h = np.histogram(np.abs(z["d_dom"][m & z["heard"]]), bins=36, range=(0, 180))[0].astype(float)
            h = np.convolve(np.concatenate([h[:1], h, h[-1:]]), [0.25, 0.5, 0.25], "valid")
            dens = h / h.sum() / (2 * np.radians(5))                     # per rad of signed deviation
            s.kern.append((1 - OUT) * dens + OUT / (2 * np.pi))           # outliers from any direction
            for k in (0, 1):
                mk = m & (z["nsrc"] == (1 if k == 0 else z["nsrc"].max()))
                for b in range(len(LEN_EDGES) + 1):
                    q = mk & (lb == b)
                    s.ph[k, c, b] = z["heard"][q if q.sum() >= 20 else mk].mean()
        s.ph = np.clip(s.ph, 0.02, 0.98)


def post_decide(ep, free_s, om, n_goals=12):
    """Decision of cpost / upost / tpost: frontier of least expected travel under the joint posterior of (map
    hypothesis, source cell). free_s [K, N, N] bool: believed free cells of the K hypotheses. Candidate source cells
    of a hypothesis: its traversable cells reachable from the robot that are not observed free (all of them under
    NOSIGHT). Under NOSIGHT also the arrival rule (ARR): may set ep.declared, or return a goal near the estimate.
    Returns (goal or None, distance field from the robot, info row of ep.log or None)."""
    kt = ep.known_trav()
    d = geodesic(kt, [ep.pos])
    unknown = ~ep.of & ~ep.oo
    fr = kt & ndimage.binary_dilation(unknown, structure=K5) & np.isfinite(d) & (d >= 2)
    if not fr.any() and not NOSIGHT:
        return None, d, None
    fy, fx = np.where(fr)
    it = iter(ep.obs)                                      # the reports in the order of the listens that heard
    st = [(c, h, next(it)[2] if h > 0 else None) for c, h in zip(ep.stops, ep.heard)][-MAX_STOPS:]
    ko = 1 if ep.src2 is not None else 0
    idx = np.arange(N * N)
    hyps = []
    for bf in free_s:
        btrav = ndimage.binary_erosion(bf, structure=K3) | kt
        gt, ga = grid_graph(btrav), grid_graph(bf)
        cand = (btrav & (NOSIGHT | ~ep.of) & np.isfinite(dijkstra(gt, directed=False, indices=ep.pos[0] * N + ep.pos[1]).reshape(N, N))).ravel()
        if not cand.any():
            hyps.append(None)
            continue
        ll = np.zeros(N * N)
        for (y, x), h, th in st:
            dist, pred = dijkstra(ga, directed=False, indices=y * N + x, return_predecessors=True)
            vis = visible_set(bf, y, x).ravel()
            fp = np.where(vis | (pred < 0), idx, pred)
            for _ in range(12):                            # pointer jumping: last path cell seen from (y, x)
                fp = fp[fp]
            ok = np.isfinite(dist) & vis[fp]
            cls = (~vis).astype(int)
            ph = om.ph[ko, cls, np.digitize(dist * CELL, LEN_EDGES)] * (1 - P_SILENT)
            if h > 0:
                dev = np.abs((th - np.arctan2(fp // N - y, fp % N - x) + np.pi) % (2 * np.pi) - np.pi)
                b = np.minimum((np.degrees(dev) / 5).astype(int), 35)
                kd = np.where(cls == 0, om.kern[0][b], om.kern[1][b])
                kd = np.where(idx == y * N + x, 1 / (2 * np.pi), kd)      # source in the listening cell: no direction
                ll += np.where(ok, np.log(ph) + np.log(kd), np.log(1e-6))
            else:
                ll += np.where(ok, np.log(1 - ph), 0.0)
        mx = ll[cand].max()
        L = np.where(cand, np.exp(ll - mx), 0.0)
        hyps.append((mx + np.log(L[cand].mean()), L / L.sum(), gt))
    ok_h = [k for k, h in enumerate(hyps) if h is not None]
    if not ok_h:
        if not len(fy):
            return None, d, None
        j = int(np.argmin(d[fy, fx]))
        return (int(fy[j]), int(fx[j])), d, None
    le = np.array([hyps[k][0] for k in ok_h])
    w = np.exp(le - le.max())
    w /= w.sum()
    near = (np.hypot(*(np.mgrid[0:N, 0:N] - np.array(ep.src)[:, None, None])) <= 15).ravel()
    info = (len(st), int(sum(h > 0 for _, h, _ in st)), float(1 / (w ** 2).sum()), len(ok_h),
            float(sum(wk * hyps[k][1][near].sum() for wk, k in zip(w, ok_h))))
    tot, draws = np.zeros(len(fy)), []
    for k in ep.rng_g.choice(len(ok_h), size=n_goals, p=w):
        post, gt = hyps[ok_h[k]][1], hyps[ok_h[k]][2]
        c = int(ep.rng_g.choice(N * N, p=post))
        draws.append((c // N, c % N))
        dg = dijkstra(gt, directed=False, indices=c).reshape(N, N)[fy, fx]
        tot += np.where(np.isfinite(dg), dg, 2.0 * np.hypot(fy - c // N, fx - c % N) + 20)
    if ep.trace is not None:
        ep.trace.append(dict(pos=ep.pos, of=np.packbits(ep.of), oo=np.packbits(ep.oo), w=w.copy(),
                             mass=sum(wk * hyps[k][1] for wk, k in zip(w, ok_h)).astype(np.float32).reshape(N, N)))
    if NOSIGHT and ARR == "mass":
        mass = sum(wk * hyps[k][1] for wk, k in zip(w, ok_h))
        if mass[np.hypot(idx // N - ep.pos[0], idx % N - ep.pos[1]) <= ARRIVE_R].sum() >= ARR_P:
            ep.declared = True
            return None, d, info
        if mass[np.isfinite(d).ravel()].sum() >= APPROACH:
            sm = ndimage.gaussian_filter(mass.reshape(N, N), 1.5) * np.isfinite(d)
            c = np.unravel_index(int(np.argmax(sm)), sm.shape)
            return (int(c[0]), int(c[1])), d, info
        if not len(fy):
            return None, d, info
    elif NOSIGHT:
        dr = np.array(draws)
        kn = np.isfinite(d[dr[:, 0], dr[:, 1]])
        if kn.mean() >= APPROACH:
            q = dr[kn]
            med = q[int(np.argmin(np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1]).sum(1)))]
            near = np.mean(np.hypot(dr[:, 0] - ep.pos[0], dr[:, 1] - ep.pos[1]) <= ARRIVE_R)
            if np.hypot(med[0] - ep.pos[0], med[1] - ep.pos[1]) <= REACH and near >= ARRIVE:
                ep.declared = True
                return None, d, info
            return (int(med[0]), int(med[1])), d, info
        if not len(fy):
            return None, d, info
    j = int(np.argmin(d[fy, fx] + tot / n_goals))
    return (int(fy[j]), int(fx[j])), d, info


class Ep:
    """One episode: true map and sources, robot pose, lidar map, listens and reports, path length."""

    def __init__(s, occ, trav, src, src2, start, opt, seed, em):
        s.occ, s.free, s.trav, s.src, s.src2, s.pos, s.opt, s.em = occ, occ == 0, trav, src, src2, start, opt, em
        s.dist = geodesic(s.free, [src])
        s.dist2 = geodesic(s.free, [src2]) if src2 is not None else None
        s.of, s.oo = np.zeros((N, N), bool), np.zeros((N, N), bool)
        s.rng = np.random.default_rng(seed)
        s.stops, s.heard, s.obs, s.obs2 = [], [], [], []
        s.len, s.steps, s.done, s.success = 0.0, 0, False, False
        s.rng_g = np.random.default_rng([seed, 7])          # goal draws of the posterior methods
        s.log = []                                          # c/u/tpost: (listens, heard, ESS, K, mass 3 m)
        s.prev = {}                                         # RHO: last (class, deviation) per source
        s.declared, s.decl = False, np.nan                  # NOSIGHT: arrival declared, distance to the source then
        s.trace, s.path = ([] if TRACE else None), [start]  # TRACE: decisions; every cell the robot stood on
        s.budget = 3 * opt + 50                             # cells: 3 x shortest path + 10 m
        s.observe()

    def hear(s, dist, src):
        """One report of the source src at the robot: None (not heard) or (y, x, direction rad, atan2(dy, dx))."""
        g = path_geometry(s.free, dist, s.pos[0], s.pos[1], src)
        if g is None:
            if not (np.isfinite(dist[s.pos]) and dist[s.pos] < 1):
                return None
            g = dict(los=True, bends=0, length_m=0.0, ref_dir=float(s.rng.uniform(-np.pi, np.pi)))    # on the source cell
        c = 0 if g["los"] else 1 if g["bends"] == 1 else 2
        d = s.em.draw(2 if s.src2 is not None else 1, c, g["length_m"], s.rng)
        if d is None:
            return None
        p = s.prev.get(src)
        if RHO > 0 and p is not None and p[0] == c and s.rng.random() < RHO:
            d = p[1]
        s.prev[src] = (c, d)
        return (s.pos[0], s.pos[1], g["ref_dir"] + ERRX * d)

    def observe(s, hear=True):
        """Lidar scan; with hear also one listen to the target and the other sound (SWAP applied here)."""
        lidar_scan(s.occ, s.pos[0], s.pos[1], s.of, s.oo)
        if not hear:
            return
        o = s.hear(s.dist, s.src)
        o2 = s.hear(s.dist2, s.src2) if s.src2 is not None else None
        if SWAP > 0 and s.src2 is not None and s.rng.random() < SWAP:
            o, o2 = o2, o
        s.stops.append(s.pos)
        s.heard.append(1 if o is not None else -1)
        if o is not None:
            s.obs.append(o)
        if o2 is not None:
            s.obs2.append(o2)

    def cond(s):
        """The condition of model_gs [5, N, N] from the last MAX_STOPS stops."""
        st = set(s.stops[-MAX_STOPS:])
        gk = grid_graph(s.of)
        ev = [evidence(s.of, gk, [o for o in ob if (o[0], o[1]) in st], s.em).astype(np.float32) / 255 for ob in (s.obs, s.obs2)]
        pos, neg = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
        for (y, x), h in list(zip(s.stops, s.heard))[-MAX_STOPS:]:
            (pos if h > 0 else neg)[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 1
        return np.stack([s.of, s.oo, ev[0], ev[1], pos - neg * (pos == 0)]).astype(np.float32)

    def known_trav(s):
        """Traversable cells of the known map: observed free, eroded by one cell."""
        return ndimage.binary_erosion(s.of, structure=K3)

    def move_along(s, path, limit):
        """Walk path for at most limit cells (None: to its end), observing every STOP_SPACING cells and at the end;
        with a limit and recognition on sight, stop as soon as the source cell is seen."""
        moved = 0
        for a, b in zip(path[:-1], path[1:]):
            s.len += float(np.hypot(b[0] - a[0], b[1] - a[1]))
            s.pos = b
            s.path.append(b)
            moved += 1
            if moved % STOP_SPACING == 0:
                s.observe(not SPARSE)
                if s.of[s.src] and limit is not None and not NOSIGHT:
                    return
            if limit is not None and moved >= limit:
                break
        if moved % STOP_SPACING != 0 or SPARSE:
            s.observe()

    def arrived(s):
        """Success with recognition on sight: source cell seen and within REACH (never under NOSIGHT)."""
        return not NOSIGHT and s.of[s.src] and np.hypot(s.pos[0] - s.src[0], s.pos[1] - s.src[1]) <= REACH


def believed_cost(kt, bfree, g, fy, fx):
    """Believed path length (cells) from the frontier cells to goal g through the believed free space."""
    btrav = ndimage.binary_erosion(bfree, structure=K3) | kt
    by, bx = np.where(btrav)
    j = int(np.argmin((by - g[0]) ** 2 + (bx - g[1]) ** 2))
    euclid = np.hypot(fy - g[0], fx - g[1])
    if (by[j] - g[0]) ** 2 + (bx[j] - g[1]) ** 2 > 36:
        return 2.0 * euclid + 20
    dg = geodesic(btrav, [(int(by[j]), int(bx[j]))])[fy, fx]
    return np.where(np.isfinite(dg), dg, 2.0 * euclid + 20)


def choose(ep, method, cond, samples):
    """Goal of one decision -> (goal cell or None, distance field from the robot, direct: the source is seen and
    the robot goes straight to it). cond: Ep.cond(); samples [S, 2 or 1, N, N] of the network or None."""
    kt = ep.known_trav()
    d = geodesic(kt, [ep.pos])
    if ep.of[ep.src] and not NOSIGHT:
        ty, tx = ep.src
        if not np.isfinite(d[ty, tx]):
            yy, xx = np.where(np.isfinite(d))
            j = int(np.argmin((yy - ty) ** 2 + (xx - tx) ** 2))
            ty, tx = int(yy[j]), int(xx[j])
        return (ty, tx), d, True
    unknown = ~ep.of & ~ep.oo
    if method in ("cpost", "tpost", "upost"):
        fs = ep.free[None] if method == "tpost" else (~ep.oo)[None] if method == "upost" else samples[:, 0] < 0
        tgt, d2, info = post_decide(ep, fs, OM)
        if ep.trace:
            ep.trace[-1]["target"] = (-1, -1) if tgt is None else tgt
        if info is not None:
            ep.log.append(info)
        return tgt, d2, False
    if method in ("gpost", "mpost"):
        st = set(ep.stops[-MAX_STOPS:])
        tgt, d2, _ = POST.choose_frontier_post(ep.of, ep.oo, ep.pos, [o for o in ep.obs if (o[0], o[1]) in st],
                                               samples[:, 0] < 0, ep.rng_g)
        return tgt, (d2 if d2 is not None else d), False
    fr = kt & ndimage.binary_dilation(unknown, structure=K5) & np.isfinite(d) & (d >= 2)
    if not fr.any():
        return None, d, False
    fy, fx = np.where(fr)
    if method == "frontier" or (method == "ev" and cond[2].max() <= 0):
        cost = d[fy, fx]
    elif method == "ev":
        cost = -(ndimage.maximum_filter(cond[2], size=5)[fy, fx] - 0.004 * d[fy, fx])
    elif method == "gs":
        tot = np.zeros(len(fy))
        for smp in samples:                                      # [2, N, N]
            ps = ndimage.gaussian_filter(smp[1], 1.5)
            g = np.unravel_index(int(np.argmax(ps)), ps.shape)
            tot += believed_cost(kt, ep.of | (unknown & (smp[0] < 0)), g, fy, fx)
        cost = d[fy, fx] + tot / len(samples)
    else:                                                        # gsmap: predicted free space behind the frontier
        pf = np.mean([unknown & (smp[0] < 0) for smp in samples], 0)
        gain = ndimage.uniform_filter(pf, size=25)[fy, fx] * 625
        cost = -(gain / (d[fy, fx] + 10))
    j = int(np.argmin(cost))
    return (int(fy[j]), int(fx[j])), d, False


def make_episodes(n_maps, starts, em):
    """Episode specs (occ, trav, src, src2 or None, start, shortest path in cells, seed); em is not used."""
    eps, rng = [], np.random.default_rng(EPSEED)
    for mi in range(n_maps):
        occ = gen_map(rng, wmax=20) if mi % 2 else gen_map(rng)
        trav = clearance(occ) >= 1.5
        lab, k = ndimage.label(trav, structure=K3)
        if k > 1:
            trav = lab == (1 + int(np.argmax(ndimage.sum(trav, lab, index=np.arange(1, k + 1)))))
        ty, tx = np.where(trav)
        for _ in range(starts):
            for _ in range(200):
                i = rng.choice(len(ty), 3, replace=False)
                src, start = (int(ty[i[0]]), int(tx[i[0]])), (int(ty[i[1]]), int(tx[i[1]]))
                opt = geodesic(trav, [src])[start]
                if np.isfinite(opt) and opt >= 30 and not visible(occ == 0, start, src):
                    break
            else:
                continue
            src2 = (int(ty[i[2]]), int(tx[i[2]])) if rng.random() < P_OTHER else None
            eps.append((occ, trav, src, src2, start, float(opt), int(rng.integers(1 << 30))))
    return eps


def run(method, specs, net, em):
    """All episodes of one method, stepped together (network samples in batches of 16) -> per-episode arrays."""
    eps = [Ep(*sp, em) for sp in specs]
    t0 = time.time()
    while True:
        act = [e for e in eps if not e.done]
        if not act:
            break
        conds = [e.cond() for e in act]
        smp = [None] * len(act)
        if method not in ("frontier", "ev", "tpost", "upost"):
            need = [i for i, e in enumerate(act) if NOSIGHT or not e.of[e.src]]
            for a in range(0, len(need), 16):
                c = torch.from_numpy(np.stack([conds[i] for i in need[a:a + 16]])).to(dev)
                if method in ("mpost", "cpost"):                 # map completion without sound: [B, S, N, N]
                    x0 = MM.sample_maps(net[1], c[:, :2], S_SAMPLES, STEPS).cpu().numpy()[:, :, None]
                else:
                    x0 = M.sample_maps(net[0], c, S_SAMPLES, STEPS).cpu().numpy()
                for i, x in zip(need[a:a + 16], x0):
                    smp[i] = x
        for e, c, x in zip(act, conds, smp):
            tgt, d, direct = choose(e, method, c, x)
            e.steps += 1
            if e.declared:
                e.decl = float(np.hypot(e.pos[0] - e.src[0], e.pos[1] - e.src[1]))
                e.done, e.success = True, e.decl <= REACH
                continue
            if tgt is None:
                e.done = True
                continue
            path = descend(d, tgt[0], tgt[1])[::-1]
            if len(path) < 2:
                if NOSIGHT and e.steps < 80:                     # at the goal without a declaration: listen again
                    e.observe()
                    continue
                e.done, e.success = True, e.arrived()
                continue
            e.move_along(path, None if direct else MOVE)
            if e.arrived():
                e.done, e.success = True, True
            elif e.len > e.budget or e.steps >= 80:
                e.done = True
    succ = np.array([e.success for e in eps])
    L, opt = np.array([e.len for e in eps]), np.array([e.opt for e in eps])
    spl = succ * opt / np.maximum(L, opt)
    print(f"{method:8s} success {succ.mean():.3f} SPL {spl.mean():.3f} path of the successes {np.mean(L[succ]) * CELL if succ.any() else float('nan'):.1f} m "
          f"(shortest {opt.mean() * CELL:.1f} m), decisions {np.mean([e.steps for e in eps]):.1f} ({time.time() - t0:.0f}s)", flush=True)
    lg = np.array([(i,) + r for i, e in enumerate(eps) for r in e.log], float).reshape(-1, 6)
    if TRACE:
        os.makedirs(TRACE, exist_ok=True)
        for i, e in zip(TRACE_IDS, eps):
            tr = e.trace or []
            np.savez_compressed(f"{TRACE}/{TRACE_TAG}_{method}_{i}.npz", occ=e.occ, src=e.src, src2=(-1, -1) if e.src2 is None else e.src2,
                                start=e.path[0], path=np.array(e.path), opt=e.opt, len=e.len, success=e.success, decl=e.decl,
                                stops=np.array(e.stops), heard=np.array(e.heard), obs=np.array(e.obs, float).reshape(-1, 3),
                                pos=np.array([t["pos"] for t in tr]).reshape(-1, 2), target=np.array([t.get("target", (-1, -1)) for t in tr]).reshape(-1, 2),
                                of=np.array([t["of"] for t in tr]), oo=np.array([t["oo"] for t in tr]),
                                mass=np.array([t["mass"] for t in tr], np.float16))
    if NOSIGHT:
        dc = np.array([e.decl for e in eps]) * CELL
        print(f"         declared {np.isfinite(dc).mean():.3f}, of these within 1 m {np.mean(dc[np.isfinite(dc)] <= 1.0):.3f} "
              f"2 m {np.mean(dc[np.isfinite(dc)] <= 2.0):.3f}, median {np.median(dc[np.isfinite(dc)]):.2f} m", flush=True)
    return dict(success=succ, len=L, opt=opt, spl=spl, other=np.array([e.src2 is not None for e in eps]), log=lg,
                decl=np.array([e.decl for e in eps]))


def main():
    name, tag = sys.argv[1], sys.argv[2]
    n_maps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    starts = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    methods = (sys.argv[5] if len(sys.argv) > 5 else "frontier,ev,gs").split(",")
    global OM
    em = ErrModel(ERRMODEL)
    OM = ObsModel(ERRMODEL)
    net, ck = [None, None], dict(it=0)
    if any(m in ("gs", "gsmap", "gpost") for m in methods):
        ck = torch.load(f"../runs/{name}.pt", map_location=dev)
        net[0] = M.make_net().to(dev)
        net[0].load_state_dict(ck["ema"])
        net[0].eval()
    if "mpost" in methods or "cpost" in methods:
        net[1] = MM.make_net().to(dev)
        net[1].load_state_dict(torch.load("../runs/map_diff.pt", map_location=dev)["ema"])
        net[1].eval()
    specs = make_episodes(n_maps, starts, em)
    global TRACE_IDS, TRACE_TAG
    TRACE_TAG = tag
    if TRACE:
        TRACE_IDS = [int(v) for v in os.environ["TRACE_EP"].split(",")]
        specs = [specs[i] for i in TRACE_IDS]
    if os.environ.get("SHARD"):
        i, n = (int(v) for v in os.environ["SHARD"].split("/"))
        specs, tag = specs[i::n], f"{tag}_{i}"
        torch.set_num_threads(2)
    print(f"stress: SWAP {SWAP} RHO {RHO} ERRX {ERRX} OUT {OUT} SPARSE {SPARSE} NOSIGHT {NOSIGHT} "
          f"ARR {ARR} {ARR_P} {ARRIVE_R} EPSEED {EPSEED} ERRMODEL {ERRMODEL}", flush=True)
    print(f"model {name} (iteration {ck['it']}), {len(specs)} episodes on {n_maps} test maps, with another sound "
          f"{np.mean([sp[3] is not None for sp in specs]):.2f}, shortest path {np.mean([sp[5] for sp in specs]) * CELL:.1f} m", flush=True)
    res = {m: run(m, specs, net, em) for m in methods}
    out = {m: dict(success=float(r["success"].mean()), spl=float(r["spl"].mean())) for m, r in res.items()}
    rng = np.random.default_rng(0)
    for a in methods:
        for b in methods:
            if a < b:
                d = res[a]["spl"] - res[b]["spl"]
                bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
                out[f"{a} minus {b}"] = dict(spl=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
                print(f"SPL {a} minus {b}: {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]", flush=True)
    json.dump(dict(model=name, iteration=int(ck["it"]), episodes=len(specs), results=out), open(f"../runs/search_gs_{tag}.json", "w"), indent=1)
    np.savez(f"../runs/search_gs_{tag}.npz", **{f"{m}_{k}": v for m, r in res.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
