"""Opening-level score of the first-arrival direction: through which opening of the lidar map the sound came.
The scoring of this script is run on the saved spectra of fa_ipd_proto.py; its functions openings(), arc(), arc_dist()
and adiff() are also used by `am_joint.py eval` for the detour of an estimate, and visible_set() by gen_data_gs.py
and eval_search_gs.py.

The error in degrees of fa_ipd_proto.py is measured against one point: the corner at which the shortest path from the
receiver to the source turns first (for a source in a room: one jamb of the door). The robot does not need that point;
it needs to know through which opening the sound came, to go there and listen again. This script scores the same
outputs (the per-receiver direction spectra saved by `fa_ipd_proto.py eval`) at that level.

Openings of a receiver, from the true map (what a lidar scan at that position shows as places where the range jumps):
  visible   the free cells in line of sight of the receiver (surrogate.visible, the function that defines the labels)
  window    a connected group of hidden free cells that touch visible cells: the edge of a hidden region, a line that
            runs radially away from the receiver behind a corner. Hidden regions under MIN_AREA cells are ignored.
            Its direction is that of its cell nearest to the receiver (the corner).
  opening   windows whose corners are within MERGE cells of each other with a free line between them are one opening
            (the two jambs of a door, 4 to 6 cells wide; corridors are 8 cells or wider and stay apart). An opening is
            the arc of directions between its windows (one direction when it has one window).
  true      the opening that holds the window nearest in direction to the label (the shortest path leaves the visible
            region there)
An estimate picks the opening nearest to it in direction (inside the arc = distance 0). Reported for the receivers out
of line of sight: the share that picks the true opening (door level) and the true window (jamb level, no merging),
against the number of openings (chance = 1 / number) and the separation of the true opening from the nearest other one.
Detour of a choice (what a wrong opening costs the search): going to the corner of the chosen opening first and to the
source from there, against the shortest path: straight distance to the corner (it is in line of sight) + shortest free
path from the corner to the source - shortest free path from the receiver, minus the same for the best opening (0 for
the opening on the shortest path; a door on the way costs little, an opening the other way costs twice the way back).
Simplifications: the visible region is that of the one position with no range limit (a map built along a path has
fewer open candidates, a 10 m lidar adds the range limit as a boundary); maps and labels are those of the 2D set.

usage: python3 score_openings.py [--tag 2d_wide_m20] [--run bal80] [--snrs 40,10]
       -> ../runs/openings_<tag>[_run].npz (one row per receiver, split and SNR) and a printed summary
"""
import math, time, argparse
import numpy as np
from scipy import ndimage
from common import geodesic, CELL
from surrogate import visible

MERGE, MIN_AREA = 7.5, 10            # cells
GRID = (np.arange(360) + 0.5) * 2 * np.pi / 360
CLASSES = ("los", "1bend", "2plus")


def adiff(a, b):
    """Absolute difference of angles (rad), 0..pi."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def visible_set(free, ry, rx):
    """Free cells in line of sight of (ry, rx): surrogate.visible for all cells at once."""
    ys, xs = np.nonzero(free)
    n = np.maximum(np.abs(ys - ry), np.abs(xs - rx)) * 2 + 1
    t = np.minimum(np.arange(int(n.max()))[None, :] / np.maximum(n[:, None] - 1, 1), 1.0)
    py = np.round(ry + (ys[:, None] - ry) * t).astype(int)
    px = np.round(rx + (xs[:, None] - rx) * t).astype(int)
    ok = free[py, px].all(1)
    V = np.zeros_like(free)
    V[ys[ok], xs[ok]] = True
    return V


def arc(angles):
    """The shortest arc that holds the angles -> (start, span)."""
    a = np.sort(np.asarray(angles) % (2 * np.pi))
    if len(a) == 1:
        return float(a[0]), 0.0
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    i = int(np.argmax(gaps))
    return float(a[(i + 1) % len(a)]), float(2 * np.pi - gaps[i])


def arc_dist(p, start, span):
    """Angular distance of directions p to an arc (0 inside)."""
    d = (p - start) % (2 * np.pi)
    return np.where(d <= span, 0.0, np.minimum(d - span, 2 * np.pi - d))


def openings(free, ry, rx):
    """Openings seen from receiver cell (ry, rx) of the free mask -> (window directions [W] (rad, atan2(dy, dx)),
    opening index of each window [W], corner cells [W, 2] (row, column))."""
    V = visible_set(free, ry, rx)
    H = free & ~V
    lab, k = ndimage.label(H)
    if k == 0:
        return np.zeros(0), np.zeros(0, int), np.zeros((0, 2), int)
    area = ndimage.sum(H, lab, np.arange(1, k + 1))
    near = np.zeros_like(V)
    near[1:] |= V[:-1]
    near[:-1] |= V[1:]
    near[:, 1:] |= V[:, :-1]
    near[:, :-1] |= V[:, 1:]
    edge = H & near
    edge[H] &= area[lab[H] - 1] >= MIN_AREA
    wl, nw = ndimage.label(edge, structure=np.ones((3, 3)))
    base = []
    for w in range(1, nw + 1):
        c = np.argwhere(wl == w)
        base.append(c[int(np.argmin(np.hypot(c[:, 0] - ry, c[:, 1] - rx)))])
    base = np.array(base).reshape(-1, 2)
    grp = np.arange(nw)
    for i in range(nw):
        for j in range(i + 1, nw):
            if np.hypot(*(base[i] - base[j])) <= MERGE and visible(free, tuple(base[i]), tuple(base[j])):
                grp[grp == grp[j]] = grp[i]
    grp = np.unique(grp, return_inverse=True)[1] if nw else grp
    return np.arctan2(base[:, 0] - ry, base[:, 1] - rx), grp, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2d_wide_m20")
    ap.add_argument("--run", default="bal80")
    ap.add_argument("--snrs", default="40,10")
    a = ap.parse_args()
    name = f"{a.tag}" + (f"_{a.run}" if a.run else "")
    Z = np.load(f"../runs/fa_ipd_{name}_eval.npz")
    D = np.load("../data/test_0.npz")
    meta = np.load(f"../data_ts/ts_{a.tag}_meta.npz")
    snrs = [int(s) for s in a.snrs.split(",")]
    keep = np.nonzero(np.isin(Z["snr"], snrs) & (Z["cls"] > 0))[0]
    cache, dsrc, rows, t0 = {}, {}, [], time.time()
    for n, i in enumerate(keep):
        s, k = int(Z["s"][i]), int(Z["k"][i])
        if (s, k) not in cache:
            free = D["maps"][int(D["sim_map"][s])] == 0
            ry, rx = (int(v) for v in meta["rec"][s][k])
            if s not in dsrc:
                dsrc[s] = geodesic(free, [(int(D["sim_src"][s][0]), int(D["sim_src"][s][1]))])
            wdir, grp, base = openings(free, ry, rx)
            det = np.zeros(0)
            if len(wdir):                                    # detour per opening (m): the best of its windows
                dw = np.hypot(base[:, 0] - ry, base[:, 1] - rx) + dsrc[s][base[:, 0], base[:, 1]] - dsrc[s][ry, rx]
                det = np.array([dw[grp == g].min() for g in range(int(grp.max()) + 1)])
                det = (det - det.min()) * CELL
            cache[(s, k)] = (wdir, grp, base, det)
        wdir, grp, base, det = cache[(s, k)]
        th = float(Z["th"][i])
        r = dict(split=str(Z["split_names"][Z["split"][i]]), snr=int(Z["snr"][i]), s=s, k=k, cls=int(Z["cls"][i]), th=th,
                 n_win=len(wdir), n_open=int(grp.max()) + 1 if len(wdir) else 0)
        est = {m: float(GRID[int(np.argmax(Z["spec_" + m][i]))]) for m in ("ipd", "srp")}
        for m, p in est.items():
            r["err_" + m] = float(np.degrees(adiff(p, th)))
        if len(wdir) == 0:
            r.update(lab_gap=np.nan, sep=np.nan, det_true=np.nan, det_rand=np.nan,
                     **{f"{lv}_{m}": np.nan for lv in ("open", "win", "det") for m in est})
        else:
            tw = int(np.argmin(adiff(wdir, th)))
            arcs = [arc(wdir[grp == g]) for g in range(r["n_open"])]
            r["lab_gap"] = float(np.degrees(adiff(wdir[tw], th)))
            r["det_true"], r["det_rand"] = float(det[grp[tw]]), float(det.mean())
            others = [g for g in range(r["n_open"]) if g != grp[tw]]
            ends = np.array([arcs[grp[tw]][0], arcs[grp[tw]][0] + arcs[grp[tw]][1]])
            r["sep"] = float(np.degrees(min([arc_dist(ends, *arcs[g]).min() for g in others] +
                                            [arc_dist(np.array([arcs[g][0], arcs[g][0] + arcs[g][1]]), *arcs[grp[tw]]).min()
                                             for g in others]))) if others else np.nan
            for m, p in est.items():
                d = np.array([float(arc_dist(np.array(p), *arcs[g])) for g in range(r["n_open"])])
                mid = np.array([adiff(p, arcs[g][0] + arcs[g][1] / 2) for g in range(r["n_open"])])
                g = int(np.lexsort((mid, d))[0])
                r["open_" + m] = float(g == grp[tw])
                r["det_" + m] = float(det[g])
                r["win_" + m] = float(int(np.argmin(adiff(wdir, p))) == tw)
        rows.append(r)
        if (n + 1) % 2000 == 0:
            print(f"{n + 1}/{len(keep)} rows, {len(cache)} receivers ({time.time() - t0:.0f}s)", flush=True)
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(f"../runs/openings_{name}.npz", **R)
    ok = (R["n_open"] > 0) & (R["lab_gap"] <= 20)
    print(f"\n{len(rows)} rows out of line of sight; no window {np.mean(R['n_open'] == 0):.3f}; label within 20 deg of a window "
          f"{ok.mean():.3f} (median gap {np.nanmedian(R['lab_gap']):.1f} deg). Scores below: those rows only.")
    f = lambda v: f"{np.mean(v):.2f}" if len(v) else " nan"
    for split in ("test", "val"):
        for snr in snrs:
            for c in (1, 2):
                m = ok & (R["split"] == split) & (R["snr"] == snr) & (R["cls"] == c)
                if not m.any():
                    continue
                print(f"\n{split} snr{snr} {CLASSES[c]} n {m.sum()} | openings: median {np.median(R['n_open'][m]):.0f}, chance "
                      f"{np.mean(1 / R['n_open'][m]):.2f} | door level: ipd {f(R['open_ipd'][m])} srp {f(R['open_srp'][m])} | jamb "
                      f"level: ipd {f(R['win_ipd'][m])} srp {f(R['win_srp'][m])} | within 15 deg: ipd "
                      f"{f(R['err_ipd'][m] < 15)} srp {f(R['err_srp'][m] < 15)}")
                q = m & (R["n_open"] > 1)
                d = lambda k: f"mean {np.mean(R[k][q]):4.1f} m, under 1 m {np.mean(R[k][q] < 1):.2f}, under 3 m {np.mean(R[k][q] < 3):.2f}"
                print(f"    two or more openings: n {q.sum()} door level ipd {f(R['open_ipd'][q])} srp {f(R['open_srp'][q])} chance "
                      f"{np.mean(1 / R['n_open'][q]):.2f}")
                print(f"    detour ipd: {d('det_ipd')}")
                print(f"    detour srp: {d('det_srp')}")
                print(f"    detour of a random opening: mean {np.mean(R['det_rand'][q]):4.1f} m | of the label's opening: mean "
                      f"{np.mean(R['det_true'][q]):4.2f} m")
                for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 99)):
                    q = m & (R["n_open"] >= lo) & (R["n_open"] <= hi)
                    if q.any():
                        print(f"    openings {lo}-{hi}: n {q.sum():4d} door level ipd {f(R['open_ipd'][q])} srp {f(R['open_srp'][q])}")
                for lo, hi in ((0, 15), (15, 45), (45, 181)):
                    q = m & (R["sep"] >= lo) & (R["sep"] < hi)
                    if q.any():
                        print(f"    nearest other opening {lo}-{hi} deg away: n {q.sum():4d} door level ipd {f(R['open_ipd'][q])} "
                              f"srp {f(R['open_srp'][q])}")


if __name__ == "__main__":
    main()
