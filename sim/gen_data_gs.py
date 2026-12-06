"""Training data of the map and source generator (model_gs.py) conditioned on what the robot heard. The reports of
the acoustic model are drawn from its measured error model (am_joint.py errmodel), without a wave simulation.

usage: python3 gen_data_gs.py SPLIT SHARD N_MAPS N_PER_MAP [ERRMODEL=../runs/am_s2_errmodel.npz]
       -> ../data_gs/SPLIT_SHARD.npz: obs [n, N, N] uint8 (0 unknown, 1 free, 2 occupied), ev [n, 2, N, N] uint8 (0..255),
          stops [n, 14, 2] int16 (-1 = none), heard [n, 14] int8 (1 heard, -1 listened and not heard, 0 none; the target),
          src [n, 2] int16, other [n] bool, map_id [n], maps [N_MAPS, N, N]
"""
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from common import N, clearance, gen_map, geodesic
from gen_data import grid_graph
from gen_data_map import observe
from score_openings import visible_set
from surrogate import path_geometry

SEED_BASE = {"train": 51000, "val": 52000, "test": 53000}
P_SILENT, P_OTHER, FLOOR = 0.2, 0.5, 0.05     # source quiet during a listen, another sound, kernel floor (of peak)
MAX_STOPS = 14
LEN_EDGES = (5.0, 10.0, 16.0)                 # path length bins (m)


class ErrModel:
    """Measured behavior of the acoustic model: heard probability by (k, class, length bin) and deviation samples by
    (k, class); k = 1 alone, 2 with another source; class 0 line of sight, 1 one bend, 2 two or more."""

    def __init__(s, fn):
        z = np.load(fn)
        s.p, s.dev = {}, {}
        lb = np.digitize(z["length"], LEN_EDGES)
        for k in (1, 2):
            for c in range(3):
                m = (z["nsrc"] == (k if k == 1 else z["nsrc"].max())) & (z["cls"] == c)
                s.dev[(k, c)] = np.radians(z["d_dom"][m & z["heard"]])
                for b in range(len(LEN_EDGES) + 1):
                    q = m & (lb == b)
                    s.p[(k, c, b)] = float(z["heard"][q if q.sum() >= 20 else m].mean())
        d = np.abs(z["d_dom"][z["heard"]])
        h = np.histogram(d, bins=36, range=(0, 180))[0].astype(float)
        h = np.convolve(np.concatenate([h[:1], h, h[-1:]]), [0.25, 0.5, 0.25], "valid")
        s.kernel = np.maximum(h / h.max(), FLOOR)                       # likelihood by 5 deg of deviation

    def draw(s, k, c, length, rng):
        """-> None (not heard) or the deviation of the reported direction (rad)."""
        if rng.random() >= s.p[(k, c, int(np.digitize(length, LEN_EDGES)))] * (1 - P_SILENT):
            return None
        return float(s.dev[(k, c)][int(rng.integers(len(s.dev[(k, c)])))])

    def like(s, dev):
        """Likelihood (peak 1, floor FLOOR) of a deviation dev (rad, any sign) of the reported direction."""
        return s.kernel[np.minimum((np.abs(np.degrees(dev)) / 5).astype(int), 35)]


def arrival_bearing(known_free, graph, y, x):
    """For every cell: the direction (rad, atan2(dy, dx)) in which a sound from that cell reaches (y, x) through the
    known free space, and whether it is defined."""
    dist, pred = dijkstra(graph, directed=False, indices=y * N + x, return_predecessors=True)
    vis = visible_set(known_free, y, x).ravel()
    f = np.where(vis | (pred < 0), np.arange(N * N), pred)
    for _ in range(12):                                                 # first cell on the path that the stop sees
        f = f[f]
    ok = np.isfinite(dist) & vis[f] & (f != y * N + x)
    return np.arctan2(f // N - y, f % N - x).astype(np.float32), ok


def evidence(known_free, graph, obs_list, em):
    """obs_list [(y, x, direction)] -> likelihood of every known free cell, peak 1, uint8 [N, N] (zeros: nothing heard)."""
    if not obs_list:
        return np.zeros((N, N), np.uint8)
    L = np.ones(N * N)
    for y, x, th in obs_list:
        b, ok = arrival_bearing(known_free, graph, y, x)
        dev = (th - b + np.pi) % (2 * np.pi) - np.pi
        L *= np.where(ok, em.like(dev), em.kernel.mean())
    L = L.reshape(N, N) * known_free
    return np.round(255 * L / max(L.max(), 1e-30)).astype(np.uint8)


def listen(free, src, stops, k, em, rng):
    """What is heard of a source at each stop -> (heard [len(stops)] in {1, -1, 0}, [(y, x, direction)])."""
    dist = geodesic(free, [src])
    heard, obs = np.zeros(len(stops), np.int8), []
    for j, (y, x) in enumerate(stops):
        g = path_geometry(free, dist, int(y), int(x), src)
        if g is None:
            continue
        c = 0 if g["los"] else 1 if g["bends"] == 1 else 2
        d = em.draw(k, c, g["length_m"], rng)
        heard[j] = -1 if d is None else 1
        if d is not None:
            obs.append((int(y), int(x), g["ref_dir"] + d))
    return heard, obs


def main():
    split, shard, n_maps, n_per = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    em = ErrModel(sys.argv[5] if len(sys.argv) > 5 else "../runs/am_s2_errmodel.npz")
    rng = np.random.default_rng(SEED_BASE[split] + shard)
    out = {k: [] for k in ("obs", "ev", "stops", "heard", "src", "other", "map_id")}
    maps, t0 = [], time.time()
    for mi in range(n_maps):
        occ = gen_map(rng, wmax=20) if mi % 2 else gen_map(rng)
        free = occ == 0
        cl = clearance(occ)
        trav = cl >= 1.5
        lab, k = ndimage.label(trav, structure=np.ones((3, 3)))
        if k > 1:
            sizes = ndimage.sum(trav, lab, index=np.arange(1, k + 1))
            trav = lab == (1 + int(np.argmax(sizes)))
        graph = grid_graph(trav)
        ty, tx = np.where(trav)
        maps.append(occ.astype(np.uint8))
        for _ in range(n_per):
            obs, _, _, _, stops = observe(occ, trav, graph, rng)
            stops = [(int(y), int(x)) for y, x in stops][-MAX_STOPS:]
            i = rng.choice(len(ty), 2, replace=False)
            src, src2 = (int(ty[i[0]]), int(tx[i[0]])), (int(ty[i[1]]), int(tx[i[1]]))
            other = bool(rng.random() < P_OTHER)
            kn = 2 if other else 1
            known_free = obs == 1
            gk = grid_graph(known_free)
            heard, ob = listen(free, src, stops, kn, em, rng)
            ev = [evidence(known_free, gk, ob, em)]
            ev.append(evidence(known_free, gk, listen(free, src2, stops, 2, em, rng)[1], em) if other else np.zeros((N, N), np.uint8))
            st = np.full((MAX_STOPS, 2), -1, np.int16)
            st[:len(stops)] = stops
            hd = np.zeros(MAX_STOPS, np.int8)
            hd[:len(stops)] = heard
            for key, v in zip(("obs", "ev", "stops", "heard", "src", "other", "map_id"),
                              (obs, np.stack(ev), st, hd, np.array(src, np.int16), other, mi)):
                out[key].append(v)
        if (mi + 1) % 25 == 0:
            print(f"[{split} {shard}] map {mi + 1}/{n_maps} elapsed {time.time() - t0:.0f}s", flush=True)
    os.makedirs("../data_gs", exist_ok=True)
    np.savez_compressed(f"../data_gs/{split}_{shard}.npz", maps=np.stack(maps), **{k: np.array(v) for k, v in out.items()})
    h = np.array(out["heard"])
    print(f"[{split} {shard}] done: {len(out['obs'])} samples of {n_maps} maps, listening points per sample "
          f"{(h != 0).sum(1).mean():.1f}, heard at {(h == 1).sum() / max((h != 0).sum(), 1):.2f} of them, samples with "
          f"nothing heard {np.mean((h == 1).sum(1) == 0):.2f}, with another sound {np.mean(out['other']):.2f}, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
