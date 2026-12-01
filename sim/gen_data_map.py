"""Training data of the map completion model (model_map.py, train_map.py): procedural maps and the LiDAR observation
along a random path, without any acoustics (the map model does not receive sound, so no wave simulation is needed and
the number of maps can grow freely).

usage: python3 gen_data_map.py SPLIT(train|val|trainw|valw) SHARD N_MAPS N_PER_MAP      -> ../data_map/SPLIT_SHARD.npz
       (obs [n, N, N] uint8: 0 unknown, 1 observed free, 2 observed occupied; map_id [n]; maps [N_MAPS, N, N];
        robot [n, 2] last stop; nstops [n]; lidar_m [n])

Same map generator, path and LiDAR as the earlier sets (random start, 1 to 14 stops 1 m apart along a shortest
path, LiDAR range 10 m or, with probability 0.4, uniform 3 to 10 m), without the source: no sample is rejected for
seeing a source. Seeds differ from every earlier set (test 3000 / 13000, v3 31000 / 32000).

Splits trainw / valw: the same with corridors 8 to MAP_WMAX cells wide (env, default 20: 1.6 to 4.0 m) instead of
8 to 12, for building corridors wider than the generator's (beyond 2.4 m the model trained on train alone closes
the corridor ahead of the robot).
"""
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from common import LIDAR_RANGE, N, STOP_SPACING, clearance, descend, gen_map, lidar_scan
from gen_data import grid_graph
from stress import make_lidar

SEED_BASE = {"train": 41000, "val": 42000, "trainw": 43000, "valw": 44000}
WMAX = int(os.environ.get("MAP_WMAX", "20"))
P_SHORT, LIDAR_RANGE_SHORT = 0.4, (3.0, LIDAR_RANGE)


def observe(occ, trav, graph, rng):
    """LiDAR observation along a random path -> (obs [N, N] uint8, last stop, number of stops, LiDAR range m, stops)."""
    ys, xs = np.where(trav)
    i = int(rng.integers(len(ys)))
    sy, sx = int(ys[i]), int(xs[i])
    dist = dijkstra(graph, directed=False, indices=sy * N + sx).reshape(N, N).astype(np.float32)
    dist[~trav] = np.inf
    n_stops = int(rng.integers(1, 15))
    L = (n_stops - 1) * STOP_SPACING
    fin = np.isfinite(dist)
    cand = np.where(fin & (dist >= L) & (dist < L + STOP_SPACING))
    if len(cand[0]) == 0:
        cand = np.where(fin & (dist >= 0.9 * dist[fin].max()))
    j = int(rng.integers(len(cand[0])))
    path = descend(dist, int(cand[0][j]), int(cand[1][j]))[::-1]
    stops = path[::STOP_SPACING]
    if stops[-1] != path[-1]:
        stops.append(path[-1])
    lidar_m = float(rng.uniform(*LIDAR_RANGE_SHORT)) if rng.random() < P_SHORT else LIDAR_RANGE
    scan = lidar_scan if lidar_m >= LIDAR_RANGE else make_lidar(lidar_m)
    of, oo = np.zeros((N, N), bool), np.zeros((N, N), bool)
    for (y, x) in stops:
        scan(occ, y, x, of, oo)
    obs = np.zeros((N, N), np.uint8)
    obs[of] = 1
    obs[oo] = 2
    return obs, stops[-1], len(stops), lidar_m, stops


def main():
    split, shard, n_maps, n_per = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(SEED_BASE[split] + shard)
    out = {k: [] for k in ("obs", "map_id", "robot", "nstops", "lidar_m")}
    maps = []
    t0 = time.time()
    for mi in range(n_maps):
        occ = gen_map(rng, wmax=WMAX if split.endswith("w") else None)
        cl = clearance(occ)
        trav = cl >= 1.5
        lab, k = ndimage.label(trav, structure=np.ones((3, 3)))
        if k > 1:
            sizes = ndimage.sum(trav, lab, index=np.arange(1, k + 1))
            trav = lab == (1 + int(np.argmax(sizes)))
        graph = grid_graph(trav)
        maps.append(occ.astype(np.uint8))
        for _ in range(n_per):
            obs, robot, ns, lm, _ = observe(occ, trav, graph, rng)
            out["obs"].append(obs)
            out["map_id"].append(mi)
            out["robot"].append(robot)
            out["nstops"].append(ns)
            out["lidar_m"].append(lm)
        if (mi + 1) % 100 == 0:
            print(f"[{split} {shard}] map {mi + 1}/{n_maps} elapsed {time.time() - t0:.0f}s", flush=True)
    os.makedirs("../data_map", exist_ok=True)
    np.savez_compressed(f"../data_map/{split}_{shard}.npz", obs=np.stack(out["obs"]),
                        map_id=np.array(out["map_id"], np.int32), robot=np.array(out["robot"], np.int16),
                        nstops=np.array(out["nstops"], np.int16), lidar_m=np.array(out["lidar_m"], np.float32),
                        maps=np.stack(maps))
    print(f"[{split} {shard}] done: {len(out['obs'])} samples of {n_maps} maps, mean stops "
          f"{np.mean(out['nstops']):.1f}, observed share {np.mean([(o > 0).mean() for o in out['obs']]):.2f}, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
