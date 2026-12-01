"""Generate maps, acoustic simulations (fdtd.py) and training / evaluation samples of the sound-conditioned model of
model.py. The map model and the search evaluation import only grid_graph from this file.

usage: python3 gen_data.py SPLIT(train|val|test) SHARD N_MAPS N_SRC N_SAMPLES_PER_SRC [keep_hist]
       -> ../data/SPLIT_SHARD.npz (obs [n, N, N] uint8 0 unknown / 1 free / 2 occupied, fe / ff fan maps 0..255,
          gt true map, robot, src, los, nstops, map_id, sim_id; maps, sim_map, sim_src; HE / HF with keep_hist)
"""
import sys, time
import numpy as np, torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from common import *
import fdtd

SEED_BASE = {"train": 1000, "val": 2000, "test": 3000}


def grid_graph(trav):
    """Sparse 8-connected graph of the True cells of trav (node y * m + x, edge length 1 or sqrt 2 cells)."""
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


def normalize(h):
    """h: [S, K, N, N] torch -> float32 numpy normalized per cell to max 1."""
    mx = h.amax(1, keepdim=True).clamp_min(1e-30)
    return (h / mx).cpu().numpy().astype(np.float32)


def make_sample(occ, trav, graph, he, hf, src, rng):
    """One sample: 1 to 14 stops 1 m apart along a shortest path from a random start, LiDAR and fans of the degraded
    histograms he / hf averaged over the stops. A sample that sees the source is rejected with probability 0.7;
    None after 20 failed tries."""
    ys, xs = np.where(trav)
    for _ in range(20):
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
        gy, gx = int(cand[0][j]), int(cand[1][j])
        path = descend(dist, gy, gx)[::-1]
        stops = path[::STOP_SPACING]
        if stops[-1] != path[-1]:
            stops.append(path[-1])
        of, oo = np.zeros((N, N), bool), np.zeros((N, N), bool)
        fe, ff = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
        for (y, x) in stops:
            lidar_scan(occ, y, x, of, oo)
            fe += fan(degrade_hist(he[:, y, x], rng), y, x)
            ff += fan(degrade_hist(hf[:, y, x], rng), y, x)
        fe /= len(stops); ff /= len(stops)
        los = bool(of[src[0], src[1]])
        if los and rng.random() < 0.7:
            continue
        obs = np.zeros((N, N), np.uint8)
        obs[of] = 1
        obs[oo] = 2
        return dict(obs=obs, fe=(fe * 255).astype(np.uint8), ff=(ff * 255).astype(np.uint8),
                    robot=np.array(stops[-1], np.int16), src=np.array(src, np.int16), los=los, nstops=len(stops))
    return None


def main():
    split, shard, n_maps, n_src, n_per = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    keep_hist = len(sys.argv) > 6
    rng = np.random.default_rng(SEED_BASE[split] + shard)
    out = {k: [] for k in ["obs", "fe", "ff", "gt", "robot", "src", "los", "nstops", "map_id", "sim_id"]}
    maps, sim_map, sim_src, HE, HF = [], [], [], [], []
    t0 = time.time()
    for mi in range(n_maps):
        occ = gen_map(rng)
        cl = clearance(occ)
        trav = cl >= 1.5
        lab, k = ndimage.label(trav, structure=np.ones((3, 3)))
        if k > 1:
            sizes = ndimage.sum(trav, lab, index=np.arange(1, k + 1))
            trav = lab == (1 + int(np.argmax(sizes)))
        ys, xs = np.where(trav & (cl >= 2.5))
        sel = rng.choice(len(ys), n_src, replace=False)
        srcs = [(int(ys[i]), int(xs[i])) for i in sel]
        I = fdtd.simulate(occ, srcs)
        he_t, hf_t = fdtd.histograms(I)
        he, hf = normalize(he_t), normalize(hf_t)
        del I, he_t, hf_t
        graph = grid_graph(trav)
        maps.append(occ)
        for si, src in enumerate(srcs):
            sim_id = len(sim_map)
            sim_map.append(mi); sim_src.append(src)
            if keep_hist:
                HE.append((he[si] * 255).astype(np.uint8)); HF.append((hf[si] * 255).astype(np.uint8))
            for _ in range(n_per):
                s = make_sample(occ, trav, graph, he[si], hf[si], src, rng)
                if s is None:
                    continue
                for k_ in ["obs", "fe", "ff", "robot", "src", "los", "nstops"]:
                    out[k_].append(s[k_])
                out["gt"].append(occ); out["map_id"].append(mi); out["sim_id"].append(sim_id)
        if (mi + 1) % 10 == 0:
            print(f"[{split} {shard}] map {mi + 1}/{n_maps} samples {len(out['obs'])} elapsed {time.time() - t0:.0f}s", flush=True)
    arrs = {k: np.stack(v) for k, v in out.items()}
    arrs["maps"] = np.stack(maps)
    arrs["sim_map"] = np.array(sim_map, np.int32)
    arrs["sim_src"] = np.array(sim_src, np.int16)
    if keep_hist:
        arrs["HE"] = np.stack(HE); arrs["HF"] = np.stack(HF)
    np.savez_compressed(f"../data/{split}_{shard}.npz", **arrs)
    print(f"[{split} {shard}] done: {len(arrs['obs'])} samples, NLOS ratio {1 - arrs['los'].mean():.2f}, "
          f"mean stops {arrs['nstops'].mean():.1f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
