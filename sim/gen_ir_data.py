"""Impulse-response data for the acoustic model: 2D wave simulations (fdtd.py) of procedural maps (common.gen_map),
recorded at the robot's four microphones. First stage of the acoustic pipeline: am_joint.py prep reads these files.

usage: python3 gen_ir_data.py FIRST_MAP N_MAPS [SOURCES_PER_RUN=2]       (needs a CUDA GPU)
  -> ../data_ir/ir_<id>.npy   float16 [4 sources, R, 4 microphones, T]: response / scale of its source
     ../data_ir/meta_<id>.npz occ [N, N], srcs [4, 2] cells, rec [R, 2] cells, ring_of [R] (index of the source the
                              cell is a 1 m ring cell of, -1 for the shared receivers), valid [R], scale [4] (median
                              peak of the ring cells of each source), t60, dt (s per sample), mic_off [4, 2] (m, dy dx),
                              config (json), seed
     R = 232 slots: up to 200 shared receivers, then up to 8 ring cells per source (unused slots repeat the first
     receiver and have valid False).
Map <id> uses the seed 61000 + id for everything, so maps are independent: finished maps are skipped, several ranges
can run side by side, and a run can be stopped at any time.

As the band test (tag 2d_wide: fdtd.simulate on the 0.2 / 18 m = 1.1 cm grid, the
XVF3800 square of 3 nodes = 0.033 m off both axes, one sample every 3 steps = 16.2 kHz, rigid walls), except:
  * every source of a map is recorded at the SAME receivers (200 cells with clearance >= 1.5 cells, connected to
    the sources and more than 1 m from each of them), so that a target and interferers can be mixed at one position;
  * 0.4 s instead of 0.25 s;
  * source = impulse through a 6th-order Butterworth band-pass 30-2800 Hz (band test: 100-2800): the low end
    is kept so that the floor and ceiling of a real corridor can be added afterwards from the same 2D responses (for
    vertical walls the 3D response is a sum over vertical modes of the 2D response read at lower frequencies);
  * the uniform decay T60 is drawn per map, log-uniform 0.4-1.2 s (band test: 0.6 s), for reverberation
    diversity.
  * corridor width: maps 0-14 and even ids use the default 1.6-2.4 m of gen_map; odd ids from 15 on draw
    1.6-4.0 m (gen_map wmax=20). Basis: the corridor of the demonstration has not been
    measured, building corridors run from about 1.2 m (minimum of the building code) to 3-4 m (halls), and the
    map model closed corridors of 3 m and more until wide ones were added to its training.
GPU memory: SOURCES_PER_RUN sources are simulated at a time (2: about 0.7 GB with the CUDA context), the run waits
while less than NEED_GB is free, and the cache is released after every map, so that it can share the 8 GB card with
a training run and an evaluation.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage
from scipy.signal import butter, sosfilt

import fdtd
from common import N, clearance, gen_map, geodesic, ring_cells

FIRST, COUNT = int(sys.argv[1]), int(sys.argv[2])
B_RUN = int(sys.argv[3]) if len(sys.argv) > 3 else 2
UP, REC_EVERY, T_END = 18, 3, 0.4
BAND, ORDER = (30.0, 2800.0), 6
MICS = [(-3, -3), (-3, 3), (3, -3), (3, 3)]                 # (dy, dx) grid nodes of 0.2 / 18 m
N_SRC, K_REC, RING = 4, 200, 8
T60_RANGE = (0.4, 1.2)
SEED0 = 61000
NEED_GB = float(os.environ.get("IR_NEED_GB", "0.9"))
OUT = "../data_ir"
dx, _, dt = fdtd.grid(UP)
steps = int(T_END / dt)
imp = np.zeros(steps)
imp[0] = 1.0
SRC = sosfilt(butter(ORDER, BAND, btype="band", fs=1.0 / dt, output="sos"), imp)
SRC /= np.abs(SRC).max()
T = len(range(0, steps, REC_EVERY))
R = K_REC + N_SRC * RING
CONFIG = dict(up=UP, rec_every=REC_EVERY, t_end=T_END, T=T, source=f"impulse, Butterworth band-pass order {ORDER} "
              f"{BAND} Hz", mics=MICS, n_src=N_SRC, k_rec=K_REC, ring=RING, t60_range=T60_RANGE, seed0=SEED0,
              walls="rigid", solver="fdtd.simulate (2D)", corridors="ids 0-13 and even ids: 8-12 cells, odd ids from 15: 8-20 cells", ts="float16 / median ring peak of the source")
os.makedirs(OUT, exist_ok=True)


def wait_for_memory():
    """Block while less than NEED_GB of GPU memory is free."""
    while torch.cuda.mem_get_info()[0] / 1e9 < NEED_GB:
        time.sleep(30)


t_all = time.time()
for mid in range(FIRST, FIRST + COUNT):
    if os.path.exists(f"{OUT}/meta_{mid:05d}.npz"):
        continue
    t0 = time.time()
    rng = np.random.default_rng(SEED0 + mid)
    occ = gen_map(rng, wmax=20) if mid >= 14 and mid % 2 else gen_map(rng)
    cl = clearance(occ)
    trav = cl >= 1.5
    lab, k = ndimage.label(trav, structure=np.ones((3, 3)))
    if k > 1:
        sizes = ndimage.sum(trav, lab, index=np.arange(1, k + 1))
        trav = lab == (1 + int(np.argmax(sizes)))
    ys, xs = np.where(trav & (cl >= 2.5))
    srcs = [(int(ys[i]), int(xs[i])) for i in rng.choice(len(ys), N_SRC, replace=False)]
    yy, xx = np.mgrid[0:N, 0:N]
    cand = trav & np.isfinite(geodesic(occ == 0, [srcs[0]]))
    for sy, sx in srcs:
        cand &= np.hypot(yy - sy, xx - sx) > 5
    cy, cx = np.where(cand)
    pick = rng.choice(len(cy), min(K_REC, len(cy)), replace=False)
    rec = [(int(cy[i]), int(cx[i])) for i in pick]
    ring_of = [-1] * len(rec)
    for b, s_ in enumerate(srcs):
        rc = ring_cells(occ, s_, RING)
        rec += rc
        ring_of += [b] * len(rc)
    n_valid = len(rec)
    rec += [rec[0]] * (R - n_valid)
    ring_of += [-1] * (R - n_valid)
    valid = np.arange(R) < n_valid
    ring_of = np.array(ring_of)
    t60 = float(10 ** rng.uniform(np.log10(T60_RANGE[0]), np.log10(T60_RANGE[1])))
    ts = np.zeros((N_SRC, R, 4, T), np.float32)
    peak = 0.0
    for a in range(0, N_SRC, B_RUN):
        wait_for_memory()
        torch.cuda.reset_peak_memory_stats()
        part = srcs[a:a + B_RUN]
        res = fdtd.simulate(occ, part, up=UP, rec=np.array([rec] * len(part)), rec_every=REC_EVERY, src_signal=SRC,
                            mics=MICS, a1m=1.0, t60=t60, t_end=T_END)
        assert abs(res["ts_dt"] - REC_EVERY * dt) < 1e-12 and res["ts"].shape == (len(part), R, 4, T), res["ts"].shape
        ts[a:a + len(part)] = res["ts"].cpu().numpy()
        peak = max(peak, torch.cuda.max_memory_reserved() / 1e9)
        del res
        torch.cuda.empty_cache()
    scale = np.zeros(N_SRC)
    for b in range(N_SRC):
        rk = np.nonzero((ring_of == b) & valid)[0]
        assert len(rk), f"map {mid}: source {b} has no ring cell"
        scale[b] = float(np.median(np.abs(ts[b, rk]).max((1, 2))))
        ts[b] /= scale[b]
    assert np.isfinite(ts).all() and np.abs(ts).max() < 6e4, float(np.abs(ts).max())
    np.save(f"{OUT}/ir_{mid:05d}.npy", ts.astype(np.float16))
    np.savez(f"{OUT}/meta_{mid:05d}.npz", occ=occ.astype(np.uint8), srcs=np.array(srcs, np.int16),
             rec=np.array(rec, np.int16), ring_of=ring_of.astype(np.int8), valid=valid, scale=scale, t60=np.float64(t60),
             dt=np.float64(REC_EVERY * dt), mic_off=np.array(MICS, float) * dx, config=json.dumps(CONFIG),
             seed=np.int64(SEED0 + mid))
    print(f"map {mid}: {n_valid - int((ring_of >= 0).sum())} receivers + {int((ring_of >= 0).sum())} ring cells, "
          f"T60 {t60:.2f} s, peak value {np.abs(ts).max():.1f}, {time.time() - t0:.0f} s, GPU peak {peak:.2f} GB "
          f"(total {time.time() - t_all:.0f} s)", flush=True)
