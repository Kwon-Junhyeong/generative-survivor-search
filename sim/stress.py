"""Degraded sensing conditions (shorter LiDAR range, an interfering source, a silent target) and an .npz memory map.

Library, no script. In the map pipeline gen_data_map.py uses make_lidar (LiDAR ranges below 10 m); the other
functions serve the scripts on simulated microphone spectra.
"""
import struct, zipfile
import numpy as np
import common
from common import CELL, K_BINS, srp_phat


def npz_memmap(path, name):
    """Memory-map one stored (uncompressed) member of an .npz file instead of loading it."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
        assert info.compress_type == 0, "member is compressed"
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        hdr = f.read(30)
        n, m = struct.unpack("<HH", hdr[26:30])
        f.seek(info.header_offset + 30 + n + m)
        ver = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        off = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


def make_lidar(range_m):
    """common.lidar_scan with a given maximum range: same rays (common._ANG), samples 0.5 j cells, j = 1 .. range/0.1."""
    n_steps = int(round(range_m / CELL / 0.5))
    steps = 0.5 * np.arange(1, n_steps + 1)
    DY, DX = np.outer(np.sin(common._ANG), steps), np.outer(np.cos(common._ANG), steps)

    def scan(occ, ry, rx, obs_free, obs_occ):
        n = occ.shape[0]
        yy = np.rint(ry + DY).astype(np.int32)
        xx = np.rint(rx + DX).astype(np.int32)
        inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
        yyc, xxc = np.clip(yy, 0, n - 1), np.clip(xx, 0, n - 1)
        solid = (occ[yyc, xxc] == 1) | ~inb
        cs = np.cumsum(solid, axis=1)
        free_m = (cs == 0) & inb
        obs_free[yyc[free_m], xxc[free_m]] = True
        first = solid & (cs == 1) & inb
        obs_occ[yyc[first], xxc[first]] = True
        obs_free[ry, rx] = True
    scan.n_steps = n_steps
    return scan


def array_doa_stress(H, ref, rng, snr_db=None, frames=16, k_bins=K_BINS, Hi=None, g=0.0, rng_i=None, active=True):
    """common.array_doa with an optional interferer and an optional silent target.
    H: [F, 4] target transfer spectra; Hi: [F, 4] interferer whole-response spectra (None = no interferer).
    Both are expected in units of their own 1 m reference level, so g = 10^(-SIR/20) sets the ratio of the two sources.
    active=False silences the target (only the interferer and the noise remain); rng_i draws the interferer signal."""
    F_ = H.shape[0]
    if frames >= 2:
        S = (rng.standard_normal((frames, F_)) + 1j * rng.standard_normal((frames, F_))) / np.sqrt(2)
        X = H[None] * S[:, :, None]
    else:
        X = H[None].astype(np.complex128)
    if not active:
        X = np.zeros_like(X)
    if Hi is not None:
        L_ = X.shape[0]
        S2 = (rng_i.standard_normal((L_, F_)) + 1j * rng_i.standard_normal((L_, F_))) / np.sqrt(2)
        X = X + g * Hi[None] * S2[:, :, None]
    if snr_db is not None:
        sig = ref * 10 ** (-snr_db / 20)
        X = X + sig[None, :, None] * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)
    s = srp_phat(X, k_bins)
    return ((s - s.min()) / max(s.max() - s.min(), 1e-12)).astype(np.float32)


def array_obs_stress(H, ref, rng, snr_db=None, frames=16, Hi=None, g=0.0, rng_i=None, active=True):
    """The microphone spectra X [L, F, 4] behind array_doa_stress, with the same random draws in the same order
    (srp_phat(X) normalized to [0, 1] is the spectrum array_doa_stress returns)."""
    F_ = H.shape[0]
    if frames >= 2:
        S = (rng.standard_normal((frames, F_)) + 1j * rng.standard_normal((frames, F_))) / np.sqrt(2)
        X = H[None] * S[:, :, None]
    else:
        X = H[None].astype(np.complex128)
    if not active:
        X = np.zeros_like(X)
    if Hi is not None:
        L_ = X.shape[0]
        S2 = (rng_i.standard_normal((L_, F_)) + 1j * rng_i.standard_normal((L_, F_))) / np.sqrt(2)
        X = X + g * Hi[None] * S2[:, :, None]
    if snr_db is not None:
        sig = ref * 10 ** (-snr_db / 20)
        X = X + sig[None, :, None] * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)
    return X
