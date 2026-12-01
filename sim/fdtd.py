"""2D acoustic FDTD (pressure-velocity, staggered grid) on GPU, with a virtual 4-microphone array.

Why a wave solver: the target is a source hidden behind walls. Image-source tools (gpuRIR, pyroomacoustics)
contain no diffraction, so an occluded source would be reached by specular reflections only. Solving the
wave equation gives diffraction and reflection together.

One run per (map, source) yields, at every 0.2 m map cell:
  * frames of the net acoustic intensity vector  -> ideal ("oracle") direction of arrival;
  * complex spectra of the sound pressure at four microphone positions around the cell
      - over the whole response                       -> what an array hears from a continuous source,
      - over a short window after the first arrival   -> what an onset-gated array hears from an impulsive source.
The default array is a square of four omnidirectional microphones, MIC_R meters from the center (assumed geometry).
With rec=, mics= and src_signal= simulate() also records the pressure time series at chosen cells for a given array
and source signal: this is how gen_ir_data.py makes the impulse responses of the acoustic model (up=18, 1.1 cm grid,
the XVF3800 square).

Limits: 2D propagation (no floor or ceiling, cylindrical spreading), rigid walls with uniform damping (or locally
reacting walls with xi), one static source; at the default up=4 (5 cm grid) the band is below roughly 700 Hz.

simulate with sim= and a1m= runs the same recording loop on a 3D grid: a solver object only has to provide step(n)
and plane() (pressure and horizontal velocities in the plane of the array).
"""
import math
import numpy as np
import torch
from common import N, CELL, K_BINS

C = 343.0
F0 = 250.0                   # Ricker center frequency (Hz)
T60 = 0.6                    # uniform decay (s)
T_END = 0.25                 # seconds simulated
FRAME_T = 0.0025             # intensity frame length (s)
EARLY_FRAMES = 4             # oracle early window in frames (~10 ms)
EARLY_T = 0.015              # array early window after the first arrival (s)
ONSET_ABS = 1e-3             # first arrival = |p| exceeds this fraction of the direct-sound peak at 1 m (-60 dB)
MIC_R = 0.05                 # microphone distance from the array center (m)
FREQS = [150.0 + 50.0 * i for i in range(12)]     # analysis bins, 150 ... 700 Hz


def grid(up):
    """Grid of up nodes per 0.2 m map cell -> (node spacing dx (m), Courant number, time step dt (s))."""
    dx = CELL / up
    s = 0.9 / math.sqrt(2.0)             # Courant number
    return dx, s, s * dx / C


def ricker(t):
    """Ricker pulse of center frequency F0 at time t (s), delayed by 1.5 / F0."""
    a = (math.pi * F0 * (t - 1.5 / F0)) ** 2
    return (1 - 2 * a) * math.exp(-a)


class _Sim:
    """State and one time step of the solver."""

    def __init__(s, occ, sources, up, device, t60, xi=None, src_signal=None):
        """xi: specific wall impedance Z / (rho c). None = rigid walls.
        With xi the walls are locally reacting: normal-incidence absorption 4 xi / (1 + xi)^2.
        src_signal: source samples per time step instead of the Ricker pulse (zero after its end)."""
        s.xi = xi
        s.src = None if src_signal is None else np.asarray(src_signal, np.float64)
        s.up, s.dev = up, device
        s.dx, s.S, s.dt = grid(up)
        free = torch.from_numpy(occ == 0).to(device).repeat_interleave(up, 0).repeat_interleave(up, 1)
        s.H, s.W = free.shape
        s.B = len(sources)
        s.fm = free.float()[None]
        s.mx = (free[:, 1:] & free[:, :-1]).float()[None]
        s.my = (free[1:, :] & free[:-1, :]).float()[None]
        if xi is not None:                                   # faces between a free cell and a wall cell
            s.bxp = (free[:, :-1] & ~free[:, 1:]).float()[None]      # wall on the +x side of the free cell
            s.bxn = (~free[:, :-1] & free[:, 1:]).float()[None]      # wall on the -x side
            s.byp = (free[:-1, :] & ~free[1:, :]).float()[None]
            s.byn = (~free[:-1, :] & free[1:, :]).float()[None]
        s.bi = torch.arange(s.B, device=device)
        s.sy = torch.tensor([q[0] * up + up // 2 for q in sources], device=device)
        s.sx = torch.tensor([q[1] * up + up // 2 for q in sources], device=device)
        s.decay = math.exp(-6.908 / t60 * s.dt) if t60 else 1.0
        s.p = torch.zeros(s.B, s.H, s.W, device=device)
        s.vx = torch.zeros(s.B, s.H, s.W + 1, device=device)
        s.vy = torch.zeros(s.B, s.H + 1, s.W, device=device)

    def step(s, n):
        p, vx, vy, S = s.p, s.vx, s.vy, s.S
        vx[:, :, 1:s.W] -= S * (p[:, :, 1:] - p[:, :, :-1]) * s.mx
        vy[:, 1:s.H, :] -= S * (p[:, 1:, :] - p[:, :-1, :]) * s.my
        if s.xi is not None:
            # locally reacting wall: the velocity into the wall equals pressure / xi (velocities are in units of p / rho c)
            vx[:, :, 1:s.W] = vx[:, :, 1:s.W] * s.mx + (p[:, :, :-1] * s.bxp - p[:, :, 1:] * s.bxn) / s.xi
            vy[:, 1:s.H, :] = vy[:, 1:s.H, :] * s.my + (p[:, :-1, :] * s.byp - p[:, 1:, :] * s.byn) / s.xi
        p -= S * ((vx[:, :, 1:] - vx[:, :, :-1]) + (vy[:, 1:, :] - vy[:, :-1, :]))
        if s.src is None:
            p[s.bi, s.sy, s.sx] += ricker(n * s.dt)
        elif n < len(s.src):
            p[s.bi, s.sy, s.sx] += float(s.src[n])
        p *= s.fm
        if s.decay < 1.0:
            p *= s.decay
            vx *= s.decay
            vy *= s.decay

    def plane(s):
        """Pressure and velocities where the array listens (the whole grid in 2D)."""
        return s.p, s.vx, s.vy


_A1M = {}


@torch.no_grad()
def amp_1m(up, device="cuda"):
    """Peak of the direct sound 1 m from the source in free field (calibration, cached per grid)."""
    if up not in _A1M:
        occ = np.ones((N, N), np.uint8)
        occ[2:N - 2, 2:N - 2] = 0
        sim = _Sim(occ, [(N // 2, N // 2)], up, device, None)
        y, x = int(sim.sy[0]), int(sim.sx[0]) + round(1.0 / sim.dx)
        pk = 0.0
        for n in range(int(0.02 / sim.dt)):
            sim.step(n)
            pk = max(pk, abs(float(sim.p[0, y, x])))
        _A1M[up] = pk
    return _A1M[up]


def _mics(P, up, offs=None):
    """P[..., H, W] on the FDTD grid -> [..., M, N, N]: the microphones around each map-cell center.
    offs: grid-node offsets (dy, dx) of the microphones; None = the four at MIC_R on the axes (M = 4)."""
    o = up // 2
    if offs is None:
        d = max(1, round(MIC_R / (CELL / up)))
        return torch.stack([P[..., o - d::up, o::up][..., :N, :N], P[..., o + d::up, o::up][..., :N, :N],
                            P[..., o::up, o - d::up][..., :N, :N], P[..., o::up, o + d::up][..., :N, :N]], -3)
    return torch.stack([P[..., o + dy::up, o + dx::up][..., :N, :N] for dy, dx in offs], -3)


@torch.no_grad()
def simulate(occ, sources, device="cuda", up=4, snap_times=None, array=True, t60=T60, t_end=T_END, xi=None,
             sim=None, a1m=None, rec=None, rec_every=2, src_signal=None, mics=None):
    """occ: uint8 [N,N] numpy (1 solid). sources: list of (y, x) map cells.
    sim: a prepared solver (3D) instead of the 2D one; a1m: its 1 m direct-sound peak (onset threshold).
    rec: int array [B, K, 2] of map cells per source (needs array): the pressure at their four microphones is recorded
         every rec_every steps -> ts [B, K, 4, T'] and ts_dt (s). Without rec nothing else changes.
    src_signal: source samples per step instead of the Ricker pulse (2D solver only; amp_1m stays the Ricker's).
    mics: grid-node offsets (dy, dx) of the four microphones instead of the default array (_mics).
    Returns dict with
      I      [T, B, 2, N, N]   intensity frames (components y, x)
      Xf     [B, F, 4, N, N]   complex microphone spectra, whole response                    (if array)
      Xe     [B, F, 4, N, N]   complex microphone spectra, window after the first arrival    (if array)
      ref    [B, F]            spectrum magnitude 1 m from the source (noise reference)      (if array)
      snaps  [K, B, H/2, W/2]  pressure snapshots                                            (if snap_times)
    """
    assert sim is None or src_signal is None, "src_signal is for the 2D solver"
    sim = _Sim(occ, sources, up, device, t60, xi, src_signal) if sim is None else sim
    B, H, W, dt = sim.B, sim.H, sim.W, sim.dt
    steps = int(t_end / dt)
    frame = max(1, round(FRAME_T / dt))
    o = up // 2
    dec = max(1, int(1.0 / (dt * 4 * FREQS[-1])))          # decimation of the running DFT (>= 4x oversampled)
    fr = torch.tensor(FREQS, device=device).view(1, -1, 1, 1, 1)
    out, frames, snaps = {}, [], []
    snap_steps = [int(t / dt) for t in snap_times] if snap_times else []
    ay = torch.zeros(B, N, N, device=device)
    ax = torch.zeros(B, N, N, device=device)
    if array:
        # spectra are accumulated only at the microphone nodes: [B, F, 4, N, N]
        thr = ONSET_ABS * (amp_1m(up, device) if a1m is None else a1m)
        wsteps = int(EARLY_T / dt)
        onset = torch.full((B, 4, N, N), 1 << 30, device=device, dtype=torch.int32)
        fR = torch.zeros(B, len(FREQS), 4, N, N, device=device)
        fI = torch.zeros(B, len(FREQS), 4, N, N, device=device)
        eR = torch.zeros(B, len(FREQS), 4, N, N, device=device)
        eI = torch.zeros(B, len(FREQS), 4, N, N, device=device)
        if rec is not None:
            rec_t = torch.as_tensor(np.asarray(rec), device=device, dtype=torch.long)       # [B, K, 2]
            rec_b = torch.arange(B, device=device)[:, None]
            ts = []
    for n in range(steps):
        sim.step(n)
        p, vx, vy = sim.plane()
        pc = p[:, o::up, o::up]
        ay += pc * 0.5 * (vy[:, o:H:up, o::up] + vy[:, o + 1:H + 1:up, o::up])
        ax += pc * 0.5 * (vx[:, o::up, o:W:up] + vx[:, o::up, o + 1:W + 1:up])
        if (n + 1) % frame == 0:
            frames.append(torch.stack([ay, ax], 1).clone())
            ay.zero_()
            ax.zero_()
        if array:
            pm = _mics(p, up, mics)                             # [B, 4, N, N]
            onset = torch.where((onset > n) & (pm.abs() > thr), torch.full_like(onset, n), onset)
            if rec is not None and n % rec_every == 0:
                ts.append(pm[rec_b, :, rec_t[..., 0], rec_t[..., 1]])          # [B, K, 4]
            if n % dec == 0:
                ph = 2 * math.pi * fr * (n * dt)
                cs, sn = torch.cos(ph), torch.sin(ph)
                pe = pm[:, None]
                fR += pe * cs
                fI -= pe * sn
                m = (n - onset < wsteps) & (onset <= n)
                if m.any():
                    pw = (pm * m)[:, None]
                    eR += pw * cs
                    eI -= pw * sn
        if n in snap_steps:
            snaps.append(p[:, ::2, ::2].clone())
    out["I"] = torch.stack(frames, 0)
    if snap_times:
        out["snaps"] = torch.stack(snaps, 0)
    if not array:
        return out
    out["Xf"] = torch.complex(fR, fI)
    out["Xe"] = torch.complex(eR, eI)
    if rec is not None:
        out["ts"] = torch.stack(ts, -1)
        out["ts_dt"] = rec_every * dt
    # noise reference: median magnitude of the whole-response spectrum on a ring 1 m from the source
    yy, xx = torch.meshgrid(torch.arange(N, device=device), torch.arange(N, device=device), indexing="ij")
    freem = torch.from_numpy(occ == 0).to(device)
    ref = torch.zeros(B, len(FREQS), device=device)
    for b, (sy, sx) in enumerate(sources):
        d = torch.sqrt((yy - sy).float() ** 2 + (xx - sx).float() ** 2) * CELL
        ring = (d > 0.8) & (d < 1.2) & freem
        mag = out["Xf"][b].abs().mean(1)                   # [F, N, N]
        ref[b] = mag[:, ring].median(1).values if ring.any() else mag.flatten(1).amax(1)
    out["ref"] = ref
    return out


@torch.no_grad()
def histograms(I, rel_thresh=0.1):
    """Ideal direction of arrival from intensity frames I[T,B,2,N,N] -> (early, full), each [B, K, N, N].
    Bearing = direction the energy comes FROM (opposite to the intensity vector)."""
    T, B = I.shape[:2]
    mag = torch.sqrt(I[:, :, 0] ** 2 + I[:, :, 1] ** 2)
    ang = torch.atan2(-I[:, :, 0], -I[:, :, 1]) % (2 * math.pi)
    bins = torch.clamp((ang / (2 * math.pi) * K_BINS).long(), 0, K_BINS - 1)
    peak = mag.amax(0, keepdim=True)
    above = mag > rel_thresh * peak
    t_idx = torch.arange(T, device=I.device).view(T, 1, 1, 1)
    arrival = torch.where(above, t_idx, torch.full_like(t_idx, T)).amin(0, keepdim=True)
    early = (t_idx >= arrival) & (t_idx < arrival + EARLY_FRAMES)
    hf = torch.zeros(B, K_BINS, N, N, device=I.device)
    he = torch.zeros(B, K_BINS, N, N, device=I.device)
    for t in range(T):
        hf.scatter_add_(1, bins[t][:, None], mag[t][:, None])
        he.scatter_add_(1, bins[t][:, None], (mag[t] * early[t])[:, None])
    return he, hf
