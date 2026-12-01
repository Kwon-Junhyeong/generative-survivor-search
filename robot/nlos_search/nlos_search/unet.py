"""Conditional U-Net, diffusion utilities (cosine schedule, v-prediction, DDIM with observed-cell clamping)
and data helpers shared by training and evaluation in the simulation (sim/).
On the robot planner.py builds the network and calls one sampler per checkpoint kind: sample_maps for the map
completion model without sound (kind "map", UNet(cin=3, cout=1); the one in use), ddim_sample for the earlier "fan"
model (UNet() default), sample_gs for the generator conditioned on what was heard (UNet(cin=7, cout=2)).
Samples are N x N grids in [-1, 1]; occupancy channel > 0 = occupied, observed cells clamped to the observation.
"""
import math, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
N = 128          # map cells per side (common.N)

COND_CH = 5      # condition of the "fan" model: obs_free, obs_occ, fan_early, fan_full, robot blob
TGT_CH = 2       # output of the "fan" model: full occupancy, source heatmap
SRC_SIGMA = 2.5  # cells


# ----------------------------------------------------------------------------- network
def t_embed(t, dim):
    """Sinusoidal embedding [B, dim] of the diffusion time t [B] (in steps, 0..T_STEPS)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    """Residual block (GroupNorm, SiLU, 3 x 3 convolutions) with the time embedding added in between."""
    def __init__(s, cin, cout, tdim):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        s.t = nn.Linear(tdim, cout)
        s.n2, s.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        s.sk = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(s, x, te):
        h = s.c1(F.silu(s.n1(x)))
        h = h + s.t(te)[:, :, None, None]
        h = s.c2(F.silu(s.n2(h)))
        return h + s.sk(x)


class Attn(nn.Module):
    """Self-attention over all positions (4 heads), residual."""
    def __init__(s, c):
        super().__init__()
        s.n = nn.GroupNorm(8, c)
        s.a = nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(s, x):
        b, c, h, w = x.shape
        q = s.n(x).flatten(2).transpose(1, 2)
        return x + s.a(q, q, q, need_weights=False)[0].transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """U-Net with 4 levels (C x mult channels), attention at the bottom; input = noisy target and condition
    concatenated (cin channels), output = v-prediction (cout channels)."""
    def __init__(s, cin=TGT_CH + COND_CH, cout=TGT_CH, C=32, mult=(1, 2, 4, 8)):
        super().__init__()
        s.C = C
        td = C * 4
        s.temb = nn.Sequential(nn.Linear(C, td), nn.SiLU(), nn.Linear(td, td))
        s.inc = nn.Conv2d(cin, C, 3, padding=1)
        chs = [C * m for m in mult]
        s.down, s.pool = nn.ModuleList(), nn.ModuleList()
        c = C
        for i, ch in enumerate(chs):
            s.down.append(nn.ModuleList([Res(c, ch, td), Res(ch, ch, td)]))
            c = ch
            s.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
        s.m1, s.ma, s.m2 = Res(c, c, td), Attn(c), Res(c, c, td)
        s.up = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            s.up.append(nn.ModuleList([Res(c + ch, ch, td), Res(ch, ch, td)]))
            c = ch
        s.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))

    def forward(s, x, t):
        te = s.temb(t_embed(t, s.C))
        h = s.inc(x)
        skips = []
        for (r1, r2), p in zip(s.down, s.pool):
            h = r2(r1(h, te), te)
            skips.append(h)
            h = p(h)
        h = s.m2(s.ma(s.m1(h, te)), te)
        for i, (r1, r2) in enumerate(s.up):
            sk = skips.pop()
            if h.shape[-1] != sk.shape[-1]:
                h = F.interpolate(h, size=sk.shape[-2:], mode="nearest")
            h = r2(r1(torch.cat([h, sk], 1), te), te)
        return s.out(h)


# ----------------------------------------------------------------------------- diffusion
T_STEPS = 1000


def alpha_bar(t):
    """cosine schedule; t in [0, 1] tensor -> cumulative alpha."""
    return torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2 / math.cos(0.008 / 1.008 * math.pi / 2) ** 2


def q_sample(x0, t01):
    """Training (not called in nlos_search): noisy sample xt at time t01 in [0, 1] and its v-prediction target."""
    ab = alpha_bar(t01)[:, None, None, None].clamp(1e-5, 1.0)
    eps = torch.randn_like(x0)
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    v = ab.sqrt() * eps - (1 - ab).sqrt() * x0
    return xt, v


@torch.no_grad()
def ddim_sample(net, cond, n_samples=8, steps=20, clamp_obs=True, progress=None):
    """Earlier "fan" model: cond [B, COND_CH, N, N] -> x0 samples [B, n_samples, TGT_CH, N, N] in [-1, 1]."""
    B = cond.shape[0]
    c = cond.repeat_interleave(n_samples, 0)
    known = (c[:, 0:1] + c[:, 1:2]) > 0.5
    known_val = c[:, 1:2] * 2 - 1                      # observed occupied -> +1, observed free -> -1
    x = torch.randn(B * n_samples, TGT_CH, N, N, device=cond.device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=cond.device)
    for i in range(steps):
        t, tn = ts[i].expand(x.shape[0]), ts[i + 1].expand(x.shape[0])
        ab, abn = alpha_bar(t)[:, None, None, None].clamp(1e-5, 1), alpha_bar(tn)[:, None, None, None].clamp(1e-5, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            v = net(torch.cat([x, c], 1), t * T_STEPS)
        v = v.float()
        x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-1, 1)
        if clamp_obs:
            x0[:, 0:1] = torch.where(known, known_val, x0[:, 0:1])
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
        x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        if progress is not None:                      # robot: report DDIM steps to the console
            progress(i + 1, steps)
    return x0.view(B, n_samples, TGT_CH, N, N)


@torch.no_grad()
def sample_maps(net, cond, n_samples=8, steps=20, progress=None):
    """In use. Map completion model without sound (sim/model_map.py sample_maps): cond [B, 2, N, N] (observed free,
    observed occupied) -> occupancy samples [B, n_samples, N, N] in [-1, 1], observed cells equal to the observation."""
    B = cond.shape[0]
    c = cond.repeat_interleave(n_samples, 0)
    known = (c[:, 0:1] + c[:, 1:2]) > 0.5
    known_val = c[:, 1:2] * 2 - 1
    x = torch.randn(B * n_samples, 1, N, N, device=cond.device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=cond.device)
    amp = cond.device.type == "cuda"
    for i in range(steps):
        t, tn = ts[i].expand(x.shape[0]), ts[i + 1].expand(x.shape[0])
        ab, abn = alpha_bar(t)[:, None, None, None].clamp(1e-5, 1), alpha_bar(tn)[:, None, None, None].clamp(1e-5, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            v = net(torch.cat([x, c], 1), t * T_STEPS)
        v = v.float()
        x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-1, 1)
        x0 = torch.where(known, known_val, x0)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
        x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        if progress is not None:
            progress(i + 1, steps)
    return x0.view(B, n_samples, N, N)


def probs_from_samples(x0):
    """x0 [B, S, 2, N, N] -> (p_occ [B,N,N], p_src [B,N,N], occ_var [B,N,N]). Not called in nlos_search."""
    occ = (x0[:, :, 0] > 0).float()
    p_occ = occ.mean(1)
    p_src = ((x0[:, :, 1] + 1) / 2).clamp(0, 1).mean(1)
    return p_occ, p_src, occ.var(1) if x0.shape[1] > 1 else torch.zeros_like(p_occ)


# --------------------------------------------------------- data helpers (training; not called in nlos_search)
def load_split(pattern):
    """Training data: concatenate the .npz shards matching pattern into tensors."""
    files = sorted(glob.glob(pattern))
    parts = [np.load(f) for f in files]
    keys = ["obs", "fe", "ff", "gt", "robot", "src", "los", "nstops"]
    return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in keys}


_yy, _xx = None, None


def blob(pos, sigma, device):
    """pos [B, 2] (y, x) -> gaussian maps [B, N, N] with peak 1."""
    global _yy, _xx
    if _yy is None or _yy.device != device:
        _yy, _xx = torch.meshgrid(torch.arange(N, device=device).float(), torch.arange(N, device=device).float(), indexing="ij")
    d2 = (_yy[None] - pos[:, 0, None, None].float()) ** 2 + (_xx[None] - pos[:, 1, None, None].float()) ** 2
    return torch.exp(-d2 / (2 * sigma ** 2))


def make_batch(d, idx, device, audio=True, augment=False):
    """Returns cond [B,5,N,N] in [0,1], target x0 [B,2,N,N] in [-1,1], and raw tensors for metrics."""
    obs = d["obs"][idx].to(device)
    gt = d["gt"][idx].to(device).float()
    fe = d["fe"][idx].to(device).float() / 255
    ff = d["ff"][idx].to(device).float() / 255
    robot = d["robot"][idx].to(device).float()
    src = d["src"][idx].to(device).float()
    cond = torch.stack([(obs == 1).float(), (obs == 2).float(), fe, ff, blob(robot, 1.5, device)], 1)
    tgt = torch.stack([gt * 2 - 1, blob(src, SRC_SIGMA, device) * 2 - 1], 1)
    if augment:
        k = int(torch.randint(0, 4, (1,)))
        flip = bool(torch.randint(0, 2, (1,)))
        cond, tgt = torch.rot90(cond, k, (2, 3)), torch.rot90(tgt, k, (2, 3))
        if flip:
            cond, tgt = cond.flip(3), tgt.flip(3)
    if not audio:
        cond = cond.clone()
        cond[:, 2:4] = 0
    return cond, tgt


@torch.no_grad()
def sample_gs(net, cond, n_samples=8, steps=20, progress=None):
    """Method gs only. Generator conditioned on what was heard (sim/model_gs.py sample_maps): cond [B, 5, N, N]
    -> samples [B, n_samples, 2, N, N] in [-1, 1] (occupancy with the observed cells clamped, source field)."""
    B = cond.shape[0]
    c = cond.repeat_interleave(n_samples, 0)
    known = (c[:, 0:1] + c[:, 1:2]) > 0.5
    known_val = c[:, 1:2] * 2 - 1
    x = torch.randn(B * n_samples, 2, N, N, device=cond.device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=cond.device)
    amp = cond.device.type == "cuda"
    for i in range(steps):
        t, tn = ts[i].expand(x.shape[0]), ts[i + 1].expand(x.shape[0])
        ab, abn = alpha_bar(t)[:, None, None, None].clamp(1e-5, 1), alpha_bar(tn)[:, None, None, None].clamp(1e-5, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            v = net(torch.cat([x, c], 1), t * T_STEPS)
        v = v.float()
        x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-1, 1)
        x0 = torch.cat([torch.where(known, known_val, x0[:, 0:1]), x0[:, 1:2]], 1)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
        x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        if progress is not None:
            progress(i + 1, steps)
    return x0.view(B, n_samples, 2, N, N)
