"""Map and source generator conditioned on what the robot heard: data helpers, sampling and metrics with the
interface of model_map.py, so train_map.py trains it (MAP_MODULE=model_gs, data of gen_data_gs.py).
eval_search_gs.py imports it for the methods gs, gsmap and gpost; the proposed method cpost does not use it.

Condition [5, N, N]: observed free, observed occupied (the lidar map); evidence of the target sound and of another
sound (gen_data_gs.py: likelihood of each known free cell under the heard directions, 0..1); listening points
(+1 where the target was heard, -1 where the robot listened and did not hear it, 3 x 3 cells each).
Output [2, N, N]: full occupancy (+1 solid, -1 free) and the target source as a field that falls off with the distance
from the source, 2 exp(-r / LAMBDA) - 1 (+1 at the source). Why not a blob of 2.5 cells (as model.py): it covers 0.25 %
of the image, the denoiser learned to answer -1 everywhere and the generated source stayed at chance for 10,000
iterations (3 m hit 6-7 %), while the occupancy learned normally. A field that is non-trivial in every cell carries the
source position through all noise levels. LAMBDA = 20 cells (4 m) [DESIGN].
v-prediction diffusion as model_map.py; the observed cells of the occupancy are clamped at every step, the source
channel is free everywhere (a source may stand in observed space).
"""
import glob

import numpy as np
import torch
import torch.nn.functional as F

from common import CELL, N
from model import T_STEPS, UNet, alpha_bar, q_sample  # noqa: F401
from model_map import _iou_free, _pack, _unpack

COND_CH, TGT_CH = 5, 2
W_KNOWN, LAMBDA = 0.1, 20.0


def make_net():
    """The U-Net of model.py with 7 input channels (2 noisy targets + 5 condition) and 2 output channels."""
    return UNet(cin=TGT_CH + COND_CH, cout=TGT_CH)


def load_map_split(pattern):
    """../data_gs shards -> tensors on the CPU: the lidar map and the true maps as bits, the evidence as uint8."""
    k = {x: [] for x in ("obs", "ev", "stops", "heard", "src", "mid", "maps")}
    off = 0
    for fn in [f for p in pattern.split(",") for f in sorted(glob.glob(p))]:
        z = np.load(fn)
        o = z["obs"]
        k["obs"].append(np.stack([_pack(o == 1), _pack(o == 2)], 1))
        k["ev"].append(z["ev"])
        k["stops"].append(z["stops"].astype(np.int64))
        k["heard"].append(z["heard"].astype(np.float32))
        k["src"].append(z["src"].astype(np.int64))
        k["mid"].append(z["map_id"].astype(np.int64) + off)
        k["maps"].append(_pack(z["maps"] > 0))
        off += len(z["maps"])
    return {x: torch.from_numpy(np.concatenate(v)) for x, v in k.items()}


def make_batch(d, idx, device, augment=False):
    """cond [B, 5, N, N], target x0 [B, 2, N, N] in [-1, 1]."""
    B = len(idx)
    obs = _unpack(d["obs"][idx].to(device))
    ev = d["ev"][idx].to(device).float() / 255
    st, hd = d["stops"][idx].to(device), d["heard"][idx].to(device)
    ok = (st[..., 0] >= 0).float()
    flat = st[..., 0].clamp(min=0) * N + st[..., 1].clamp(min=0)
    pos = torch.zeros(B, N * N, device=device).scatter_reduce(1, flat, (hd * ok).clamp(min=0), "amax")
    neg = torch.zeros(B, N * N, device=device).scatter_reduce(1, flat, (-hd * ok).clamp(min=0), "amax")
    pos = F.max_pool2d(pos.view(B, 1, N, N), 3, 1, 1)
    neg = F.max_pool2d(neg.view(B, 1, N, N), 3, 1, 1)
    pts = pos - neg * (pos == 0)                    # a heard point wins where the two overlap
    cond = torch.cat([obs, ev, pts], 1)
    occ = (_unpack(d["maps"][d["mid"][idx]].to(device)) * 2 - 1)[:, None]
    s = d["src"][idx].to(device)
    yy, xx = torch.meshgrid(torch.arange(N, device=device), torch.arange(N, device=device), indexing="ij")
    d2 = (yy[None] - s[:, 0, None, None]) ** 2 + (xx[None] - s[:, 1, None, None]) ** 2
    blob = torch.exp(-d2.float().sqrt() / LAMBDA) * 2 - 1
    tgt = torch.cat([occ, blob[:, None]], 1)
    if augment:                                    # one of the 8 symmetries of the square, per sample
        k = torch.randint(0, 8, (B,), device=device)
        both = torch.cat([cond, tgt], 1)
        out = torch.empty_like(both)
        for q in range(8):
            m = k == q
            if m.any():
                r = torch.rot90(both[m], q % 4, (2, 3))
                out[m] = r.flip(3) if q >= 4 else r
        cond, tgt = out[:, :COND_CH], out[:, COND_CH:]
    return cond, tgt


def known_mask(cond):
    """[B, 1, N, N] bool: cells observed free or observed occupied."""
    return (cond[:, 0:1] + cond[:, 1:2]) > 0.5


def loss_weight(cond):
    """Weights of the denoising loss [B, 2, N, N]: W_KNOWN on the observed cells of the occupancy, 1 elsewhere."""
    return torch.cat([torch.where(known_mask(cond), W_KNOWN, 1.0), torch.ones_like(cond[:, 0:1])], 1)


@torch.no_grad()
def sample_maps(net, cond, n_samples=8, steps=20, progress=None):
    """DDIM samples: cond [B, 5, N, N] -> x0 [B, n_samples, 2, N, N] in [-1, 1] (occupancy, source)."""
    B = cond.shape[0]
    c = cond.repeat_interleave(n_samples, 0)
    known = known_mask(c)
    known_val = c[:, 1:2] * 2 - 1
    x = torch.randn(B * n_samples, TGT_CH, N, N, device=cond.device)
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
        if progress:
            progress(i + 1, steps)
    return x0.view(B, n_samples, TGT_CH, N, N)


@torch.no_grad()
def map_metrics(cond, tgt, x0=None, p_occ=None):
    """Occupancy metrics of model_map.map_metrics on the unobserved cells, and for the source: src_hit3m = share of
    the cases in which the peak of the mean source field of the samples lies within 3 m of the true source, src_err_m =
    median distance of that peak; both also for the cases where the target was heard at some point (_heard) and where it
    was not (_silent). ev_hit3m / ev_err_m: the same for the peak of the target evidence channel alone (no
    generation), on the heard cases only, the reference that the generator has to beat. p_occ is not used (interface
    of model_map.map_metrics); x0 is required."""
    unk = ~known_mask(cond)[:, 0]
    gt_occ = tgt[:, 0] > 0
    occ = x0[:, :, 0] > 0
    p_occ = occ.float().mean(1)
    ious = _iou_free(~occ, ~gt_occ[:, None], unk[:, None])
    out = dict(iou_sample=ious.mean().item(), iou_best=ious.max(1).values.mean().item(),
               spread=((2 * p_occ * (1 - p_occ)) * unk).sum().item() / unk.sum().item(),
               iou_mean=_iou_free(p_occ < 0.5, ~gt_occ, unk).mean().item(),
               brier=(((p_occ - gt_occ.float()) ** 2) * unk).sum().item() / unk.sum().item())
    p = x0[:, :, 1].mean(1)                                                            # [B, N, N]
    src = tgt[:, 1].flatten(1).argmax(1)
    sy, sx = src // N, src % N
    yy, xx = torch.meshgrid(torch.arange(N, device=cond.device), torch.arange(N, device=cond.device), indexing="ij")
    dist = torch.sqrt((yy[None] - sy[:, None, None]).float() ** 2 + (xx[None] - sx[:, None, None]).float() ** 2) * CELL
    def peak_err(field):
        pk = field.flatten(1).argmax(1)
        return torch.sqrt((pk // N - sy).float() ** 2 + (pk % N - sx).float() ** 2) * CELL

    err, ev = peak_err(p), peak_err(cond[:, 2])
    heard = (cond[:, 4] > 0).flatten(1).any(1)
    out.update(src_hit3m=(err <= 3.0).float().mean().item(), src_err_m=err.median().item())
    for name, m in (("heard", heard), ("silent", ~heard)):
        if m.any():
            out[f"src_hit3m_{name}"] = (err[m] <= 3.0).float().mean().item()
            out[f"src_err_m_{name}"] = err[m].median().item()
    if heard.any():
        out.update(ev_hit3m=(ev[heard] <= 3.0).float().mean().item(), ev_err_m=ev[heard].median().item())
    return out
