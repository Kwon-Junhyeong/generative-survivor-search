"""Map completion model without sound: data helpers, sampling and metrics shared by training (train_map.py, weights
../runs/map_diff.pt), evaluation (eval_search_gs.py methods mpost and cpost) and the robot.

Input (condition) [2, N, N]: observed free, observed occupied (the SLAM map). Output [1, N, N]: full occupancy
(+1 solid, -1 free). The sound is not an input: the heard directions weight the generated maps afterwards (physics).
Generative (diff): v-prediction diffusion as model.py, observed cells clamped to the SLAM values at every step.
Deterministic control (det): one pass, logit of occupancy.
Loss and metrics count the unobserved cells (the observed ones are given): the diffusion loss keeps a weight
W_KNOWN on the observed cells so that the network still denoises them consistently.
"""
import glob

import numpy as np
import torch

from common import N
from model import T_STEPS, UNet, alpha_bar, q_sample  # noqa: F401

COND_CH, TGT_CH = 2, 1
W_KNOWN = 0.1


def make_net():
    """The U-Net of model.py with 3 input channels (noisy occupancy + condition) and 1 output channel."""
    return UNet(cin=TGT_CH + COND_CH, cout=TGT_CH)


def _pack(a):
    """bool [n, N, N] -> bits, uint8 [n, N * N / 8]."""
    return np.packbits(a.reshape(len(a), -1), axis=1)


def _unpack(p):
    """Bits uint8 [..., N * N / 8] (any device) -> float [..., N, N] in {0, 1}."""
    sh = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    return ((p.unsqueeze(-1) >> sh) & 1).flatten(-2).view(*p.shape[:-1], N, N).float()


def load_map_split(pattern):
    """../data_map shards -> dict(obs [n, 2, N * N / 8] uint8: observed free and observed occupied, mid [n] index
    into maps, maps [M, N * N / 8] uint8), kept as bits: one cell takes 2 bits instead of a byte, so the 360,000
    samples of train + trainw hold 1.5 GB of RAM instead of 5.9 GB (the server has 15 GB; make_batch unpacks the
    batch on the GPU). Several patterns can be given separated by commas."""
    obs, mid, maps, off = [], [], [], 0
    for fn in [f for p in pattern.split(",") for f in sorted(glob.glob(p))]:
        z = np.load(fn)
        o = z["obs"]
        obs.append(np.stack([_pack(o == 1), _pack(o == 2)], 1))
        mid.append(z["map_id"].astype(np.int64) + off)
        maps.append(_pack(z["maps"] > 0))
        off += len(z["maps"])
    return dict(obs=torch.from_numpy(np.concatenate(obs)), mid=torch.from_numpy(np.concatenate(mid)),
                maps=torch.from_numpy(np.concatenate(maps)))


def make_batch(d, idx, device, augment=False):
    """cond [B, 2, N, N] in {0, 1}, target x0 [B, 1, N, N] in {-1, +1}."""
    cond = _unpack(d["obs"][idx].to(device))
    tgt = (_unpack(d["maps"][d["mid"][idx]].to(device)) * 2 - 1)[:, None]
    if augment:                                    # one of the 8 symmetries of the square, per sample
        k = torch.randint(0, 8, (len(idx),), device=device)
        out_c, out_t = torch.empty_like(cond), torch.empty_like(tgt)
        for s in range(8):
            m = k == s
            if m.any():
                c, t = torch.rot90(cond[m], s % 4, (2, 3)), torch.rot90(tgt[m], s % 4, (2, 3))
                if s >= 4:
                    c, t = c.flip(3), t.flip(3)
                out_c[m], out_t[m] = c, t
        cond, tgt = out_c, out_t
    return cond, tgt


def known_mask(cond):
    """[B, 1, N, N] bool: cells observed free or observed occupied."""
    return (cond[:, 0:1] + cond[:, 1:2]) > 0.5


@torch.no_grad()
def sample_maps(net, cond, n_samples=8, steps=20, progress=None):
    """DDIM samples of the occupancy: cond [B, 2, N, N] -> x0 [B, n_samples, N, N] in [-1, 1] (observed cells equal
    to the observation)."""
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
        x0 = torch.where(known, known_val, x0)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
        x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        if progress:
            progress(i + 1, steps)
    return x0.view(B, n_samples, N, N)


@torch.no_grad()
def predict_det(net, cond):
    """Deterministic control: probability of occupancy [B, N, N] (observed cells equal to the observation)."""
    B = cond.shape[0]
    amp = cond.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logit = net(torch.cat([torch.zeros(B, TGT_CH, N, N, device=cond.device), cond], 1),
                    torch.zeros(B, device=cond.device))
    p = torch.sigmoid(logit.float())
    return torch.where(known_mask(cond), cond[:, 1:2], p)[:, 0]


def _iou_free(pred_free, gt_free, unk):
    """IoU of the free cells of prediction and truth, counted on the cells where unk is True."""
    inter = (pred_free & gt_free & unk).flatten(-2).sum(-1).float()
    union = ((pred_free | gt_free) & unk).flatten(-2).sum(-1).float()
    return inter / union.clamp_min(1)


@torch.no_grad()
def map_metrics(cond, tgt, x0=None, p_occ=None):
    """Metrics on the unobserved cells. x0 [B, S, N, N] samples (generative) or p_occ [B, N, N] (deterministic).
    iou_mean: free-space IoU of the thresholded mean prediction (comparable between the two);
    iou_sample / iou_best: mean and best free-space IoU of the single samples; brier: of the occupancy probability;
    spread: mean pairwise disagreement of the samples (0 = all samples equal)."""
    unk = ~known_mask(cond)[:, 0]
    gt_occ = tgt[:, 0] > 0
    out = {}
    if x0 is not None:
        occ = x0 > 0
        p_occ = occ.float().mean(1)
        ious = _iou_free(~occ, ~gt_occ[:, None], unk[:, None])                # B, S
        out["iou_sample"] = ious.mean().item()
        out["iou_best"] = ious.max(1).values.mean().item()
        out["spread"] = ((2 * p_occ * (1 - p_occ)) * unk).sum().item() / unk.sum().item()
    out["iou_mean"] = _iou_free(p_occ < 0.5, ~gt_occ, unk).mean().item()
    out["brier"] = (((p_occ - gt_occ.float()) ** 2) * unk).sum().item() / unk.sum().item()
    return out
