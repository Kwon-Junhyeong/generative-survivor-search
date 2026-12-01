"""Train the map completion model without sound (model_map.py): generative (diff) or deterministic control (det).
The weights used by the search evaluation are ../runs/map_diff.pt (NAME map_diff, MODE diff).

usage: python3 train_map.py NAME MODE(diff|det) ITERS [BATCH=32]
  env MAP_MODULE=model_gs trains the generator conditioned on what was heard (model_gs.py, data ../data_gs, diff only);
  data ../data_map/train_*.npz and val_*.npz (gen_data_map.py); env MAP_TRAIN_GLOB / MAP_VAL_GLOB give other
  shards (comma-separated patterns), MAP_INIT=NAME2 starts a new run from ../runs/NAME2_state.pt (fine-tuning:
  the iteration count continues, so ITERS is the total and the cosine part of the schedule covers the new data)
  -> ../runs/NAME.pt (EMA weights, every 5000 iterations), ../runs/NAME_itK.pt (every 20000),
     ../runs/NAME_state.pt (network, EMA, optimizer: the run resumes from it when started again),
     ../runs/NAME_log.json (loss and validation metrics)

Convergence is judged on the validation metrics of model_map.map_metrics (every 5000 iterations, 128 cases,
generative: 8 samples of 20 steps), not on the denoising loss alone: the loss of the runs of the first,
sound-conditioned model (12000 iterations) was still falling when their schedule ended.
AdamW 2e-4, weight decay 1e-4, gradient clipping 1.0, mixed precision. Learning rate: 1000 warm-up iterations,
constant until 80 % of ITERS, cosine to 10 %. EMA 0.9995. Augmentation: the 8 symmetries of the square.
"""
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

import importlib

M = importlib.import_module(os.environ.get("MAP_MODULE", "model_map"))   # model_gs: the generator conditioned on sound

name, mode, iters = sys.argv[1], sys.argv[2], int(sys.argv[3])
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
dev = "cuda"
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
EVAL_EVERY, KEEP_EVERY = 5000, 20000

train = M.load_map_split(os.environ.get("MAP_TRAIN_GLOB", "../data_map/train_*.npz"))
val = M.load_map_split(os.environ.get("MAP_VAL_GLOB", "../data_map/val_*.npz"))
ntr = len(train["obs"])
print(f"[{name}] mode={mode} train={ntr} samples of {len(train['maps'])} maps, val={len(val['obs'])}, "
      f"iters={iters} bs={bs}", flush=True)

net = M.make_net().to(dev).to(memory_format=torch.channels_last)
ema = copy.deepcopy(net).requires_grad_(False)
print(f"[{name}] params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)


def lr_factor(i):
    """Multiplier of the base learning rate 2e-4 at iteration i."""
    if i < 1000:
        return (i + 1) / 1000
    if i < 0.8 * iters:
        return 1.0
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - 0.8 * iters) / (0.2 * iters)))


scaler = torch.amp.GradScaler("cuda")
start, log = 0, []
state_fn = f"../runs/{name}_state.pt"
init_fn = state_fn if os.path.exists(state_fn) or "MAP_INIT" not in os.environ else     f"../runs/{os.environ['MAP_INIT']}_state.pt"
if os.path.exists(init_fn):
    st = torch.load(init_fn, map_location=dev, weights_only=False)
    net.load_state_dict(st["net"])
    ema.load_state_dict(st["ema"])
    opt.load_state_dict(st["opt"])
    start, log = st["it"], st["log"]
    print(f"[{name}] resumed at iteration {start}", flush=True)


def loss_fn(model, cond, tgt, t=None):
    """diff: weighted v-prediction MSE at times t (uniform in [0, 1] when None); det: BCE on the unobserved cells."""
    B = cond.shape[0]
    known = M.known_mask(cond)
    if mode == "diff":
        t = torch.rand(B, device=dev) if t is None else t
        xt, v = M.q_sample(tgt, t)
        pred = model(torch.cat([xt, cond], 1), t * M.T_STEPS).float()
        w = M.loss_weight(cond) if hasattr(M, "loss_weight") else torch.where(known, M.W_KNOWN, 1.0)
        return ((pred - v) ** 2 * w).sum() / w.sum()
    pred = model(torch.cat([torch.zeros_like(tgt), cond], 1), torch.zeros(B, device=dev)).float()
    unk = (~known).float()
    return (F.binary_cross_entropy_with_logits(pred, (tgt + 1) / 2, reduction="none") * unk).sum() / unk.sum()


@torch.no_grad()
def validate():
    """Validation loss and map metrics of the EMA network on 128 evenly spaced validation cases."""
    torch.manual_seed(1)
    idx = torch.arange(0, len(val["obs"]), max(1, len(val["obs"]) // 128))[:128]
    cond, tgt = M.make_batch(val, idx, dev)
    cond, tgt = cond.contiguous(memory_format=torch.channels_last), tgt.contiguous(memory_format=torch.channels_last)
    out = {}
    ch = range(0, len(idx), 32)                    # chunks: the training tensors stay on the 8 GB GPU

    def mean_loss(tv=None):
        with torch.autocast("cuda", dtype=torch.float16):
            return sum(loss_fn(ema, cond[s:s + 32], tgt[s:s + 32],
                               None if tv is None else torch.full((len(cond[s:s + 32]),), tv, device=dev)).item()
                       for s in ch) / len(ch)

    if mode == "diff":                             # denoising loss at fixed noise levels
        for tv in (0.2, 0.5, 0.8):
            out[f"val_t{tv}"] = mean_loss(tv)
        out["val"] = sum(out[f"val_t{tv}"] for tv in (0.2, 0.5, 0.8)) / 3
        x0 = torch.cat([M.sample_maps(ema, cond[s:s + 8], 8, 20) for s in range(0, len(idx), 8)])
        out.update(M.map_metrics(cond, tgt, x0=x0))
    else:
        out["val"] = mean_loss()
        out.update(M.map_metrics(cond, tgt, p_occ=torch.cat([M.predict_det(ema, cond[s:s + 32]) for s in ch])))
    return out


t0, run = time.time(), None
for it in range(start, iters):
    for g in opt.param_groups:
        g["lr"] = 2e-4 * lr_factor(it)
    idx = torch.randint(0, ntr, (bs,))
    cond, tgt = M.make_batch(train, idx, dev, augment=True)
    cond, tgt = cond.contiguous(memory_format=torch.channels_last), tgt.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = loss_fn(net, cond, tgt)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    with torch.no_grad():
        d = min(0.9995, (it + 1) / (it + 10))
        for pe, pn in zip(ema.parameters(), net.parameters()):
            pe.lerp_(pn, 1 - d)
    run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
    if (it + 1) % EVAL_EVERY == 0 or it + 1 == iters or it == start:
        vm = validate()
        torch.manual_seed(it)
        el = time.time() - t0
        print(f"[{name}] it {it + 1}/{iters} loss {run:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in vm.items())
              + f" | {el:.0f}s ({(it + 1 - start) / el:.1f} it/s) mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB",
              flush=True)
        log.append(dict(it=it + 1, loss=run, sec=el, **vm))
        if it > start:
            torch.save(dict(ema=ema.state_dict(), mode=mode, kind="map", it=it + 1), f"../runs/{name}.pt")
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), it=it + 1, log=log),
                       state_fn)
            json.dump(log, open(f"../runs/{name}_log.json", "w"))
    if (it + 1) % KEEP_EVERY == 0:
        torch.save(dict(ema=ema.state_dict(), mode=mode, kind="map", it=it + 1), f"../runs/{name}_it{it + 1}.pt")
print(f"[{name}] finished in {time.time() - t0:.0f}s", flush=True)
