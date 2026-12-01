"""Acoustic model as a network service on the GPU PC: the robot sends the last seconds of its four raw microphones and
gets back, per source slot, whether a source is active, the directions of its two tracks and a human-sound score.
The model (am_joint.Net, weights ../runs/am_<run>_best.pt) needs a CUDA build of Mamba, which the robot computer does
not have, so it runs on the GPU PC and the robot only records.

POST /infer   (any POST path) body: int16 little-endian samples, interleaved [n, 4], 16 kHz, n >= MIN_SIG (1 s); the
              last N_SIG (3.02 s) are used, or all of a shorter signal. On the test scenes the dominant direction of
              the target is within 15 deg in 0.80 of the cases with 2.0 s as with 3.02 s, 0.78 with 1.5 s, 0.74 with
              1.0 s, so the robot may stand for less than 3 s.
              Channel order: the simulation's microphones, i.e. robot (x forward, y left) rear-right, front-right,
              rear-left, front-left = device channels 2, 5, 3, 4 of the XVF3800 6-channel firmware.
              -> JSON {"slots": [{"active": share of active frames, "dom_deg", "fa_deg": directions in the robot frame
                 (0 = front, counter-clockwise), "dom_len", "fa_len": mean length of the track vectors (confidence),
                 "level_db": level of the separated signal re the mixture, "human": human-sound score of the
                 separated signal or null}], "level_db": input level re 1 LSB, "ms": processing time,
                 "seconds": length of the signal used}
GET /health   (any GET path) -> {"ok": true, "run", "step", "n_sig", "human": whether BEATs is loaded}

Human-sound score: the separated signal of every slot that is active in a tenth of the frames or more
goes, set to -20 dBFS RMS, through BEATs (iter3+ AS2M, ../beats); the score is the largest probability among
the vocal classes (VOICE). The robot takes the active slot of the highest score as the
target. Reason: on the robot a steady background sound holds one slot at full activity, so "the most active slot" is
that background and not the voice (seen in a recording on the robot).

usage: python3 am_server.py [--run s2] [--port 8765] [--beats ../beats | --beats ""]
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

import am_joint as A
import fa_ipd_proto as P

MIC = np.array([(-0.033, -0.033), (-0.033, 0.033), (0.033, -0.033), (0.033, 0.033)])   # (dy, dx) m: gen_ir_data.MICS
LOCK = threading.Lock()
MIN_SIG = 16000                                     # samples: the shortest signal the service answers to
VOICE = ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
         "Conversation", "Narration, monologue", "Babbling", "Shout", "Bellow", "Whoop", "Yell",
         "Children shouting", "Screaming", "Whispering", "Crying, sobbing", "Baby cry, infant cry", "Whimper",
         "Wail, moan", "Sigh", "Groan", "Grunt", "Gasp", "Cough", "Humming", "Singing", "Laughter"]


class Tagger:
    """BEATs as a human-sound detector on separated signals (16 kHz, 3 s)."""

    def __init__(self, path):
        sys.path.insert(0, path)
        from BEATs import BEATs, BEATsConfig
        ck = torch.load(os.path.join(path, "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"), map_location="cpu", weights_only=True)
        self.model = BEATs(BEATsConfig(ck["cfg"]))
        self.model.load_state_dict(ck["model"])
        self.model.eval().to(A.dev)
        with open(os.path.join(path, "class_labels_indices.csv"), newline="", encoding="utf-8") as f:
            names = {r["mid"]: r["display_name"] for r in csv.DictReader(f)}
        labels = [names[ck["label_dict"][i]] for i in range(len(ck["label_dict"]))]
        self.idx = [labels.index(v) for v in VOICE]

    @torch.no_grad()
    def human(self, w):
        """w [n, samples] -> largest vocal-class probability per signal, each set to -20 dBFS RMS first."""
        w = (w / (w.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12) * 10 ** (-20 / 20)).clamp(-1, 1).float()
        p, _ = self.model.extract_features(w, padding_mask=torch.zeros(w.shape, dtype=torch.bool, device=w.device))
        return p.float()[:, self.idx].max(1).values.cpu().numpy()



def wave(X):
    """Band spectra [n, 2, nf, T] -> waveforms by overlap-add (am_joint.to_wave for any number of frames)."""
    T = X.shape[-1]
    ns = (T - 1) * A.HOP + A.NFFT
    full = torch.zeros(X.shape[0], A.NFFT // 2 + 1, T, dtype=torch.complex64, device=X.device)
    full[:, A.BINS] = torch.complex(X[:, 0], X[:, 1])
    w = torch.hann_window(A.NFFT, device=X.device)
    fr = torch.fft.irfft(full, A.NFFT, dim=1) * w[None, :, None]
    y = F.fold(fr, (1, ns), (1, A.NFFT), stride=(1, A.HOP))[:, 0, 0]
    return y / F.fold((w ** 2)[None, :, None].expand(1, A.NFFT, T), (1, ns), (1, A.NFFT), stride=(1, A.HOP))[:, 0, 0].clamp(min=1e-3)


def infer(net, x, tagger=None):
    """x [n, 4] float (LSB units) -> result dict of POST /infer. The mean of each channel is removed, then the input
    is normalized as in am_joint.Scenes.make."""
    t0 = time.time()
    y = torch.from_numpy(x[-A.N_SIG:].T.astype(np.float32).copy()).to(A.dev)[None]          # [1, 4, N_SIG]
    y = y - y.mean(-1, keepdim=True)
    Y = P.stft(y)
    mag = Y.abs().mean()
    inp = torch.cat([Y.real, Y.imag], 1) / (mag + 1e-12)
    with torch.no_grad():
        sep, ipd, act = net(inp)
        d, vl = A.decode(ipd, MIC)
    slots = []
    for s in range(A.S_MAX):
        slots.append(dict(active=float((act[0, s] > 0).float().mean()),
                          dom_deg=math.degrees(float(d[0, s, 1])) % 360, fa_deg=math.degrees(float(d[0, s, 0])) % 360,
                          dom_len=float(vl[0, s, 1]), fa_len=float(vl[0, s, 0]),
                          level_db=float(10 * torch.log10(sep[0, s].pow(2).mean() / inp[0, [0, 4]].pow(2).mean() + 1e-12))))
    for q in slots:
        q["human"] = None
    on = [s for s in range(A.S_MAX) if slots[s]["active"] >= 0.1]
    if tagger is not None and on:
        for s, v in zip(on, tagger.human(wave(sep[0, on]))):
            slots[s]["human"] = float(v)
    return dict(slots=slots, level_db=float(20 * torch.log10(y.pow(2).mean().sqrt() + 1e-9)), ms=int(1000 * (time.time() - t0)),
                seconds=round(y.shape[-1] / A.FS, 2))


def main():
    """Load the model (and BEATs unless --beats ""), then serve on 0.0.0.0:--port, one inference at a time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="s2")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--beats", default="../beats")
    a = ap.parse_args()
    net = A.Net().to(A.dev)
    ck = torch.load(f"../runs/am_{a.run}_best.pt", map_location=A.dev)
    net.load_state_dict(ck["state"])
    net.eval()
    tagger = Tagger(a.beats) if a.beats else None
    infer(net, np.random.randn(A.N_SIG, 4), tagger)                                        # warm-up (kernel compilation)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.reply(200, dict(ok=True, run=a.run, step=int(ck["step"]), n_sig=A.N_SIG, human=tagger is not None))

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            x = np.frombuffer(self.rfile.read(n), "<i2").astype(np.float32)
            if len(x) % 4 or len(x) // 4 < MIN_SIG:
                return self.reply(400, dict(error=f"need at least {MIN_SIG} samples of 4 channels, got {len(x) // 4}"))
            with LOCK:
                r = infer(net, x.reshape(-1, 4), tagger)
            self.reply(200, r)

    print(f"acoustic model am_{a.run} (step {ck['step']}) on port {a.port}, human-sound score {'on' if tagger else 'off'}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
