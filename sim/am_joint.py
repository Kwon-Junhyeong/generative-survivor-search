"""Joint acoustic model of the robot: training, evaluation and export of the network that turns the 4-microphone
signal into, per sound source (slot): the separated signal, the inter-channel phase difference (IPD) of its first
arrival and of its dominant arrival, and its activity.
Pipeline: gen_ir_data.py (impulse responses) and sound_sources.py (recordings) -> this file (scenes, training) ->
am_server.py (the service the robot calls). Network: 4-channel STFT -> backbone (net_v3.SharedTrunkV3 of the
live-caption device, loaded from V3_DIR: SpatialNet layout with cross-band blocks and two Mamba layers along time per
frequency bin, causal) -> separation head, IPD head with two path tracks, activity head; three slots, one source per
slot. The separated signal goes to BEATs (human sound or not, am_server.py); the IPD tracks go with the array geometry
and the lidar map to the opening the sound came through (computed, not learned; score_openings.py).

usage: python3 am_joint.py MODE [options]       (run from sim; data in ../data_ir, models and results in ../runs)
  prep                      caches per map: ../data_ir/ir16_<id>.npy (16 kHz responses) and lab_<id>.npz (labels)
  train --run R --nsrc K [--init R0] [--steps S] [--batch B] [--lr L] [--every N] [--accum A] [--amp 1] [--ckpt 1]
        [--fresh] [--fix N] [--max_maps M]
                            -> ../runs/am_<R>.pt (latest, resumed unless --fresh) and am_<R>_best.pt (best sum of the
                            shares within 15 deg of the two tracks); every N steps the fixed validation scenes are
                            scored (monitor()); --init starts from am_<R0>_best.pt; --fix N fits N training scenes only
  ref                       prints references without learning (steered power of the mixture) on the single-source
                            validation scenes
  eval --run R [--split test] [--nsrc K] [--n N]     -> ../runs/am_<R>_eval_<split>.json and a printed summary
  export --run R [--split test] [--nsrc K] [--n N]   -> ../runs/am_<R>_wav_<K>.npz (waveforms for BEATs)
  errmodel --run R [--nsrc K] [--n N]                -> ../runs/am_<R>_errmodel.npz (what the search receives)
  (--n: scenes per path class, default 400; eval, export and errmodel read ../runs/am_<R>_best.pt)
Environment: V3_DIR (net_v3 code), QREF and AMBUP (converter quantization and raised ambient noise of the scenes, see
Scenes), QVAL (training only: validation scored also under the robot's condition, see run_train).

Every data value below has its basis next to it. Tags: [HW] the robot's hardware, [SIM] a limit or a measured property
of the simulation, [EXP] a result of this project's experiments, [LIT] literature (the LEVELS block below), [DESIGN] a
design choice of this project without an outside basis.

Responses (gen_ir_data.py, ../data_ir): 2D wave simulation on a 1.1 cm grid, valid to 2.8 kHz [SIM: 11 points per
wavelength, phase speed within 1 %]; the XVF3800 square of 66 mm [HW]; 4 sources per map recorded at
the same 200 receivers, so that sources can be mixed at one position [DESIGN]; 0.4 s [DESIGN]; uniform decay
T60 0.4-1.2 s per map, corridors 1.6-2.4 m and, from map 15, 1.6-4.0 m on odd ids (basis in gen_ir_data.py).
Known gaps of the simulation [SIM]: 2D (first-arrival directions agree with 3D, median
14.5 deg both; levels fall by 9.5 dB per decade of path length instead of 13.8 to 16.0 in 3D), rigid walls without
transmission, omnidirectional microphones without the board and the body of the robot, no moving source.
Split by map id (id mod 20): 8 and 17 validation, 9 and 16 test, the rest training; both corridor rules are in every
split once ids go past 20.

Scene (one clip, N_SIG = 48384 samples = 3.02 s = NT = 188 frames of 32 ms / hop 16 ms at 16 kHz, bins 156-2781 Hz
[EXP: the wide band halves the line-of-sight error; SIM limit 2.8 kHz]; 3 s holds the 0.4 s response,
onsets and offsets and partial overlaps of events of 0.8-3 s [DESIGN]):
  receiver  one of the 200 shared receivers of a map; the first source is drawn by path class with the shares
            MIX = line of sight 0.2 / one bend 0.3 / two or more 0.5 [EXP: against the natural 0.18 / 0.11 / 0.71
            this lowered the one-bend error 20.9 -> 15.9 deg at equal training]
  sources   1 to --nsrc of the map's 4 positions. The first is a target sound: speech or a disaster sound (ESC-50
            knocking, crying baby, coughing, clapping), half each [DESIGN]. Each further one is an interferer: of
            another kind (ESC-50 machines, vehicles, water, fire, ... and Noise92) with probability 3/4, of the same
            kind (another talker, babble) with 1/4 [DESIGN]. sound_sources.py lists the recordings and the splits.
  timing    with probability P_FULL = 0.3 a source sounds through the whole clip (it started before); otherwise it
            starts at a uniform time and lasts 0.8 s to the end of the clip (an event recording shorter than its
            stretch is repeated with gaps of 0.2-1.0 s [DESIGN]), so that the number of active sources
            changes inside the clip and onsets and offsets with their reverberant build-up and decay are in the data
            (random start and length as in IPDnet) [DESIGN: the shares]. Cut points of running sounds are faded over
            20 ms so that no click stands in for an onset that the recording does not have; event recordings keep
            their own attacks.
  levels    acoustic_levels: the level of each source at 1 m [LIT] sets its gain, measured on the simulated 1 m ring of
            that source (the power of the sound through a ring response, over its active frames). The simulation then
            gives the loss on the way to the receiver. The 2D loss is corrected to 3D by -KAPPA dB per decade of path
            length, KAPPA uniform 4.3-6.5 [SIM: 13.8 and 16.0 against 9.5 dB per decade]; one factor per source, so the
            ratios between its paths stay those of the 2D simulation.
  noise     (a) ambient noise as a 2D diffuse field: N_DIFF plane waves from all directions with independent signals
            (inter-microphone coherence J0(kd): at 500 Hz and 66 mm 0.91, so independent noise per microphone would be
            wrong at these frequencies), level and spectral slope from acoustic_levels [LIT]; (b) microphone self-noise,
            white and independent, level from the microphone data [LIT/HW].
Labels per source, from the clean simulation:
  first arrival (track 0)  direction of the first segment of the shortest free path [EXP: the first
            4 ms of the response give this direction within 1.5-2.5 deg median, 83-95 % within 15 deg]. Target vector
            per time-frequency bin and microphone pair = m0 * exp(j IPD), m0 = share of the bin's energy that the first
            wavefront of this source carries (0..1). [EXP: choosing the bins where the first wavefront
            dominates gives 95 / 87 / 45-51 % within 15 deg (line of sight / one bend / two or more) at this very
            frame length, against 81 / 44 / 32 % for all bins; the prototype fa_ipd_proto.py asked for the label in
            every bin of an active frame and returned averages where it cannot be read. m0 makes the length of the
            output vector the confidence, and the target is 0 where the first arrival cannot be observed (two or more
            bends, speech).]
  dominant arrival (track 1)  direction of the largest steered power of the source's own clean response; target vector
            m1 * exp(j IPD), m1 = share of the bin's energy that this source carries. [EXP score_openings.py: the
            dominant direction leads to the opening with a mean detour of 1.1-1.4 m against 3.2-3.8 m for a random
            opening and 0.25-0.8 m for the first-arrival label; it is what remains readable at two or more bends.]
  activity  frame is active when the source's image is at most 10 dB below the noise in the band (ACT_DB = -10)
            [DESIGN]
  separation  the source's reverberant image at microphone 0 [EXP diffraction test of BEATs: on reverberant
            responses the human-sound AUC stays 0.94-0.95 (x5), so the classifier does not need a dereverberated input]
Loss: slot permutation of lowest total; IPD = squared error over the squared target (1 for an output of 0), activity =
cross-entropy, separation = -SI-SDR / 10 on the band spectra of the present sources plus the output power of empty
slots over the mixture power; the four terms have weight 1 [DESIGN: no tuning; each is of order 1].
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
from scipy.signal import resample, resample_poly

import fa_ipd_proto as P
from common import geodesic, C_SOUND
from surrogate import path_geometry

dev = P.dev
DIR = "../data_ir"
V3_DIR = os.environ.get("V3_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "net"))
FS, NFFT, HOP, BINS, FREQ = P.FS, P.NFFT, P.HOP, P.BINS, P.FREQ
NT = 188
N_SIG = NFFT + (NT - 1) * HOP                       # 48384 samples = 3.02 s
# Scene constants (basis in the header): slots and IPD tracks; path-class shares of the first source; share of sources
# that sound through the whole clip, shortest stretch (s), fade at cut points (s); probability that the target is
# speech and that an interferer is of another kind; 2D-to-3D level correction (dB per decade of path length); plane
# waves of the diffuse noise; activity threshold (dB re the noise).
S_MAX, N_TRK = 3, 2
MIX = (0.2, 0.3, 0.5)
P_FULL, DUR_MIN, FADE = 0.3, 0.8, 0.02
P_TARGET_SPEECH, P_OTHER = 0.5, 0.75
KAPPA = (4.3, 6.5)
N_DIFF, ACT_DB = 48, -10.0
GATE = (16, 48)                                     # first wavefront: 1 ms before to 3 ms after the onset
EVENT_GAP = (0.2, 1.0)                              # s between repeats of a short event (knocks, claps, coughs) [DESIGN]
# LEVELS (acoustic_levels): dB at 1 m (sources) and at the microphone (noise), from a literature survey.
#   speech      Pearsons, Bennett, Fidell 1977 (EPA-600/1-77-025, Table I, A-weighted, 1 m, anechoic): normal 55-58,
#               raised 63-65, loud 71-76, shout 82-89 dB; a trapped person may speak or shout: 55-89.
#   same        another talker or babble nearby: normal to loud voice of the same table, 55-76.
#   crying_baby Vinyals Rodriguez et al. 2022 (IJERPH): median of the mean level at 1 m 89 dB, quartiles 81-96.
#   clapping    Papadakis and Stavroulakis 2020 (Acoustics 2:224): 85 dB for the loudest hand shape (distance not
#               stated, read from a secondary report): 79-91 taken as 85 +- 6.
#   coughing, door_wood_knock   no published level at a stated distance was found [DESIGN]: raised voice to shout, 64-89.
#   other       machines, vehicles, water, fire: no single basis [DESIGN]: 55-85.
#   ambient     unoccupied offices 35.6-51.0 dBA (Yadav et al. 2025), classrooms with ventilation 40-47 dBA (Choi et al.
#               2025), occupied offices 48-58, hospital corridor by day 55-56 dBA (Negreira et al. 2023): 35-58. No level
#               for a disaster site was found (Gabrielson et al. 2003 describe voids in rubble as quiet, no number).
#   slope       ventilation noise about -5 dB per octave (Broner, ASHRAE RP-714), hospital noise flat from 63 Hz to 2 kHz
#               (Busch-Vishniac et al. 2005): -5 to 0.
#   self_noise  XVF3800 microphones: signal-to-noise ratio 64 dBA (board maker) or 69 dBA (chip maker) re 94 dB:
#               equivalent input noise 25-30 dBA. Their match is not specified; no gain mismatch is simulated yet.
# Reverberation of the responses (0.4-1.2 s) against measurements: offices 0.3-1.2 s (Yadav 2025), classrooms 0.58-1.07
# (Choi 2025), hospital corridor 0.66 (Negreira 2023), 271 everyday spaces quartiles 0.2 / 0.35 / 0.5 / 0.9 s (Traer
# and McDermott 2016), limits for stairwells and corridors 1.0-1.3 s (Nordic building codes).
# Cross-check with the simulated sets of IPDnet (SNR -5..15 dB, RT60 0.2-1.3 s, 2 sources, 4.5 s clips, 300,000 clips)
# and online SpatialNet (SNR -5..10 dB, RT60 0.1-1.0 s, 4 s clips).
LEVELS = dict(speech=(55.0, 89.0), same=(55.0, 76.0), crying_baby=(81.0, 96.0), clapping=(79.0, 91.0),
              coughing=(64.0, 89.0), door_wood_knock=(64.0, 89.0), other=(55.0, 85.0), ambient=(35.0, 58.0),
              self_noise=(25.0, 30.0), slope=(-5.0, 0.0))    # slope: dB per octave of the ambient noise spectrum
LEVEL_NOTE = "survey 2026-11-25"


def level_of(role, kind, u):
    """Level (dB, LEVELS scale) at quantile u in [0, 1]: the kind's own range if LEVELS has one, else by role."""
    lo, hi = LEVELS[kind] if kind in LEVELS else LEVELS["same" if role == "same" else "speech" if role == "speech" else "other"]
    return lo + u * (hi - lo)


def split_of(mid):
    """Split of map id mid: 8, 17 (mod 20) validation, 9, 16 test, the rest training."""
    r = mid % 20
    return "val" if r in (8, 17) else "test" if r in (9, 16) else "train"


# ----------------------------------------------------------------------------- responses and labels
def steer_full(mic, freqs, pairs):
    """Steering vectors [360, F, pairs] of the GRID360 directions (rad, atan2(dy, dx) in the map frame) for SRP-PHAT."""
    g = P.GRID360
    u = torch.stack([torch.sin(g), torch.cos(g)], -1)
    d = torch.tensor(np.array([mic[i] - mic[j] for i, j in pairs]), dtype=torch.float32)
    tau = (u @ d.T) / C_SOUND
    return torch.exp(-2j * math.pi * torch.tensor(freqs, dtype=torch.float32)[None, :, None] * tau[:, None, :])


def srp_dir(h, st, sel):
    """h [n, 4, L] -> direction of the largest PHAT steered power of each response in the band [n] (rad)."""
    H = torch.fft.rfft(h, 8192)[..., sel]
    C = torch.stack([H[:, i] * H[:, j].conj() for i, j in P.PAIRS], 1)
    C = C / (C.abs() + 1e-12)
    return P.GRID360[torch.einsum("npf,afp->na", C, st).real.argmax(1)]


def prepare(mid):
    """16 kHz responses and labels of one map -> ir16_<id>.npy (float16 [4 sources, R, 4, L]) and lab_<id>.npz.
    Labels per (source, receiver), shared receivers only: ok, th (first-segment direction, rad), dom (direction of the
    largest steered power of the clean response, rad), efw (error of the steered power of the gated first wavefront
    against th, deg), length (m), los, bends, on (onset sample at 16 kHz: first sample above -60 dB of the median ring
    peak), e (energy), fw_db (first-wavefront share of the first 15 ms, dB); e1 = median ring energy per source."""
    out_ir, out_lab = f"{DIR}/ir16_{mid:05d}.npy", f"{DIR}/lab_{mid:05d}.npz"
    if os.path.exists(out_ir) and os.path.exists(out_lab):
        return
    m = np.load(f"{DIR}/meta_{mid:05d}.npz")
    ts = np.load(f"{DIR}/ir_{mid:05d}.npy").astype(np.float32)                 # [4, R, 4, T]
    fs_in = 1.0 / float(m["dt"])
    k = int(0.02 * fs_in)
    ts[..., -k:] *= np.hanning(2 * k)[k:].astype(np.float32)
    ts = np.concatenate([ts, np.zeros(ts.shape[:3] + (int(0.05 * fs_in),), np.float32)], -1)
    L = int(round(ts.shape[-1] * FS / fs_in))
    ir = resample(ts, L, axis=-1).astype(np.float32)
    del ts
    nS, R = ir.shape[:2]
    free = m["occ"] == 0
    mic = np.asarray(m["mic_off"], float)
    shared = m["valid"] & (m["ring_of"] < 0)
    freqs = np.fft.rfftfreq(8192, 1 / FS)
    sel = np.nonzero((freqs >= FREQ[0]) & (freqs <= FREQ[-1]))[0]
    st = steer_full(mic, freqs[sel], P.PAIRS)
    lab = {k: np.zeros((nS, R), t) for k, t in (("th", np.float32), ("dom", np.float32), ("efw", np.float32),
                                                 ("length", np.float32), ("e", np.float64), ("fw_db", np.float32))}
    lab.update(los=np.zeros((nS, R), bool), bends=np.zeros((nS, R), np.int16), on=np.zeros((nS, R), np.int32),
               ok=np.zeros((nS, R), bool))
    e1 = np.zeros(nS)
    for b in range(nS):
        src = (int(m["srcs"][b][0]), int(m["srcs"][b][1]))
        dist = geodesic(free, [src])
        rk = np.nonzero((m["ring_of"] == b) & m["valid"])[0]
        e1[b] = float(np.median((ir[b, rk] ** 2).sum((1, 2)) / 4))
        peak = float(np.median(np.abs(ir[b, rk]).max((1, 2))))
        for r in np.nonzero(shared)[0]:
            g = path_geometry(free, dist, int(m["rec"][r][0]), int(m["rec"][r][1]), src)
            above = np.nonzero((np.abs(ir[b, r]) > 1e-3 * peak).any(0))[0]
            if g is None or len(above) == 0 or above[0] + GATE[1] >= L:
                continue
            lab["ok"][b, r], lab["th"][b, r], lab["los"][b, r] = True, g["ref_dir"], g["los"]
            lab["bends"][b, r], lab["length"][b, r], lab["on"][b, r] = g["bends"], g["length_m"], above[0]
            lab["e"][b, r] = float((ir[b, r] ** 2).sum() / 4)
        ok = np.nonzero(lab["ok"][b])[0]
        h = torch.from_numpy(ir[b, ok])
        lab["dom"][b, ok] = srp_dir(h, st, sel).numpy()
        hg = torch.zeros_like(h)
        for n, r in enumerate(ok):
            a = max(0, lab["on"][b, r] - GATE[0])
            hg[n, :, a:lab["on"][b, r] + GATE[1]] = h[n, :, a:lab["on"][b, r] + GATE[1]]
            e15 = float((h[n, :, a:lab["on"][b, r] + 240] ** 2).sum())
            lab["fw_db"][b, r] = 10 * math.log10(float((hg[n] ** 2).sum()) / (e15 + 1e-30) + 1e-30)
        lab["efw"][b, ok] = P.angdiff(srp_dir(hg, st, sel), torch.from_numpy(lab["th"][b, ok])).numpy()
    np.save(out_ir, ir.astype(np.float16))
    np.savez(out_lab, e1=e1, mic=mic, t60=float(m["t60"]), occ=m["occ"], srcs=m["srcs"], rec=m["rec"],
             ring_of=m["ring_of"], valid=m["valid"], **lab)


class Rooms:
    """The prepared maps of a split: responses (memory-mapped) and labels."""

    def __init__(s, split, max_maps=0):
        ids = sorted(int(f[4:9]) for f in os.listdir(DIR) if f.startswith("lab_") and split_of(int(f[4:9])) == split)
        s.ids = ids[:max_maps] if max_maps else ids
        assert s.ids, f"no prepared maps for {split}"
        s.ir = {i: np.load(f"{DIR}/ir16_{i:05d}.npy", mmap_mode="r") for i in s.ids}
        s.lab = {i: dict(np.load(f"{DIR}/lab_{i:05d}.npz")) for i in s.ids}
        s.L = next(iter(s.ir.values())).shape[-1]
        s.mic = s.lab[s.ids[0]]["mic"]
        s.by_cls = [[], [], []]
        for i in s.ids:
            lb = s.lab[i]
            for b, r in zip(*np.nonzero(lb["ok"])):
                s.by_cls[0 if lb["los"][b, r] else 1 if lb["bends"][b, r] == 1 else 2].append((i, int(b), int(r)))

    def ring(s, mid, b, rng):
        """A random valid 1 m ring receiver of source b (its response sets the level at 1 m)."""
        rk = np.nonzero((s.lab[mid]["ring_of"] == b) & s.lab[mid]["valid"])[0]
        return int(rk[int(rng.integers(len(rk)))])


# ----------------------------------------------------------------------------- source signals
def active_power(x):
    """Mean power of the 20 ms frames within 30 dB of the loudest (the level of a sound while it sounds)."""
    n = len(x) // 320
    if n < 1:
        return float((x ** 2).mean() + 1e-12)
    p = (x[:n * 320].reshape(n, 320) ** 2).mean(1)
    return float(p[p >= p.max() * 1e-3].mean() + 1e-12)


class Sounds:
    """Recordings of a split by role (sound_sources.py): speech pool of fa_ipd_proto, ESC-50 and Noise92 in memory."""

    def __init__(s, split):
        man = json.load(open("../data_ts/sound_manifest.json"))
        s.speech = P.pool(split)
        s.clips = {"event": [], "other": [], "same": []}
        t0 = time.time()
        for e in man["entries"]:
            if e["split"] != split or e["kind"] == "speech":
                continue
            role = {"target": "event", "interferer_other": "other", "interferer_same": "same"}[e["role"]]
            if e["kind"].startswith("noise92_"):
                info = sf.info(e["path"])
                x, fs = sf.read(e["path"], dtype="float32", start=int(e["start"] * info.samplerate),
                                stop=int(e["end"] * info.samplerate))
            else:
                x, fs = sf.read(e["path"], dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            if fs != FS:
                g = math.gcd(FS, fs)
                x = resample_poly(x, FS // g, fs // g).astype(np.float32)
            if not e["kind"].startswith("noise92_"):             # ESC-50: the stretch that holds the sound (-40 dB)
                a = np.nonzero(np.abs(x) > 1e-2 * np.abs(x).max())[0]
                if len(a) < 800:
                    continue
                x = x[max(0, a[0] - 160):a[-1] + 160]
            s.clips[role].append((e["kind"], x.astype(np.float16), e["kind"].startswith("noise92_")))
        print(f"sounds {split}: speech {len(s.speech)} utterances, " + ", ".join(f"{k} {len(v)}" for k, v in s.clips.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)

    def draw(s, role, n, rng):
        """-> (signal of n samples at unit active power, kind). Speech and recordings at least n long are cut and
        faded over FADE; a shorter event keeps its attacks and is repeated with gaps of EVENT_GAP s. Role "same" is
        speech half of the time, else a recording of that role (babble)."""
        if role == "speech" or (role == "same" and rng.random() < 0.5):
            x, kind, running = P.speech(s.speech, rng, n), "speech", True
        else:
            kind, c, running = s.clips[role][int(rng.integers(len(s.clips[role])))]
            c = c.astype(np.float32)
            if len(c) >= n:
                a = int(rng.integers(0, len(c) - n + 1))
                x, running = c[a:a + n].copy(), True
            else:                                               # an event shorter than the stretch is repeated
                x, a = np.zeros(n, np.float32), 0
                while a < n:
                    x[a:a + len(c)] = c[:n - a]
                    a += len(c) + int(rng.uniform(*EVENT_GAP) * FS)
        if running:
            k = int(FADE * FS)
            w = np.hanning(2 * k).astype(np.float32)
            x[:k] *= w[:k]
            x[-k:] *= w[k:]
        pw = active_power(x)
        if pw < 1e-9:                                           # a silent stretch: draw again
            return s.draw(role, n, rng)
        return x / math.sqrt(pw), kind


# ----------------------------------------------------------------------------- scene
def diffuse(B, n, mic, slope, gen):
    """2D diffuse noise [B, 4, n] of unit power in the band of the model: N_DIFF plane waves with independent signals,
    spectrum falling by slope [B] dB per octave."""
    f = torch.fft.rfftfreq(n, 1 / FS).to(dev)
    band = ((f >= 100) & (f <= 2800)).float()
    shape = band[None] * (f.clamp(min=100)[None] / 1000) ** (slope[:, None] / 6.02)          # amplitude: half the dB
    ang = (torch.arange(N_DIFF, device=dev) + torch.rand(B, 1, device=dev, generator=gen)) * 2 * math.pi / N_DIFF
    u = torch.stack([torch.sin(ang), torch.cos(ang)], -1)                                  # [B, D, 2]
    tau = (u @ torch.tensor(mic, dtype=torch.float32, device=dev).T) / C_SOUND             # [B, D, 4]
    W = torch.randn(B, N_DIFF, len(f), 2, device=dev, generator=gen)
    W = torch.complex(W[..., 0], W[..., 1]) * shape[:, None]
    Y = torch.einsum("bdf,bdmf->bmf", W, torch.exp(-2j * math.pi * f[None, None, None] * tau[..., None]))
    y = torch.fft.irfft(Y, n)
    return y / y.pow(2).mean((1, 2), keepdim=True).sqrt()


def conv(sp, h, n_out):
    """sp [M, n], h [M, 4, L] -> [M, 4, n_out]: the response to sp from its first sample."""
    n = sp.shape[-1] + h.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(sp, n)[:, None] * torch.fft.rfft(h, n), n)[..., :n_out]


def band_power(x):
    """[M, 4, n] -> mean power of the 20 ms frames within 30 dB of the loudest [M]."""
    p = x[..., :x.shape[-1] // 320 * 320].reshape(x.shape[0], 4, -1, 320).pow(2).mean((1, 3))
    keep = p >= p.max(1, keepdim=True).values * 1e-3
    return (p * keep).sum(1) / keep.sum(1).clamp(min=1)


class Scenes:
    """Scenes of a split, made on the GPU: mixture, and per source its image, its first-wavefront part and labels."""

    def __init__(s, split, seed, nsrc, max_maps=0):
        s.rooms, s.sounds, s.nsrc = Rooms(split, max_maps), Sounds(split), nsrc
        s.rng = np.random.default_rng(seed)
        s.gen = torch.Generator(device=dev).manual_seed(seed)
        # Quantization of the microphone signal as on the robot [HW, measured on the robot]: the raw
        # channels of the XVF3800 arrive as 16-bit integers at a very low gain: 0.7-0.8 LSB rms in a quiet room, 1.4-2.2
        # with the lidar running, speech from a small loudspeaker at 3 m 10.7 LSB rms in its loud frames (peak 98).
        # The acoustic service takes these integers as they are, so a weak sound is a few steps of the converter.
        # QREF = "lo,hi,share": level in dB (the scale of LEVELS) of 1 LSB, uniform per scene, applied to that share
        # of the scenes; "40" = every scene at 40. The level of 1 LSB is not measured: the loud speech frames at
        # 20.6 dB re 1 LSB with a loudspeaker of 55-70 dB at the array put it at 34-49 dB. Unset: no quantization.
        q = [float(v) for v in os.environ.get("QREF", "").split(",") if v]
        s.q = None if not q else (q[0], q[0], 1.0) if len(q) == 1 else tuple(q)
        s.qgen = torch.Generator(device=dev).manual_seed(seed + 77)       # its own stream: the scenes stay the same
        # Noise of the robot itself [HW, measured on the robot]: with the lidar running the level of the raw channels
        # rises from 0.7-0.8 to 1.4-2.2 LSB rms, 5 to 9 dB. AMBUP = "lo,hi,share": that share of the scenes gets the
        # ambient level raised by lo..hi dB (its spectrum on the robot is not measured yet; the diffuse field stands
        # in for it). Unset: none.
        u = [float(v) for v in os.environ.get("AMBUP", "").split(",") if v]
        s.amb_up = tuple(u) if len(u) == 3 else None

    def plan(s, B, cls=None, nsrc=None):
        """Draws of B scenes (cls: path class of the first source, nsrc: fixed number of sources) -> per scene
        dict(srcs, amb, selfn, slope); srcs = list of dict(mid, b, r, role, start, dur, level_u, kappa), start and dur
        in samples of the clip (a source sounding through the whole clip starts at -L)."""
        rm, rng, out = s.rooms, s.rng, []
        for i in range(B):
            c = cls if cls is not None else int(rng.choice(3, p=MIX))
            mid, b0, r = rm.by_cls[c][int(rng.integers(len(rm.by_cls[c])))]
            k = nsrc if nsrc is not None else int(rng.integers(1, s.nsrc + 1))
            others = [b for b in rng.permutation(4) if b != b0 and rm.lab[mid]["ok"][b, r]][:k - 1]
            srcs = []
            for j, b in enumerate([b0] + [int(v) for v in others]):
                if j == 0:
                    role = "speech" if rng.random() < P_TARGET_SPEECH else "event"
                else:
                    role = "other" if rng.random() < P_OTHER else "same"
                if rng.random() < P_FULL:
                    start, dur = -rm.L, N_SIG + rm.L
                else:
                    dur = int(rng.uniform(DUR_MIN, N_SIG / FS) * FS)
                    start = int(rng.integers(0, N_SIG - int(DUR_MIN * FS) + 1))
                    dur = min(dur, N_SIG - start)
                srcs.append(dict(mid=mid, b=b, r=r, role=role, start=start, dur=dur, level_u=float(rng.random()),
                                 kappa=float(rng.uniform(*KAPPA))))
            out.append(dict(srcs=srcs, amb=float(rng.uniform(*LEVELS["ambient"])), selfn=float(rng.uniform(*LEVELS["self_noise"])),
                            slope=float(rng.uniform(*LEVELS["slope"]))))
            if s.amb_up is not None and rng.random() < s.amb_up[2]:
                out[-1]["amb"] += float(rng.uniform(s.amb_up[0], s.amb_up[1]))
        return out

    def make(s, plans):
        """-> dict: inp [B, 8, nf, NT], and per scene and slot (sources first, empty slots zero): sep [B, S, 2, nf, NT],
        ipd [B, S, 2, 3, 2, nf, NT] (track, pair, cos / sin), act [B, S, NT], present [B, S], th and dom [B, S] (rad),
        plus snr [B, S] (dB of the image over the noise, on the source's active frames) and the classes."""
        rm, rng, B = s.rooms, s.rng, len(plans)
        flat = [(i, j, q) for i, pl in enumerate(plans) for j, q in enumerate(pl["srcs"])]
        M, L = len(flat), rm.L
        n_src = N_SIG + L
        sp = np.zeros((M, n_src), np.float32)
        h = np.zeros((M, 4, L), np.float32)
        hr = np.zeros((M, 4, L), np.float32)
        hg = np.zeros((M, 4, L), np.float32)
        kinds = []
        for m, (i, j, q) in enumerate(flat):
            x, kind = s.sounds.draw(q["role"], q["dur"], rng)
            a = L + q["start"]                               # the clip starts at sample L of the source signal
            sp[m, a:a + q["dur"]] = x
            kinds.append(kind)
            h[m] = rm.ir[q["mid"]][q["b"], q["r"]]
            hr[m] = rm.ir[q["mid"]][q["b"], rm.ring(q["mid"], q["b"], rng)]
            on = int(rm.lab[q["mid"]]["on"][q["b"], q["r"]])
            a0 = max(0, on - GATE[0])
            hg[m, :, a0:on + GATE[1]] = h[m, :, a0:on + GATE[1]]
        sp_t = torch.from_numpy(sp).to(dev)
        h_t, hr_t, hg_t = (torch.from_numpy(v).to(dev) for v in (h, hr, hg))
        img = conv(sp_t, h_t, n_src)[..., L:]                # [M, 4, N_SIG]
        fw = conv(sp_t, hg_t, n_src)[..., L:]
        p1m = band_power(conv(sp_t, hr_t, n_src))           # the sound at 1 m, over its active frames
        length = torch.tensor([rm.lab[q["mid"]]["length"][q["b"], q["r"]] for _, _, q in flat], device=dev).clamp(min=1.0)
        lev = torch.tensor([level_of(q["role"], kd, q["level_u"]) for (_, _, q), kd in zip(flat, kinds)], device=dev)
        kap = torch.tensor([q["kappa"] for _, _, q in flat], device=dev)
        gain = 10 ** ((lev - kap * torch.log10(length)) / 20) / p1m.clamp(min=1e-12).sqrt()
        img, fw = img * gain[:, None, None], fw * gain[:, None, None]
        amb = torch.tensor([pl["amb"] for pl in plans], device=dev)
        sn = torch.tensor([pl["selfn"] for pl in plans], device=dev)
        slope = torch.tensor([pl["slope"] for pl in plans], device=dev)
        noise = diffuse(B, N_SIG, rm.mic, slope, s.gen) * (10 ** (amb / 20))[:, None, None]
        white = torch.randn(B, 4, N_SIG, device=dev, generator=s.gen)
        noise = noise + white * (10 ** (sn / 20))[:, None, None]
        idx = torch.tensor([i for i, _, _ in flat], device=dev)
        y = noise.index_add(0, idx, img)
        if s.q is not None:                                  # the converter of the robot: whole steps of 1 LSB
            u = torch.rand(B, 2, device=dev, generator=s.qgen)
            lsb = (10 ** ((s.q[0] + (s.q[1] - s.q[0]) * u[:, 0]) / 20))[:, None, None]
            yq = torch.round(y / lsb).clamp(-32768, 32767) * lsb
            y = torch.where((u[:, 1] < s.q[2])[:, None, None], yq, y)
        Y, Nz, Xi, Xf = P.stft(y), P.stft(noise), P.stft(img), P.stft(fw)                  # [., 4, nf, NT]
        mag = Y.abs().reshape(B, -1).mean(1)[:, None, None, None]
        nf = len(BINS)
        out = dict(inp=torch.cat([Y.real, Y.imag], 1) / (mag + 1e-12),
                   sep=torch.zeros(B, S_MAX, 2, nf, NT, device=dev), ipd=torch.zeros(B, S_MAX, N_TRK, 3, 2, nf, NT, device=dev),
                   act=torch.zeros(B, S_MAX, NT, device=dev), present=torch.zeros(B, S_MAX, device=dev),
                   th=torch.zeros(B, S_MAX, device=dev), dom=torch.zeros(B, S_MAX, device=dev),
                   snr=torch.full((B, S_MAX), float("nan"), device=dev), cls=np.full((B, S_MAX), -1), kind=[[None] * S_MAX for _ in range(B)],
                   mixpow=(Y.abs() ** 2).mean((1, 2, 3)) / (mag[:, 0, 0, 0] ** 2 + 1e-12))
        tot = (Y.abs() ** 2).sum(1) + 1e-20                                               # [B, nf, NT]
        pn = (Nz.abs() ** 2).mean((1, 2))                                                 # [B, NT]
        th = torch.tensor([rm.lab[q["mid"]]["th"][q["b"], q["r"]] for _, _, q in flat], device=dev, dtype=torch.float32)
        dom = torch.tensor([rm.lab[q["mid"]]["dom"][q["b"], q["r"]] for _, _, q in flat], device=dev, dtype=torch.float32)
        T0, T1 = P.ipd_templates(th, rm.mic), P.ipd_templates(dom, rm.mic)                # [M, 2nf, 3]
        for m, (i, j, q) in enumerate(flat):
            pi = (Xi[m].abs() ** 2).mean((0, 1))                                          # [NT]
            act = pi >= pn[i] * 10 ** (ACT_DB / 10)
            out["act"][i, j], out["present"][i, j] = act.float(), float(act.any())
            out["sep"][i, j] = torch.stack([Xi[m, 0].real, Xi[m, 0].imag]) / (mag[i, 0] + 1e-12)
            m0 = ((Xf[m].abs() ** 2).sum(0) / tot[i]).clamp(max=1.0)                      # [nf, NT]
            m1 = ((Xi[m].abs() ** 2).sum(0) / tot[i]).clamp(max=1.0)
            for trk, (mm, T) in enumerate(((m0, T0[m]), (m1, T1[m]))):
                out["ipd"][i, j, trk, :, 0] = T[:nf].T[:, :, None] * mm[None]             # [3, nf, NT]
                out["ipd"][i, j, trk, :, 1] = T[nf:].T[:, :, None] * mm[None]
            out["th"][i, j], out["dom"][i, j] = th[m], dom[m]
            if act.any():
                out["snr"][i, j] = 10 * torch.log10(pi[act].mean() / pn[i][act].mean())
            lb = rm.lab[q["mid"]]
            out["cls"][i, j] = 0 if lb["los"][q["b"], q["r"]] else 1 if lb["bends"][q["b"], q["r"]] == 1 else 2
            out["kind"][i][j] = kinds[m]
        return out


# ----------------------------------------------------------------------------- model
class Net(torch.nn.Module):
    """Backbone of the live-caption device unchanged; separation head of that network; added: IPD head (1x1
    convolution, zero-initialized) and activity head (attention pooling over frequency, then logits per slot and frame).
    forward(x [B, 8, nf, NT]) -> (separated spectra [B, S, 2, nf, NT], IPD [B, S, 2, 3, 2, nf, NT], activity
    logits [B, S, NT])."""

    def __init__(s):
        super().__init__()
        sys.path.insert(0, V3_DIR)
        from net_v3 import NetConfigV3, SeparationHead, SharedTrunkV3
        cfg = NetConfigV3(n_freq=len(BINS), max_sources=S_MAX)
        s.trunk, s.separation = SharedTrunkV3(cfg), SeparationHead(cfg)
        s.ipd = torch.nn.Conv2d(cfg.hidden, S_MAX * N_TRK * 6, 1)
        torch.nn.init.zeros_(s.ipd.weight)                      # start from vectors of length 0 (IPD loss 1), not noise
        torch.nn.init.zeros_(s.ipd.bias)
        s.act_score = torch.nn.Conv2d(cfg.hidden, 1, 1)
        s.act_value = torch.nn.Conv2d(cfg.hidden, cfg.hidden, 1)
        s.act_out = torch.nn.Sequential(torch.nn.Conv1d(cfg.hidden, cfg.hidden, 1), torch.nn.GELU(),
                                        torch.nn.Conv1d(cfg.hidden, S_MAX, 1))

    def forward(s, x):
        f = s.trunk(x)                                                                    # [B, hidden, nf, NT]
        B, _, nf, nt = f.shape
        a = s.act_out((s.act_value(f) * torch.softmax(s.act_score(f), 2)).sum(2))        # [B, S, NT] logits
        return s.separation(f), s.ipd(f).reshape(B, S_MAX, N_TRK, 3, 2, nf, nt), a


def fwd(net, x, amp):
    """Forward pass, in bfloat16 when amp (the losses stay in float32)."""
    if not amp:
        return net(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x)
    return tuple(o.float() for o in out)


def si_sdr(est, ref):
    """Scale-invariant SDR (dB, clamped to +-30) along the last axis."""
    proj = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + 1e-8) * ref
    return (10 * torch.log10((proj.pow(2).sum(-1) + 1e-8) / ((est - proj).pow(2).sum(-1) + 1e-8))).clamp(-30, 30)


PERMS = list(itertools.permutations(range(S_MAX)))


def loss_fn(pred, tg):
    """-> (loss, parts dict, chosen permutation [B, S]: output slot of each target slot)."""
    sep, ipd, act = pred
    B = sep.shape[0]
    pres = tg["present"]
    floor = 1e-3 * tg["ipd"][0, :, 0].numel()               # a scene with next to no target energy: plain mean square
    den0 = tg["ipd"][:, :, 0].pow(2).sum((1, 2, 3, 4, 5)) + floor                         # [B]
    den1 = tg["ipd"][:, :, 1].pow(2).sum((1, 2, 3, 4, 5)) + floor
    cand = []
    for pm in PERMS:
        s_, i_, a_ = sep[:, list(pm)], ipd[:, list(pm)], act[:, list(pm)]
        d = (i_ - tg["ipd"]).pow(2)
        l0 = d[:, :, 0].sum((1, 2, 3, 4, 5)) / den0
        l1 = d[:, :, 1].sum((1, 2, 3, 4, 5)) / den1
        la = F.binary_cross_entropy_with_logits(a_, tg["act"], reduction="none").mean((1, 2))
        sd = si_sdr(s_.flatten(2), tg["sep"].flatten(2))                                  # [B, S]
        ls = -(sd * pres).sum(1) / pres.sum(1).clamp(min=1) / 10
        le = (s_.pow(2).mean((2, 3, 4)) * (1 - pres)).sum(1) / (tg["mixpow"] + 1e-8)
        cand.append(torch.stack([l0, l1, la, ls + le, sd.detach().mul(pres).sum(1) / pres.sum(1).clamp(min=1)], 1))
    C = torch.stack(cand, 1)                                                              # [B, perms, 5]
    pick = C[..., :4].sum(-1).argmin(1)
    best = C[torch.arange(B, device=C.device), pick]
    parts = dict(ipd0=best[:, 0].mean(), ipd1=best[:, 1].mean(), act=best[:, 2].mean(), sep=best[:, 3].mean(),
                 sisdr=best[:, 4].mean())
    return best[:, :4].sum(1).mean(), parts, torch.tensor(PERMS, device=C.device)[pick]


def decode(ipd, mic):
    """ipd [B, S, 2, 3, 2, nf, NT] -> (direction [B, S, 2] rad, mean vector length [B, S, 2])."""
    nf = ipd.shape[-2]
    T = P.ipd_templates(P.GRID360.to(ipd.device), mic)                                    # [360, 2nf, 3]
    v = ipd.mean(-1)                                                                      # [B, S, 2, 3, 2, nf]
    spec = torch.einsum("bstpf,apf->bsta", v[:, :, :, :, 0], T[:, :nf].permute(0, 2, 1)) + \
        torch.einsum("bstpf,apf->bsta", v[:, :, :, :, 1], T[:, nf:].permute(0, 2, 1))
    return P.GRID360.to(ipd.device)[spec.argmax(-1)], ipd.pow(2).sum(4).sqrt().mean((3, 4, 5))


# ----------------------------------------------------------------------------- training
def monitor(net, sc, sets, tag):
    """Fixed validation scenes -> one line: per class of single-source scenes the error of the first-arrival track
    (median deg / share within 15) and of the dominant track, activity accuracy, SI-SDR; then the two-source scenes."""
    net.eval()
    rows = []
    with torch.no_grad():
        for name, plans in sets:
            for a in range(0, len(plans), 8):
                tg = sc.make(plans[a:a + 8])
                pred = net(tg["inp"])
                _, parts, pm = loss_fn(pred, tg)
                d, vl = decode(pred[1], sc.rooms.mic)
                for i in range(len(plans[a:a + 8])):
                    for j in range(S_MAX):
                        if tg["present"][i, j] < 1:
                            continue
                        o = int(pm[i, j])
                        aa = ((pred[2][i, o] > 0).float() == tg["act"][i, j]).float().mean()
                        rows.append((name, int(tg["cls"][i, j]), float(P.angdiff(d[i, o, 0], tg["th"][i, j])),
                                     float(P.angdiff(d[i, o, 1], tg["dom"][i, j])), float(aa), float(vl[i, o, 0]),
                                     float(si_sdr(pred[0][i, o].flatten()[None], tg["sep"][i, j].flatten()[None]))))
    net.train()
    out = []
    for name, _ in sets:
        for c in range(3):
            r = np.array([x[2:] for x in rows if x[0] == name and x[1] == c])
            if len(r):
                out.append(f"{name}-{P.CLASSES[c]} fa {np.median(r[:, 0]):.1f}/{(r[:, 0] <= 15).mean():.2f} dom "
                           f"{np.median(r[:, 1]):.1f}/{(r[:, 1] <= 15).mean():.2f} act {r[:, 2].mean():.2f} len {r[:, 3].mean():.3f} "
                           f"sdr {r[:, 4].mean():.1f}")
    print(f"  [{tag}] " + " | ".join(out), flush=True)
    r = np.array([x[2:] for x in rows])
    return float((r[:, 0] <= 15).mean()), float((r[:, 1] <= 15).mean()), float(r[:, 4].mean())


def val_sets(sc, nsrc, n=96):
    """Fixed validation scenes: n single-source scenes per class and, for nsrc > 1, n scenes per class with nsrc."""
    sets = [("1src", [p for c in range(3) for p in sc.plan(n, cls=c, nsrc=1)])]
    if nsrc > 1:
        sets.append((f"{nsrc}src", [p for c in range(3) for p in sc.plan(n, cls=c, nsrc=nsrc)]))
    return sets


def run_train(a):
    """`train`: AdamW with a one-cycle rate; batches with a non-finite loss are skipped (exit after 20)."""
    tr = Scenes("train", 0, a.nsrc, a.max_maps)
    va = Scenes("val", 1, a.nsrc)
    net = Net().to(dev)
    net.trunk.checkpoint = bool(a.ckpt)
    if a.init:
        net.load_state_dict(torch.load(f"../runs/am_{a.init}_best.pt", map_location=dev)["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    path, step, best = f"../runs/am_{a.run}.pt", 0, -1.0
    if os.path.exists(path) and not a.fresh:
        ck = torch.load(path, map_location=dev)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        tr.rng = np.random.default_rng(1000 + step)
    # QVAL = "level of 1 LSB,rise of the ambient level": the validation scenes are scored twice, as they are and with
    # that quantization and that much more ambient noise; the score is the mean of the two.
    qval = [float(v) for v in os.environ["QVAL"].split(",")] if os.environ.get("QVAL") else None
    va.q = va.amb_up = None                                 # QREF and AMBUP are for the training scenes
    sets = val_sets(va, a.nsrc)
    sets_q = [(nm, [dict(p_, amb=p_["amb"] + qval[1]) for p_ in pl]) for nm, pl in sets] if qval else None
    fixed = tr.plan(a.fix) if a.fix else None                  # --fix N: N scenes only, to check that the model can fit
    if fixed:
        sets = [("fit", fixed)]
        va = tr
    print(f"run am_{a.run}: nsrc {a.nsrc}, {len(tr.rooms.ids)} training maps {tr.rooms.ids[:3]}..{tr.rooms.ids[-1]}, "
          f"{len(va.rooms.ids)} validation maps, receivers per class {[len(v) for v in tr.rooms.by_cls]}, batch {a.batch}, "
          f"steps {step}/{a.steps}, lr {a.lr:g}, params {sum(p.numel() for p in net.parameters()) / 1e6:.3f} M, levels "
          f"{LEVEL_NOTE} {LEVELS}", flush=True)
    net.train()
    t0, acc, bad = time.time(), {}, 0
    while step < a.steps:
        opt.zero_grad()
        for _ in range(a.accum):                                # a.accum batches per optimizer step
            tg = tr.make([fixed[int(i)] for i in tr.rng.integers(len(fixed), size=a.batch)] if fixed else tr.plan(a.batch))
            loss, parts, _ = loss_fn(fwd(net, tg["inp"], a.amp), tg)
            if not torch.isfinite(loss):
                bad += 1
                print(f"step {step}: loss not finite ({ {k: float(v) for k, v in parts.items()} }), input finite "
                      f"{bool(torch.isfinite(tg['inp']).all())}, targets finite "
                      f"{bool(torch.isfinite(tg['ipd']).all() and torch.isfinite(tg['sep']).all())}, weights finite "
                      f"{all(bool(torch.isfinite(p_).all()) for p_ in net.parameters())}; batch skipped ({bad})", flush=True)
                if bad >= 20:
                    sys.exit(2)
                continue
            (loss / a.accum).backward()
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v) / a.accum
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        step += 1
        if step % a.log == 0:
            print(f"step {step}/{a.steps} " + " ".join(f"{k} {v / a.log:.3f}" for k, v in acc.items())
                  + f" ({(time.time() - t0) / a.log:.2f} s/step, mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
            t0, acc = time.time(), {}
        if step % a.every == 0 or step == a.steps:
            if qval is None:
                w15, d15, sdr = monitor(net, va, sets, f"step {step}")
            else:
                va.q = None
                w15, d15, sdr = monitor(net, va, sets, f"step {step}")
                va.q, va.qgen = (qval[0], qval[0], 1.0), torch.Generator(device=dev).manual_seed(78)
                w15q, d15q, _ = monitor(net, va, sets_q, f"step {step} robot")
                va.q = None
                w15, d15 = (w15 + w15q) / 2, (d15 + d15q) / 2
            ck = dict(state=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=max(best, w15 + d15),
                      nsrc=a.nsrc, levels=LEVELS)
            torch.save(ck, path + ".tmp")
            os.replace(path + ".tmp", path)
            if w15 + d15 > best:
                best = w15 + d15
                torch.save(dict(state=net.state_dict(), step=step, score=best, nsrc=a.nsrc, levels=LEVELS), f"../runs/am_{a.run}_best.pt")
            t0 = time.time()


def run_ref(a):
    """References without learning on the fixed single-source validation scenes of monitor(): the steered power of the
    mixture over all bins (what the signal gives as it is), over the bins where the first wavefront carries more than
    half of the energy (oracle choice: the bound of the first-arrival track) and weighted by the source's share."""
    sc = Scenes("val", 1, a.nsrc)
    plans = val_sets(sc, 1)[0][1]
    st = steer_full(sc.rooms.mic, FREQ, P.PAIRS).to(dev)
    rows = []
    for a0 in range(0, len(plans), 8):
        tg = sc.make(plans[a0:a0 + 8])
        X = torch.complex(tg["inp"][:, :4], tg["inp"][:, 4:])
        C = torch.stack([X[:, i] * X[:, j].conj() for i, j in P.PAIRS], 1)
        C = C / (C.abs() + 1e-12)                                                         # [B, 6, nf, NT]
        m0 = tg["ipd"][:, 0, 0, 0].pow(2).sum(1).sqrt()                                   # [B, nf, NT]
        m1 = tg["ipd"][:, 0, 1, 0].pow(2).sum(1).sqrt()
        pk = lambda w: P.GRID360.to(dev)[torch.einsum("bpft,afp->ba", C * w[:, None], st).real.argmax(1)]
        e = dict(all_fa=P.angdiff(pk(torch.ones_like(m0)), tg["th"][:, 0]), all_dom=P.angdiff(pk(torch.ones_like(m0)), tg["dom"][:, 0]),
                 orc_fa=P.angdiff(pk((m0 > 0.5).float()), tg["th"][:, 0]), soft_fa=P.angdiff(pk(m0), tg["th"][:, 0]),
                 soft_dom=P.angdiff(pk(m1), tg["dom"][:, 0]))
        has = (m0 > 0.5).flatten(1).any(1)
        for i in range(len(plans[a0:a0 + 8])):
            if tg["present"][i, 0] > 0:
                rows.append([int(tg["cls"][i, 0]), float(has[i]), float(tg["snr"][i, 0])] + [float(e[k][i]) for k in e])
    r = np.array(rows)
    names = ["all bins -> first arrival", "all bins -> dominant", "first-wavefront bins (oracle) -> first arrival",
             "weighted by first-wavefront share -> first arrival", "weighted by source share -> dominant"]
    print(f"{len(r)} audible single-source validation scenes of {len(plans)}; median error deg / share within 15 deg")
    for c in range(3):
        q = r[r[:, 0] == c]
        print(f"{P.CLASSES[c]:5s} n {len(q):3d} SNR median {np.median(q[:, 2]):5.1f} dB, scenes with a first-wavefront bin {q[:, 1].mean():.2f} | "
              + " | ".join(f"{nm}: {np.median(q[:, 3 + k]):.1f}/{(q[:, 3 + k] <= 15).mean():.2f}" for k, nm in enumerate(names)))


def run_eval(a):
    """Test maps: per path class the errors of the two tracks, activity, SI-SDR, and what the estimate costs the search
    (score_openings.py: the opening nearest to the estimate, detour of going there first), with the same for the
    labels, for the steered power of the mixture (no learning) and for a random opening."""
    import score_openings as so
    sc = Scenes(a.split, 7, a.nsrc)
    rm = sc.rooms
    net = Net().to(dev)
    ck = torch.load(f"../runs/am_{a.run}_best.pt", map_location=dev)
    net.load_state_dict(ck["state"])
    net.eval()
    st = steer_full(rm.mic, FREQ, P.PAIRS).to(dev)
    ocache, dcache, rows = {}, {}, []

    def detour(mid, b, r, est):
        lb = rm.lab[mid]
        free = lb["occ"] == 0
        ry, rx = int(lb["rec"][r][0]), int(lb["rec"][r][1])
        if (mid, r) not in ocache:
            ocache[(mid, r)] = so.openings(free, ry, rx)
        if (mid, b) not in dcache:
            dcache[(mid, b)] = geodesic(free, [(int(lb["srcs"][b][0]), int(lb["srcs"][b][1]))])
        wdir, grp, base = ocache[(mid, r)]
        if len(wdir) < 1 or int(grp.max()) < 1:
            return None                                          # no choice to make at this position
        dw = np.hypot(base[:, 0] - ry, base[:, 1] - rx) + dcache[(mid, b)][base[:, 0], base[:, 1]] - dcache[(mid, b)][ry, rx]
        det = np.array([dw[grp == g].min() for g in range(int(grp.max()) + 1)])
        det = (det - det.min()) * 0.2
        arcs = [so.arc(wdir[grp == g]) for g in range(len(det))]
        out = {}
        for k, pdir in est.items():
            d = np.array([float(so.arc_dist(np.array(pdir), *arcs[g])) for g in range(len(det))])
            mid_ = np.array([so.adiff(pdir, arcs[g][0] + arcs[g][1] / 2) for g in range(len(det))])
            out[k] = float(det[int(np.lexsort((mid_, d))[0])])
        out["random"] = float(det.mean())
        return out

    sets = val_sets(sc, a.nsrc, a.n)
    with torch.no_grad():
        for name, plans in sets:
            for a0 in range(0, len(plans), 8):
                pl = plans[a0:a0 + 8]
                tg = sc.make(pl)
                pred = net(tg["inp"])
                _, _, pm = loss_fn(pred, tg)
                d, vl = decode(pred[1], rm.mic)
                X = torch.complex(tg["inp"][:, :4], tg["inp"][:, 4:])
                C = torch.stack([X[:, i] * X[:, j].conj() for i, j in P.PAIRS], 1)
                mixdir = P.GRID360.to(dev)[torch.einsum("bpf,afp->ba", (C / (C.abs() + 1e-12)).mean(-1), st).real.argmax(1)]
                for i, scn in enumerate(pl):
                    for j, q in enumerate(scn["srcs"]):
                        if tg["present"][i, j] < 1:
                            continue
                        o = int(pm[i, j])
                        est = dict(fa=float(d[i, o, 0]), dom=float(d[i, o, 1]), lab_fa=float(tg["th"][i, j]),
                                   lab_dom=float(tg["dom"][i, j]), mix=float(mixdir[i]))
                        dt = detour(q["mid"], q["b"], q["r"], est) if tg["cls"][i, j] > 0 else None
                        rows.append(dict(set=name, cls=int(tg["cls"][i, j]), kind=tg["kind"][i][j], snr=float(tg["snr"][i, j]),
                                         e_fa=float(P.angdiff(d[i, o, 0], tg["th"][i, j])), e_dom=float(P.angdiff(d[i, o, 1], tg["dom"][i, j])),
                                         e_mix_fa=float(P.angdiff(mixdir[i], tg["th"][i, j])), e_mix_dom=float(P.angdiff(mixdir[i], tg["dom"][i, j])),
                                         len_fa=float(vl[i, o, 0]), len_dom=float(vl[i, o, 1]),
                                         act=float(((pred[2][i, o] > 0).float() == tg["act"][i, j]).float().mean()),
                                         sdr=float(si_sdr(pred[0][i, o].flatten()[None], tg["sep"][i, j].flatten()[None])),
                                         sdr_in=float(si_sdr(tg["inp"][i, [0, 4]].flatten()[None], tg["sep"][i, j].flatten()[None])),
                                         **{f"det_{k}": (dt[k] if dt else float("nan")) for k in ("fa", "dom", "lab_fa", "lab_dom", "mix", "random")}))
    json.dump(dict(run=a.run, step=ck["step"], split=a.split, maps=rm.ids, rows=rows), open(f"../runs/am_{a.run}_eval_{a.split}.json", "w"))
    med = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")
    print(f"am_{a.run} step {ck['step']} on the {a.split} maps {rm.ids}; errors: median deg / share within 15 deg; detour: mean m "
          f"(positions with two or more openings)")
    for name, _ in sets:
        for c in range(3):
            r = [x for x in rows if x["set"] == name and x["cls"] == c]
            if not r:
                continue
            g = lambda k: np.array([x[k] for x in r], float)
            line = (f"{name} {P.CLASSES[c]:5s} n {len(r):3d} | first arrival {med(g('e_fa')):.1f}/{(g('e_fa') <= 15).mean():.2f} (mixture "
                    f"{med(g('e_mix_fa')):.1f}/{(g('e_mix_fa') <= 15).mean():.2f}) | dominant {med(g('e_dom')):.1f}/{(g('e_dom') <= 15).mean():.2f} "
                    f"(mixture {med(g('e_mix_dom')):.1f}/{(g('e_mix_dom') <= 15).mean():.2f}) | activity {g('act').mean():.2f} | SI-SDR "
                    f"{g('sdr').mean():.1f} dB (input {g('sdr_in').mean():.1f})")
            if c > 0:
                line += " | detour " + " ".join(f"{k} {np.nanmean(g('det_' + k)):.1f}" for k in ("fa", "dom", "mix", "lab_fa", "lab_dom", "random"))
            print(line, flush=True)


def to_wave(X):
    """Band spectra [n, 2, nf, NT] (real, imaginary; the units of the input) -> waveforms [n, N_SIG] by overlap-add."""
    full = torch.zeros(X.shape[0], NFFT // 2 + 1, X.shape[-1], dtype=torch.complex64, device=X.device)
    full[:, BINS] = torch.complex(X[:, 0], X[:, 1])
    w = torch.hann_window(NFFT, device=X.device)
    fr = torch.fft.irfft(full, NFFT, dim=1) * w[None, :, None]                             # [n, NFFT, NT]
    y = F.fold(fr, (1, N_SIG), (1, NFFT), stride=(1, HOP))[:, 0, 0]
    return y / F.fold((w ** 2)[None, :, None].expand(1, NFFT, X.shape[-1]), (1, N_SIG), (1, NFFT), stride=(1, HOP))[:, 0, 0].clamp(min=1e-3)


def run_export(a):
    """Test scenes with a.nsrc sources as waveforms for the sound classifier (BEATs): per audible source the mixture at
    microphone 0, the output of its slot and its clean image, with its kind and role -> ../runs/am_<run>_wav_<nsrc>.npz"""
    sc = Scenes(a.split, 11, a.nsrc)
    net = Net().to(dev)
    net.load_state_dict(torch.load(f"../runs/am_{a.run}_best.pt", map_location=dev)["state"])
    net.eval()
    plans = [p_ for c in range(3) for p_ in sc.plan(a.n, cls=c, nsrc=a.nsrc)]
    out = {k: [] for k in ("mix", "est", "ref", "kind", "role", "cls", "snr", "sdr")}
    with torch.no_grad():
        for a0 in range(0, len(plans), a.batch):
            pl = plans[a0:a0 + a.batch]
            tg = sc.make(pl)
            pred = net(tg["inp"])
            _, _, pm = loss_fn(pred, tg)
            mix = to_wave(tg["inp"][:, [0, 4]])
            for i, scn in enumerate(pl):
                for j, q in enumerate(scn["srcs"]):
                    if tg["present"][i, j] < 1:
                        continue
                    o = int(pm[i, j])
                    out["mix"].append(mix[i].cpu().numpy().astype(np.float32))
                    out["est"].append(to_wave(pred[0][i, o][None])[0].cpu().numpy().astype(np.float32))
                    out["ref"].append(to_wave(tg["sep"][i, j][None])[0].cpu().numpy().astype(np.float32))
                    out["kind"].append(tg["kind"][i][j])
                    out["role"].append(q["role"])
                    out["cls"].append(int(tg["cls"][i, j]))
                    out["snr"].append(float(tg["snr"][i, j]))
                    out["sdr"].append(float(si_sdr(pred[0][i, o].flatten()[None], tg["sep"][i, j].flatten()[None])))
    np.savez(f"../runs/am_{a.run}_wav_{a.nsrc}.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"saved ../runs/am_{a.run}_wav_{a.nsrc}.npz: {len(out['kind'])} sources, kinds {sorted(set(out['kind']))[:12]}")


def run_errmodel(a):
    """What the search receives from this model, for the observation model of the map generator (gen_data_gs.py):
    per source of validation scenes with one and with a.nsrc sources, its path class and length, whether it is audible
    (label), whether its slot is active in a tenth of the frames or more (heard), and the signed deviation of the
    dominant and the first-arrival track from the direction of the first segment of the shortest path (deg).
    -> ../runs/am_<run>_errmodel.npz"""
    sc = Scenes("val", 21, a.nsrc)
    rm = sc.rooms
    net = Net().to(dev)
    net.load_state_dict(torch.load(f"../runs/am_{a.run}_best.pt", map_location=dev)["state"])
    net.eval()
    out = {k: [] for k in ("nsrc", "first", "cls", "length", "present", "heard", "d_dom", "d_fa", "len_dom", "len_fa", "snr")}
    wrap = lambda x: float((x + 180.0) % 360.0 - 180.0)
    with torch.no_grad():
        for k in sorted({1, a.nsrc}):
            plans = [p_ for c in range(3) for p_ in sc.plan(a.n, cls=c, nsrc=k)]
            for a0 in range(0, len(plans), a.batch):
                pl = plans[a0:a0 + a.batch]
                tg = sc.make(pl)
                pred = net(tg["inp"])
                _, _, pm = loss_fn(pred, tg)
                d, vl = decode(pred[1], rm.mic)
                for i, scn in enumerate(pl):
                    for j, q in enumerate(scn["srcs"]):
                        o = int(pm[i, j])
                        th = math.degrees(float(tg["th"][i, j]))
                        out["nsrc"].append(k)
                        out["first"].append(j == 0)
                        out["cls"].append(int(tg["cls"][i, j]))
                        out["length"].append(float(rm.lab[q["mid"]]["length"][q["b"], q["r"]]))
                        out["present"].append(bool(tg["present"][i, j] > 0))
                        out["heard"].append(bool((pred[2][i, o] > 0).float().mean() >= 0.1))
                        out["d_dom"].append(wrap(math.degrees(float(d[i, o, 1])) - th))
                        out["d_fa"].append(wrap(math.degrees(float(d[i, o, 0])) - th))
                        out["len_dom"].append(float(vl[i, o, 1]))
                        out["len_fa"].append(float(vl[i, o, 0]))
                        out["snr"].append(float(tg["snr"][i, j]))
    R = {k: np.array(v) for k, v in out.items()}
    np.savez(f"../runs/am_{a.run}_errmodel.npz", **R)
    print(f"saved ../runs/am_{a.run}_errmodel.npz: {len(R['cls'])} sources")
    for k in sorted({1, a.nsrc}):
        for c in range(3):
            m = (R["nsrc"] == k) & (R["cls"] == c)
            h = m & R["heard"]
            e = np.abs(R["d_dom"][h])
            print(f"{k} source(s) {P.CLASSES[c]:5s} n {m.sum():4d} | audible {R['present'][m].mean():.2f} | heard {R['heard'][m].mean():.2f} "
                  f"(of the audible {R['heard'][m & R['present']].mean():.2f}, of the inaudible "
                  f"{R['heard'][m & ~R['present']].mean() if (m & ~R['present']).any() else float('nan'):.2f}) | dominant track against "
                  f"the path direction, heard: median {np.median(e):.1f} deg, within 15 {np.mean(e <= 15):.2f}, 30 {np.mean(e <= 30):.2f}, "
                  f"beyond 90 {np.mean(e > 90):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train", "ref", "eval", "export", "errmodel"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--run", default="s1")
    ap.add_argument("--nsrc", type=int, default=1)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--log", type=int, default=100)
    ap.add_argument("--max_maps", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--ckpt", type=int, default=0)             # 1: gradient checkpointing in the backbone (less memory)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--fix", type=int, default=0)
    ap.add_argument("--amp", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "prep":
        ids = sorted(int(f[5:10]) for f in os.listdir(DIR) if f.startswith("meta_"))
        for mid in ids:
            t0 = time.time()
            done = os.path.exists(f"{DIR}/lab_{mid:05d}.npz")
            prepare(mid)
            if not done:
                print(f"prepared map {mid} ({split_of(mid)}, {time.time() - t0:.0f}s)", flush=True)
    elif a.mode == "ref":
        run_ref(a)
    elif a.mode == "eval":
        run_eval(a)
    elif a.mode == "export":
        run_export(a)
    elif a.mode == "errmodel":
        run_errmodel(a)
    else:
        run_train(a)
