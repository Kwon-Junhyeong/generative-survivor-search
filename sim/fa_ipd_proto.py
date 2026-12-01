"""First-arrival IPD prototype: IPDnet (Wang, Yang, Li, TASLP 2024; code Audio-WestlakeU/FN-SSL, copy on this PC under
IPDNET_DIR, used unchanged) trained to estimate the inter-channel phase difference of the FIRST-ARRIVING sound
(around a corner: the diffracted path, not a direct path) from 2D wave-simulation impulse responses, against SRP-PHAT on
the same signals. It precedes the joint acoustic model; am_joint.py and am_server.py import its constants and helpers
(FS, NFFT, HOP, BINS, FREQ, stft, ipd_templates, GRID360, angdiff, the speech pool).

Data: microphone time series (default TAG 2d_wide_m20: 20 maps, 4 sources each, 200 receivers and 8
ring cells per source, 2D FDTD on a 1.1 cm grid, the robot's microphone square (meta mic_off), response to an impulse
band-passed to 100-2800 Hz, 0.25 s). Splits by map: maps 0-13 train, 14-16 validation, 17-19 test.
Per receiver: the label direction (first segment of the shortest free path to the source, surrogate.path_geometry), the
first-arrival onset (first sample above -60 dB of the median ring peak) and the first-arrival response (the impulse
response gated to [onset - 1 ms, onset + 15 ms], the simulation's early window).
Signals, made on the fly: a LibriSpeech utterance (train-clean-100 / dev-clean / test-clean; POOL_SIZE utterances per
split are held in memory, drawn once with a fixed seed) of unit power convolved
with the 4 responses (the steady part after one response length is kept) plus independent white noise per microphone;
SNR at 1 m = power of the speech through the ring responses (median ring energy) over the noise power, uniform in
SNR_TRAIN for training. STFT 512 / hop 256 at 16 kHz, bins BINS (156-2781 Hz); input = real and imaginary parts of the
4 channels divided by the mean magnitude (IPDnet's offline normalization) -> [nb, 8, nf, NT], NT = 96 frames (1.55 s).
Target (IPDnet 'M' mode, pairs (0, 1), (0, 2), (0, 3), two tracks): the source track = cos and sin of the plane-wave IPD
of the label direction, angle(X_j conj(X_0)) = 2 pi f (m_j - m_0) . u / c, on output frames where the first-arrival
component is active (IPDnet's dp-vad computed on the first-arrival signal); the other track and inactive frames =
IPDnet's non-source target (2D diffuse coherence J0(k d), sine part 0). Loss: permutation-invariant MSE (IPDnet).
Decoding: per output frame, the track farther from the non-source target; cosine similarity of its IPD to the
plane-wave templates, averaged over frames = direction spectrum (24 bins normalized to [0, 1] like SRP-PHAT, 360 bins
for the peak). Baseline: SRP-PHAT of the same noisy STFT (PHAT per frame and bin, all 6 pairs, same bins).
Reported on the test maps per path class and SNR (one utterance per receiver and SNR, fixed seeds): peak error, share
within 15 deg, conformal score s = 1 - h(label), miss = s > 0.5.
Limits of the prototype: one source (the second track is always empty), 2D, 0.25 s responses (late reverberation cut
at about -25 dB), 14 training maps.

usage: python3 fa_ipd_proto.py check [--tag T]            label and template sanity check on clean first arrivals
       python3 fa_ipd_proto.py train [--tag T] [--epochs E] [--steps S] [--run R] [--mix a,b,c]
                                     [--init R0] [--lr L] [--gamma G] [--every N]
                                                          -> ../runs/fa_ipd_<T>[_R].pt (best validation)
                                                          --init: start from the weights of run R0; --lr, --gamma: start
                                                          rate and its factor per epoch (default 5e-4, 0.975); --every N:
                                                          every N epochs the peak error of 160 fixed validation receivers
                                                          per class at 40 dB is printed (median deg / share within 15)
       python3 fa_ipd_proto.py eval  [--tag T] [--run R]  -> ../runs/fa_ipd_<T>[_R]_eval.json (test maps) and _eval.npz
                                                          (validation and test maps: per receiver and SNR the raw 360-bin
                                                          spectra of IPDnet and SRP-PHAT and the length of the decoded IPD
                                                          vectors)
--run names a training run (default: none, the first prototype). --mix: shares of the training draws in
line of sight, at one bend and at 2+ bends (default: the natural shares of the training receivers, about 0.18 / 0.11 /
0.71; 0.2,0.3,0.5 follows the one-bend diagnosis, result at MIX in am_joint.py). Without a GPU
(CUDA_VISIBLE_DEVICES=) everything runs on the CPU with FA_THREADS threads (default 8).
FA_ONLINE=1 uses the causal IPDnet (is_online=True; give the run its own --run name).
"""
import sys, os, json, math, time, glob, argparse
import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample
from scipy.special import j0
from common import geodesic, MIC_OFF, C_SOUND
from surrogate import path_geometry

# the reference code (FN-SSL repository, folder IPDnet)
IPDNET_DIR = os.environ.get("IPDNET_DIR", "IPDnet")
ONLINE = bool(int(os.environ.get("FA_ONLINE", "0")))        # 1: causal IPDnet (unidirectional narrow-band LSTM)
LIBRI = os.path.join(os.environ.get("AUDIO_ROOT", os.path.expanduser("~/data")), "source_audio/LibriSpeech")
FS, NFFT, HOP, NT = 16000, 512, 256, 96
N_SIG = NFFT + (NT - 1) * HOP                      # 24832 samples
BINS = np.arange(5, int(float(os.environ.get("FA_FMAX", 2800)) * NFFT / FS) + 1)   # 156.25 ... 2781.25 Hz
# FA_FMAX (Hz) lowers the top bin, only for checks on data valid in a smaller band (e.g. the 5 cm grid up to 700 Hz)
FREQ = BINS * FS / NFFT
PAIRS0 = [(0, 1), (0, 2), (0, 3)]                  # IPDnet 'M' mode
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]
SNR_TRAIN, SNR_EVAL = (0.0, 40.0), (40, 30, 20, 10, 0)
SPLIT = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}
SPEECH = {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}
# VAD_TH: first-arrival activity threshold (mean |XF| / |X| of a frame, see make); POOL: input frames per output frame
# of IPDnet (NT2 = NT / POOL = 8); MISS: conformal score above which an estimate counts as a miss
VAD_TH, POOL = 0.001, 12
MISS = 0.5
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    torch.set_num_threads(int(os.environ.get("FA_THREADS", 8)))
CLASSES = ("los", "1bend", "2plus")


def cls_of(it):
    """Path class of an item: 0 line of sight, 1 one bend, 2 two or more (index into CLASSES)."""
    return 0 if it["los"] else 1 if it["bends"] == 1 else 2


def run_name(tag, run):
    return f"fa_ipd_{tag}" + (f"_{run}" if run else "")


# ----------------------------------------------------------------------------- data
def to16k(x, fs_in):
    """[4, T] at fs_in -> float32 [4, L] at 16 kHz; the end is tapered and padded so the FFT resampling does not wrap."""
    x = x.astype(np.float64).copy()
    k = int(0.02 * fs_in)
    x[:, -k:] *= np.hanning(2 * k)[k:]
    x = np.concatenate([x, np.zeros((4, int(0.05 * fs_in)))], 1)
    return resample(x, int(round(x.shape[1] * FS / fs_in)), axis=1).astype(np.float32)


class Store:
    """Impulse responses at 16 kHz, labels and splits of one time-series set."""

    def __init__(s, tag):
        meta = np.load(f"../data_ts/ts_{tag}_meta.npz")
        TS = np.load(f"../data_ts/ts_{tag}.npy", mmap_mode="r")
        D = np.load("../data/test_0.npz")
        fs_in = 1.0 / float(meta["dt"])
        s.mic = np.asarray(meta["mic_off"], float) if "mic_off" in meta.files else MIC_OFF.astype(float)
        S, R = TS.shape[:2]
        s.L = to16k(np.zeros((4, TS.shape[-1])), fs_in).shape[1]
        s.ir = np.zeros((S, R, 4, s.L), np.float16)
        s.e1 = np.zeros(S)
        s.items = {k: [] for k in SPLIT}
        t0 = time.time()
        for si in range(S):
            m = int(D["sim_map"][si])
            split = next((n for n, r in SPLIT.items() if m in r), None)
            if split is None:                                   # maps outside the 20 of the prototype
                continue
            occ = D["maps"][m]
            src = (int(D["sim_src"][si][0]), int(D["sim_src"][si][1]))
            free = occ == 0
            dist = geodesic(free, [src])
            rec, ring, valid = meta["rec"][si], meta["ring"][si], meta["valid"][si]
            ir = {k: to16k(np.asarray(TS[si, k], np.float32), fs_in) for k in range(R) if valid[k]}
            rk = [k for k in ir if ring[k]]
            peak = float(np.median([np.abs(ir[k]).max() for k in rk]))
            s.e1[si] = float(np.median([(ir[k] ** 2).sum(1).mean() for k in rk]))
            for k, h in ir.items():
                s.ir[si, k] = h
                if ring[k]:
                    continue
                g = path_geometry(free, dist, int(rec[k][0]), int(rec[k][1]), src)
                above = np.nonzero((np.abs(h) > 1e-3 * peak).any(0))[0]
                if g is None or len(above) == 0:
                    continue
                s.items[split].append(dict(s=si, k=k, th=float(g["ref_dir"]), los=bool(g["los"]), bends=int(g["bends"]),
                                           length=float(g["length_m"]), on=int(above[0])))
        print(f"store {tag}: {S} sims, L {s.L}, receivers " + ", ".join(f"{n} {len(v)}" for n, v in s.items.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)

    def fa(s, it):
        """First-arrival response of an item: the response gated to [onset - 1 ms, onset + 15 ms] with 1 ms ramps."""
        h = s.ir[it["s"], it["k"]].astype(np.float32)
        a, b = max(0, it["on"] - 16), min(s.L, it["on"] + 240)
        w = np.zeros(s.L, np.float32)
        w[a:b] = 1.0
        r = np.hanning(32)[16:]
        w[b - 16:b] *= r[:b - a] if b - a < 16 else r
        return h * w


def speech_files(split):
    files = sorted(glob.glob(f"{LIBRI}/{SPEECH[split]}/**/*.flac", recursive=True))
    assert files, f"no LibriSpeech files for {split}"
    return files


POOL_SIZE = {k: max(8, int(v * float(os.environ.get("FA_POOL_FRAC", 1)))) for k, v in
             {"train": 2000, "val": 300, "test": 300}.items()}             # FA_POOL_FRAC < 1 only for code checks
_POOLS = {}


def pool(split):
    """POOL_SIZE utterances of the split held in memory (float16), drawn once with a fixed seed."""
    if split not in _POOLS:
        files = speech_files(split)
        pick = np.random.default_rng(99).choice(len(files), min(POOL_SIZE[split], len(files)), replace=False)
        utts = []
        for i in pick:
            x, fs = sf.read(files[int(i)], dtype="float32")
            assert fs == FS
            utts.append(x.astype(np.float16))
        _POOLS[split] = utts
        print(f"speech pool {split}: {len(utts)} utterances, {sum(len(u) for u in utts) / FS / 3600:.2f} h", flush=True)
    return _POOLS[split]


def speech(utts, rng, n):
    """A unit-power speech segment of n samples (utterances concatenated when one is too short)."""
    out = np.zeros(0, np.float32)
    while len(out) < n:
        x = utts[int(rng.integers(len(utts)))]
        a = int(rng.integers(0, max(1, len(x) - n)))
        out = np.concatenate([out, x[a:a + n - len(out)].astype(np.float32)])
    return out / np.sqrt((out ** 2).mean() + 1e-12)


class Batches:
    """Source signals for a split: (speech [B, n] on the GPU, items, snr [B])."""

    def __init__(s, store, split, seed, mix=None):
        s.store, s.split = store, split
        s.utts = pool(split)
        s.rng = np.random.default_rng(seed)
        s.mix = mix
        s.by_cls = [[it for it in store.items[split] if cls_of(it) == c] for c in range(3)]

    def draw(s, B, snr=None, items=None):
        """B speech signals for the given items (else drawn by class shares or uniformly); SNR fixed or in SNR_TRAIN."""
        st = s.store
        if items is not None:
            its = items
        elif s.mix is not None:                             # class first (shares mix), then a receiver of that class
            its = [s.by_cls[c][int(s.rng.integers(len(s.by_cls[c])))] for c in s.rng.choice(3, size=B, p=s.mix)]
        else:
            its = [st.items[s.split][int(i)] for i in s.rng.integers(len(st.items[s.split]), size=B)]
        sp = np.stack([speech(s.utts, s.rng, N_SIG + st.L) for _ in its])
        snrs = np.full(len(its), snr, float) if snr is not None else s.rng.uniform(*SNR_TRAIN, len(its))
        return torch.from_numpy(sp).to(dev), its, snrs


def convolve(sp, h):
    """sp [B, n], h [B, 4, L] -> [B, 4, N_SIG]: the steady part of the convolution (after one response length)."""
    L = h.shape[-1]
    n = sp.shape[-1] + L
    y = torch.fft.irfft(torch.fft.rfft(sp, n)[:, None] * torch.fft.rfft(h, n), n)
    return y[..., L:L + N_SIG]


def stft(x):
    """[B, 4, N_SIG] -> complex [B, 4, nf, NT] in BINS."""
    B = x.shape[0]
    X = torch.stft(x.reshape(B * 4, -1), NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), center=False,
                   return_complex=True)
    return X.reshape(B, 4, X.shape[-2], X.shape[-1])[:, :, BINS]


def make(store, sp, its, snrs, gen):
    """Noisy STFT input, the first-arrival frame activity and the labels for a batch."""
    h = torch.from_numpy(np.stack([store.ir[it["s"], it["k"]] for it in its]).astype(np.float32)).to(dev)
    hf = torch.from_numpy(np.stack([store.fa(it) for it in its])).to(dev)
    x, xf = convolve(sp, h), convolve(sp, hf)
    e1 = torch.tensor([store.e1[it["s"]] for it in its], device=dev, dtype=torch.float32)
    sig = torch.sqrt(e1 * torch.tensor(10 ** (-snrs / 10), device=dev, dtype=torch.float32))
    noise = torch.randn(x.shape, device=dev, generator=gen) * sig[:, None, None]
    X, XF = stft(x + noise), stft(xf)
    act = (XF[:, 0].abs() / (X[:, 0].abs() + 1e-12)).mean(1)                              # [B, NT]
    act = act.reshape(len(its), NT // POOL, POOL).mean(-1) > VAD_TH                      # [B, NT2]
    mag = X.abs().reshape(len(its), -1).mean(1)[:, None, None, None]
    inp = torch.cat([X.real, X.imag], 1) / (mag + 1e-12)                                 # [B, 8, nf, NT]
    th = torch.tensor([it["th"] for it in its], device=dev, dtype=torch.float32)
    return inp, act, th


# ----------------------------------------------------------------------------- targets and decoding
def ipd_templates(theta, mic):
    """cos / sin of the plane-wave IPD of directions theta [A] (toward the source, atan2(dy, dx)) -> [A, 2nf, 3]."""
    u = torch.stack([torch.sin(theta), torch.cos(theta)], -1)                             # (dy, dx)
    d = torch.tensor(np.array([mic[j] - mic[i] for i, j in PAIRS0]), dtype=torch.float32, device=theta.device)
    tau = (u @ d.T) / C_SOUND                                                            # [A, 3]
    ph = 2 * math.pi * torch.tensor(FREQ, dtype=torch.float32, device=theta.device)[None, :, None] * tau[:, None, :]
    return torch.cat([torch.cos(ph), torch.sin(ph)], 1)


def non_source(mic):
    """IPDnet's non-source target: 2D diffuse coherence J0(k d) for the pairs (0, j), sine part 0 -> [2nf, 3]."""
    d = np.array([np.linalg.norm(mic[j] - mic[i]) for i, j in PAIRS0])
    c = j0(2 * np.pi * FREQ[:, None] * d[None] / C_SOUND)
    return torch.tensor(np.concatenate([c, np.zeros_like(c)], 0), dtype=torch.float32, device=dev)


def targets(th, act, mic, ns):
    """[B, NT2, 2nf, 3, 2]: track 0 = source IPD on active frames, else and track 1 = non-source."""
    B, NT2 = act.shape
    src = ipd_templates(th, mic)[:, None].expand(B, NT2, -1, -1)
    t0 = torch.where(act[..., None, None], src, ns.expand(B, NT2, -1, -1))
    return torch.stack([t0, ns.expand(B, NT2, -1, -1)], -1)


def pit_mse(pred, tgt):
    """Mean square error under the better of the two track orders (last axis), averaged over the batch."""
    a = ((pred - tgt) ** 2).flatten(1).mean(1)
    b = ((pred - tgt.flip(-1)) ** 2).flatten(1).mean(1)
    return torch.minimum(a, b).mean()


GRID360 = torch.arange(360, dtype=torch.float32) * 2 * math.pi / 360 + math.pi / 360
GRID24 = torch.arange(24, dtype=torch.float32) * 2 * math.pi / 24 + math.pi / 24


def decode(pred, mic, ns):
    """pred [B, NT2, 2nf, 3, 2] -> (24-bin spectrum [B, 24] in [0, 1], peak direction [B], raw 360-bin spectrum [B, 360],
    mean length of the decoded IPD vectors [B]: 1 for a clean plane wave, shorter for an average over directions)."""
    dist = ((pred - ns[None, None, ..., None]) ** 2).sum((2, 3))                          # [B, NT2, 2]
    src = torch.gather(pred, 4, dist.argmax(-1)[:, :, None, None, None].expand(*pred.shape[:4], 1))[..., 0]
    nf = src.shape[2] // 2
    vlen = torch.sqrt(src[:, :, :nf] ** 2 + src[:, :, nf:] ** 2).mean((1, 2, 3))
    src = src.flatten(2)                                                                  # [B, NT2, 6nf]
    src = src / (src.norm(dim=-1, keepdim=True) + 1e-12)
    out = []
    for grid in (GRID24, GRID360):
        T = ipd_templates(grid.to(pred.device), mic).flatten(1)
        T = T / T.norm(dim=-1, keepdim=True)
        out.append((src @ T.T).mean(1))                                                   # [B, A]
    p24, p360 = out
    p24 = (p24 - p24.min(1, keepdim=True).values) / (p24.max(1, keepdim=True).values - p24.min(1, keepdim=True).values + 1e-12)
    return p24, GRID360.to(pred.device)[p360.argmax(1)], p360, vlen


def srp(X, mic):
    """SRP-PHAT of the STFT [B, 4, nf, NT], all 6 pairs -> (24-bin spectrum in [0, 1], peak direction, raw 360-bin
    spectrum)."""
    C = torch.stack([(X[:, i] * X[:, j].conj()) / ((X[:, i] * X[:, j].conj()).abs() + 1e-12) for i, j in PAIRS], 1).mean(-1)
    out = []
    for grid in (GRID24, GRID360):
        g = grid.to(X.device)
        u = torch.stack([torch.sin(g), torch.cos(g)], -1)
        d = torch.tensor(np.array([mic[i] - mic[j] for i, j in PAIRS]), dtype=torch.float32, device=X.device)
        tau = (u @ d.T) / C_SOUND                                                        # [A, 6]
        st = torch.exp(-2j * math.pi * torch.tensor(FREQ, device=X.device, dtype=torch.float32)[None, :, None] * tau[:, None, :])
        out.append(torch.einsum("bpf,afp->ba", C, st).real)
    p24, p360 = out
    p24 = (p24 - p24.min(1, keepdim=True).values) / (p24.max(1, keepdim=True).values - p24.min(1, keepdim=True).values + 1e-12)
    return p24, GRID360.to(X.device)[p360.argmax(1)], p360


def h_at(h, th):
    """Spectrum [B, K] at directions th [B], interpolated between bins."""
    K = h.shape[1]
    f = (th % (2 * math.pi)) / (2 * math.pi) * K - 0.5
    i0 = torch.floor(f).long()
    w = f - i0
    b = torch.arange(h.shape[0], device=h.device)
    return h[b, i0 % K] * (1 - w) + h[b, (i0 + 1) % K] * w


def angdiff(a, b):
    """Absolute angle between directions a and b (rad) in degrees, 0..180."""
    return torch.rad2deg(torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs())


# ----------------------------------------------------------------------------- model
def model():
    """IPDnet of the reference code (8 input channels, 2 tracks; causal when FA_ONLINE=1)."""
    sys.path.insert(0, IPDNET_DIR)
    from FixedAarryIPDnet import IPDnet
    return IPDnet(input_size=8, hidden_size=256, max_track=2, is_online=ONLINE).to(dev)


def run_check(store):
    """Clean first-arrival signals of the test receivers: measured IPD against the label template, and SRP-PHAT error."""
    bt = Batches(store, "test", 1)
    its = store.items["test"]
    rows = []
    for a in range(0, len(its), 64):
        sp, b_its, _ = bt.draw(len(its[a:a + 64]), 100.0, its[a:a + 64])
        hf = torch.from_numpy(np.stack([store.fa(it) for it in b_its])).to(dev)
        XF = stft(convolve(sp, hf))
        th = torch.tensor([it["th"] for it in b_its], device=dev)
        meas = torch.stack([(XF[:, j] * XF[:, i].conj()).sum(-1) for i, j in PAIRS0], -1)  # [B, nf, 3]
        meas = meas / (meas.abs() + 1e-12)
        T = ipd_templates(th, store.mic)                                                     # [B, 2nf, 3]
        nf = len(BINS)
        tmpl = torch.complex(T[:, :nf], T[:, nf:])
        agree = (meas * tmpl.conj()).real.mean((1, 2))
        pk = srp(XF, store.mic)[1]
        for it, g, e in zip(b_its, agree.tolist(), angdiff(pk, th).tolist()):
            rows.append((it["los"], it["bends"], g, e))
    for name, sel in (("LOS", lambda r: r[0]), ("1 bend", lambda r: not r[0] and r[1] == 1), ("2+ bends", lambda r: not r[0] and r[1] >= 2)):
        rr = [r for r in rows if sel(r)]
        if rr:
            print(f"check {name:8s} n {len(rr):5d}  IPD agreement with the label template {np.mean([r[2] for r in rr]):.3f}"
                  f"  SRP-PHAT peak error median {np.median([r[3] for r in rr]):.1f} deg", flush=True)


def quick(net, store, ns, bt, sets):
    """Peak error of fixed validation receivers per class at 40 dB -> 'los 4.6/0.89 1bend ...' (median deg / within 15)."""
    bt.rng = np.random.default_rng(6)
    g = torch.Generator(device=dev).manual_seed(7)
    out = []
    with torch.no_grad():
        for c, its in enumerate(sets):
            e = []
            for a in range(0, len(its), 16):
                sp, b_its, snrs = bt.draw(len(its[a:a + 16]), 40.0, its[a:a + 16])
                inp, act, th = make(store, sp, b_its, snrs, g)
                e += angdiff(decode(net(inp), store.mic, ns)[1], th).tolist()
            e = np.array(e)
            out.append(f"{CLASSES[c]} {np.median(e):.1f}/{(e <= 15).mean():.2f}")
    return " ".join(out)


def run_train(store, tag, epochs, steps, run="", mix=None, B=16, init=None, lr=5e-4, gamma=0.975, every=0):
    """`train`: Adam, rate times gamma per epoch; keeps the weights of the lowest loss on 512 fixed validation draws."""
    net = model()
    if init is not None:
        net.load_state_dict(torch.load(f"../runs/{run_name(tag, init)}.pt", map_location=dev)["state"])
    print(f"run {run_name(tag, run)}: {epochs} epochs of {steps} steps, training draws per class "
          + (str(dict(zip(CLASSES, mix))) if mix is not None else "natural")
          + f", start rate {lr:g} x {gamma:g} per epoch" + (f", weights of run {init}" if init is not None else ""), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    ns = non_source(store.mic)
    qr = np.random.default_rng(8)
    qsets = [[v[int(i)] for i in qr.choice(len(v), min(160, len(v)), replace=False)]
             for v in ([it for it in store.items["val"] if cls_of(it) == c] for c in range(3))]
    tr, va = Batches(store, "train", 0, mix), Batches(store, "val", 1)
    g = torch.Generator(device=dev).manual_seed(0)
    gv = torch.Generator(device=dev)
    val_its = [store.items["val"][i] for i in np.random.default_rng(2).integers(len(store.items["val"]), size=512)]
    val_snr = np.random.default_rng(3).uniform(*SNR_TRAIN, 512)
    best, path = float("inf"), f"../runs/{run_name(tag, run)}.pt"
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for st in range(steps):
            sp, its, snrs = tr.draw(B)
            inp, act, th = make(store, sp, its, snrs, g)
            loss = pit_mse(net(inp), targets(th, act, store.mic, ns))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        net.eval()
        va.rng = np.random.default_rng(4)
        gv.manual_seed(5)
        vl = 0.0
        with torch.no_grad():
            for a in range(0, 512, B):
                sp, its, _ = va.draw(B, None, val_its[a:a + B])
                inp, act, th = make(store, sp, its, val_snr[a:a + B], gv)
                vl += float(pit_mse(net(inp), targets(th, act, store.mic, ns))) * len(its)
        vl /= 512
        if vl < best:
            best = vl
            torch.save(dict(state=net.state_dict(), epoch=ep, val=vl, tag=tag, run=run, mix=mix), path)
        print(f"epoch {ep + 1}/{epochs} train {tot / steps:.4f} val {vl:.4f} best {best:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if every and (ep + 1) % every == 0:
            print("  val 40 dB " + quick(net, store, ns, va, qsets), flush=True)


def run_eval(store, tag, run=""):
    """`eval`: IPDnet and SRP-PHAT on every validation and test receiver at each SNR of SNR_EVAL."""
    name = run_name(tag, run)
    net = model()
    ck = torch.load(f"../runs/{name}.pt", map_location=dev)
    net.load_state_dict(ck["state"])
    net.eval()
    ns = non_source(store.mic)
    res = []
    arr = {k: [] for k in ("split", "snr", "s", "k", "cls", "th", "vlen", "spec_ipd", "spec_srp")}
    t0 = time.time()
    with torch.no_grad():
        for si, split in enumerate(("val", "test")):
            its = store.items[split]
            for snr in SNR_EVAL:
                off = 5000 * (split == "val")              # the test draws keep the seeds of the first evaluation
                bt = Batches(store, split, 10 + snr + off)
                g = torch.Generator(device=dev).manual_seed(20 + snr + off)
                for a in range(0, len(its), 16):          # the batch of the validation in run_train (32 ran out of memory)
                    sp, b_its, snrs = bt.draw(len(its[a:a + 16]), float(snr), its[a:a + 16])
                    inp, act, th = make(store, sp, b_its, snrs, g)
                    h_n, pk_n, s_n, vl = decode(net(inp), store.mic, ns)
                    X = torch.complex(inp[:, :4], inp[:, 4:])
                    h_s, pk_s, s_s = srp(X, store.mic)
                    arr["split"] += [si] * len(b_its)
                    arr["snr"] += [snr] * len(b_its)
                    arr["s"] += [it["s"] for it in b_its]
                    arr["k"] += [it["k"] for it in b_its]
                    arr["cls"] += [cls_of(it) for it in b_its]
                    arr["th"].append(th.cpu().numpy())
                    arr["vlen"].append(vl.cpu().numpy())
                    arr["spec_ipd"].append(s_n.cpu().numpy().astype(np.float16))
                    arr["spec_srp"].append(s_s.cpu().numpy().astype(np.float16))
                    if split != "test":
                        continue
                    for m, h, pk in (("ipdnet", h_n, pk_n), ("srp", h_s, pk_s)):
                        sc = (1 - h_at(h, th)).tolist()
                        e = angdiff(pk, th).tolist()
                        for it, sv, ev in zip(b_its, sc, e):
                            res.append(dict(method=m, snr=snr, los=it["los"], bends=it["bends"], s=sv, err=ev))
                print(f"eval {split} snr {snr}: {len(its)} receivers ({time.time() - t0:.0f}s)", flush=True)
    np.savez(f"../runs/{name}_eval.npz", split_names=np.array(["val", "test"]), class_names=np.array(CLASSES),
             **{k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in arr.items()})
    out = {"tag": tag, "run": run, "mix": ck.get("mix"), "checkpoint_epoch": ck["epoch"], "val_loss": ck["val"], "groups": {}}
    groups = {"all": lambda r: True, "los": lambda r: r["los"], "nlos_1bend": lambda r: not r["los"] and r["bends"] == 1,
              "nlos_2plus": lambda r: not r["los"] and r["bends"] >= 2}
    for gname, sel in groups.items():
        for m in ("ipdnet", "srp"):
            for snr in SNR_EVAL:
                rr = [r for r in res if r["method"] == m and r["snr"] == snr and sel(r)]
                if not rr:
                    continue
                e, sc = np.array([r["err"] for r in rr]), np.array([r["s"] for r in rr])
                out["groups"].setdefault(gname, {}).setdefault(m, {})[f"snr{snr}"] = dict(
                    n=len(rr), err_median=round(float(np.median(e)), 2), within15=round(float((e <= 15).mean()), 4),
                    score=round(float(sc.mean()), 4), miss=round(float((sc > MISS).mean()), 4))
    json.dump(out, open(f"../runs/{name}_eval.json", "w"), indent=1)
    for gname, d in out["groups"].items():
        for m, v in d.items():
            print(gname, m, " ".join(f"{k}: err {x['err_median']:.1f} w15 {x['within15']:.2f} miss {x['miss']:.2f}"
                                     for k, x in v.items()))
    print(f"saved ../runs/{name}_eval.json and _eval.npz", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "train", "eval"])
    ap.add_argument("--tag", default="2d_wide_m20")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--run", default="")
    ap.add_argument("--mix", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.975)
    ap.add_argument("--every", type=int, default=0)
    a = ap.parse_args()
    mix = None
    if a.mix:
        mix = [float(x) for x in a.mix.split(",")]
        assert len(mix) == 3 and abs(sum(mix) - 1) < 1e-6, "--mix: three shares (line of sight, one bend, 2+ bends) summing to 1"
    st = Store(a.tag)
    if a.mode == "check":
        run_check(st)
    elif a.mode == "train":
        run_train(st, a.tag, a.epochs, a.steps, a.run, mix, init=a.init, lr=a.lr, gamma=a.gamma, every=a.every)
    else:
        run_eval(st, a.tag, a.run)
