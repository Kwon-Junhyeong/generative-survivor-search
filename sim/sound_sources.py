"""Source-signal manifest of the acoustic model: lists the recordings by role and split for am_joint.py (Sounds), which
reads the ESC-50 and Noise92 entries from it (speech comes from the LibriSpeech pool of fa_ipd_proto.py). The roles
and the mixing rule were decided with the user.

Roles:
  target            speech (LibriSpeech) and disaster sounds (ESC-50 TARGET_ESC: knocking, a crying baby, coughing,
                    clapping; their fundamentals and harmonics lie inside the simulated band, unlike high-pitched alarms
                    and whistles near 3 kHz, which are left out)
  interferer_other  sounds of another kind: ESC-50 OTHER_ESC (machines, vehicles, sirens, water, fire, weather, ...)
                    and Noise92 OTHER_N92
  interferer_same   sounds of the same kind as speech: LibriSpeech speech of other speakers and Noise92 babble
Mixing rule of the training data (applied in am_joint.py, Scenes.plan): target speech and disaster sounds half each;
an interferer of another kind in about three quarters of the scenes with an interferer and of the same kind in the rest
(the evaluation reports the two cases separately, the other-kind case being the main condition).
Splits: LibriSpeech by subset (train-clean-100 / dev-clean / test-clean); ESC-50 by its folds (1-3 train, 4 val, 5 test,
so no recording is shared between splits); Noise92 by time (first 70 % train, next 15 % val, last 15 % test).

usage: python3 sound_sources.py  -> ../data_ts/sound_manifest.json (entries: role, kind, split, path, sample rate,
       start and end in seconds)
"""
import csv, glob, json, os
import soundfile as sf

ROOT = os.environ.get("AUDIO_ROOT", os.path.expanduser("~/data"))
LIBRI = f"{ROOT}/source_audio/LibriSpeech"
ESC = f"{ROOT}/ESC-50-master"
N92 = f"{ROOT}/source_audio/NoiSig/noise92"
TARGET_ESC = ["door_wood_knock", "crying_baby", "coughing", "clapping"]
OTHER_ESC = ["engine", "chainsaw", "hand_saw", "siren", "helicopter", "airplane", "train", "car_horn", "vacuum_cleaner",
             "washing_machine", "toilet_flush", "rain", "pouring_water", "water_drops", "sea_waves", "crackling_fire",
             "wind", "thunderstorm", "glass_breaking", "door_wood_creaks", "footsteps", "clock_alarm", "clock_tick",
             "church_bells", "fireworks", "keyboard_typing"]
OTHER_N92 = ["factory1", "factory2", "f16", "leopard", "machinegun", "tank", "volvo", "pink", "white"]
SAME_N92 = ["babble"]
LIBRI_SPLIT = {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}
ESC_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
N92_SPLIT = [("train", 0.0, 0.70), ("val", 0.70, 0.85), ("test", 0.85, 1.0)]


def main():
    out = []
    for split, sub in LIBRI_SPLIT.items():
        for f in sorted(glob.glob(f"{LIBRI}/{sub}/**/*.flac", recursive=True)):
            for role in ("target", "interferer_same"):
                out.append(dict(role=role, kind="speech", split=split, path=f, sr=16000, start=0.0, end=None))
    for r in csv.DictReader(open(f"{ESC}/meta/esc50.csv")):
        role = "target" if r["category"] in TARGET_ESC else "interferer_other" if r["category"] in OTHER_ESC else None
        if role:
            out.append(dict(role=role, kind=r["category"], split=ESC_SPLIT[int(r["fold"])], path=f"{ESC}/audio/{r['filename']}",
                            sr=44100, start=0.0, end=None))
    for name in OTHER_N92 + SAME_N92:
        info = sf.info(f"{N92}/{name}.wav")
        role = "interferer_same" if name in SAME_N92 else "interferer_other"
        for split, a, b in N92_SPLIT:
            out.append(dict(role=role, kind=f"noise92_{name}", split=split, path=f"{N92}/{name}.wav", sr=info.samplerate,
                            start=round(a * info.duration, 3), end=round(b * info.duration, 3)))
    os.makedirs("../data_ts", exist_ok=True)
    json.dump(dict(target_esc=TARGET_ESC, other_esc=OTHER_ESC, other_n92=OTHER_N92, same_n92=SAME_N92, entries=out),
              open("../data_ts/sound_manifest.json", "w"), indent=0)
    for role in ("target", "interferer_other", "interferer_same"):
        for split in ("train", "val", "test"):
            e = [x for x in out if x["role"] == role and x["split"] == split]
            kinds = sorted(set(x["kind"] for x in e))
            print(f"{role:17s} {split:5s} {len(e):6d} entries, {len(kinds)} kinds")
    print("saved ../data_ts/sound_manifest.json")


if __name__ == "__main__":
    main()
