"""A dry vocal for the lipsync models (the picture's guide only; the film keeps the song).

The models follow real audio better than words they are told to say, so a sung shot's take is driven by the isolated
vocal. But the Demucs vocal stem is the voice with its room: between sung words it is only ~3 dB quieter than the words
(median over the sung shots of one film; some louder in the gaps), and never below -25..-40 dB - reverb tails, echoes
and doubles. A model hearing sound in every gap keeps the mouth moving.

Two steps, plain signal processing (no downloaded model):
  1. late reverb removed by spectral subtraction (Lebart et al.: the late reverb's power at t is the power at t - Td,
     decayed by the room's T60; subtract it, floor -18 dB);
  2. a downward expander on what is left: anything more than 20 dB under the line's running peak (0.6 s window) is
     pushed down 3:1, fast attack, 60 ms release - the gaps become near-silence, the words keep their shape.

  python -m filmkit.audio.dryvox <in.wav> <out.wav> [--t60 1.2]
  python -m filmkit.audio.dryvox --shots ID,ID,... [--t60 1.2]
        each shot's audio/vocal/<ID>_vocal.wav -> audio/vocal_dry/<ID>_vocal.wav

Needs numpy, scipy and soundfile (ComfyUI's Python has them: COMFY_PYTHON). --shots also prints, per shot, how far
below the sung words the gaps sit before and after, from the song's word timings (FILMKIT_WORDS, listen.py's words).
"""
import argparse
import json

import numpy as np

from filmkit import boardio, config


def dry(x, sr, t60=1.2, td=0.05, floor_db=-18.0, exp_thr=-20.0, ratio=3.0):
    from scipy.signal import istft, stft
    mono = x.ndim == 1
    X = x[:, None] if mono else x
    nper, hop = 2048, 256
    out = []
    for ch in range(X.shape[1]):
        f, t, Z = stft(X[:, ch], sr, nperseg=nper, noverlap=nper - hop)
        P = np.abs(Z) ** 2
        Ps = np.copy(P)                                  # smoothed power, one-pole over frames
        a = 0.6
        for i in range(1, P.shape[1]):
            Ps[:, i] = a * Ps[:, i - 1] + (1 - a) * P[:, i]
        d = max(1, int(round(td * sr / hop)))
        delta = 3 * np.log(10) / t60
        R = np.zeros_like(P)
        R[:, d:] = np.exp(-2 * delta * td) * Ps[:, :-d]
        g = np.maximum(1 - R / (P + 1e-12), 10 ** (floor_db / 10))
        g = np.sqrt(g)                                   # power gain -> amplitude gain
        _, y = istft(Z * g, sr, nperseg=nper, noverlap=nper - hop)
        out.append(y[: len(X)])
    Y = np.stack(out, 1)
    # downward expander on the broadband level, against the running peak
    k = int(0.01 * sr)
    lev = 10 * np.log10(np.convolve((Y ** 2).mean(1), np.ones(k) / k, "same") + 1e-12)
    w = int(0.6 * sr) // k
    lv = lev[::k]
    peak = np.array([lv[max(0, i - w):i + w + 1].max() for i in range(len(lv))])
    under = np.minimum(0, (lv - peak) - exp_thr)        # dB below the threshold (negative)
    gdb = under * (ratio - 1)                            # extra reduction
    rel = np.exp(-1 / (0.06 * sr / k))
    sm = np.copy(gdb)
    for i in range(1, len(sm)):                          # fast attack (down at once), 60 ms release (up slowly)
        sm[i] = gdb[i] if gdb[i] < sm[i - 1] else rel * sm[i - 1] + (1 - rel) * gdb[i]
    gain = np.repeat(10 ** (sm / 20), k)[: len(Y)]
    gain = np.pad(gain, (0, len(Y) - len(gain)), mode="edge")
    Y = Y * gain[:, None]
    Y *= (np.abs(X).max() + 1e-9) / (np.abs(Y).max() + 1e-9)   # same peak as the input
    return Y[:, 0] if mono else Y


def report(x, y, sr, name, a, z):
    """Sung vs between-words level, before and after (word times from the song's words file)."""
    wf = config.get().words_file
    if not wf.is_file():
        return
    w = json.loads(wf.read_text(encoding="utf-8"))
    words = w.get("words") if isinstance(w, dict) else w
    inw = np.zeros(len(x), bool)
    for q in words:
        if q["t1"] > a and q["t0"] < z:
            inw[max(0, int((q["t0"] - a) * sr)):max(0, int((q["t1"] - a) * sr))] = True

    def db(v):
        return 10 * np.log10(np.mean(v ** 2) + 1e-12)
    xm, ym = (x.mean(1) if x.ndim > 1 else x), (y.mean(1) if y.ndim > 1 else y)
    if inw.any() and (~inw).any():
        print(f"{name}: between words vs sung  before {db(xm[~inw]) - db(xm[inw]):+5.1f} dB   "
              f"after {db(ym[~inw]) - db(ym[inw]):+5.1f} dB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--shots", help="shot ids: their voice files on the board, made dry")
    ap.add_argument("--t60", type=float, default=1.2, help="the room's reverb time, seconds")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    import soundfile as sf
    if a.shots:
        shots = boardio.by_id()
        out = cfg.audio / "vocal_dry"
        out.mkdir(parents=True, exist_ok=True)
        for sid in boardio.ids(a.shots):
            s = shots[sid]
            x, sr = sf.read(str(cfg.vocal_dir / f"{sid}_vocal.wav"), always_2d=False)
            y = dry(x, sr, a.t60)
            sf.write(str(out / f"{sid}_vocal.wav"), y, sr)
            report(x, y, sr, sid, *boardio.span(s))
    else:
        if not (a.inp and a.out):
            ap.error("give <in.wav> <out.wav>, or --shots")
        x, sr = sf.read(a.inp, always_2d=False)
        sf.write(a.out, dry(x, sr, a.t60), sr)


if __name__ == "__main__":
    main()
