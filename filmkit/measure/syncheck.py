"""Is the mouth in sync with the voice? A take measured against its own sound.

  python -m filmkit.measure.syncheck [IDs] [--all-takes] [--json out.json]      (ComfyUI's Python: COMFY_PYTHON, CPU)

For each lipsync take (default: every sung shot's newest take): the mouth's opening per frame (InsightFace 106 points,
the lip points 52-71: their height over the eye distance) against the loudness of the take's own audio per frame, cut
to the part with the voice in it. The two are compared at every offset from -0.5 s to +0.5 s; the best offset says how
far the mouth runs behind (+) or ahead of (-) the voice, and the match there (0-1) says how well the mouth follows the
voice at all. A mouth that follows at a constant offset can be shifted; one that does not follow needs a new take.
This is a measurement, not an ear: the director's ear decides.

measure/syncnet.py measures the same thing with SyncNet (the measure lipsync papers report); measure/syncfilm.py and
measure/syncfilm_sn.py measure what the film shows rather than the raw take. mouthrow.py, mouthspec.py, lipends.py and
syncfilm.py use this module's mouth() and zs().
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config

FPS = 24
MAXLAG = 12


def film_path():
    """The assembled cut the film measures read by default: <out>/cut/<board>_cut.mp4 (edit/cut.py writes it)."""
    cfg = config.get()
    return cfg.cut / f"{cfg.board}_cut.mp4"


def loudness(path, n, fps=FPS):
    """Loudness in dB of a clip's audio per film frame, for n frames."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le",
                          "-"], capture_output=True).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    hop = 16000 // fps
    e = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) if i * hop < len(x) else 0.0 for i in range(n)])
    return 20 * np.log10(e + 1e-4)                       # dB: a quiet consonant still counts


def lip_opening(fc):
    """How far one face's mouth is open: lip height (106-point landmarks 52-71) over the eye distance."""
    L = fc.landmark_2d_106
    k = fc.kps
    lips = L[52:72]
    return (lips[:, 1].max() - lips[:, 1].min()) / max(1.0, float(np.hypot(*(k[1] - k[0]))))


def mouth(app, path):
    """Mouth opening per frame of a clip (the biggest face), gaps filled in; all NaN when no face is ever found."""
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs = app.get(f)
        if not fs:
            out.append(np.nan)
            continue
        fc = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        out.append(lip_opening(fc))
    cap.release()
    m = np.array(out)
    if np.isnan(m).all():
        return m
    idx = np.arange(len(m))
    good = ~np.isnan(m)
    m[~good] = np.interp(idx[~good], idx[good], m[good])
    return m


def zs(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-6 else v * 0


def best_lag(m, e):
    """Positive lag = the mouth runs behind the voice by that many frames. (lag, match there, match at 0) or None."""
    voiced = e > (e.max() - 30)
    idx = np.nonzero(voiced)[0]
    if len(idx) < 12:
        return None
    a, b = max(idx[0] - 6, MAXLAG), min(idx[-1] + 6, len(m) - MAXLAG)
    if b - a < 12:
        return None
    ee = zs(e[a:b])
    res = {}
    for lag in range(-MAXLAG, MAXLAG + 1):
        mm = zs(m[a + lag:b + lag])
        res[lag] = float(np.mean(ee * mm))
    lag = max(res, key=res.get)
    return lag, res[lag], res[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", help="shot ids, comma separated (default: every sung shot)")
    ap.add_argument("--all-takes", action="store_true")
    ap.add_argument("--json")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    want = set(boardio.ids(a.ids)) or None
    rows = []
    for s in boardio.shots():
        if not boardio.is_sung(s) or (want and s["id"] not in want):
            continue
        takes = [t for t in s.get("takes") or [] if t["path"].endswith(".mp4") and not boardio.is_edit(t)]
        for t in (takes if a.all_takes else takes[-1:]):
            p = cfg.at_root(t["path"])
            m = mouth(app, p)
            if np.isnan(m).all():
                print(f"{s['id']:7} {p.name[:44]:44} no face")
                continue
            e = loudness(p, len(m))
            r = best_lag(m, e)
            if r is None:
                print(f"{s['id']:7} {p.name[:44]:44} too short to tell")
                continue
            lag, peak, at0 = r
            verdict = "follows" if peak >= 0.45 else ("weak" if peak >= 0.25 else "does not follow")
            print(f"{s['id']:7} {p.name[:44]:44} mouth {'behind' if lag > 0 else 'ahead of' if lag < 0 else 'on'} the "
                  f"voice by {abs(lag) / FPS:.2f}s  match {peak:.2f} (at 0: {at0:.2f})  {verdict}")
            rows.append({"id": s["id"], "take": t["path"], "lag_frames": lag, "match": round(peak, 3),
                         "match_at_0": round(at0, 3)})
            sys.stdout.flush()
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
