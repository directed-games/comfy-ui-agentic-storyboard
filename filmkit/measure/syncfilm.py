"""The singer's mouth against the voice, shot by shot, AS THE FILM PLAYS IT - from the mouth's opening, without SyncNet.

  python -m filmkit.measure.syncfilm [IDs] [--film <cut.mp4>] [--json <out>/cut/syncfilm.json] [--kinds LS]
  (ComfyUI's Python: COMFY_PYTHON - insightface. CPU.)

syncheck.py measures a take against the take's own sound. This measures what is on screen: for every sung shot the
frames the film shows at that shot's place in the song, against the isolated voice at the same place in the song
(the stems' vocals.wav), at every offset from -0.6 s to +0.6 s. So it also catches a clip that was built from the
wrong second of its take, and a slot that starts before the word does.
  lag     how far the mouth runs behind (+) or ahead of (-) the voice, where the two agree best
  match   how well they agree there (0-1), and at no offset at all
It also writes, per shot, the whole match curve, the face's height in pixels, how much the mouth moves and how much of
the shot the voice is quiet - the numbers that say WHY a shot cannot be measured (a small face, a held note).

A clear lag with a fair match is fixed in the edit: the same take, read that much later (mouth ahead) or earlier
(mouth behind) - never a new render (measure/lipshift.py). A poor match at every offset is a take that does not follow:
new take. A measured lag is checked by eye against a picture of the sound (measure/mouthspec.py) before it is used.
measure/syncfilm_sn.py is the SyncNet version of this measure (needs torch and the SyncNet weights) and is the one
lipshift.py plans from; this one needs neither and gives the curve.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.measure import syncheck as sc

MAXLAG = 15


def voice(t0, n, fps=24):
    """Loudness of the voice per film frame, in dB, for n frames from song time t0 (silence before 0)."""
    pad = max(0.0, -t0)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.4f}", "-t", f"{n / fps + 0.1:.4f}", "-i",
                          str(config.get().vocals), "-ac", "1", "-ar", "16000", "-af", "highpass=f=150,lowpass=f=5000",
                          "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(pcm, np.float32)
    x = np.concatenate([np.zeros(int(pad * 16000), np.float32), x])
    hop = 16000 / fps
    e = np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2)) if int((i + 1) * hop) <= len(x) else 0.0
                  for i in range(n)])
    return 20 * np.log10(e + 1e-4)


def mouth_of(app, cap, f0, n):
    """Mouth opening for n frames of an open clip from frame f0; (curve, share of frames with a face, face height)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out, size = [], []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            out.append(np.nan)
            size.append(0)
            continue
        fs = app.get(f)
        if not fs:
            out.append(np.nan)
            size.append(0)
            continue
        fc = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        out.append(sc.lip_opening(fc))
        size.append(float(fc.bbox[3] - fc.bbox[1]))
    m = np.array(out)
    seen = float((~np.isnan(m)).mean())
    if seen > 0:
        idx = np.arange(len(m))
        good = ~np.isnan(m)
        m[~good] = np.interp(idx[~good], idx[good], m[good])
    return m, seen, float(np.mean([s for s in size if s]) if any(size) else 0)


def lags(m, e):
    """m: mouth for the shot's n frames. e: voice for n + 2*MAXLAG frames, starting MAXLAG before the shot.
    Positive lag = the mouth runs behind the voice by that many frames."""
    n = len(m)
    mm = sc.zs(m)
    res = {}
    for lag in range(-MAXLAG, MAXLAG + 1):
        ee = e[MAXLAG - lag:MAXLAG - lag + n]             # the voice of `lag` frames ago, against the mouth now
        res[lag] = float(np.mean(sc.zs(ee) * mm))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?")
    ap.add_argument("--film", help="the assembled cut (default <out>/cut/<board>_cut.mp4)")
    ap.add_argument("--json", help="default <out>/cut/syncfilm.json")
    ap.add_argument("--kinds", default=boardio.SUNG, help="shot kinds to measure when no ids are given")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    want = set(boardio.ids(a.ids)) or None
    cap = cv2.VideoCapture(a.film or str(sc.film_path()))
    rows = {}
    for s in boardio.shots():
        if (want and s["id"] not in want) or (not want and s.get("kind") not in a.kinds.split(",")):
            continue
        f0, f1 = round(s["song_in"] * fps), round(s["song_out"] * fps)
        n = f1 - f0
        status = s.get("status", "")
        m, seen, tall = mouth_of(app, cap, f0, n)
        if seen < 0.5:
            print(f"{s['id']:7} {status:8} no face to read ({seen:.0%} of frames)")
            continue
        e = voice(f0 / fps - MAXLAG / fps, n + 2 * MAXLAG, fps)
        res = lags(m, e)
        lag = max(res, key=res.get)
        quiet = float((e[MAXLAG:MAXLAG + n] < e.max() - 25).mean())
        verdict = "follows" if res[lag] >= 0.45 else ("weak" if res[lag] >= 0.25 else "does not follow")
        rows[s["id"]] = {"status": status, "lag_frames": lag, "match": round(res[lag], 2),
                         "match_at_0": round(res[0], 2), "face_px": round(tall),
                         "mouth_std": round(float(np.std(m)), 4),
                         "voice_quiet_share": round(quiet, 2), "curve": {str(k): round(v, 2) for k, v in res.items()},
                         "lyric": s.get("lyric")}
        how = "on the voice" if lag == 0 else (f"{'behind' if lag > 0 else 'ahead of'} the voice by {abs(lag)} fr "
                                               f"({abs(lag) / fps:.2f} s)")
        print(f"{s['id']:7} {status:8} mouth {how:38} match {res[lag]:.2f} (as cut: {res[0]:.2f})  {verdict:15} "
              f"face {tall:3.0f} px", flush=True)
    cap.release()
    out = Path(a.json or cfg.cut / "syncfilm.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
