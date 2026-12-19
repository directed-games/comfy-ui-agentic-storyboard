"""The first and last half second of every sung shot: is the mouth doing what the voice is doing?

  python -m filmkit.measure.lipends [ID,ID...] [--film <cut.mp4>] [--json <out>/cut/lipends.json]
  (COMFY_PYTHON: insightface, CPU)

Two faults SyncNet cannot see (it scores the middle of a line and one constant offset), both found by watching:
  HEAD  the lips move, or hang open, while there is no voice yet (a mouth that moves before the first sung word; one
        shot held its mouth open for 0.8 s before the first word).
  TAIL  the note is still held at the cut and the mouth has already shut (the last word of a line looked out of sync).
        Cause: the lipsync model was given a voice file that STOPS at the cut, followed by silence; it draws the mouth
        early, so it closes for that silence before the shot is over. A line that runs on past the cut must be rendered
        from a voice file that runs on past it too (audio/voxrun.py).

For each sung shot it reads the clip the film uses (cut/post/<ID>.mp4, else cut/shots/<ID>.mp4, else the film's own
frames), measures how far the mouth is open on every frame (lip height over eye distance, InsightFace) and how loud
the isolated voice is in the vowel band, and prints both ends. Voice is "on" above 30% of the shot's own loud level,
"off" below 12%; the mouth is "open" above 45% of its own range in the shot and "shut" below 25%.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.measure import syncheck as sc


def voice(t0, t1, sr=16000, fps=24):
    """Loudness of the sung voice (200-3500 Hz), one value a film frame, from t0 to t1."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t0):.4f}", "-t", f"{t1 - t0:.4f}", "-i",
                          str(config.get().vocals), "-ac", "1", "-ar", str(sr), "-af", "highpass=f=200,lowpass=f=3500",
                          "-f", "f32le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.float32)
    hop = sr // fps
    n = len(a) // hop
    return np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


def opening(app, frames):
    out = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        fs = app.get(f) if f is not None else []
        if not fs:
            continue
        fc = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        out[i] = sc.lip_opening(fc)
    return out


def ends(m, v, tail, n, fps):
    """The head and tail verdicts of one shot: mouth curve m, voice v (n frames), the voice after the cut."""
    idx = np.arange(n)
    m = np.interp(idx, idx[np.isfinite(m)], m[np.isfinite(m)])
    lo, hi = np.percentile(m, 5), np.percentile(m, 95)
    mo = np.clip((m - lo) / max(1e-6, hi - lo), 0, 1)                 # 0 shut .. 1 as wide as it gets in this shot
    loud = np.percentile(v, 90)
    vo = v / max(1e-9, loud)
    # head: frames before the voice first comes on, and how open the mouth is there
    on = np.nonzero(vo > 0.30)[0]
    first = int(on[0]) if len(on) else n
    quiet = np.nonzero(vo[:first] < 0.12)[0]
    head_open = float(mo[quiet].max()) if len(quiet) >= 6 else 0.0
    head_move = float(mo[quiet].max() - mo[quiet].min()) if len(quiet) >= 6 else 0.0
    head = len(quiet) >= 6 and (head_open > 0.45 or head_move > 0.35)
    # tail: the voice is still on over the last 6 frames (and after the cut), the mouth has shut
    end_voice = float(vo[-6:].mean())
    after = float((tail / max(1e-9, loud)).mean()) if len(tail) else 0.0
    end_mouth = float(mo[-5:].mean())
    shut_at = n
    for i in range(n - 1, -1, -1):
        if mo[i] > 0.25:
            shut_at = i + 1
            break
    tail_bad = end_voice > 0.30 and end_mouth < 0.25
    flag = " ".join(x for x in ("HEAD" if head else "", "TAIL" if tail_bad else "") if x) or "ok"
    return {"face": True, "flag": flag, "voice_on": round(first / fps, 3), "head_open": round(head_open, 2),
            "head_move": round(head_move, 2), "silence_before": round(len(quiet) / fps, 3),
            "end_voice": round(end_voice, 2), "voice_after": round(after, 2), "end_mouth": round(end_mouth, 2),
            "shut_last": round((n - shut_at) / fps, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="")
    ap.add_argument("--film", help="the assembled cut (default <out>/cut/<board>_cut.mp4)")
    ap.add_argument("--json", help="default <out>/cut/lipends.json")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    want = boardio.ids(a.ids)
    film = Path(a.film) if a.film else sc.film_path()
    rows = {}
    for s in boardio.shots():
        if not boardio.is_sung(s) or (want and s["id"] not in want):
            continue
        sid = s["id"]
        f0, f1 = round(s["song_in"] * fps), round(s["song_out"] * fps)
        n = f1 - f0
        src, at = next(((p, 0) for p in (cfg.post / f"{sid}.mp4", cfg.cut / "shots" / f"{sid}.mp4") if p.is_file()),
                       (film, f0))
        cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_POS_FRAMES, at)
        fr = []
        for _ in range(n):
            ok, f = cap.read()
            fr.append(f if ok else None)
        cap.release()
        m = opening(app, fr)
        if np.isfinite(m).sum() < max(6, n // 2):
            print(f"{sid:7} no face to read")
            rows[sid] = {"face": False}
            continue
        v = voice(f0 / fps, f1 / fps + 0.75, fps=fps)
        tail = v[n:n + int(0.75 * fps)]                                   # the voice AFTER the cut, 0.75 s
        r = ends(m, v[:n], tail, n, fps)
        r["clip"] = src.name
        rows[sid] = r
        shut = "" if not r["shut_last"] else f", shut for the last {r['shut_last']:.2f} s"
        print(f"{sid:7} {s.get('status', ''):8} {r['flag']:9} | head: voice on from {r['voice_on']:.2f} s, mouth up to "
              f"{r['head_open']:.2f} open and moving {r['head_move']:.2f} in the {r['silence_before']:.2f} s "
              f"of silence "
              f"before | tail: voice {r['end_voice']:.2f} at the cut ({r['voice_after']:.2f} after it), mouth "
              f"{r['end_mouth']:.2f}{shut}", flush=True)
    out = Path(a.json or cfg.cut / "lipends.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
