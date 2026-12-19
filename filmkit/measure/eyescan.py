"""Where does a singer shut their eyes for longer than a blink, and on which word?

  python -m filmkit.measure.eyescan [IDs...] [--all] [--min 6]      (COMFY_PYTHON: insightface, CPU;
                                                                     CUDA_VISIBLE_DEVICES="" keeps the card free)

Reads each lipsync shot's clip as the edit uses it (cut/post/<ID>.mp4, else cut/shots/<ID>.mp4), finds the biggest
face in every frame and measures how open the eyes are (height of the eye outline over its width, InsightFace's 106
points). A stretch of --min frames or more (6 = a quarter second; a blink is 3 to 5) under 60% of the clip's own open
value is listed with its song time and the words sung under it (the words file from audio/listen.py). Picked shots
only with --all.

Why: the line the whole film was about went out with the singer's eyes shut from the middle of a word to the cut,
13 frames, in a shot where the board says the singer holds our eyes. Three takes with the same seed did it, and on a
contact sheet of six frames it passed twice. A sheet cannot show it; this can. A face that is small, in profile or lit
from below can read as shut: look at each stretch it names.
"""
import argparse
import json
import sys

import cv2
import numpy as np

from filmkit import boardio, config

EYE_L, EYE_R = list(range(33, 43)), list(range(87, 97))


def ratio(p):
    return float((p[:, 1].max() - p[:, 1].min()) / max(p[:, 0].max() - p[:, 0].min(), 1e-6))


def openness(app, path):
    """Eye openness per frame of a clip (NaN where no face)."""
    cap = cv2.VideoCapture(str(path))
    e = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs = app.get(f)
        if not fs:
            e.append(np.nan)
            continue
        r = max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
        e.append((ratio(r.landmark_2d_106[EYE_L]) + ratio(r.landmark_2d_106[EYE_R])) / 2)
    cap.release()
    return np.array(e, float)


def shut_runs(e, min_frames):
    """(first, last) frame of every stretch of min_frames or more under 60% of the clip's own open value."""
    n = len(e)
    open_ = float(np.nanpercentile(e, 85))
    shut = e < 0.6 * open_
    runs = []
    i = 0
    while i < n:
        if shut[i]:
            j = i
            while j + 1 < n and shut[j + 1]:
                j += 1
            if j - i + 1 >= min_frames:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true", help="picked shots too")
    ap.add_argument("--min", type=int, default=6)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    words = json.loads(cfg.words_file.read_text(encoding="utf-8")) if cfg.words_file.is_file() else []
    want = set(boardio.ids(a.ids))
    found = 0
    for s in boardio.shots():
        if want and s["id"] not in want:
            continue
        if not want and (not boardio.is_sung(s) or (boardio.is_picked(s) and not a.all)):
            continue
        p = cfg.post / f"{s['id']}.mp4"
        if not p.is_file():
            p = cfg.cut / "shots" / f"{s['id']}.mp4"
        if not p.is_file():
            continue
        e = openness(app, p)
        n = len(e)
        status = s.get("status", "")
        if n == 0 or np.isnan(e).all():
            print(f"{s['id']:7} {status:9} no face found")
            continue
        note = ""
        for i, j in shut_runs(e, a.min):
            t0, t1 = s["song_in"] + i / fps, s["song_in"] + (j + 1) / fps
            w = " ".join(x["w"] for x in words if x["t1"] > t0 and x["t0"] < t1)
            note += (f"  shut {j - i + 1} frames ({t0:.2f}-{t1:.2f} s{', to the cut' if j == n - 1 else ''}) "
                     f"on: {w or '(no words)'};")
            found += 1
        print(f"{s['id']:7} {status:9} {n:3} frames, face in {int((~np.isnan(e)).sum())}:"
              f"{note or '  eyes open throughout (blinks only)'}", flush=True)
    print(found, "long closure(s)")


if __name__ == "__main__":
    sys.exit(main())
