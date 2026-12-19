"""A passer-by who crosses the lens late in a take, laid over an earlier stretch of the same take.

  python -m filmkit.layers.passby <take> --parts "<sec>:<frames>[:<speed>]" ... --pass <first frame>,<last frame>
        (--shot ID | --out FILE) [--roto <file.json>] [--size 1280x720]

The take does everything asked, but at its own slow pace: the look, the turn away, a long walk into the crowd, and
only then the dark shoulder that crosses the lens and closes the shot. The shot is too short for the walk. Speeding
a calm walk up shows; cutting the walk leaves no shoulder. So the shoulder is lifted off its own frames and laid over
the earlier ones. Same take, same lens, same light: it is the take's own passer-by, arriving sooner.

  parts: the shot, as timing/seq writes them (nearest frame when sped up); the passer-by's frames (--pass, frames of the
         take) are laid, at their own speed, over the END of the shot.
  roto:  {"right": {"<take frame>": [x at the top, at 1/4, 1/2, 3/4, the bottom of the picture], ...},
          "left": {...} (where the mass begins, once it has moved on; left out = from the frame's edge),
          "bias": -0.015 (pull the edge that far into the mass), "soft": 14 (pixels of blur on the edge)}
         x in fractions of the width. Read them off frames lifted 3x with a grid over them; four or five traced frames
         carry a crossing of a dozen. --roto is a file; without it the shot's entry in film.json's "passby" section.

The passer-by's shape is traced by hand because two automatic keys failed the same way: the coat is near-black and so
are the crowd, the building above it and the figure at the frame's edge, so "what got darker" and "the largest dark,
smooth patch" both ran on into the place behind and pasted the later frame's far, small figure next to the near one.
Writes the clip and <clip>_passby_matte.mp4 beside it (look at it).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def load_roto(a):
    if a.roto:
        return json.loads(Path(a.roto).read_text(encoding="utf-8"))
    sec = config.film("passby")
    if a.shot and a.shot in sec:
        return sec[a.shot]
    raise SystemExit("give --roto <file.json>, or an entry for the shot in film.json's \"passby\" section")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--pass", dest="span", required=True)
    ap.add_argument("--roto")
    ap.add_argument("--size", default="1280x720")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    SIZE = cvio.size_arg(a.size)
    dst, _, _ = cvio.target(a, need_frames=False)
    T = cvio.read(a.take, SIZE, interp=cv2.INTER_LANCZOS4)
    base = []
    for p in a.parts:
        q = p.split(":")
        at, n, sp = float(q[0]), int(q[1]), float(q[2]) if len(q) > 2 else 1.0
        base += [T[min(len(T) - 1, int(round(at * fps + i * sp)))] for i in range(n)]
    p0, p1 = (int(v) for v in a.span.split(","))
    R = load_roto(a)
    rows = np.linspace(0, SIZE[1] - 1, 5)
    ys = np.arange(SIZE[1], dtype=np.float32)
    xs = np.arange(SIZE[0], dtype=np.float32)[None, :]

    def edge(keys, i, default):
        if not keys:
            return np.full(SIZE[1], default, np.float32)
        fs = sorted(int(k) for k in keys)
        v = np.array([np.interp(i, fs, [keys[str(f)][j] for f in fs]) for j in range(5)], np.float32)
        return np.interp(ys, rows, v).astype(np.float32) * SIZE[0]

    mats = []
    for i in range(p0, p1 + 1):
        right = edge(R["right"], i, 0) + float(R.get("bias", 0)) * SIZE[0]
        left = edge(R.get("left"), i, -1)
        solid = ((xs >= left[:, None]) & (xs < right[:, None])).astype(np.float32)
        mats.append(np.clip(cv2.GaussianBlur(solid, (0, 0), float(R.get("soft", 14))), 0, 1))
    k = len(mats)
    if k > len(base):
        raise SystemExit(f"the crossing has {k} frames, the shot only {len(base)}")
    out = [f.copy() for f in base]
    for j in range(k):
        b = len(base) - k + j
        m = mats[j][..., None]
        out[b] = np.uint8(np.clip(base[b] * (1 - m) + T[min(len(T) - 1, p0 + j)] * m, 0, 255))
    cvio.write(dst, out)
    cvio.write(dst.with_name(dst.stem + "_passby_matte.mp4"),
               [cv2.cvtColor(np.uint8(m * 255), cv2.COLOR_GRAY2BGR) for m in mats])
    if a.shot and not a.out:
        cvio.mark(dst, "passby")
    print(f"-> {dst} {len(out)} frames; the passer-by's {k} frames lie over the last {k}; covers "
          f"{float(mats[0].mean()):.0%} at first, {float(mats[-1].mean()):.0%} at the end")


if __name__ == "__main__":
    main()
