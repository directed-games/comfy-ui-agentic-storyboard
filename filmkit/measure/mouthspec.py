"""See a sung shot's mouth against a picture of the voice, on one time line: the check a measured lag has to pass.

  python -m filmkit.measure.mouthspec <ID>[,<ID>...] [--film <cut.mp4>] [--clip file.mp4] [--shift frames] [--out dir]
  (COMFY_PYTHON: insightface, CPU)

Top: the isolated voice from 0.6 s before the shot to 0.6 s after it (bright bands = a sung vowel, a tall grey haze =
s, f, sh, h; black = silence), a line every 0.1 s, the shot between the two green lines.
Middle: how far the mouth is open, frame by frame, at the same scale.
Bottom: the mouth, cut out of every 2nd-4th frame, each under its own moment.
A mouth that opens before the band starts is early; the gap in tenths of a second is the lag. --clip reads another
clip as the shot (frame 0 = the shot's first frame); --shift N shows the clip read N frames later (a mouth that is
early by N frames lines up when the take is read N frames EARLIER, which is --shift -N).
A soft, held line can lead by far more than SyncNet can see: there the lag is set by eye on this picture.
The word-timing file (Whisper) is not used: on held notes and shouts it is up to 0.9 s out.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.measure import syncheck as sc

W, PAD = 1800, 0.6


def spectrum(t0, t1, h=250):
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "s.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, t0):.4f}", "-t", f"{t1 - max(0, t0):.4f}", "-i",
                        str(config.get().vocals), "-lavfi",
                        f"aresample=16000,showspectrumpic=s={W}x{h}:legend=0:scale=log:fscale=lin:stop=8000"
                        ":color=intensity", p], check=True)
        return cv2.imread(p)


def sheet(app, s, src, is_clip, shift, fps):
    """The picture for one shot: spectrum, mouth curve, mouth strip."""
    f0, f1 = round(s["song_in"] * fps), round(s["song_out"] * fps)
    n = f1 - f0
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, (0 if is_clip else f0) + shift))
    fr = []
    for _ in range(n):
        ok, f = cap.read()
        fr.append(f if ok else None)
    cap.release()
    t0, t1 = f0 / fps - PAD, f1 / fps + PAD

    def x_of(t):
        return int((t - t0) / (t1 - t0) * W)
    spec = spectrum(t0, t1)
    k = 0
    while t0 + k * 0.1 < t1:
        cv2.line(spec, (x_of(t0 + k * 0.1), 0), (x_of(t0 + k * 0.1), spec.shape[0] - 1), (70, 70, 70), 1)
        k += 1
    for tt in np.arange(np.ceil(t0 * 2) / 2, t1, 0.5):
        cv2.line(spec, (x_of(tt), 0), (x_of(tt), spec.shape[0] - 1), (255, 255, 255), 1)
        cv2.putText(spec, f"{tt:.1f}", (x_of(tt) + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1,
                    cv2.LINE_AA)
    for tt in (f0 / fps, f1 / fps):
        cv2.line(spec, (x_of(tt), 0), (x_of(tt), spec.shape[0] - 1), (0, 255, 0), 2)
    step = 2 if (t1 - t0) < 3.4 else (3 if (t1 - t0) < 5.2 else 4)
    tw = int(W * (step / fps) / (t1 - t0))
    strip = np.zeros((tw + 4, W, 3), np.uint8)
    opening = np.full(n, np.nan)
    for i, f in enumerate(fr):
        if f is None:
            continue
        fs = app.get(f)
        if not fs:
            continue
        fc = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        L = fc.landmark_2d_106
        kp = fc.kps
        lips = L[52:72]
        eye = max(1.0, float(np.hypot(*(kp[1] - kp[0]))))
        opening[i] = (lips[:, 1].max() - lips[:, 1].min()) / eye
        if i % step == 0:
            cx, cy = lips[:, 0].mean(), lips[:, 1].mean()
            r = eye * 0.62
            x0, y0, x1, y1 = int(cx - r), int(cy - r), int(cx + r), int(cy + r)
            x0, y0 = max(0, x0), max(0, y0)
            c = f[y0:y1, x0:x1]
            if c.size:
                c = cv2.resize(c, (tw, tw), interpolation=cv2.INTER_AREA)
                c = cv2.convertScaleAbs(c, alpha=1.5, beta=12)
                x = x_of((f0 + i) / fps)
                strip[2:2 + tw, x:x + tw] = c[:, :max(0, min(tw, W - x))]
    curve = np.zeros((90, W, 3), np.uint8)
    good = ~np.isnan(opening)
    if good.any():
        lo, hi = np.nanmin(opening), np.nanmax(opening)
        pts = [(x_of((f0 + i + 0.5) / fps), int(84 - (opening[i] - lo) / max(1e-6, hi - lo) * 78))
               for i in range(n) if good[i]]
        cv2.polylines(curve, [np.array(pts, np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
    for tt in (f0 / fps, f1 / fps):
        cv2.line(curve, (x_of(tt), 0), (x_of(tt), 89), (0, 255, 0), 2)
    label = f"{s['id']}  {s['song_in']}-{s['song_out']}  shift {shift:+d} fr" + ("  CLIP" if is_clip else "")
    cv2.putText(curve, label,
                (x_of(f0 / fps) + 8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([spec, curve, strip])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--film", help="the assembled cut (default <out>/cut/<board>_cut.mp4)")
    ap.add_argument("--clip")
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--out", default=".")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    want = boardio.ids(a.ids)
    for s in boardio.shots():
        if s["id"] not in want:
            continue
        img = sheet(app, s, a.clip or a.film or str(sc.film_path()), bool(a.clip), a.shift, cfg.fps)
        tag = ('_clip' if a.clip else '') + (('_s%+d' % a.shift) if a.shift else '')
        out = Path(a.out) / f"mouthspec_{s['id']}{tag}.jpg"
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out, flush=True)


if __name__ == "__main__":
    main()
