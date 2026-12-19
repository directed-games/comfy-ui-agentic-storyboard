"""Face lock for a run of face shots cut one after another (for example a run where each shot is one person looking
into the lens, and the plan says "every face in exactly the same place in the frame"): each clip is moved and scaled,
frame by frame, so its face's eyes sit on the same point at the same size as every other face in the run - the cuts
read as one face becoming the next. Run with ComfyUI's Python (COMFY_PYTHON: insightface); no ComfyUI server needed.

  python -m filmkit.layers.facelock <clip> [<clip> ...] [--eye-y 0.42] [--check sheet.jpg]

Clips are rewritten IN PLACE (the edit runs this on its own trims of a run; edit/cut.py does it for shots marked
"facelock" on the board). For a planned lock written to a new folder, with a re-lock of one shot onto its
neighbours, use layers/face_lock.py.

The face is found with InsightFace on every frame (the largest face; frames where none is found borrow their
neighbours'); its eye line is smoothed over 5 frames so the lock does not shiver. The group's mark is the run's median
eye position, and its face size is just big enough that every clip can put its eyes on the mark without uncovering an
edge (no clip is ever zoomed out; zoom stops at 1.3, past which a face stays a little off). Rotation is left alone:
a head that tilts still tilts.
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import config, faces
from filmkit.layers.common import FPS, frames as read

MAXZOOM = 1.3                  # past this the picture goes soft: a face that cannot reach the mark stays a little off


def eyes(app, frames):
    """Per frame: (eye-centre x, y, eye distance) of the largest face, gaps filled, smoothed."""
    raw = []
    for f in frames:
        fs = app.get(f)
        if not fs:
            raw.append(None)
            continue
        fc = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        le, re = fc.kps[0], fc.kps[1]
        raw.append(((le[0] + re[0]) / 2, (le[1] + re[1]) / 2, float(np.hypot(*(re - le)))))
    got = [i for i, r in enumerate(raw) if r is not None]
    if not got:
        return None
    a = np.array([raw[min(got, key=lambda j: abs(j - i))] if raw[i] is None else raw[i] for i in range(len(raw))])
    if len(a) >= 5:
        pad = np.pad(a, ((2, 2), (0, 0)), mode="edge")
        a = np.array([np.median(pad[i:i + 5], axis=0) for i in range(len(a))])
        pad = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        a = (pad[:-2] + pad[1:-1] + pad[2:]) / 3
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--eye-y", type=float, default=None, help="put the eyes at this height (share of the frame)")
    ap.add_argument("--check", help="a sheet of each clip's first locked frame with the mark")
    config.add_args(ap, only={"insightface_home"})
    a = ap.parse_args()
    config.from_args(a)
    app = faces.load(["detection"], det_size=(640, 640))
    clips = [Path(c) for c in a.clips]
    frames = [read(c) for c in clips]
    tracks = [eyes(app, f) for f in frames]
    ok = [t for t in tracks if t is not None]
    if not ok:
        print("facelock: no faces")
        return
    h, w = frames[0][0].shape[:2]
    med = np.array([np.median(t, axis=0) for t in ok])            # each clip's usual eye centre and eye distance
    tx_t, ty_t = float(np.median(med[:, 0])), float(np.median(med[:, 1]))
    if a.eye_y is not None:
        ty_t = h * a.eye_y

    def need(ex, ey):
        """The group's face size: every clip must be able to put its eyes on the mark without uncovering an edge, so
        it needs at least this zoom (never below 1: zooming out shows the edges)."""
        return max(1.0, tx_t / max(ex, 1), (w - tx_t) / max(w - ex, 1), ty_t / max(ey, 1), (h - ty_t) / max(h - ey, 1))
    d_t = max(m[2] * need(m[0], m[1]) for m in med)
    d_t = min(d_t, float(np.median(med[:, 2])) * MAXZOOM)
    sheet = []
    for clip, fr, tr in zip(clips, frames, tracks):
        if tr is None:
            print(f"facelock: {clip.name}: no face, left as it is")
            continue
        out, ss, moves = [], [], []
        for f, (ex, ey, d) in zip(fr, tr):
            s = min(max(d_t / d, 1.0), MAXZOOM)
            tx, ty = tx_t - s * ex, ty_t - s * ey               # x' = s x + tx puts the eyes on the mark
            tx = min(max(tx, w - s * w), 0.0)                    # ...as far as the frame stays covered
            ty = min(max(ty, h - s * h), 0.0)
            M = np.float32([[s, 0, tx], [0, s, ty]])
            out.append(cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT))
            ss.append(s)
            moves.append(np.hypot(s * ex + tx - tx_t, s * ey + ty - ty_t))
        tmp = clip.with_suffix(".lock.mp4")
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                              str(tmp)], stdin=subprocess.PIPE)
        for f in out:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        tmp.replace(clip)
        print(f"facelock: {clip.name}: face {np.median(tr[:, 2]):.0f}px -> {d_t:.0f}px, "
              f"scale {min(ss):.2f}-{max(ss):.2f},"
              f" off target by up to {max(moves):.0f}px")
        if a.check:
            t = cv2.resize(out[0], (480, 270))
            cv2.drawMarker(t, (int(480 * tx_t / w), int(270 * ty_t / h)), (0, 255, 255), cv2.MARKER_CROSS, 30, 1)
            cv2.putText(t, clip.stem, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 200, 255), 1)
            sheet.append(t)
    if a.check and sheet:
        while len(sheet) % 3:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(a.check, np.vstack([np.hstack(sheet[i:i + 3]) for i in range(0, len(sheet), 3)]))


if __name__ == "__main__":
    main()
