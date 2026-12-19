"""Shared by the edit-side layer tools (vanish, hingedrop, passby, rotor, wake, windows, ...): clips in and out of
OpenCV's BGR frames through ffmpeg, where a shot built in the edit goes, and a contact sheet to look at it. Not a tool
on its own.

A shot built in the edit is written either to a file (--out) or, with --shot <ID>, to cut/post/<ID>.mp4: the edit plays
that file in place of the shot's take. With --shot the board is read for the shot's frame count (song_in, song_out),
and a `picked` shot is refused: picked is the director's word for done.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config


def size_arg(text):
    """'1280x720' -> (1280, 720)."""
    w, h = (int(v) for v in str(text).lower().split("x"))
    return w, h


def fit(f, size, interp=cv2.INTER_AREA):
    """A frame at `size` (w, h); a frame of another shape is centre-cropped to the aspect first."""
    if size is None or (f.shape[1], f.shape[0]) == tuple(size):
        return f
    W, H = size
    h, w = f.shape[:2]
    if abs(w / h - W / H) > 0.01:
        nw = int(round(h * W / H))
        if nw <= w:
            f = f[:, (w - nw) // 2:(w - nw) // 2 + nw]
        else:
            nh = int(round(w * H / W))
            f = f[(h - nh) // 2:(h - nh) // 2 + nh]
    return cv2.resize(f, (W, H), interpolation=interp)


def read(path, size=None, start_frame=0, count=None, start_sec=None, grey=False, interp=cv2.INTER_AREA, hold=False):
    """A clip (or a still, repeated `count` times) as a list of BGR uint8 frames (grey: the first channel only).
    hold=True pads a short clip with its last frame up to `count`."""
    p = str(path)
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        f = cv2.imread(p, cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)
        if f is None:
            sys.exit(f"cannot read {p}")
        f = fit(f, size, interp)
        return [f.copy() for _ in range(count or 1)]
    cap = cv2.VideoCapture(p)
    if start_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
    elif start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    out = []
    while count is None or len(out) < count:
        ok, f = cap.read()
        if not ok:
            break
        f = fit(f, size, interp)
        out.append(f[..., 0] if grey else f)
    cap.release()
    if not out:
        sys.exit(f"nothing to read in {p}")
    if hold and count:
        out += [out[-1]] * (count - len(out))
    return out


def write(path, frames, fps=None, crf=12, preset=None, grey=False):
    """BGR (or grey) uint8 frames -> an H.264 mp4 without sound."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray" if grey else "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps or config.get().fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", str(crf)]
    cmd += (["-preset", preset] if preset else []) + ["-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit(f"ffmpeg could not write {path}")


def sheet(path, frames, idx, cols=4, tile=(640, 360), label=True):
    """Chosen frames, labelled with their numbers, on one JPEG."""
    tiles = []
    for k in idx:
        k = int(min(max(k, 0), len(frames) - 1))
        f = frames[k]
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        t = cv2.resize(f, tile, interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(t, f"f{k}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def add_target_args(ap):
    """--shot ID (write cut/post/<ID>.mp4, checked against the board) and --out FILE (write there, board untouched)."""
    ap.add_argument("--shot", help="a board shot id: writes cut/post/<ID>.mp4 at the shot's frame count; a picked shot "
                                   "is refused")
    ap.add_argument("--out", help="write here instead (the board is not read for the target, a picked shot is allowed "
                                  "to be tried this way)")


def target(a, need_frames=True):
    """(destination, frame count the board wants or None, shot or None) for parsed --shot/--out."""
    cfg = config.get()
    if not a.shot and not a.out:
        sys.exit("give --shot <ID> (writes cut/post/<ID>.mp4) or --out <file>")
    s = n = None
    if a.shot:
        s = boardio.shot(a.shot)
        if boardio.is_picked(s) and not a.out:
            sys.exit(f"{a.shot} is picked: left alone (use --out to try something without touching it)")
        if need_frames and "song_in" in s and "song_out" in s:
            n = round(float(s["song_out"]) * cfg.fps) - round(float(s["song_in"]) * cfg.fps)
    dst = Path(a.out) if a.out else cfg.post / f"{a.shot}.mp4"
    return dst, n, s


def mark(dst, tool, extra=None):
    """A note beside a clip written into cut/post: which tool made it, with which arguments."""
    d = {"made_by": tool, "args": sys.argv[1:]}
    d.update(extra or {})
    Path(dst).with_suffix(f".{tool}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")


def beats():
    """The song's beat times (beats.json from audio/listen.py), or [] when there is none."""
    f = config.get().beats_file
    if not f.is_file():
        return []
    return [float(t) for t in json.loads(f.read_text(encoding="utf-8")).get("beats", [])]
