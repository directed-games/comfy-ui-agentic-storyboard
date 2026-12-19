"""One shot cut from several takes in a row -> cut/post/<ID>.mp4 (the edit plays that file).

A blow that has to land three times does not come out of one take: asked for three blows on a door, H3 gave one long
fall of dust and no blow at all. What works is what a film crew does: each blow is its own take, from a frame painted
AT the instant of impact (so the take opens on the hit and has nowhere to wait), each from a different size (the
corridor, the door, the bolt), and the cut between them is on the beat.

  python -m filmkit.timing.seq <ID> <part> [<part> ...] [--size 1280x720] [--no-rain]
     part = <take.mp4>@<second>:<frames>[:<speed>[:<jolt>]]
            second = where in the take the part starts, frames = how long it is in the shot,
            speed  = take seconds per shot second (default 1.0; 0 = hold that frame)
            jolt   = pixels the camera is knocked by on the part's first frame (default 0), settling in five frames.
                     Only for a blow whose take has no shake of its own: the camera stands on the floor the blow shakes.
  python -m filmkit.timing.seq SHOT01 wide.mp4@0:5:0 wide.mp4@0:22:1.25:8 door.mp4@0.17:22:1.25 bolt.mp4@0:37

The parts must add up to the shot's frames on the board. A picked shot is never rebuilt.

A shot listed in the work folder's rain_shots.json (layers/rain.py's list) gets its rain here, at the scene's angle and
weight: the edit only adds rain to clips it trims itself, never to a made clip in cut/post. It is laid on after the
re-timing, so the rain falls at its own speed.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config


def frames_of(path, size):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_LANCZOS4))
    cap.release()
    return out


def shift(f, dx, dy, size):
    return cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), size, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def build(parts, size, fps):
    cache, out = {}, []
    for p in parts:
        path, rest = p.rsplit("@", 1)
        bits = rest.split(":")
        t0, n, speed = float(bits[0]), int(bits[1]), float(bits[2]) if len(bits) > 2 else 1.0
        jolt = float(bits[3]) if len(bits) > 3 else 0.0
        fr = cache.setdefault(path, frames_of(path, size))
        if not fr:
            sys.exit(f"cannot read {path}")
        for k in range(n):
            x = t0 * fps + k * speed
            if x > len(fr) - 1:
                sys.exit(f"{Path(path).name}: frame {x:.1f} is past its end ({len(fr)} frames)")
            i = int(x)
            a = x - i
            if speed >= 1:                                # sped up: the nearest frame. Two frames of a fast mover
                f = fr[min(len(fr) - 1, int(round(x)))]   # mixed are a double image (two faces), not motion blur
            else:                                         # slowed: mix neighbours, or the frames repeat and stutter
                f = fr[i] if a < 0.02 or i + 1 >= len(fr) else cv2.addWeighted(fr[i], 1 - a, fr[i + 1], a, 0)
            if jolt and k < 5:                # knocked down-and-back, up, down... each swing about half the last
                d = jolt * (-0.55) ** k
                f = (shift(f, 0.35 * d, d, size) if k else
                     cv2.addWeighted(shift(f, 0.35 * d, d, size), 0.5, shift(f, 0.17 * d, 0.5 * d, size), 0.5, 0))
            out.append(f)
        print(f"  {Path(path).name[:44]:44s} from {t0:.2f} s, {n} frames at x{speed:g}"
              + (f", knocked {jolt:g} px" if jolt else ""))
    return out


def add_rain(sid, dst):
    """Lay the shot's rain layer on (rain_shots.json in the work folder), as layers/rain.py draws it."""
    cfg = config.get()
    f = cfg.work / "rain_shots.json"
    r = json.loads(f.read_text(encoding="utf-8")).get(sid) if f.is_file() else None
    if not isinstance(r, dict) or r.get("by_hand"):
        return
    tmp = dst.with_name(dst.stem + "_wet.mp4")
    q = config.run_tool("layers.rain", [dst, tmp, "--angle", r.get("angle", 5), "--heavy", r.get("heavy", 1.0),
                                        "--gain", r.get("gain", 1.0), "--soft", r.get("soft", 1.0)],
                        capture_output=True, text=True)
    if q.returncode or not tmp.is_file():
        sys.exit(f"{sid} RAIN FAILED {q.stderr[-300:]}")
    tmp.replace(dst)
    print(f"  rain layer (angle {r.get('angle', 5)}, heavy {r.get('heavy', 1.0)}, gain {r.get('gain', 1.0)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("parts", nargs="+", metavar="part")
    ap.add_argument("--size", default="1280x720", help="WxH of the result")
    ap.add_argument("--no-rain", action="store_true", help="do not lay the rain layer on, even if the shot is listed")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    size = tuple(int(v) for v in a.size.split("x"))
    s = boardio.shot(a.id)
    if boardio.is_picked(s):
        sys.exit(f"{a.id} is picked on the board: it is done, not rebuilt")
    need = round(s["song_out"] * fps) - round(s["song_in"] * fps)
    out = build(a.parts, size, fps)
    if len(out) != need:
        sys.exit(f"{a.id} is {need} frames on the board; the parts add up to {len(out)}")
    cfg.post.mkdir(parents=True, exist_ok=True)
    dst = cfg.post / f"{a.id}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                           f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14",
                           "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    for f in out:
        ff.stdin.write(np.ascontiguousarray(f).tobytes())
    ff.stdin.close()
    ff.wait()
    if not a.no_rain:
        add_rain(a.id, dst)
    print(f"{a.id} -> {dst} {len(out)} frames")


if __name__ == "__main__":
    main()
