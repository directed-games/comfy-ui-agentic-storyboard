"""Small coloured lights in a take that blink the way an infrared ring or a warning lamp does - on, off, never quite
regular - when the take held them steady.

  python -m filmkit.layers.blinkers --shot <ID> [--channel r] [--pattern 0-0.55,0.85-1.30,...] [--check sheet.jpg]
  python -m filmkit.layers.blinkers <clip.mp4> <out.mp4> [--start 0.6] [--seconds 4.5] [--channel r|g|b] [...]

Why: asked for a ring of night-vision lights that blink (on a camera, reflected in a window), a video model keeps them
burning steady for the whole take. The blinking is done here, on the take's own pixels.

The lights are found on the first frame: strongly coloured pixels, the --channel well above the other two (red by
default). The glow round them is that colour too but much dimmer, so it is looked for only close to the lights (a red
mouth elsewhere in the frame is never touched). On the off stretches the colour is taken out of just those pixels
(down to the level of the other two channels), with a one-frame half step at each change so it reads as a light, not
a cut. --pattern lists the ON stretches in seconds from the shot's first frame; without it an irregular pattern is
drawn from --seed.

With --shot the clip is the shot's source take, cut from its lead-in at the shot's length (the same trim the edit
uses), a picked shot is refused, and the result goes to cut/post/<ID>.mp4 (the edit plays it in place of the take).
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import config

DEFAULT_PATTERN = "0.00-0.55,0.85-1.30,1.62-2.05,2.40-2.95,3.22-3.62,3.95-4.50,4.80-9.0"


def shot_source(sid):
    """(take path, lead-in seconds, duration) of a board shot; refuses a picked one."""
    from filmkit import boardio
    cfg = config.get()
    s = boardio.shot(sid)
    if boardio.is_picked(s):                             # the director's word for done: never rebuilt
        raise SystemExit(f"{sid} is picked on the board: it is done, not rebuilt")
    t = boardio.source_take(s)
    if not t:
        raise SystemExit(f"{sid} has no take")
    lead = float((t.get("params") or s.get("workflow_params") or {}).get("lead_in", 0) or 0)
    return cfg.at_root(t["path"]), lead, float(s["duration"])


def read(path, start, seconds, fps):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    n = round(seconds * fps) if seconds else None
    fr = []
    while n is None or len(fr) < n:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f.astype(np.float32))
    cap.release()
    if not fr:
        raise SystemExit(f"nothing to read in {path} from {start} s")
    return fr


def pattern(text, seed, seconds):
    if text:
        return [tuple(float(v) for v in p.split("-")) for p in text.split(",") if p.strip()]
    rng = np.random.default_rng(seed)                    # on 0.40-0.55 s, off 0.28-0.36 s: never quite regular
    out, t = [], 0.0
    while t < seconds + 1:
        on = rng.uniform(0.40, 0.55)
        out.append((t, t + on))
        t += on + rng.uniform(0.28, 0.36)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--shot", help="a board shot: its source take from its lead-in, out = cut/post/<ID>.mp4")
    ap.add_argument("--start", type=float, default=None, help="seconds into the clip where the shot starts")
    ap.add_argument("--seconds", type=float, default=0, help="the shot's length (default: to the clip's end)")
    ap.add_argument("--channel", default="r", choices=["r", "g", "b"], help="the lights' colour")
    ap.add_argument("--pattern", default=DEFAULT_PATTERN,
                    help="ON stretches in seconds, 'a-b,c-d,...'; give '' to draw an irregular one from --seed")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--check", help="two frames (on, off) and the mask, side by side")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    if a.shot:
        src, lead, secs = shot_source(a.shot)
        if a.clip:
            src = Path(a.clip)
        dst = Path(a.out) if a.out else cfg.post / f"{a.shot}.mp4"
    else:
        if not (a.clip and a.out):
            raise SystemExit("give <clip> <out> (or --shot ID)")
        src, lead, secs, dst = Path(a.clip), 0.0, 0.0, Path(a.out)
    if a.start is not None:
        lead = a.start
    if a.seconds:
        secs = a.seconds
    fr = read(src, lead, secs, fps)
    on_at = pattern(a.pattern, a.seed, len(fr) / fps)
    c = "bgr".index(a.channel)
    others = [k for k in range(3) if k != c]
    ch = cv2.split(fr[0])
    me, o1, o2 = ch[c], ch[others[0]], ch[others[1]]
    lights = ((me > 70) & (me > 2.0 * o1) & (me > 2.0 * o2)).astype(np.uint8)
    lights = cv2.morphologyEx(lights, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if not lights.any():
        raise SystemExit(f"no strongly {a.channel.upper()} lights found on the first frame")
    # the glow round the lights is that colour too but much dimmer: look for it only close to them
    near = cv2.dilate(lights, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    glow = near & (me > 28) & (me > 1.45 * np.maximum(o1, o2))
    m = cv2.GaussianBlur(cv2.dilate(glow.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32),
                         (0, 0), 3.0)[..., None]

    def lit(i):
        return 1.0 if any(x <= i / fps < y for x, y in on_at) else 0.0
    out = []
    for i, f in enumerate(fr):
        on = lit(i)
        if i and lit(i - 1) != on:                          # a half step at each change
            on = 0.5
        parts = list(cv2.split(f))
        parts[c] = np.minimum(parts[c], np.maximum(parts[others[0]], parts[others[1]]) * 1.15)
        dark = cv2.merge(parts)                             # the colour taken out
        img = f * (1 - m * (1 - on)) + dark * m * (1 - on)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    h, w = out[0].shape[:2]
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
                          str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(dst)],
                         stdin=subprocess.PIPE)
    for f in out:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    print(f"{len(out)} frames, lights {int(lights.sum())} px, from {src.name} at {lead}s -> {dst}")
    if a.check:
        off = next((k for k in range(len(out)) if not lit(k)), len(out) - 1)
        ks = [min(5, len(out) - 1), off]
        cv2.imwrite(a.check, np.hstack([cv2.resize(out[k], (640, 360)) for k in ks] +
                                       [cv2.resize((np.repeat(m, 3, 2) * 255).astype(np.uint8), (640, 360))]))


if __name__ == "__main__":
    main()
