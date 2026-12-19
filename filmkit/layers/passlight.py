"""Light that passes: a moving vehicle at night, done in the edit over a take that holds still. Streetlights outside
lay a bar of light across a face and take it away again, and the city's lights drift past the window glass.

  python -m filmkit.layers.passlight --shot <ID> [--glass window_mask.png] [--passes 0.15:1.0,1.7:0.8,3.3:1.0]
  python -m filmkit.layers.passlight <take.mp4 | still.png> --frames N --out <clip.mp4> [--start 0.6] [...]
        [--eye-y 0.355] [--face-x 0.60] [--near-from 0.7] [--sweep 0.95] [--dim 0.80] [--flip] [--check sheet.jpg]

Why: a video model asked for a face in a moving vehicle with light sweeping over it relights the whole shot into a
different one (a dark frame came back as a bright, different place). So the take is rendered on a frame where the face
reads in the vehicle's own dim light (a lipsync take, usually), and the moving light goes on here:
- the city slides past: soft out-of-focus lights drift through the window glass (--glass: a mask of the glass only,
  white = glass, so rain on it stays put), flowing toward the back of the vehicle as it drives; lights in the near
  window (right of --near-from) are bigger and faster than those seen through the far side's panes;
- each streetlight is first seen through the near window, then its light crosses the face: a soft horizontal bar at
  the eye line slides over the face from the window side and is gone, and the interior glints with it;
- between them the picture sits a little darker than the frame (--dim), so the light is felt.
Passes are not on the beat: a vehicle keeps its own time. --flip mirrors the layout (window on the left).

With --shot the frame count comes from the board's cut points (song_in / song_out), the take is the shot's source take
read from its lead-in, a picked shot is refused, and the clip goes to cut/post/<ID>.mp4 (the edit plays it).
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import config

# BGR: cold whites, steel, a red - the colours of a city at night seen through glass
CITY = ((255, 244, 228), (255, 236, 200), (240, 226, 190), (210, 228, 255), (70, 60, 235))
CITY_P = (0.3, 0.25, 0.15, 0.2, 0.1)


def shot_source(sid, fps):
    """(frames, take or frame path, lead-in seconds) of a board shot; refuses a picked one."""
    from filmkit import boardio
    cfg = config.get()
    s = boardio.shot(sid)
    if boardio.is_picked(s):
        raise SystemExit(f"{sid} is picked on the board: it is done, not rebuilt")
    n = round(float(s["song_out"]) * fps) - round(float(s["song_in"]) * fps)
    t = boardio.source_take(s)
    lead = float(((t or {}).get("params") or s.get("workflow_params") or {}).get("lead_in", 0.6) or 0) if t else 0.0
    return n, cfg.at_root(t["path"] if t else s["start_frame"]), lead


def frames_of(src, start, n, size):
    W, H = size
    if src.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
        f = cv2.resize(cv2.imread(str(src)), (W, H), interpolation=cv2.INTER_AREA)
        return [f] * n
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_LANCZOS4))
    if not out:
        raise SystemExit(f"nothing to read in {src} from {start} s")
    return out + [out[-1]] * (n - len(out))


def disc(r):
    """An out-of-focus light through wet glass: soft, with a halo."""
    k = int(r * 5) | 1
    d = np.zeros((k, k), np.float32)
    cv2.circle(d, (k // 2, k // 2), int(max(2, r)), 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(d, (0, 0), max(1.0, r * 0.35)) * 0.8 + cv2.GaussianBlur(d, (0, 0), max(2.0, r * 0.9)) * 0.35


def parse_passes(text):
    out = []
    for p in text.split(","):
        if p.strip():
            t, _, st = p.partition(":")
            out.append((float(t), float(st or 1.0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", help="a take (read from --start) or a still")
    ap.add_argument("--shot", help="a board shot: frames, source take and lead-in from the board; "
                                   "out = cut/post/<ID>.mp4")
    ap.add_argument("--frames", type=int, default=0, help="frames to write (without --shot)")
    ap.add_argument("--start", type=float, default=None, help="seconds into the take where the shot starts (lead-in)")
    ap.add_argument("--out", help="the clip to write (default cut/post/<ID>.mp4 with --shot)")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--glass", help="mask of the window glass (white = glass); without it no city lights drift past")
    ap.add_argument("--near-from", type=float, default=0.7, help="x fraction: glass right of it is the near window")
    ap.add_argument("--eye-y", type=float, default=0.355, help="the eye line, a fraction of the height")
    ap.add_argument("--face-x", type=float, default=0.60, help="the face's centre, a fraction of the width")
    ap.add_argument("--passes", default="0.15:1.0,1.70:0.8,3.30:1.0",
                    help="seconds into the shot each bar is on the face : its strength, comma separated")
    ap.add_argument("--sweep", type=float, default=0.95, help="seconds a bar takes to cross the frame")
    ap.add_argument("--dim", type=float, default=0.80, help="how bright the picture sits between passes (1 = as is)")
    ap.add_argument("--flip", action="store_true", help="mirror the layout: the window is on the left")
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--check", help="a sheet of six frames around the passes")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    FPS = cfg.fps
    W, H = (int(v) for v in a.size.split("x"))
    if a.shot:
        n, src, lead = shot_source(a.shot, FPS)
        if a.src:
            src = Path(a.src)
        out_path = Path(a.out) if a.out else cfg.post / f"{a.shot}.mp4"
    else:
        if not (a.src and a.frames and a.out):
            raise SystemExit("give a take or still, --frames and --out (or --shot ID)")
        n, src, lead, out_path = a.frames, Path(a.src), 0.6, Path(a.out)
    if a.start is not None:
        lead = a.start
    passes = parse_passes(a.passes)
    face_x = 1 - a.face_x if a.flip else a.face_x
    frames = frames_of(src, lead, n, (W, H))
    if a.flip:
        frames = [f[:, ::-1] for f in frames]

    if a.glass:
        glass = cv2.resize(cv2.imread(a.glass, 0), (W, H), interpolation=cv2.INTER_AREA)
        if a.flip:
            glass = glass[:, ::-1]
        glass = cv2.GaussianBlur((glass > 128).astype(np.float32), (0, 0), 1.2)[..., None]
    else:
        glass = np.zeros((H, W, 1), np.float32)
    near = glass.copy()
    near[:, : int(a.near_from * W)] = 0                       # the window beside the face
    far = glass - near                                        # the far side's panes, behind it

    rng = np.random.default_rng(a.seed)
    cols = [np.array(c, np.float32) for c in CITY]
    lights = []                                    # (window, t0, y, r, colour, strength, speed, x_from, x_to)
    lanes = (("near", (1.08, a.near_from, 0.05, 0.70)), ("far", (-0.05, a.near_from * 0.67, 0.18, 0.55)))
    for win, (x_from, x_to, y0, y1) in lanes:
        t = -1.5
        while t < n / FPS + 0.5:
            t += rng.uniform(0.12, 0.45)
            c = cols[rng.choice(len(cols), p=CITY_P)]
            lights.append((win, t, rng.uniform(y0, y1), rng.uniform(5, 20 if win == "near" else 11), c,
                           rng.uniform(0.25, 0.7), rng.uniform(0.9, 1.4), x_from, x_to))
    for t_hit, st in passes:                       # the streetlight itself, crossing the near window ahead of its light
        lights.append(("near", t_hit - 0.55, 0.12, 34, cols[1], 0.5 * st, 1.6, 1.10, a.near_from))
    sprites = {}

    yy = (np.arange(H, dtype=np.float32) / H)[:, None]
    xx = (np.arange(W, dtype=np.float32) / W)[None, :]
    out = []
    for i in range(n):
        t = i / FPS
        f = frames[i].astype(np.float32)
        # the city: lights flowing toward the back of the vehicle, faster where they are nearer the camera
        lay = np.zeros((H, W, 3), np.float32)
        if a.glass:
            for win, t0, y, r, c, stn, sp, x_from, x_to in lights:
                u = (t - t0) * sp / 1.6
                if not 0 <= u <= 1:
                    continue
                x = x_from + (x_to - x_from) * (1 - (1 - u) ** 1.6)
                rr = r * (1 - 0.45 * u)
                key = max(4, int(rr * 2))
                if key not in sprites:
                    sprites[key] = disc(key / 2)
                d = sprites[key]
                k = d.shape[0]
                cx, cy = int(x * W), int(y * H)
                x0, y0 = cx - k // 2, cy - k // 2
                xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(W, x0 + k), min(H, y0 + k)
                if xs0 >= xs1 or ys0 >= ys1:
                    continue
                fade = min(1.0, u * 5, (1 - u) * 4)
                lay[ys0:ys1, xs0:xs1] += d[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0, None] * c * stn * fade
            lay = cv2.GaussianBlur(lay, (0, 0), 1.5)
        city = lay * (near + far * 0.6)
        # the bar of light at the eye line, sliding in from the window side
        bar = np.zeros((H, W), np.float32)
        fill = 0.0
        for t_hit, st in passes:
            u = (t - t_hit) / a.sweep + 0.5                   # 0.5 = on the face
            if not -0.3 <= u <= 1.3:
                continue
            xc = 1.25 - 1.6 * u                               # from the window side across the frame
            env = np.exp(-((xx - xc) / 0.22) ** 2)
            tilt = a.eye_y + (xx - face_x) * 0.06
            band = np.exp(-((yy - tilt) / 0.075) ** 4)        # a bar with soft but definite edges
            amp = st * np.clip(min(u + 0.3, 1.3 - u) / 0.35, 0, 1)
            bar += band * env * amp
            fill += 0.10 * st * float(np.exp(-((u - 0.5) / 0.45) ** 2))
        bar = bar[..., None]
        img = f * (a.dim + fill) + f * bar * 1.35 + bar * np.array([20, 14, 6], np.float32)
        img = 255 - (255 - img) * (1 - city / 255.0)           # screen the city lights in
        img = np.clip(img, 0, 255).astype(np.uint8)
        out.append(np.ascontiguousarray(img[:, ::-1]) if a.flip else img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r",
                          str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out_path)],
                         stdin=subprocess.PIPE)
    for f in out:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    print(n, "frames from", Path(src).name, "->", out_path)
    if a.check and passes:
        p0 = passes[0][0]
        p1 = passes[1][0] if len(passes) > 1 else p0 + 1.0
        p2 = passes[2][0] if len(passes) > 2 else p1 + 1.0
        idx = [int((p0 - 0.3) * FPS), int(p0 * FPS) + 2, int((p0 + 0.4) * FPS), int((p1 - 0.6) * FPS), int(p1 * FPS),
               int((p2 + 0.2) * FPS)]
        tiles = [cv2.resize(out[max(0, min(k, n - 1))], (640, 360)) for k in idx]
        cv2.imwrite(a.check, np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


if __name__ == "__main__":
    main()
