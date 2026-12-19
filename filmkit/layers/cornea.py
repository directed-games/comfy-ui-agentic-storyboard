"""A screen reflected in an eye, reshaped so it reads as light on a wet curved surface and not as a pasted picture.

Why: asked for "the cold reflection of a screen" in a macro of an eye, H3 kept the soft patch of the start frame for a
third of a second and then resolved it into a flat, sharp, axis-straight little television with a readable person in
it. Four things give it away, and this undoes them: straight edges (a cornea is a convex mirror: the edges bow and the
corners pull in), a readable picture (at this exposure a screen in an eye is a burnt-out glow with a hint of shape),
no spill (a lit screen blooms over the wet surface round it), and a dead level rectangle.

  python -m filmkit.layers.cornea <clip.mp4> <out.mp4> [--roi x0,y0,x1,y1] [--bow 0.22] [--blur 2.2] [--gain 1.35]
                                  [--bloom 0.4] [--tilt -4] [--key 0.10] [--sheet <jpg> --frames a,b,c]

The reflection is found per frame by its colour (blue well above red: a cold screen) inside --roi (pixels of the
clip; default the whole frame), lifted off the frame, the hole filled from its surroundings, the lifted light bent and
softened, and put back as light (screen), so iris texture under it still shows. Locked-off shots only.
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np

from filmkit import config


def frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.release()
    return out, fps


def write(path, fr, fps):
    h, w = fr[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for f in fr:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def bend(layer, cx, cy, half, bow, tilt, key):
    """Barrel the patch round its own centre (edges bow out, corners pull in), lean it, and squeeze its far side."""
    h, w = layer.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx - cx) / half, (yy - cy) / half
    a = np.radians(tilt)
    ca, sa = np.cos(a), np.sin(a)
    dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca                       # undo the lean
    dy = dy / (1 - key * dx)                                            # the side further round the eye is shorter
    r2 = dx * dx + dy * dy
    k = 1 + bow * r2                                                    # source is further out than the output point
    mx, my = np.float32(cx + dx * k * half), np.float32(cy + dy * k * half)
    return cv2.remap(layer, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def one(f, roi, a):
    x0, y0, x1, y1 = roi
    g = f.astype(np.float32)
    b, r = g[..., 0], g[..., 2]
    m = np.clip((b - r - 10) / 28, 0, 1)
    box = np.zeros_like(m)
    box[y0:y1, x0:x1] = 1
    m = cv2.GaussianBlur(m * box, (0, 0), 1.2)
    if m.max() < 0.3:
        return f
    # the whole screen, not only its blue: whatever it shows (a face, a dark figure) is not blue and would be left
    # behind, flat and sharp, inside the bent light (the first try left a pink smear where the person was)
    cs, _ = cv2.findContours(np.uint8(m > 0.3), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cs)), 1)
    m = np.maximum(m, cv2.GaussianBlur(hull.astype(np.float32), (0, 0), 1.2))
    ys, xs = np.nonzero(m > 0.3)
    cx, cy = float(xs.mean()), float(ys.mean())
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 1
    hole = cv2.dilate(np.uint8(m > 0.08) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    base = cv2.inpaint(f, hole, 5, cv2.INPAINT_TELEA).astype(np.float32)
    soft = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 2.5)[..., None]
    base = g * (1 - soft) + base * soft
    light = np.clip(g - base, 0, 255)                                   # what the screen adds over what is under it
    light = bend(light, cx, cy, half, a.bow, a.tilt, a.key)
    light = cv2.GaussianBlur(light, (0, 0), a.blur) * a.gain
    light = light + a.bloom * cv2.GaussianBlur(light, (0, 0), half * 0.22)
    # burn the middle toward a cold white, as a bright screen does at this exposure
    lum = light.max(2, keepdims=True) / 255.0
    white = np.array((255, 244, 232), np.float32)
    light = light * (1 - 0.45 * np.clip(lum, 0, 1)) + white * 0.45 * np.clip(lum, 0, 1) ** 1.5
    out = 255 - (255 - base) * (1 - np.clip(light, 0, 255) / 255)       # screen
    return np.uint8(np.clip(out, 0, 255))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--roi", help="x0,y0,x1,y1 in pixels: where the reflection can be")
    ap.add_argument("--bow", type=float, default=0.22, help="how far the edges bow out")
    ap.add_argument("--blur", type=float, default=2.2)
    ap.add_argument("--gain", type=float, default=1.35)
    ap.add_argument("--bloom", type=float, default=0.4)
    ap.add_argument("--tilt", type=float, default=-4.0, help="degrees the reflection leans")
    ap.add_argument("--key", type=float, default=0.10, help="how much shorter the side further round the eye is")
    ap.add_argument("--sheet")
    ap.add_argument("--frames", default="", help="frames for the sheet, a,b,c (default first, middle, last)")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    fr, fps = frames(a.clip)
    if not fr:
        sys.exit(f"nothing to read in {a.clip}")
    h, w = fr[0].shape[:2]
    roi = [int(v) for v in a.roi.split(",")] if a.roi else [0, 0, w, h]
    out = [one(f, roi, a) for f in fr]
    write(a.out, out, fps)
    print(f"cornea: {len(out)} frames -> {a.out}")
    if a.sheet:
        pick = [int(v) for v in a.frames.split(",") if v] or [0, len(fr) // 2, len(fr) - 1]
        rows = [np.hstack([fr[i], out[i]]) for i in pick]
        cv2.imwrite(a.sheet, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
