"""A rigid thing that swings down on its hinge, done in the edit from the take's own picture.

  python -m filmkit.layers.hingedrop <take.mp4|still.png> --plate <plate.png> --pivot x,y --frames N --at F
        (--shot ID | --out FILE) [--shape <shape.json>] [--from <take seconds of the shot's frame 0>] [--angle 48]
        [--tilt 30] [--len 0.45] [--back 0.28] [--bounce 0.35] [--rain angle,heavy,gain] [--size 1280x720]
        [--sheet <jpg>]

A video model lets a heavy object sink a few degrees; it does not drop it (two takes of a camera on a pole: about 10
degrees in three seconds). A box turning on a hinge that points at the lens is the one movement a flat rotation gets
exactly right, so the drop is authored here: the thing is cut out of the take's own frame, the place behind it comes
from a plate with the thing painted out (an image edit of the start frame: "remove the housing, keep the pole, the arm
and the hinge"), and the cut-out is turned about the hinge on a pendulum's timing - it falls under its own weight,
hits its stop, bounces once and hangs. Each frame is the mean of several turns across the shutter, so the fast part
smears like film.

  shape: {"head": [[x,y],...] the thing's outline, "front": [[x,y],...] and "front_disc": [x,y,r] what stays put in
         front of it, "fill": [dx,dy] where to copy the thing's own surface from for the part the front hid}, all in
         pixels of the --size picture, read off a frame lifted 3x with the outline drawn back on it to check.
         --shape is a file; without it the shot's entry in film.json's "hingedrop" section is used (--shot).
  pivot: the hinge bolt. angle: how far it turns before its stop, degrees (+ = the left end goes down). tilt: how far
         below level it points before it falls. len / back: its real length in metres and how far along it the hinge
         sits from its back end (they set how fast it falls). Everything before --at is the take untouched.
  rain:  rain is a layer of its own (layers/rain), laid over the finished picture so it falls in front of the moving
         thing too.
Writes the clip and <clip>_hinge_matte.png beside it (the cut-out, the pivot marked: look at it); prints the frame it
meets its stop - that is where the eye feels the hit, so put it on a beat by moving --at.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def swing(total, length, back, e, dur, tilt0):
    """Angle turned (radians) against time, for a uniform bar hinged `back` of its length from its rear end, let go
    from rest `tilt0` below level, stopped `total` further on with restitution e.
    -> (function t -> angle, seconds until it first meets its stop or None)."""
    d = (0.5 - back) * length                          # hinge to the middle of the bar
    k2 = length * length / 12 + d * d                  # radius of gyration about the hinge, squared
    c = 9.81 * d / k2
    dt, th, om, ts, out, first = 1 / 4800, 0.0, 0.0, 0.0, [(0.0, 0.0)], None
    while ts < dur:
        om += c * math.cos(tilt0 + th) * dt - 1.2 * om * dt          # weight, and a little friction in the hinge
        th += om * dt
        if th >= total and om > 0:
            th = total
            om = -e * om
            first = ts if first is None else first
            if abs(om) < 0.25:
                om = 0.0
        ts += dt
        out.append((ts, th))
    T = np.array([o[0] for o in out])
    A = np.array([o[1] for o in out])
    return (lambda t: float(np.interp(t, T, A))), first


def load_shape(a):
    if a.shape:
        return json.loads(Path(a.shape).read_text(encoding="utf-8"))
    sec = config.film("hingedrop")
    if a.shot and a.shot in sec:
        return sec[a.shot]
    raise SystemExit("give --shape <file.json>, or an entry for the shot in film.json's \"hingedrop\" section")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--plate", required=True)
    ap.add_argument("--pivot", required=True)
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--frames", type=int, help="frames in the shot (default: the board's count with --shot)")
    ap.add_argument("--at", type=int, required=True, help="shot frame on which it lets go")
    ap.add_argument("--angle", type=float, default=48.0)
    ap.add_argument("--tilt", type=float, default=30.0, help="how far below level it points before it falls, degrees")
    ap.add_argument("--len", dest="length", type=float, default=0.45)
    ap.add_argument("--back", type=float, default=0.28)
    ap.add_argument("--bounce", type=float, default=0.35)
    ap.add_argument("--shape")
    ap.add_argument("--rain", help="angle,heavy,gain for a layers.rain pass over the result, e.g. 5,1.0,0.8")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--sheet")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    SIZE = cvio.size_arg(a.size)
    dst, want, _ = cvio.target(a)
    nfr = a.frames or want
    if not nfr:
        raise SystemExit("--frames is needed (the shot's frame count)")
    px, py = (float(v) for v in a.pivot.split(","))
    T = cvio.read(a.take, SIZE, interp=cv2.INTER_LANCZOS4)
    f0 = int(round(a.t0 * fps))
    base = [T[min(len(T) - 1, f0 + i)] for i in range(nfr)]
    plate = cvio.read(a.plate, SIZE)[0].astype(np.float32)
    spr = base[a.at].astype(np.float32)                 # the thing as the take shows it the frame it lets go

    # The thing's outline is traced by hand (--shape): a difference against the plate was tried first and failed,
    # because a wet box has a lit top and a black underside, and the underside and the inside of its hood are as dark
    # as the sky, so the key left them behind. "front" is what stays put IN FRONT of the thing (the bracket arm and
    # hinge): it is drawn back on top from every frame of the take, and where it hid the thing, the thing is filled in
    # by copying its own surface from `fill` pixels away, so no hole opens beside the hinge as it turns.
    sh = load_shape(a)

    def poly(pts):
        return cv2.fillPoly(np.zeros(SIZE[::-1], np.uint8), [np.int32(pts)], 255,
                            lineType=cv2.LINE_AA).astype(np.float32) / 255
    head = poly(sh["head"])
    front = poly(sh["front"]) if sh.get("front") else np.zeros_like(head)
    if sh.get("front_disc"):
        cx, cy, r = sh["front_disc"]
        cv2.circle(front, (int(cx), int(cy)), int(r), 1.0, -1, cv2.LINE_AA)
    front = cv2.GaussianBlur(front, (0, 0), 0.8)
    dx, dy = sh.get("fill", [0, 0])
    if dx or dy:
        src = cv2.warpAffine(spr, np.float32([[1, 0, -dx], [0, 1, -dy]]), SIZE, borderMode=cv2.BORDER_REPLICATE)
        hid = cv2.GaussianBlur(np.minimum(head, cv2.dilate(front, np.ones((5, 5), np.uint8))), (0, 0), 2.0)[..., None]
        spr = spr * (1 - hid) + src * hid
    matte = cv2.GaussianBlur(head, (0, 0), 1.0)

    # the plate was painted from the start frame and sits a few pixels off: slide it until the part that stays put
    # (the bracket) lies on the take's
    def grey(im):
        return cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(im, 0, 255)), cv2.COLOR_BGR2GRAY).astype(np.float32),
                                (0, 0), 1.5)
    gs, gp = grey(base[a.at].astype(np.float32)), grey(plate)
    ys, xs = np.where(front > 0.5)
    if len(xs):
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        m = 24
        res = cv2.matchTemplate(gp[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m], gs[y0:y1, x0:x1],
                                cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        sx, sy = (x0 - max(0, x0 - m)) - loc[0], (y0 - max(0, y0 - m)) - loc[1]
        plate = cv2.warpAffine(plate, np.float32([[1, 0, sx], [0, 1, sy]]), SIZE, borderMode=cv2.BORDER_REPLICATE)
        print(f"plate slid by {sx},{sy} (match {score:.2f})")
    # The plate is never the take's exact shade (a painted copy of the start frame against a take that has drifted
    # darker): laid in as it is, the old place of the thing shows as a patch with an edge. So per frame the plate is
    # corrected by the smooth difference between the take and the plate, measured only outside the thing and carried
    # across the hole (blur of the difference over blur of where it is known). Its texture stays, its shade follows.
    known = 1.0 - cv2.dilate(np.maximum(np.float32(head > 0.02), np.float32(front > 0.02)), np.ones((25, 25), np.uint8))
    kb = np.maximum(cv2.GaussianBlur(known, (0, 0), 28), 1e-3)[..., None]

    def behind(frame):
        diff = (frame - plate) * known[..., None]
        return np.clip(plate + cv2.GaussianBlur(diff, (0, 0), 28) / kb, 0, 255)

    # The patch has no edge to find: it is whole over the thing's old place and six pixels round it, then fades out over
    # sixty. With a tight patch and a five-pixel edge, the old outline of the thing could be picked out against the
    # sky: plain painted sky inside it, the take's own cloud outside.
    hole = cv2.GaussianBlur(cv2.dilate(np.uint8(head > 0.02), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (73, 73)))
                            .astype(np.float32), (0, 0), 12.0)
    look = np.uint8(np.clip(spr * (0.3 + 0.7 * matte[..., None]), 0, 255))
    cv2.circle(look, (int(px), int(py)), 6, (0, 0, 255), 2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst.with_name(dst.stem + "_hinge_matte.png")), look)

    th, first = swing(math.radians(a.angle), a.length, a.back, a.bounce, (nfr - a.at + 2) / fps, math.radians(a.tilt))
    rgba = np.dstack([spr, matte * 255])
    out = [f.copy() for f in base]
    K = 9
    for i in range(a.at, nfr):
        t = (i - a.at) / fps
        fr = base[i].astype(np.float32)
        bg = fr * (1 - hole[..., None]) + behind(fr) * hole[..., None]
        acc = np.zeros((SIZE[1], SIZE[0], 4), np.float32)
        for k in range(K):                              # half-open shutter: a quarter frame either side
            ang = math.degrees(th(max(0.0, t + (k / (K - 1) - 0.5) * 0.5 / fps)))
            M = cv2.getRotationMatrix2D((px, py), ang, 1.0)          # + = anticlockwise on screen: left end down
            wv = cv2.warpAffine(rgba, M, SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            al = wv[..., 3:4] / 255
            acc[..., :3] += wv[..., :3] * al
            acc[..., 3:] += al
        al = acc[..., 3:] / K
        col = acc[..., :3] / np.maximum(acc[..., 3:], 1e-4)
        comp = bg * (1 - al) + col * al
        keep_front = base[i].astype(np.float32) * front[..., None]
        out[i] = np.uint8(np.clip(comp * (1 - front[..., None]) + keep_front, 0, 255))
    cvio.write(dst, out)
    if a.rain:
        ang, heavy, gain = a.rain.split(",")
        tmp = dst.with_name(dst.stem + "_dry.mp4")
        dst.replace(tmp)
        r = config.run_tool("layers.rain", [tmp, dst, "--angle", ang, "--heavy", heavy, "--gain", gain])
        if r.returncode:
            tmp.replace(dst)
            raise SystemExit("the rain layer failed: the clip is left dry")
        tmp.unlink()
        out = cvio.read(dst)
    if a.shot and not a.out:
        cvio.mark(dst, "hingedrop")
    print(f"-> {dst} {len(out)} frames; lets go at frame {a.at}, "
          + (f"meets its stop at frame {a.at + first * fps:.1f} ({first:.2f} s later)" if first is not None
             else "never reaches its stop"))
    if a.sheet:
        idx = sorted(set([0, a.at - 1] + list(range(a.at, min(nfr, a.at + 12))) + [nfr - 1]))
        cvio.sheet(a.sheet, out, idx, cols=5, tile=(512, 288))


if __name__ == "__main__":
    main()
