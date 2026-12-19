"""Rain as a layer of its own, laid over a finished shot.

Rain painted into a start frame does not survive a video model: LTX stops it and crawls the drops over a face, and H3
turned the same painted rain into a growing column of water (twice, on one shot). So frames and background plates are
made dry of falling rain (frames/dry.py), takes are not told about rain, and the rain is drawn here, on top of the
composite: three sheets at three depths, every drop keeping its own path from frame to frame so it reads as falling
water, lit by what is behind it (backlit rain only shows against light).

  python -m filmkit.layers.rain <clip.mp4> <out.mp4> [--angle 6] [--heavy 1.0] [--fast 1.0] [--soft 1.0] [--seed 7]
        [--front <matte.mp4>] [--gain 1.0] [--only far|near] [--toward 0.7,0.15] [--where <mask.png>]

--angle   degrees the rain leans (positive = falling to the right). Keep one angle and weight through a scene.
--heavy   how many drops (1 = steady rain, 1.6 = pouring, 0.5 = drizzle). --fast scales the fall speed.
--soft    larger = bigger, softer near drops (a close-up: 1.6).
--front   a matte of the people in front (white = person): the two far sheets fall behind them, the near sheet in front.
          Drawn straight across a lit face, rain reads as scratch lines on the film: a face that fills the frame
          needs it.
--gain    brightness of the rain. Look at the result: it must read as water in the light, not as scratches.
--toward  x,y (fractions of the frame): the camera looks UP into the rain, and the drops come at the lens. The streaks
          then run outward from that point (where straight up is in the picture: the roof opening), not in parallel:
          parallel streaks over an upward view read as scratches on the lens. --angle is ignored.
--where   a grey picture (white = rain falls here). Rain does not fall indoors: inside a building it falls only under
          an open roof, and a shot inside that does not show the opening has no falling rain at all (its people can be
          wet from outside). A relative path is read from the work folder.

The shots that get rain, and at what angle and weight, are listed in rain_shots.json in the work folder (`entry()`):
the layered-shot tools (layers.py, persons.py) put it on when they composite, the edit (edit/cut.py) on plain takes.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers.common import FPS, frames as _frames, write as _write


def frames(path, grey=False):
    return _frames(path, grey=grey)


def write(path, fr):
    _write(path, fr, FPS)


def shots():
    """rain_shots.json from the work folder: {shot id: entry}; keys starting with "_" are notes."""
    f = config.get().work / "rain_shots.json"
    if not f.is_file():
        return {}
    return {k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def entry(sid):
    """The shot's rain settings, or None. An entry with "by_hand": true is a note only (that shot's rain is made by
    hand): the tools skip it."""
    wet = shots().get(sid)
    if not wet or wet.get("by_hand"):
        return None
    return wet


class Rain:
    """Three sheets of drops for n frames of a W x H picture. Counts and speeds are for a 1280 x 720 frame and scale.
    A first version with 1,700 short fat dashes in one cold white read as scratches beside the rain an image model
    paints. Painted rain is thousands of thin streaks, long from the shutter, the colour of the lamp that lights them,
    bright only in the light and next to nothing in the dark. So: many, thin, long, tinted, lit."""
    #         drops  px/frame  streak (x fall)  width  brightness  blur
    SHEETS = ((5200, 15, 1.0, 1, 0.20, 0.5), (2300, 30, 1.25, 1, 0.38, 0.6), (240, 62, 1.35, 2, 0.50, 1.7))
    LEVELS = 4                                             # brightness classes a sheet is drawn in

    def __init__(self, n, W, H, angle=6.0, heavy=1.0, fast=1.0, soft=1.0, seed=7):
        rng = np.random.default_rng(seed)
        self.n, self.W, self.H = n, W, H
        k = H / 720.0
        self.sheets = []
        for cnt, sp, st, wd, br, bl in self.SHEETS:
            cnt = max(1, int(cnt * heavy * (W * H) / (1280 * 720)))
            th = np.radians(angle + rng.normal(0, 1.2, cnt))                  # every drop leans a little differently
            dx, dy = np.sin(th), np.cos(th)
            reach = H * 1.35 / max(float(np.cos(np.radians(abs(angle) + 4))), 0.25)
            ex = abs(float(np.sin(np.radians(abs(angle) + 4)))) * reach
            self.sheets.append(dict(sp=sp * fast * k * rng.uniform(0.85, 1.15, cnt), st=st,
                                    wd=max(1, int(round(wd * soft * k))), br=br, bl=bl * soft * k,
                                    lev=rng.integers(0, self.LEVELS, cnt), dx=dx, dy=dy, reach=reach,
                                    x0=rng.uniform(-ex - 60, W + ex + 60, cnt), s0=rng.uniform(0, reach, cnt)))

    def sheet(self, i, k):
        """(H, W) float32 0..1: the light sheet k adds in frame i."""
        L = self.sheets[k]
        im = np.zeros((self.H, self.W), np.uint8)
        s = (L["s0"] + i * L["sp"]) % L["reach"]
        x, y = L["x0"] + L["dx"] * s, -0.18 * self.H + L["dy"] * s
        ln = L["sp"] * L["st"]                              # a shutter's worth of fall
        seg = np.stack([np.stack([x, y], 1), np.stack([x + L["dx"] * ln, y + L["dy"] * ln], 1)], 1)
        for v in range(self.LEVELS):
            pts = seg[L["lev"] == v]
            if len(pts):
                g = int(255 * L["br"] * (0.45 + 0.55 * (v + 1) / self.LEVELS))
                cv2.polylines(im, list(np.round(pts * 16).astype(np.int32)), False, g, L["wd"], cv2.LINE_AA, 4)
        return cv2.GaussianBlur(im, (0, 0), max(L["bl"], 0.3)).astype(np.float32) / 255.0


def lit(frame, front=None):
    """Where rain shows, and in what colour. Rain is lit in the air by the lamps, so it is bright in a glow around
    every light source (not only where the picture behind it is bright), takes that light's colour, and is next to
    nothing in the dark. A person is not a lamp: with their cut-out given, their lit face adds nothing (without it the
    rain was brightest exactly across a lit face and read as scratches on the film)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lum = small.max(2)
    hl = lum ** 1.6
    if front is not None:
        hl = hl * (1 - cv2.dilate(cv2.resize(front, (w // 8, h // 8), interpolation=cv2.INTER_AREA),
                                  np.ones((5, 5), np.uint8)))
    g1 = cv2.GaussianBlur(hl, (0, 0), w / 8 * 0.035)
    g2 = cv2.GaussianBlur(hl, (0, 0), w / 8 * 0.13)
    k = np.clip(0.07 + 1.0 * g1 + 2.4 * g2, 0, 1.5)
    col = cv2.GaussianBlur(small * hl[..., None], (0, 0), w / 8 * 0.10) + 1e-4
    col = col / col.max(2, keepdims=True)                  # the hue of the light nearby
    col = 0.5 * col + 0.5 * np.array((1.0, 0.92, 0.86), np.float32)       # half that, half cold white (BGR)
    up = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
    return up(k), up(col)


def bend(sheet, w, h, cx, cy, maxr):
    """A sheet drawn on an (angle x radius) canvas - width = once round, height = out from the centre - bent so that its
    streaks run outward from (cx, cy). Drops spread evenly over that canvas crowd together near the centre, so they are
    faded in over the first quarter of the way out."""
    pol = np.ascontiguousarray(sheet.T)                    # rows = angle, columns = radius (warpPolar's own layout)
    pol = pol * np.clip(np.arange(pol.shape[1], dtype=np.float32) / (0.25 * pol.shape[1]), 0, 1) ** 1.5
    return cv2.warpPolar(pol, (w, h), (cx, cy), maxr, cv2.WARP_INVERSE_MAP | cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)


def where_of(wet, w, h):
    """The part of the picture the rain falls in: the entry's "where", a grey picture (white = rain, black = none),
    relative to the work folder unless absolute. Inside a building the rain falls only under the hole in the roof,
    and a shot that does not show the hole has no falling rain at all."""
    p = (wet or {}).get("where")
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = config.get().work / path
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        sys.exit(f"rain: no such picture: {path}")
    return cv2.resize(m, (w, h)).astype(np.float32) / 255.0


def over(frame, far, near, front=None, gain=1.0, light=None, where=None):
    """The rain screened over the picture; the far sheets fall behind whoever is in front."""
    f = frame.astype(np.float32)
    k, col = light if light is not None else lit(frame, front)
    if where is not None:                                  # only where the sky is open
        far = far * where
        near = near * where
    if front is not None:
        far = far * (1 - 0.94 * front)
        near = near * (1 - 0.6 * front)                    # few and faint in front of a face
    a = np.clip((far + near) * k * gain, 0, 1)[..., None] * col
    return np.uint8(np.clip(f + a * (255.0 - f), 0, 255))  # screen: it adds light and never clips to a flat white


def layer(fr, wet, mattes=None):
    """A rain_shots.json entry drawn over a list of frames (mattes: the people in front, 0..1, or None)."""
    h, w = fr[0].shape[:2]
    R = Rain(len(fr), w, h, wet.get("angle", 6), wet.get("heavy", 1.0), wet.get("fast", 1.0), wet.get("soft", 1.0),
             wet.get("seed", 7))
    wh = where_of(wet, w, h)
    return [over(f, R.sheet(i, 0) + R.sheet(i, 1), R.sheet(i, 2),
                 None if mattes is None else mattes[min(i, len(mattes) - 1)], wet.get("gain", 1.0), where=wh)
            for i, f in enumerate(fr)]


def describe(wet):
    return (f"rain layer on top (angle {wet.get('angle', 6)}, heavy {wet.get('heavy', 1.0)}, "
            f"gain {wet.get('gain', 1.0)}"
            f"{', only where the roof is open' if wet.get('where') else ''})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--angle", type=float, default=6.0)
    ap.add_argument("--heavy", type=float, default=1.0)
    ap.add_argument("--fast", type=float, default=1.0)
    ap.add_argument("--soft", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--front")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--only", choices=("far", "near"))
    ap.add_argument("--toward")
    ap.add_argument("--where", help="a grey picture: the rain falls only where it is white (relative: the work folder)")
    config.add_args(ap, only={"work", "out", "root", "board", "boards"})
    a = ap.parse_args()
    config.from_args(a)
    src = frames(a.clip)
    if not src:
        sys.exit(f"nothing to read in {a.clip}")
    h, w = src[0].shape[:2]
    mat = None
    if a.front:
        mat = [cv2.resize(m, (w, h)).astype(np.float32) / 255.0 for m in frames(a.front, grey=True)]
    if a.toward:                                           # looking up: draw on an (angle x radius) canvas and bend it
        cx, cy = (float(v) for v in a.toward.split(","))
        cx, cy = cx * w, cy * h
        maxr = float(max(np.hypot(x - cx, y - cy) for x in (0, w) for y in (0, h)))
        rain = Rain(len(src), 6000, int(maxr * 720 / h), 0.0, a.heavy * 0.5, a.fast, a.soft, a.seed)
        get = lambda i, k: bend(rain.sheet(i, k), w, h, cx, cy, maxr)  # noqa: E731
    else:
        rain = Rain(len(src), w, h, a.angle, a.heavy, a.fast, a.soft, a.seed)
        get = rain.sheet
    wh = where_of({"where": a.where}, w, h)
    out = []
    for i, f in enumerate(src):
        far = get(i, 0) + get(i, 1) if a.only != "near" else 0.0
        near = get(i, 2) if a.only != "far" else 0.0
        out.append(over(f, far, near, None if mat is None else mat[min(i, len(mat) - 1)], a.gain, where=wh))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write(a.out, out)
    print(f"{a.clip} -> {a.out}: rain over {len(out)} frames (angle {a.angle}, heavy {a.heavy}"
          f"{', behind the people in ' + Path(a.front).name if a.front else ''})")


if __name__ == "__main__":
    main()
