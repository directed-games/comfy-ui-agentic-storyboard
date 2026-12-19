"""Windows that come on across a dark city, WHEN the song says: one lit still, its dark twin, and every window switched
on at its own moment.

  python -m filmkit.layers.windows twin <lit.png> <dark.png> [--box x,y,w,h] [--dim]
        the dark twin: every warm lit window painted out (and, with --box, whatever bright thing is inside that box:
        a sign, a lit ring on a tower, that has to be dark too). Use it as the start frame of the plate take.
  python -m filmkit.layers.windows build <lit.png> <out.mp4> (--t0 S --t1 S | --shot ID) --first x,y@S[,x,y@S...]
        --spread S-S [--plate take.mp4 --plate-start S] [--box x,y,w,h] [--push 1.03] [--kill x,y,r@S]
        [--curve disc|double] [--dim] [--size 1280x720] [--sheet out.jpg]
        the shot: the plate (a moving take of the dark twin; without one, the dark twin itself) and on it each window
        switched on at its own moment. --first: the windows nearest those points come on at those song times, alone.
        --spread: all the rest, outward from the first ones ('disc': the front moves outward at one speed, so the
        number lit grows with its area; 'double': the number lit doubles at an even rate - slow, then all at once).
        --kill: the windows within r of a point go dark at that time (and stay dark).
        --dim (twin and build alike): a close view with a few big windows - they are turned down, not painted out.
  Times are seconds of the song; t0-t1 is the shot (--shot reads them from the board). Video only, the film's rate.

For "one point of light on black becomes thousands" as a PLACE instead of a diagram: the points are real windows. Two
pictures are needed and they must fit each other to the pixel, and a picture model never returns the same picture
twice. So only ONE is generated - the city with its windows lit - and the dark one is made from it here. Each window
catches like a lamp (on, a dip, on) and then shimmers a little on its own. A lit window is found as warm and bright, so
cold floodlit buildings stay as they are.
"""
import argparse
import sys

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.layers import cvio


def warm(im):
    """Mask of the lit windows: warm and bright (cold white floodlight is not a window). Dim far ones count too."""
    b, g, r = [im[..., k].astype(np.int32) for k in range(3)]
    return ((r > 52) & (r - b > 20) & (r > 1.22 * b) & (g > 0.45 * r)).astype(np.uint8)


def twin(lit, box=None, dim=False):
    """(the dark twin, the mask of what was taken out)."""
    if dim:      # a few BIG windows (a close view): a painted-out window is a smudge, so each one is turned down
        # instead - the same room behind the same glass, with its lamp off
        core = cv2.morphologyEx(warm(lit), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        f = lit.astype(np.float32)
        g = cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY)
        shade = (g < 60) & (cv2.dilate(core, np.ones((61, 61), np.uint8)) == 0)       # the unlit city: its own colour
        rg = np.median(f[..., 1][shade] / (f[..., 0][shade] + 1))
        rr = np.median(f[..., 2][shade] / (f[..., 0][shade] + 1))
        cold = np.dstack([f[..., 0], f[..., 0] * rg, f[..., 0] * rr])     # the same pixel with the lamp's warmth out
        z = cv2.GaussianBlur(cv2.dilate(core, np.ones((41, 41), np.uint8)).astype(np.float32), (0, 0), 7)[..., None]
        d = f * (1 - z) + np.minimum(f, cold) * z                    # round the window: the spill goes, brick stays
        c = cv2.GaussianBlur(cv2.dilate(core, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
        glass = np.percentile(g[shade], 25)                               # what dark glass looks like in this picture
        k = glass / max(1.0, cv2.cvtColor(np.clip(cold, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)[core > 0].mean())
        return np.clip(d * (1 - c) + cold * k * c, 0, 255).astype(np.uint8), core
    m = cv2.dilate(warm(lit), np.ones((5, 5), np.uint8))
    if box:
        x, y, w, h = box
        bm = np.zeros_like(m)
        g = cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY)
        bm[y:y + h, x:x + w] = (g[y:y + h, x:x + w] > 70).astype(np.uint8)
        m |= cv2.dilate(bm, np.ones((21, 21), np.uint8))                 # its glow in the air as well
    return cv2.inpaint(lit, m, 4, cv2.INPAINT_TELEA), m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["twin", "build"])
    ap.add_argument("lit")
    ap.add_argument("out")
    ap.add_argument("--box", help="x,y,w,h: a bright thing in this box goes dark in the twin too")
    ap.add_argument("--dim", action="store_true")
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--shot", help="read t0, t1 from this board shot's song_in, song_out")
    ap.add_argument("--first", help="x,y@S[,x,y@S...]")
    ap.add_argument("--spread", help="S-S")
    ap.add_argument("--plate")
    ap.add_argument("--plate-start", type=float, default=0.0)
    ap.add_argument("--push", type=float, default=1.0)
    ap.add_argument("--kill", help="x,y,r@S")
    ap.add_argument("--curve", choices=["disc", "double"], default="disc")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--sheet")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    W, H = cvio.size_arg(a.size)
    box = [int(v) for v in a.box.split(",")] if a.box else None
    lit = cvio.read(a.lit, (W, H))[0]
    dark, m = twin(lit, box, a.dim)
    if a.mode == "twin":
        cv2.imwrite(a.out, dark)
        n = cv2.connectedComponents(warm(lit))[0] - 1
        print(f"{a.out}: {n} windows painted out" + (", the box too" if box else ""))
        return
    if a.shot:
        s = boardio.shot(a.shot)
        t0, t1 = boardio.span(s)
    else:
        t0, t1 = a.t0, a.t1
    if t0 is None or t1 is None or not a.first or not a.spread:
        sys.exit("build needs --t0 --t1 (or --shot), --first and --spread")
    nfr = round(t1 * fps) - round(t0 * fps)
    # the light each window adds, and which window every pixel belongs to
    add = np.clip(lit.astype(np.float32) - dark.astype(np.float32), 0, None)
    src_m = m if a.dim else warm(lit)
    glow = cv2.GaussianBlur(cv2.dilate(src_m, np.ones((31, 31) if a.dim else (9, 9), np.uint8)).astype(np.float32),
                            (0, 0), 3)
    add *= np.clip(glow * 1.6, 0, 1)[..., None]         # only the windows' own light (not the box, which the twin lost)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(src_m, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2]
    if not keep:
        sys.exit("no lit windows found in the picture")
    cen = {i: cen[i] for i in keep}
    # every pixel of the glow belongs to its nearest window
    core = np.isin(lab, keep)
    _, idx = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.zeros(idx.max() + 1, np.int32)
    owner[idx[core]] = lab[core]
    own = owner[idx]                                    # (H, W) -> window id
    on = {}                                             # window id -> song time it comes on
    rng = np.random.default_rng(a.seed)
    firsts = []
    parts = a.first.replace("@", ",").split(",")
    for k in range(0, len(parts), 3):
        x, y, t = float(parts[k]), float(parts[k + 1]), float(parts[k + 2])
        i = min((i for i in keep if i not in on), key=lambda i: (cen[i][0] - x) ** 2 + (cen[i][1] - y) ** 2)
        on[i] = t
        firsts.append(i)
        print(f"first: window at {cen[i].round().tolist()} ({stats[i, cv2.CC_STAT_AREA]} px) on at {t}")
    s0, s1 = [float(v) for v in a.spread.split("-")]
    rest = [i for i in keep if i not in on]
    c0 = np.mean([cen[i] for i in firsts], axis=0)
    d = np.array([np.hypot(*(cen[i] - c0)) for i in rest])
    order = np.argsort(d * (1 + 0.35 * rng.random(len(rest))))        # outward, not in a clean ring
    for rank, j in enumerate(order):
        u = np.log2(2 + rank) / np.log2(2 + len(rest)) if a.curve == "double" else np.sqrt((rank + 1) / len(rest))
        on[rest[j]] = s0 + (s1 - s0) * u
    off = {}
    if a.kill:
        xyr, t = a.kill.split("@")
        x, y, r = [float(v) for v in xyr.split(",")]
        for i in keep:
            if np.hypot(cen[i][0] - x, cen[i][1] - y) < r:
                off[i] = float(t)
    tmax = max(keep) + 1
    T_on = np.full(tmax, 1e9, np.float32)
    T_off = np.full(tmax, 1e9, np.float32)
    seed = rng.random(tmax).astype(np.float32)
    for i, t in on.items():
        T_on[i] = t
    for i, t in off.items():
        T_off[i] = t
    Ton, Toff, Sd = T_on[own], T_off[own], seed[own]
    plate = None
    if a.plate:
        plate = cv2.VideoCapture(a.plate)
        plate.set(cv2.CAP_PROP_POS_FRAMES, round(a.plate_start * fps))
    env = np.array([0.0, 0.75, 0.2, 0.95, 1.0], np.float32)             # a lamp catching: on, dip, on
    frames, sheet = [], []
    base = dark.astype(np.float32)
    for f in range(nfr):
        t = t0 + f / fps
        if plate is not None:
            ok, p = plate.read()
            if ok:
                base = cvio.fit(p, (W, H), cv2.INTER_LANCZOS4).astype(np.float32)
        k = np.clip(np.floor((t - Ton) * fps).astype(np.int32) + 1, 0, 4)
        al = env[k] * (1 + 0.05 * np.sin(2 * np.pi * (1.3 * t + Sd)))    # and a living shimmer after
        al = np.where(t >= Toff, 0.0, al)
        fr = base + add * al[..., None]
        if a.push != 1.0:
            s = 1 + (a.push - 1) * f / max(1, nfr - 1)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, s)
            fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LANCZOS4)
        fr = np.clip(fr, 0, 255).astype(np.uint8)
        frames.append(fr)
        if f % max(1, nfr // 8) == 0 or f == nfr - 1:
            lit_n = int((T_on <= t).sum() - (T_off <= t).sum())
            sheet.append(cv2.putText(cv2.resize(fr, (640, 360)), f"{t:.2f}s  {lit_n} lit", (6, 22),
                                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 2))
    cvio.write(a.out, frames, fps=fps, crf=12, preset="slow")
    print(f"{a.out}: {nfr} frames, {len(keep)} windows")
    if a.sheet:
        while len(sheet) % 3:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(a.sheet, np.vstack([np.hstack(sheet[k:k + 3]) for k in range(0, len(sheet), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
