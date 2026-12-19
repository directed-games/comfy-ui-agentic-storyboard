"""A dark figure that moves in front of a bright background, from two takes of one frame: both layers animated.

  python -m filmkit.layers.frontback <front take> <back take> (--shot ID | --out FILE) [--frames N]
        [--front-start S] [--back-start S] [--matte <front take's matte.mp4> --matte-start S] [--floor 0.78]
        [--clean-frames 124] [--no-reflection] [--matte-out FILE] [--alpha-only [--compare <clip>]]
        [--size 1280x720] [--sheet out.jpg]

For a shot where someone walks up to a lit background (a wall of screens, a lit window, a bright sign) and the
background has to live too. One take cannot do both: it moves the person and freezes the wall, or the reverse. So:
  back   the background alone, set in motion on its own (a take of the frame with the person painted out)
  front  the person walking up and stopping (a take of the full frame), cut out frame by frame
The cut-out does not trust a general matte: a matting model (layers/matte, BiRefNet) takes the brightest thing in the
frame as the subject and joins the person to it. Here the front take's background does not move, so the brightest each
pixel gets over the take (--clean-frames) is the empty background, and the person is what is clearly darker than it.
The matte (--matte, optional) only adds what lies right next to that below --floor (fraction of the height): legs and
a coat hem on a dark floor, where nothing is darker than the floor. Where the outline overshoots onto plain background
(the take matches its empty background there), the back layer shows. The person's reflection on a wet floor, straight
below them, is carried over the same way (where the front take differs from the back layer); --no-reflection drops it.

The back take is lined up on the front take's first frame away from the person (two takes of one frame sit a few
pixels and a little light apart) and its light matched per colour.
--matte-out writes the person's cut-out as a grey clip (white = them), for an effect that has to go BEHIND them (a box
or type drawn on the wall); --alpha-only writes only that, so a finished clip is not rewritten (--compare <clip> checks
that the rebuild matches it frame for frame).
"""
import argparse

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("front")
    ap.add_argument("back")
    ap.add_argument("--frames", type=int, help="frames to write (default: the board's count with --shot)")
    ap.add_argument("--front-start", type=float, default=0.0)
    ap.add_argument("--back-start", type=float, default=0.4)
    ap.add_argument("--matte", help="the front take's matte from layers/matte (white = subject)")
    ap.add_argument("--matte-start", type=float, help="seconds into the matte clip (default: --front-start)")
    ap.add_argument("--floor", type=float, default=0.78, help="the floor starts this far down the picture")
    ap.add_argument("--clean-frames", type=int, default=124,
                    help="frames of the front take that make its empty background")
    ap.add_argument("--no-reflection", action="store_true")
    ap.add_argument("--matte-out")
    ap.add_argument("--alpha-only", action="store_true")
    ap.add_argument("--compare")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--sheet")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    W, H = cvio.size_arg(a.size)
    size = (W, H)
    if a.alpha_only and not a.matte_out:
        raise SystemExit("--alpha-only writes only the cut-out: give --matte-out <file>")
    if a.alpha_only:
        dst, want = None, a.frames
        if a.shot and not want:
            _, want, _ = cvio.target(argparse.Namespace(shot=a.shot, out="-"))
    else:
        dst, want, _ = cvio.target(a)
    n = a.frames or want
    if not n:
        raise SystemExit("--frames is needed")
    P = cvio.read(a.back, size, start_sec=a.back_start, count=n, hold=True, interp=cv2.INTER_CUBIC)
    Wk = cvio.read(a.front, size, start_sec=a.front_start, count=n, hold=True, interp=cv2.INTER_CUBIC)
    if a.matte:
        ms = a.front_start if a.matte_start is None else a.matte_start
        M = [x.astype(np.float32) / 255 for x in cvio.read(a.matte, size, start_sec=ms, count=n, hold=True, grey=True,
                                                            interp=cv2.INTER_CUBIC)]
    else:
        M = [np.zeros((H, W), np.float32)] * n

    # the clean background: the brightest each pixel gets over the front take
    allw = cvio.read(a.front, size, count=a.clean_frames, interp=cv2.INTER_CUBIC)
    clean = np.max(np.stack([cv2.GaussianBlur(x, (0, 0), 0.8) for x in allw]).astype(np.float32), axis=0)

    # the back layer onto the front take's picture, measured on the first frames away from the person
    d0 = (clean - cv2.GaussianBlur(Wk[0], (0, 0), 0.8).astype(np.float32)).max(axis=2)
    first_fig = np.maximum((d0 > 21).astype(np.uint8), (M[0] > 0.2).astype(np.uint8))
    away = (cv2.dilate(first_fig, np.ones((61, 61), np.uint8)) == 0).astype(np.uint8)
    g0 = cv2.cvtColor(Wk[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(P[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    A = np.eye(2, 3, dtype=np.float32)
    try:
        _, A = cv2.findTransformECC(g0, g1, A, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), away, 5)
    except cv2.error:
        pass
    P = [cv2.warpAffine(p, A, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
         for p in P]
    sel = away > 0
    gain = (Wk[0][sel].reshape(-1, 3).mean(0) + 1) / (P[0][sel].reshape(-1, 3).mean(0) + 1)   # per colour
    P = [np.clip(p.astype(np.float32) * gain, 0, 255) for p in P]

    out, cover, alphas = [], [], []
    floor = np.zeros((H, W), np.float32)
    floor[int(a.floor * H):] = 1
    for i in range(n):
        w = Wk[i].astype(np.float32)
        d = (clean - cv2.GaussianBlur(w, (0, 0), 0.8)).max(axis=2)
        dark = np.clip((d - 10) / 22, 0, 1)
        core = (dark > 0.5).astype(np.uint8)
        n_lab, lab, st, _ = cv2.connectedComponentsWithStats(core)
        if n_lab > 1:                                   # the biggest piece is the person, with the pieces close to it
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            reach = cv2.dilate((lab == k).astype(np.uint8), np.ones((61, 61), np.uint8))
            keep = [j for j in range(1, n_lab) if st[j, cv2.CC_STAT_AREA] >= 12 and reach[lab == j].any()]
            core = np.isin(lab, keep).astype(np.uint8)
        near = cv2.dilate(core, np.ones((15, 15), np.uint8)).astype(np.float32)
        legs = (M[i] * near * floor > 0.5).astype(np.uint8)
        # one solid figure: the pieces closed into the outline and the holes filled (inside it, a gap is the same
        # background in both takes, so the outline is what has to be right, and it is sharpest against the light)
        solid = cv2.morphologyEx(np.maximum(core, legs), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        ff = solid.copy()
        mask = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(ff, mask, (0, 0), 1)
        solid = np.maximum(solid, 1 - ff)
        # ...but where the outline overshoots onto plain background (the take matches its empty background there),
        # the back layer shows
        wall = np.clip((14 - np.abs(w - clean).max(axis=2)) / 8, 0, 1)
        keep_fig = np.maximum.reduce([cv2.dilate(dark, np.ones((3, 3), np.uint8)), legs.astype(np.float32), 1 - wall])
        m = cv2.GaussianBlur(solid.astype(np.float32) * keep_fig, (0, 0), 1.0)
        # the reflection on a wet floor, straight below the person: where the take differs from the back layer there
        r = np.zeros((H, W), np.float32)
        ys, xs = np.nonzero(core)
        if len(ys) and not a.no_reflection:
            x0, x1, yb = max(0, xs.min() - 15), min(W, xs.max() + 15), ys.max()
            col = np.zeros((H, W), np.float32)
            col[yb - 4:, x0:x1] = 1
            diff = np.clip((np.abs(w - P[i]).max(axis=2) - 12) / 25, 0, 1)
            r = cv2.GaussianBlur(col, (0, 0), 5) * diff * (1 - m)
        a3 = np.maximum(m, r)[..., None]
        out.append(np.clip(P[i] * (1 - a3) + w * a3, 0, 255).astype(np.uint8))
        cover.append(float(m.mean()))
        alphas.append(np.uint8(np.clip(a3[..., 0], 0, 1) * 255))
    if a.matte_out:
        cvio.write(a.matte_out, alphas, crf=8, grey=True)
        print(f"cut-out: {n} frames -> {a.matte_out}")
    if a.alpha_only:
        if a.compare:
            have = cvio.read(a.compare, size, count=n, hold=True)
            err = [float(np.abs(x.astype(np.float32) - y.astype(np.float32)).mean()) for x, y in zip(out, have)]
            print(f"rebuilt picture against {a.compare}: mean difference {np.mean(err):.2f}, "
                  f"worst frame {max(err):.2f} "
                  "(under 2 = the same build, so the cut-out fits it frame for frame)")
        return
    cvio.write(dst, out, crf=14)
    if a.shot and not a.out:
        cvio.mark(dst, "frontback")
    print(f"{n} frames; the person covers {min(cover):.3f}-{max(cover):.3f} of the frame -> {dst}")
    if a.sheet:
        idx = np.linspace(0, n - 1, 5).astype(int)
        rows = [np.hstack([cv2.resize(x[i], (384, 216)) for i in idx]) for x in (Wk, out)]
        rows.insert(1, np.hstack([cv2.resize(cv2.cvtColor(alphas[i], cv2.COLOR_GRAY2BGR), (384, 216)) for i in idx]))
        cv2.imwrite(a.sheet, np.vstack(rows))


if __name__ == "__main__":
    main()
