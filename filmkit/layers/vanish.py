"""A person in a finished shot comes apart like a bad signal and is gone, while everything else carries on.

  python -m filmkit.layers.vanish <clip.mp4> --plate <same view without them.png> --who <their matte.mp4 | mask.png>
        --go F --gone F (--shot ID | --out FILE)
        [--start S] [--who-live <matte.mp4>] [--keep <matte.mp4>] [--cut-x X] [--still x0,y0,x1,y1] [--plate-frame F]
        [--plate-take <empty view, moving.mp4> --plate-start S] [--pulses F,F] [--jolts F,F]
        [--light x0,y0,x1,y1 --light-off F] [--drop <mask.png> --drop-frame F --drop-hang F --drop-fall F]
        [--reach 200] [--lift 1.3 --pedestal 20] [--seed 4] [--size 1280x720] [--sheet <jpg>]

Why it exists: a video model asked for "one of them breaks up into scan-lines and is gone" either does it by itself
or not at all, and asking for two such things in one take is a gamble on a take whose first one is already right. So
the vanish is done here: bands of their picture slip sideways, go cold and lined like a surveillance feed, flicker, and
drop out one by one to the empty place behind them; the last thin lines blink off.

What it needs, and where each comes from:
  clip     the shot (or the take: --start seconds into it). Every matte below is of the clip as read, frame for frame.
  --plate  the same view with the person gone: one frame of the clip (--plate-frame, default --go), edited by the image
           model ("remove the ... keep everything else exactly"). It is lined up to that frame where nobody stands
           (--still, default: everything well away from the person) and only ever shows through where the person was.
           The plate is a re-made picture: its shade is matched per colour, and in every frame it takes the clip's
           shade from round the hole, so no faint outline of the person is left.
  --plate-take  the empty view set in motion on its own (a take of the plate): backgrounds that do not move read as a
           photograph. With a still plate the person took half the picture with them and left a still: the last frames
           changed by 0.05 of 255 a frame where the take changed by 0.5. Lined up like the still.
  --who    the person, every frame: layers/samtrack "<what they are>" or layers/matte (a difference against the plate
           cannot find a black-clad figure in a dark place). A still mask (.png) is held for the whole clip, snapped to
           the picture's own edges by GrabCut on the first frame (people who barely move); --who-live adds a per-frame
           matte near that silhouette, never less than the held one. --cut-x drops anything right of that column.
  --keep   EVERYBODY nearer the camera than the person, not only whoever overlaps them, joined into one matte. A
           slipping band travels sideways, and one that crosses in front of somebody nearer the lens turns the whole
           thing into an overlay. --reach caps the slide for the same reason. Where the person's hand lies ON someone
           kept, the gap is closed from the kept person's own picture round it, not from the plate.
  --light  a box holding the light they carry (a torch beam): whatever is brighter than the plate there, and is neither
           them nor kept, flickers from the first pulse and is dead at --light-off. Draw the box round the beam over the
           WHOLE clip (it travels with their hand), not round where it starts.
  --drop   a small thing they hold (mask of it, .png): it stays where it was when they go, hangs a moment, then falls
           and tips (gravity in px/s^2 at this picture size: --gravity; 3400 suits a person about 550 px tall).
Timing is in frames of the clip. Put --go, --jolts and --gone on beats (audio/listen.py's beats.json); --pulses are
short warnings before --go. A dark figure in a dark place has nothing to show when it slips: --lift and --pedestal
lift its picture as it turns into a signal, the way a failing video feed does.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def fill_holes(m):
    h, w = m.shape
    inv = (1 - m).astype(np.uint8)
    mm = np.zeros((h + 2, w + 2), np.uint8)
    ff = inv.copy()
    cv2.floodFill(ff, mm, (0, 0), 0)
    return m | ff


def slide(a, dx):
    """A block of rows moved sideways by dx pixels. What leaves the frame is gone (np.roll brought it back in on the
    other side: a sliver of the figure at the far edge of the picture)."""
    out = np.zeros_like(a)
    if dx == 0:
        out[:] = a
    elif 0 < dx < a.shape[1]:
        out[:, dx:] = a[:, :-dx]
    elif -a.shape[1] < dx < 0:
        out[:, :dx] = a[:, -dx:]
    return out


def cold(img):
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
    return (img * 0.25 + g * 0.75) * np.array([1.12, 1.02, 0.86], np.float32)


def held_silhouette(mask_png, first, size, live=None, n=0):
    """A drawn silhouette snapped to the first frame's edges by GrabCut, held; optionally joined with a live matte."""
    W, H = size
    sil = cvio.read(mask_png, size, grey=True)[0] > 128
    gm = np.full((H, W), cv2.GC_BGD, np.uint8)
    near = cv2.dilate(sil.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    core = cv2.erode(sil.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    gm[near] = cv2.GC_PR_BGD
    gm[sil] = cv2.GC_PR_FGD
    gm[core] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(first, gm, None, bg, fg, 4, cv2.GC_INIT_WITH_MASK)
    m0 = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
    m0 = cv2.dilate(m0, np.ones((7, 7), np.uint8))                   # a little extra: video models let people sway
    held = cv2.GaussianBlur(m0.astype(np.float32), (0, 0), 1.6)
    if live is None:
        return [np.uint8(held * 255)] * n
    zone = cv2.GaussianBlur(cv2.dilate(m0, np.ones((61, 61), np.uint8)).astype(np.float32), (0, 0), 6)
    out = []
    for x in cvio.read(live, size, grey=True, count=n, hold=True, interp=cv2.INTER_LINEAR):
        x = x.astype(np.float32) / 255
        out.append(np.uint8(np.maximum(held, cv2.GaussianBlur(np.clip((x - 0.15) / 0.7, 0, 1), (0, 0), 1.2) * zone)
                            * 255))
    return out


def line_up(plate, ref, where, limit=8.0):
    """The affine that lays the plate on ref, measured where nobody stands; identity for a wild fit."""
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                     cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32), M, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), where, 5)
        print(f"plate lined up (match {cc:.2f}, moved {M[0, 2]:.1f},{M[1, 2]:.1f})")
        if abs(M[0, 2]) > limit or abs(M[1, 2]) > limit or abs(M[0, 0] - 1) > 0.03:
            print("  that is too far for a plate made from a frame of this clip: used as it is")
            M = np.eye(2, 3, dtype=np.float32)
    except cv2.error:
        print("plate: could not line it up, used as it is")
    return M


def drop_sprite(mask_png, frame, size):
    """The held thing, cut from `frame` by its drawn mask (GrabCut cannot tell a black object from a black glove)."""
    m = cvio.read(mask_png, size, grey=True)[0]
    ys, xs = np.nonzero(m > 128)
    if not len(xs):
        raise SystemExit(f"{mask_png}: the mask is empty")
    x0, x1, y0, y1 = max(0, xs.min() - 4), xs.max() + 5, max(0, ys.min() - 4), ys.max() + 5
    a = cv2.GaussianBlur((m[y0:y1, x0:x1] > 128).astype(np.float32), (0, 0), 0.9)
    return frame[y0:y1, x0:x1].astype(np.float32), a, (int(x0), int(y0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the clip where the shot starts")
    ap.add_argument("--frames", type=int, help="frames to write (default: the board's count with --shot, else all)")
    ap.add_argument("--plate", required=True)
    ap.add_argument("--plate-frame", type=int)
    ap.add_argument("--plate-take")
    ap.add_argument("--plate-start", type=float, default=0.0)
    ap.add_argument("--who", required=True)
    ap.add_argument("--who-live")
    ap.add_argument("--keep")
    ap.add_argument("--go", type=int, required=True)
    ap.add_argument("--gone", type=int, required=True)
    ap.add_argument("--pulses", default="")
    ap.add_argument("--jolts", default="")
    ap.add_argument("--light")
    ap.add_argument("--light-off", type=int)
    ap.add_argument("--cut-x", type=int)
    ap.add_argument("--still", default="", help="x0,y0,x1,y1: where nobody stands, to line the plate up on")
    ap.add_argument("--drop")
    ap.add_argument("--drop-frame", type=int)
    ap.add_argument("--drop-hang", type=int, help="frame it is left hanging (default --go + 5)")
    ap.add_argument("--drop-fall", type=int, help="frame it starts to fall (default --go + 9)")
    ap.add_argument("--gravity", type=float, default=3400.0)
    ap.add_argument("--tip", type=float, default=35.0, help="degrees a second it tips as it falls")
    ap.add_argument("--reach", type=int, default=200)
    ap.add_argument("--lift", type=float, default=1.3)
    ap.add_argument("--pedestal", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--sheet")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    size = cvio.size_arg(a.size)
    W, H = size
    dst, want, _ = cvio.target(a)
    count = a.frames or want
    fr = cvio.read(a.clip, size, start_sec=a.start, count=count)
    n = len(fr)
    if count and n < count:
        if not a.out:
            raise SystemExit(f"{a.clip} has {n} frames from {a.start} s, the shot wants {count}")
        fr += [fr[-1]] * (count - n)
        n = count
    if str(a.who).lower().endswith((".png", ".jpg")):
        who = held_silhouette(a.who, fr[0], size, a.who_live, n)
    else:
        who = cvio.read(a.who, size, grey=True, count=n, hold=True)
    keep = cvio.read(a.keep, size, grey=True, count=n, hold=True) if a.keep else [np.zeros((H, W), np.uint8)] * n
    rng = np.random.default_rng(a.seed)
    cut_x = W if a.cut_x is None else a.cut_x

    # where nobody stands: a box, or everything well away from the person on the reference frame
    ref_i = min(a.plate_frame if a.plate_frame is not None else a.go, n - 1)
    ref = fr[ref_i]
    where = np.zeros((H, W), np.uint8)
    if a.still:
        x0, y0, x1, y1 = (int(v) for v in a.still.split(","))
        where[y0:y1, x0:x1] = 1
    else:
        busy = np.maximum(who[ref_i] > 128, keep[ref_i] > 128).astype(np.uint8)
        where = 1 - cv2.dilate(busy, np.ones((41, 41), np.uint8))
    # line it up on the frame it was made from: on any other, whatever has moved since pulls the match off
    plate = cvio.read(a.plate, size)[0]
    M = line_up(plate, ref, where)
    plate = cv2.warpAffine(plate, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
    g = [float(ref[..., c][where > 0].mean() + 1) / float(plate[..., c][where > 0].mean() + 1) for c in range(3)]
    gain = np.array(g, np.float32)
    print("plate shade x", [round(v, 2) for v in g])
    plates = [np.clip(plate.astype(np.float32) * gain, 0, 255)] * n
    if a.plate_take:                                  # the empty view moves too, lined up and shaded like the still
        pt = cvio.read(a.plate_take, size, start_sec=a.plate_start, count=n, hold=True, interp=cv2.INTER_AREA)
        Mt = line_up(pt[0], ref, where)
        plates = [np.clip(cv2.warpAffine(x, Mt, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_REFLECT).astype(np.float32) * gain, 0, 255) for x in pt]
        print("the empty view moves:", Path(a.plate_take).name, "from", a.plate_start, "s")

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mats, keeps, islands = [], [], []
    for i in range(n):
        m = (who[i] > 128).astype(np.uint8)
        m[:, cut_x:] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m = fill_holes(m)
        kp = (keep[i] > 128).astype(np.uint8)
        # their hand lying on someone kept: part of them, enclosed by the kept person
        isl = m & fill_holes(cv2.dilate(kp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))) & (1 - kp)
        isl = cv2.morphologyEx(isl, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nl, lab, st, _ = cv2.connectedComponentsWithStats(isl)      # a hand, not a body seen between two kept people
        for k in range(1, nl):
            if st[k, cv2.CC_STAT_AREA] > 8000:
                isl[lab == k] = 0
        m = cv2.dilate(m, k5) & (1 - kp)               # a little wide, so no dark rim is left; never onto the kept
        mats.append(cv2.GaussianBlur(cv2.dilate(m, k5).astype(np.float32) * (1 - kp), (0, 0), 2.2))
        keeps.append(cv2.GaussianBlur(kp.astype(np.float32), (0, 0), 1.0))
        islands.append(cv2.dilate(isl, k5))
    lbox = np.zeros((H, W), np.float32)
    if a.light:
        x0, y0, x1, y1 = (int(v) for v in a.light.split(","))
        lbox[y0:y1, x0:x1] = 1
        lbox = cv2.GaussianBlur(lbox, (0, 0), 6)
    pulses = [int(v) for v in a.pulses.split(",") if v]
    jolts = [int(v) for v in a.jolts.split(",") if v]
    loff = a.light_off if a.light_off is not None else a.go
    # how bright their light is, frame by frame: steady, a stumble on each pulse, guttering from --go, dead at
    # --light-off
    lk = np.ones(n, np.float32)
    for p in pulses:
        lk[p:p + 3] = (0.25, 0.7, 0.45)[:max(0, min(3, n - p))]
    for i in range(a.go, min(loff, n)):
        u = (i - a.go) / max(1, loff - a.go)
        lk[i] = float(np.clip((1 - u) * rng.choice((1.0, 0.55, 0.15, 0.8, 0.3)), 0, 1))
    lk[min(loff, n):] = 0.0

    bands, y = [], 0
    while y < H:
        h = int(rng.integers(3, 16))
        bands.append((y, y + h, float(rng.uniform(0.18, 1.0)), float(rng.normal(0, 1))))
        y += h
    for k in sorted(rng.choice(len(bands), 4, replace=False)):        # four thin lines outlive the rest
        y0, y1, _, kk = bands[k]
        bands[k] = (y0, min(y0 + 2, y1), float(rng.uniform(1.02, 1.12)), kk)
    lines = np.ones((H, 1, 1), np.float32)
    lines[::3] = 0.78
    dur = max(1, a.gone - a.go)

    drop = None
    if a.drop:
        df = a.drop_frame if a.drop_frame is not None else a.go
        drop = drop_sprite(a.drop, fr[min(df, n - 1)], size)
        hang = a.drop_hang if a.drop_hang is not None else a.go + 5
        fall = a.drop_fall if a.drop_fall is not None else a.go + 9

    out = []
    for i in range(n):
        f = fr[i].astype(np.float32)
        j = i if i < a.go else a.go + 3 * ((i - a.go) // 3)            # from --go their picture lags: 8 a second
        m = mats[i][..., None]
        mj = mats[j][..., None]
        kp = keeps[i][..., None]
        mm = np.maximum(m, mj * (1 - kp))
        # the plate takes the clip's shade from round the hole: the smooth difference between clip and plate, measured
        # where neither they nor anyone kept nor their light is, carried across the hole
        plate0 = plates[i]
        ok = (1 - cv2.dilate(np.maximum(mm[..., 0], keeps[i]), np.ones((25, 25), np.uint8))) * (1 - lbox)
        ok = np.clip(ok, 0, 1)[..., None]
        sm = cv2.GaussianBlur(ok, (0, 0), 30)[..., None] + 1e-3
        pl = plate0 + np.clip(cv2.GaussianBlur((f - plate0) * ok, (0, 0), 30) / sm, -40, 40)
        plum = cv2.cvtColor(np.clip(pl, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = f * (1 - mm) + pl * mm                                    # the place without them
        if islands[i].any():                                    # their hand on a kept person: close it from them
            patch = cv2.inpaint(fr[i], islands[i] * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
            im = cv2.GaussianBlur(islands[i].astype(np.float32), (0, 0), 1.2)[..., None]
            base = base * (1 - im) + patch * im
        # their light on the air and the ground: brighter than the plate inside the box, not them, not kept
        lum = cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        t0, t1 = (8, 22) if i < loff else (2, 6)       # once it is out, nothing of it is left: a soft threshold kept a
        L = np.clip((lum - plum - t0) / t1, 0, 1) * lbox * (1 - keeps[i])          # pale ghost of the beam
        L = cv2.GaussianBlur(L, (0, 0), 2.0)[..., None]
        dark = base * (1 - L) + pl * L                                   # the place with their light out as well
        lit = base * (1 - L * (1 - lk[i])) + pl * L * (1 - lk[i])        # ... and at this frame's light level
        u = (i - a.go) / dur
        fig = fr[j].astype(np.float32)
        hot = np.clip((cv2.cvtColor(fr[j], cv2.COLOR_BGR2GRAY).astype(np.float32) - 120) / 60, 0, 1)[..., None]
        hot = hot * lbox[..., None]                                      # the lamp itself gutters with the beam
        fig = fig * (1 - hot * (1 - lk[i]))
        fig = fig * (1 - L * (1 - lk[i])) + pl * L * (1 - lk[i])         # the beam where it crosses their own legs
        pulse = next((i - p for p in pulses if 0 <= i - p < 3), None)
        if u < 0 and pulse is None:
            img = lit * (1 - m) + fig * m if lk[i] < 1 else f
        elif u >= 1.15:
            img = dark
        else:
            figp = fig * mj
            if u < 0:                                                    # a warning: a few bands slip and come back
                amp, live, c, sh, flick = (22, 12, 5)[pulse], 0.35, 0.35, 2, 1.0
            else:
                amp = 6 + 90 * min(u, 1.0) ** 1.6
                if any(0 <= i - q < 2 for q in jolts) or i - a.go < 2:
                    amp *= 2.4
                live, c, sh = 1.0, min(1.0, 0.35 + u * 2.5), int(2 + 6 * min(u, 1.0))
                flick = 0.55 if (0.1 < u < 0.7 and rng.random() < 0.25) else 1.0
            layer = np.zeros_like(f)
            alpha = np.zeros((H, W, 1), np.float32)
            for y0, y1, end, kk in bands:
                if u >= end:
                    continue
                dx = 0
                if rng.random() < live:
                    jit = kk * amp * (0.6 + 0.8 * rng.random())
                    if rng.random() < 0.15:
                        jit += rng.normal(0, amp)
                    dx = int(np.clip(round(jit), -a.reach, a.reach))    # a band sliding across the frame: an overlay
                layer[y0:y1] = slide(figp[y0:y1], dx)
                alpha[y0:y1] = slide(mj[y0:y1], dx)
                if u >= 0 and end - u < 0.05:                            # just before a band goes: a thin bright line
                    layer[y0:y0 + 1] = np.maximum(layer[y0:y0 + 1], 190 * alpha[y0:y0 + 1])
            # as their picture turns into a signal it lifts (grey blacks, more gain), so the bands read in the dark
            layer = layer * (1 - c) + (cold(layer) * (1 + a.lift * c) + a.pedestal * c * alpha) * lines * c
            bl, gr, rd = cv2.split(layer)
            layer = cv2.merge([np.roll(bl, -sh, 1), gr, np.roll(rd, sh, 1)])   # red and blue come apart a little
            alpha = alpha * flick * (1 - kp)                             # never in front of the kept
            img = lit * (1 - alpha) + layer * flick * (1 - kp)
        if drop is not None and i >= hang:                               # the held thing: real, it stays, then falls
            sprite, sa, (sx, sy) = drop
            dt_ = max(0.0, (i - fall) / fps)
            sub = 6 if dt_ > 0 else 1
            acc_c = np.zeros((H, W, 3), np.float32)
            acc_a = np.zeros((H, W, 1), np.float32)
            for k in range(sub):                                         # motion blur: a 180-degree shutter, averaged
                tk = max(0.0, dt_ - 0.5 * k / fps / sub)
                yk = int(round(sy + 0.5 * a.gravity * tk ** 2))
                if yk >= H:
                    continue
                Mr = cv2.getRotationMatrix2D((sprite.shape[1] / 2, sprite.shape[0] / 2), -a.tip * tk, 1.0)
                spr = cv2.warpAffine(sprite, Mr, (sprite.shape[1], sprite.shape[0]))
                al = cv2.warpAffine(sa, Mr, (sa.shape[1], sa.shape[0]))[..., None]
                h_ = min(spr.shape[0], H - yk)
                w_ = min(spr.shape[1], W - sx)
                acc_c[yk:yk + h_, sx:sx + w_] += spr[:h_, :w_] * al[:h_, :w_]
                acc_a[yk:yk + h_, sx:sx + w_] += al[:h_, :w_]
            A = acc_a / sub
            img = img * (1 - A) + acc_c / sub
        out.append(np.uint8(np.clip(img, 0, 255)))
    cvio.write(dst, out)
    if a.shot and not a.out:
        cvio.mark(dst, "vanish")
    print(f"-> {dst} {len(out)} frames; pulses {pulses}, goes {a.go}-{a.gone}, light out {loff}"
          + (f", the held thing falls from frame {fall}" if drop is not None else ""))
    if a.sheet:
        pick = sorted(set([max(0, (pulses or [a.go])[0] - 2)] + [p + 1 for p in pulses]
                          + [a.go + 1, a.go + dur // 4, a.go + dur // 2, a.go + 3 * dur // 4, a.gone - 1, a.gone + 2,
                             n - 1]))
        cvio.sheet(a.sheet, out, pick)


if __name__ == "__main__":
    main()
