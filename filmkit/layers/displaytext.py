"""A lit display in a take that dies: give it words, so the audience knows what it IS, and a cause, so they know WHY
it goes out - inside what the take already does.

  python -m filmkit.layers.displaytext <shot.mp4> <out.mp4> --quad x,y,x,y,x,y,x,y --line "FIRST" --line "SECOND"
        [--small "small print" ...] [--ring] [--channel r] [--whole-until 11 --punched-by 16]
        [--windows <the same view with windows lit.png> --windows-from 3 --windows-to 52 --windows-skip x0,x1]
        [--font bold.ttf] [--sheet out.jpg]

Why: a take showed a big coloured display (a blank rectangle of red light) that died in blocks. Nothing in the
picture said what it was, and nothing caused its death, so the shot read as a light going off for no reason. A video
model cannot write the words, and a second take would change everything else. This works on a COPY of the shot (the
approved clip and take are not touched) and adds, all of it tied to the take's own light:

  1. the display is whole when we arrive: its dead panels (found on frame 0: inside --quad but not lit) are filled
     from an in-painted copy until --whole-until, then drop out one by one, top first, by --punched-by, each with one
     last flick (a panel does not go quietly);
  2. plain type (--line, big; --small, a rule and small print under it; --ring, a ring mark above) drawn flat and laid
     on by the display's four corners (--quad: top-left, top-right, bottom-right, bottom-left on frame 0); it lives and
     dies with the take's own light: where a panel is dead, its letters are dead; with a little bloom, as an LED wall
     has in wet air;
  3. optional, the cause: --windows is a picture of the same view with its windows lit (an image edit of the frame).
     It is registered to the take (ECC, affine), only its warm lit windows are kept, and they come on one after
     another, a little unevenly and slowing at the end, from --windows-from to --windows-to (frames), each with a
     flicker as it catches. --windows-skip x0,x1 keeps them off the display's own building. One side's lights come on
     while the other's go out.

The display's light is found by colour: --channel well above the other two (red by default).
"""
import argparse
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from filmkit import config

RATIOS = {"r": ((1, 2.2), (0, 1.6)), "g": ((2, 2.2), (0, 1.6)), "b": ((2, 2.2), (1, 1.6))}   # BGR index: (other, k)
CHANNEL = {"b": 0, "g": 1, "r": 2}


def lit_mask(f, channel):
    """1 where the display's own colour is strongly lit."""
    me = f[..., CHANNEL[channel]].astype(np.int32)
    ok = me > 110
    for other, k in RATIOS[channel]:
        ok &= me > k * f[..., other].astype(np.int32)
    return ok.astype(np.uint8)


def warm(im):
    """Lit windows: warm amber-orange pixels."""
    b, g, r = [im[..., k].astype(np.int32) for k in range(3)]
    return ((r > 70) & (r - b > 35) & (r > 1.3 * b) & (g > 0.45 * r) & (g < 0.92 * r)).astype(np.uint8)


def type_card(cw, ch, lines, small, ring, font):
    """White type on black, flat: an optional ring mark, the big lines, a rule and the small lines."""
    im = Image.new("L", (cw, ch), 0)
    d = ImageDraw.Draw(im)

    def fit(text, width, start=200):
        s = start
        while s > 8 and ImageFont.truetype(font, s).getbbox(text)[2] > width:
            s -= 2
        return ImageFont.truetype(font, s)
    y = 44
    if ring:
        d.ellipse([cw / 2 - 46, y, cw / 2 + 46, y + 92], outline=255, width=9)
        y += 192
    else:
        y = int(ch * 0.2)
    f1 = fit(max(lines, key=len), cw - 56)
    for line in lines:
        w = f1.getbbox(line)[2]
        d.text(((cw - w) / 2, y), line, font=f1, fill=255)
        y += int(f1.size * 1.08)
    if small:
        d.rectangle([40, y + 22, cw - 40, y + 27], fill=255)
        f2 = fit(max(small, key=len), cw - 80, 60)
        for k, line in enumerate(small):
            w = f2.getbbox(line)[2]
            d.text(((cw - w) / 2, y + 48 + k * int(f2.size * 1.25)), line, font=f2, fill=255)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="the shot as a clip (a copy is written; this is not changed)")
    ap.add_argument("out")
    ap.add_argument("--quad", required=True, help="the display's corners on frame 0: TL, TR, BR, BL as x,y x4")
    ap.add_argument("--channel", default="r", choices=["r", "g", "b"], help="the display's colour")
    ap.add_argument("--line", action="append", default=[], help="a line of big type (repeat)")
    ap.add_argument("--small", action="append", default=[], help="a line of small print under a rule (repeat)")
    ap.add_argument("--ring", action="store_true", help="a ring mark above the type")
    ap.add_argument("--card", default="460x560", help="the display drawn flat, WxH (its real shape)")
    ap.add_argument("--type-colour", default="228,232,255", help="B,G,R of the lit letters")
    ap.add_argument("--whole-until", type=int, default=11, help="frame until which dead panels are filled")
    ap.add_argument("--punched-by", type=int, default=16, help="frame by which the last dead panel has dropped out")
    ap.add_argument("--windows", help="the same view with its windows lit (a picture)")
    ap.add_argument("--windows-from", type=int, default=3)
    ap.add_argument("--windows-to", type=int, default=52)
    ap.add_argument("--windows-skip", help="x0,x1: columns (pixels) where no window comes on")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--sheet")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    cap = cv2.VideoCapture(a.src)
    F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    if not F:
        raise SystemExit(f"nothing to read in {a.src}")
    n = len(F)
    H, W = F[0].shape[:2]
    QUAD = np.float32([float(v) for v in a.quad.split(",")]).reshape(4, 2)
    CW, CH = (int(v) for v in a.card.split("x"))
    # --- the display
    quad = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(quad, QUAD.astype(np.int32), 1)
    r0 = lit_mask(F[0], a.channel)
    holes = (quad & (1 - cv2.dilate(r0, np.ones((3, 3), np.uint8)))).astype(np.uint8)
    holes = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nh, hl, hs, hc = cv2.connectedComponentsWithStats(holes)
    hid = sorted([i for i in range(1, nh) if hs[i, cv2.CC_STAT_AREA] > 150], key=lambda i: hc[i][1])     # top first
    whole = cv2.inpaint(F[0], cv2.dilate(holes, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA)   # no dead panels
    punch = {i: a.whole_until + (a.punched_by - a.whole_until) * k / max(1, len(hid) - 1) for k, i in enumerate(hid)}
    if a.line:
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]]), QUAD)
        flat = type_card(CW, CH, a.line, a.small, a.ring, cfg.font)
        card = cv2.warpPerspective(flat, Hm, (W, H), flags=cv2.INTER_AREA).astype(np.float32) / 255
        card = cv2.GaussianBlur(card, (0, 0), 0.7)                 # as soft as the take's own edges
    else:
        card = np.zeros((H, W), np.float32)
    ink = np.float32([float(v) for v in a.type_colour.split(",")])
    bloom_col = np.float32([60, 70, 110]) if a.channel == "r" else ink * 0.4
    # --- the windows: only the warm lit windows of the lit picture, laid onto the take (registered to it first)
    add, Ton, env = None, None, np.array([0.0, 0.7, 0.25, 0.95, 1.0], np.float32)
    nwin = 0
    if a.windows:
        lit = cv2.resize(cv2.imread(a.windows), (W, H), interpolation=cv2.INTER_AREA)
        ref = F[-1]
        g0 = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
        g1 = cv2.GaussianBlur(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(g0, g1, warp, cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
            print(f"windows registered to the take: correlation {cc:.3f}, shift {warp[0, 2]:.1f},{warp[1, 2]:.1f} px")
        except cv2.error as e:
            print("registration failed, laid on as it is:", str(e)[:80])
        lit = cv2.warpAffine(lit, warp, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        am = warm(lit)
        if a.windows_skip:
            x0, x1 = (int(v) for v in a.windows_skip.split(","))
            am[:, x0:x1] = 0                                     # nothing on the display's own building
        nw, wl, ws, wc = cv2.connectedComponentsWithStats(am)
        wid = [i for i in range(1, nw) if ws[i, cv2.CC_STAT_AREA] >= 6]
        nwin = len(wid)
        soft = cv2.GaussianBlur(cv2.dilate(am, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2.5)
        add = np.clip(lit.astype(np.float32) - ref.astype(np.float32), 0, None) * np.clip(soft * 1.5, 0, 1)[..., None]
        core = np.isin(wl, wid)
        _, idx = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        owner = np.zeros(idx.max() + 1, np.int32)
        owner[idx[core]] = wl[core]
        own = owner[idx]
        rng = np.random.default_rng(a.seed)
        order = rng.permutation(len(wid))
        t_on = np.full(max(wid) + 1 if wid else 1, 1e9, np.float32)
        for k, j in enumerate(order):              # one after another, a little unevenly, slowing at the end
            u = (k / max(1, len(wid) - 1)) ** 1.15
            t_on[wid[j]] = a.windows_from + (a.windows_to - a.windows_from) * u + rng.uniform(-1, 1)
        Ton = t_on[own]
    print(f"{len(hid)} dead panels filled until frame {a.whole_until}-{a.punched_by}"
          + (f"; {nwin} windows, on from frame {a.windows_from} to {a.windows_to}" if a.windows else ""))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "12", "-preset", "slow",
                           "-pix_fmt", "yuv420p", str(a.out)], stdin=subprocess.PIPE)
    sheet = []
    marks = {0, 6, 12, 15, 20, 28, 36, 46, n - 1}
    for t, f in enumerate(F):
        fr = f.astype(np.float32)
        alive = lit_mask(f, a.channel).astype(np.float32)
        fill = np.zeros((H, W), np.float32)
        for i in hid:
            if t < punch[i]:
                fill[hl == i] = 1.0
            elif t < punch[i] + 2:                              # a panel does not go quietly: one last flick
                fill[hl == i] = 0.45 if int(t - punch[i]) == 1 else 0.0
        fill = cv2.GaussianBlur(cv2.dilate(fill, np.ones((5, 5), np.uint8)), (0, 0), 1.2)
        fr = fr * (1 - fill[..., None]) + whole.astype(np.float32) * fill[..., None]
        lit_now = cv2.GaussianBlur(np.clip(alive + fill, 0, 1), (0, 0), 1.0)
        al = (card * lit_now * 0.9)[..., None]
        fr = fr * (1 - al) + ink * al                           # the type: a white with the display's colour in it
        fr = fr + cv2.GaussianBlur(al, (0, 0), 3.0)[..., None] * bloom_col   # the bloom an LED wall has in wet air
        if add is not None:
            k = np.clip(np.floor(t - Ton).astype(np.int32) + 1, 0, 4)
            fr = fr + add * env[k][..., None]
        fr = np.clip(fr, 0, 255).astype(np.uint8)
        ff.stdin.write(fr.tobytes())
        if t in marks:
            sheet.append(cv2.putText(fr.copy(), f"f{t}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 220, 255), 2))
    ff.stdin.close()
    ff.wait()
    print(f"{a.out}: {n} frames")
    if a.sheet and sheet:
        s = [cv2.resize(x, (853, 480)) for x in sheet]
        while len(s) % 3:
            s.append(np.zeros_like(s[0]))
        cv2.imwrite(a.sheet, np.vstack([np.hstack(s[k:k + 3]) for k in range(0, len(s), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
