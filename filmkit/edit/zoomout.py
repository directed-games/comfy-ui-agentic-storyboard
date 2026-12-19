"""A pull-out from a close-up lipsync take to a wide frame, built in the edit.

  python -m filmkit.edit.zoomout --wide <wide.png> --wide-matte <matte clip or png> --rect x,y,w,h
        --closeup <close-up frame.png> --take <take.mp4> --take-matte <matte.mp4> --take-start <s>
        --bg <background take.mp4> [--bg-start f] --frames N --out <clip.mp4> [--hold 6] [--still 0]
        [--join 0.80,0.97] [--land <clip> --blend 4] [--room-as-is] [--size 1280x720] [--sheet sheet.jpg]

For a shot that starts on a singer's face, close, singing into the lens, and pulls out to a wide picture (often the
next shot's start frame). A far face cannot be lipsynced at its size in the wide picture, and a wide take enlarged 3x
is soft. So the face is rendered first, close up, from a sharp re-drawing of that region of the wide frame; here it is
laid back on the wide picture and the view is pulled out from the close-up region to the whole frame. Three layers, in
the wide frame's own coordinates:
  the room      a background take of the wide frame's empty plate (it moves), under everything
  the body      the singer's cut-out from the wide STILL, below the join line (they stand planted until the next shot)
  the head      the singer's cut-out from the close-up TAKE, scaled down into its region, above the join line
The join is a soft ramp across the bottom of the close-up region (collar and shoulders: --join, fractions of its
height).

--rect      the close-up region in the wide frame's pixels (what the close-up frame was re-drawn from)
--closeup   the frame the take was rendered from: its small offset from the true crop is measured and undone
--hold      frames held on the close-up before the pull starts; --still frames resting on the wide frame at the end
The pull is one even zoom about a fixed point (the view's width changes by the same ratio every frame, eased at both
ends), so it reads as a lens, not a slide. Output --size (default 1280x720), the film's frame rate, no sound.

Landing in the next shot with no cut: --land <clip> are the next shot's own frames from before its first film frame
(its take read from frame 0, cut out over its own graded room), --bg is that same graded room running back from the
frame before the next shot's first (--room-as-is), --frames is the whole shot. The pull lands on the landing clip's
first frame (the singer's colour moved to its grade), hands over in --blend frames, and the landing frames play to the
cut, so the next shot carries on from the same frame. A still wide picture as the last frame cannot do this: the next
shot's first FILM frame is not its start frame (the lipsync take's lead-in has moved the singer by then).
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def to3(M):
    return np.vstack([np.asarray(M, np.float64)[:2], [0, 0, 1]])


def scale3(sx, sy=None, tx=0.0, ty=0.0):
    return np.array([[sx, 0, tx], [0, sy if sy is not None else sx, ty], [0, 0, 1]], np.float64)


def warp(img, M3, size, border=cv2.BORDER_CONSTANT):
    """img -> the output frame by the 3x3 affine M3. One filter through the whole move: a reduction is done by area to
    the exact size first and the rest is a sub-pixel move, so the picture's sharpness changes smoothly. (A version that
    switched filters at two scales visibly snapped sharper or softer on those frames.)"""
    s = float(np.sqrt(abs(np.linalg.det(M3[:2, :2]))))
    if s < 1.0:
        h, w = img.shape[:2]
        nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        M3 = M3 @ scale3(w / nw, h / nh)
    return cv2.warpAffine(img, M3[:2].astype(np.float64), size, flags=cv2.INTER_CUBIC, borderMode=border)


def read_frames(path, start=0, count=None):
    c = cv2.VideoCapture(str(path))
    c.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    while count is None or len(out) < count:
        ok, f = c.read()
        if not ok:
            break
        out.append(f)
    c.release()
    return out


def first_matte(path, size):
    if str(path).lower().endswith((".png", ".jpg")):
        m = cv2.imread(str(path), 0)
    else:
        m = cv2.cvtColor(read_frames(path, 0, 1)[0], cv2.COLOR_BGR2GRAY)
    return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0


def measure_offset(closeup, crop):
    """The affine that takes close-up frame pixels to true-crop pixels (the re-drawn frame is never pixel-true)."""
    a = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(crop, (624, 352)), cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
    b = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(closeup, (624, 352)), cv2.COLOR_BGR2GRAY), (0, 0), 2)
    b = b.astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(a, b, W, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    except cv2.error:
        return np.eye(3), 0.0
    # ECC gives crop(x) ~ closeup(W x), at 624 wide: so closeup -> crop is W^-1, rescaled to the close-up's width
    k = closeup.shape[1] / 624.0
    Wi = np.linalg.inv(to3(W))
    return scale3(k) @ Wi @ scale3(1 / k), float(cc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--wide-matte", required=True)
    ap.add_argument("--rect", required=True)
    ap.add_argument("--closeup", required=True)
    ap.add_argument("--take", required=True)
    ap.add_argument("--take-matte", required=True)
    ap.add_argument("--take-start", type=float, default=0.6)
    ap.add_argument("--bg", required=True)
    ap.add_argument("--bg-start", type=int, default=0)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold", type=int, default=6)
    ap.add_argument("--still", type=int, default=0)
    ap.add_argument("--join", default="0.80,0.97")      # the ramp, as fractions of the close-up region's height
    ap.add_argument("--sheet", default="")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--room-as-is", action="store_true",
                    help="the background is already graded (e.g. the next shot's own matched room): use it unchanged")
    ap.add_argument("--land", default="", help="frames that end the shot once the pull is out (the next shot's own "
                    "first moments, built its way): the pull lands on its first frame and these play to the cut")
    ap.add_argument("--blend", type=int, default=4, help="frames over which the pull hands over to --land")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    OUT_W, OUT_H = cvio.size_arg(a.size)
    osz = (OUT_W, OUT_H)

    wide = cv2.imread(a.wide)
    WH, WW = wide.shape[:2]
    rx, ry, rw, rh = [float(v) for v in a.rect.split(",")]
    wm = first_matte(a.wide_matte, (WW, WH))
    closeup = cv2.imread(a.closeup)
    CH, CW = closeup.shape[:2]
    land = [cv2.resize(f, osz, interpolation=cv2.INTER_AREA) for f in read_frames(a.land)] if a.land else []
    total = a.frames
    n = total - len(land)
    f0 = int(round(a.take_start * fps))
    if n < a.hold + 12:
        sys.exit(f"zoomout: {len(land)} landing frames leave {n} for the pull")
    body_shift = np.zeros(3, np.float32)
    if land:
        # where the singer stands in the landing frame against the wide still, and their colour there (the next
        # shot's grade)
        wl = cv2.resize(wide, osz, interpolation=cv2.INTER_AREA)
        ml = cv2.resize(wm, osz) > 0.9
        g1 = cv2.GaussianBlur(cv2.cvtColor(wl, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
        g2 = cv2.GaussianBlur(cv2.cvtColor(land[0], cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
        W = np.eye(2, 3, dtype=np.float32)
        try:
            cc, W = cv2.findTransformECC(g1, g2, W, cv2.MOTION_TRANSLATION,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                         ml.astype(np.uint8), 5)
        except cv2.error:
            cc = 0.0
        body_shift = (cv2.cvtColor(land[0], cv2.COLOR_BGR2LAB).astype(np.float32)[ml].mean(0)
                      - cv2.cvtColor(wl, cv2.COLOR_BGR2LAB).astype(np.float32)[ml].mean(0))
        body_shift = np.clip(body_shift, -20, 20)
        print(f"zoomout: lands on {len(land)} frames of the next shot; the singer sits "
              f"{W[0, 2]:+.1f},{W[1, 2]:+.1f} px "
              f"from the wide still there (match {cc:.2f}); colour moved L {body_shift[0]:+.1f} a {body_shift[1]:+.1f} "
              f"b {body_shift[2]:+.1f} to meet it")
        lab_w = cv2.cvtColor(wide, cv2.COLOR_BGR2LAB).astype(np.float32) + body_shift
        wide_body = cv2.cvtColor(np.clip(lab_w, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    else:
        wide_body = wide
    take = read_frames(a.take, f0, n)
    tm = read_frames(a.take_matte, f0, n)
    if len(take) < n or len(tm) < n:
        sys.exit(f"zoomout: the take has {len(take)} frames from {f0} and its matte {len(tm)}; {n} are needed")
    th, tw = take[0].shape[:2]
    bg = read_frames(a.bg, a.bg_start, n)
    if len(bg) < n:
        sys.exit(f"zoomout: the background take has {len(bg)} frames from {a.bg_start}; {n} are needed")

    # close-up frame pixels -> wide pixels
    crop_true = cv2.warpAffine(wide, np.float64([[CW / rw, 0, -rx * CW / rw], [0, CH / rh, -ry * CH / rh]]), (CW, CH),
                               flags=cv2.INTER_LANCZOS4)
    E, cc = measure_offset(closeup, crop_true)
    c2w = scale3(rw / CW, rh / CH, rx, ry) @ E @ scale3(CW / tw, CH / th)       # take pixels -> wide pixels
    print(f"zoomout: close-up region {rw:.0f}x{rh:.0f} at ({rx:.0f},{ry:.0f}) of {WW}x{WH}: a {WH / rh:.2f}x pull; "
          f"re-drawn frame sits {E[0, 2]:+.1f},{E[1, 2]:+.1f} px off, scale "
          f"{np.sqrt(abs(np.linalg.det(E[:2, :2]))):.3f} (match {cc:.2f})")

    # the singer's colour in the take, pulled to their colour in the wide still (over the cut-out, first frame)
    m0 = cv2.resize(cv2.cvtColor(tm[0], cv2.COLOR_BGR2GRAY), (CW, CH)).astype(np.float32) / 255.0
    t0 = cv2.warpAffine(cv2.resize(take[0], (CW, CH)), E[:2], (CW, CH))
    sel = (cv2.warpAffine(m0, E[:2], (CW, CH)) > 0.9)
    la = cv2.cvtColor(t0, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(crop_true, cv2.COLOR_BGR2LAB).astype(np.float32)
    shift = (lb[sel].mean(0) - la[sel].mean(0)) if sel.sum() > 1000 else np.zeros(3, np.float32)
    shift = np.clip(shift, -12, 12) + body_shift
    print(f"zoomout: the take moved by L {shift[0]:+.1f}, a {shift[1]:+.1f}, b {shift[2]:+.1f} "
          "to sit with the wide frame")

    # the room: a background take comes back relit; pull it to the wide still's own room (outside the cut-out), so the
    # last frame sits with the next shot's first. Not when it is already the next shot's own graded room.
    if not a.room_as_is:
        room_sel = cv2.erode((wm < 0.05).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        ws = cv2.cvtColor(wide, cv2.COLOR_BGR2LAB).astype(np.float32)[room_sel]
        b0 = cv2.cvtColor(cv2.resize(bg[0], (WW, WH)), cv2.COLOR_BGR2LAB).astype(np.float32)[room_sel]
        r_gain = np.clip(ws.std(0) / np.maximum(b0.std(0), 1e-3), 0.6, 1.6)
        r_off = ws.mean(0) - b0.mean(0) * r_gain
        print(f"zoomout: the room take matched to the wide still: light x{r_gain[0]:.2f} {r_off[0]:+.0f}, "
              f"a x{r_gain[1]:.2f}, b x{r_gain[2]:.2f}")

        def room_fix(f):
            lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) * r_gain + r_off
            return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        bg = [room_fix(f) for f in bg]

    j0, j1 = [float(v) for v in a.join.split(",")]
    ya, yb = ry + (rh * j0), ry + (rh * j1)                     # the join ramp, in wide rows
    ramp_w = np.clip((yb - np.arange(WH, dtype=np.float32)) / (yb - ya), 0, 1)[:, None] * np.ones((1, WW), np.float32)
    still_rgba = np.dstack([wide_body.astype(np.float32) * wm[..., None], wm])     # premultiplied

    move = max(1, n - 1 - a.hold - a.still)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                            f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset",
                            "slow", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    keep = []
    sheet_at = {0, total // 4, total // 2, (3 * total) // 4, total - 1}
    for i in range(n):
        p = min(1.0, max(0.0, (i - a.hold) / move))
        p = p * p * p * (p * (p * 6 - 15) + 10)                                  # eased both ends
        w_now = rw * (WW / rw) ** p
        u = (w_now - rw) / (WW - rw)
        vx, vy, vw = rx * (1 - u), ry * (1 - u), rw + (WW - rw) * u
        V = scale3(OUT_W / vw, OUT_W / vw, -vx * OUT_W / vw, -vy * OUT_W / vw)  # wide -> output
        b = bg[i]
        room = warp(b, V @ scale3(WW / b.shape[1], WH / b.shape[0]), osz, cv2.BORDER_REPLICATE).astype(np.float32)
        r = warp(ramp_w, V, osz, cv2.BORDER_REPLICATE)[..., None]
        st = warp(still_rgba, V, osz)
        t = cv2.cvtColor(take[i], cv2.COLOR_BGR2LAB).astype(np.float32) + shift
        t = cv2.cvtColor(np.clip(t, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        m = cv2.resize(cv2.cvtColor(tm[i], cv2.COLOR_BGR2GRAY), (tw, th)).astype(np.float32) / 255.0
        tk = warp(np.dstack([t * m[..., None], m]), V @ c2w, osz)
        person = st * (1 - r) + tk * r
        al = person[..., 3:4]
        out = np.clip(room * (1 - al) + person[..., :3], 0, 255)
        if land and i >= n - a.blend:                    # the hand-over: the pull is at rest on the wide by now
            w = (i - (n - a.blend) + 1) / (a.blend + 1)
            out = out * (1 - w) + land[0].astype(np.float32) * w
        out = out.astype(np.uint8)
        enc.stdin.write(out.tobytes())
        if a.sheet and i in sheet_at:
            keep.append(cv2.resize(out, (512, 288)))
    for j, f in enumerate(land):
        enc.stdin.write(f.tobytes())
        if a.sheet and n + j in sheet_at:
            keep.append(cv2.resize(f, (512, 288)))
    enc.stdin.close()
    enc.wait()
    if a.sheet and keep:
        cv2.imwrite(a.sheet, np.hstack(keep), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"zoomout: {total} frames ({n} pull{f', {len(land)} landing' if land else ''}) -> {a.out}")


if __name__ == "__main__":
    main()
