"""A far figure redrawn large and laid back at its own size.

On a wide shot diffusion breaks: a face 18-30 px tall is drawn by the video model from the prompt, not the reference,
and a head laid on a body (layers/farhead.py) can still read as pasted at that size. So the WHOLE figure, head to
feet, is cut out of the shot's own frame as an upright strip, enlarged five to seven times (704x1248 by default),
redrawn sharp from the character's references (frames/codex_image.py), animated on its own at that size (a movement
take: takes/extras.py), and laid back at the size it was cut at. The face is then drawn about six times bigger than the
wide could draw it, and it shrinks into the shot instead of being guessed.

  python -m filmkit.layers.farstrip crop <video> <second> <cx,cy,h> <out.png>
        the strip: a 9:16 box h pixels tall (in the video's own frame) centred on cx,cy, enlarged to the strip size.
        Writes <out.png>.json with the geometry (read by put).
  python -m filmkit.layers.farstrip put <base.mp4> <strip take.mp4> <strip.json> <out.mp4> --from S [--speed 1.0]
        [--frames N] [--track] [--grow 3] [--soft 1.2] [--match 0.8] [--plate empty.png|plate.mp4] [--check sheet.jpg]
        the strip take from second S (frame k of the out = take time S + k*speed/fps), cut out (BiRefNet:
        layers/matte.py, on a running ComfyUI), shrunk to the strip box and laid over the base. The old figure (cut out
        of the base the same way, inside the box) is painted out first wherever the new one does not cover it: from
        --plate (a still lined up automatically, or a plate take), else by inpainting. --track follows the figure in
        a handheld base by matching the box's first frame; --match pulls the new figure's mean colour toward the old
        one's (the light of the shot); --soft blurs it to the base's sharpness. --check writes before/after crops of
        the first, middle and last frame, enlarged: look at them.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import config


def size_arg(text):
    w, h = (int(v) for v in text.lower().split("x"))
    return w, h


def frames(p, size=None):
    c = cv2.VideoCapture(str(p))
    o = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        if size and (f.shape[1], f.shape[0]) != size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA if f.shape[1] > size[0] else cv2.INTER_LANCZOS4)
        o.append(f)
    return o


def frame_at(p, sec):
    c = cv2.VideoCapture(str(p))
    fps = c.get(cv2.CAP_PROP_FPS) or config.get().fps
    c.set(cv2.CAP_PROP_POS_FRAMES, round(sec * fps))
    ok, f = c.read()
    if not ok:
        sys.exit(f"no frame at {sec}s in {p}")
    return f


def box(cx, cy, h):
    w = h * 9 / 16
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def crop(img, b, size):
    """Sub-pixel crop of box b (it may run off the frame: the edge is repeated), resized to size."""
    x0, y0, x1, y1 = b
    sx, sy = (x1 - x0) / size[0], (y1 - y0) / size[1]
    m = np.float32([[sx, 0, x0 + sx / 2 - 0.5], [0, sy, y0 + sy / 2 - 0.5]])
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def matte(clip, out):
    """BiRefNet cut-out of a clip through layers/matte.py (queued behind other ComfyUI work); kept once made."""
    if not Path(out).exists():
        r = config.run_tool("layers.matte", [clip, out, "--wait"])
        if r.returncode:
            sys.exit(f"matte failed for {clip}")
    return [f[..., 0].astype(np.float32) / 255 for f in frames(out)]


def write(path, imgs, fps):
    h, w = imgs[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "slow",
                          "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for im in imgs:
        p.stdin.write(np.clip(im, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()


def cmd_crop(a):
    cx, cy, h = (float(v) for v in a.geom.split(","))
    b = box(cx, cy, h)
    img = frame_at(a.video, a.second)
    cv2.imwrite(a.out, crop(img, b, a.strip))
    geom = {"video": str(a.video), "second": a.second, "box": b, "frame": [img.shape[1], img.shape[0]],
            "strip": list(a.strip)}
    Path(a.out + ".json").write_text(json.dumps(geom, indent=1), encoding="utf-8")
    print(a.out, "box", [round(v, 1) for v in b], f"x{a.strip[1] / (b[3] - b[1]):.2f}")


def plate_frames(a, base, size):
    """The place without the old figure: ("still", picture lined up with the base) or ("take", frames), or None."""
    if not a.plate:
        return None
    W, H = size
    if not a.plate.lower().endswith((".png", ".jpg", ".jpeg")):
        return "take", [f.astype(np.float32) for f in frames(a.plate, size)]
    p0 = cv2.resize(cv2.imread(a.plate), (W, H), interpolation=cv2.INTER_AREA)
    g0 = cv2.cvtColor(base[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(p0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mp = np.eye(2, 3, dtype=np.float32)
    try:
        _, mp = cv2.findTransformECC(g0, g1, mp, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
    except cv2.error:
        pass
    p0 = cv2.warpAffine(p0, mp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return "still", p0.astype(np.float32)


def track(base, b, n):
    """Offset of the box in each base frame, by matching the first frame's box; smoothed (no jitter of its own)."""
    H, W = base[0].shape[:2]
    x0, y0, x1, y1 = b
    ix0, iy0, ix1, iy1 = (int(round(v)) for v in b)
    tpl = cv2.cvtColor(base[0][iy0:iy1, ix0:ix1], cv2.COLOR_BGR2GRAY)
    r = int((x1 - x0) * 0.4)
    offs = []
    for k in range(n):
        g = cv2.cvtColor(base[min(k, len(base) - 1)], cv2.COLOR_BGR2GRAY)
        sx0, sy0 = max(ix0 - r, 0), max(iy0 - r, 0)
        win = g[sy0:min(iy1 + r, H), sx0:min(ix1 + r, W)]
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, mx = cv2.minMaxLoc(res)
        offs.append((sx0 + mx[0] - ix0, sy0 + mx[1] - iy0))
    return [tuple(np.mean(offs[max(0, k - 2):k + 3], axis=0)) for k in range(n)]


def cmd_put(a):
    fps = config.get().fps
    g = json.loads(Path(a.geom).read_text(encoding="utf-8"))
    b = g["box"]
    x0, y0, x1, y1 = b
    tall = tuple(g.get("strip") or a.strip)
    base = frames(a.base)
    H, W = base[0].shape[:2]
    if g.get("frame") and tuple(g["frame"]) != (W, H):
        sys.exit(f"the strip was cut from a {g['frame'][0]}x{g['frame'][1]} frame; the base is {W}x{H}")
    take = frames(a.take)
    tfps = cv2.VideoCapture(a.take).get(cv2.CAP_PROP_FPS) or fps
    out = Path(a.out)
    work = out.with_suffix("")
    n = a.frames or len(base)
    # the strip take, trimmed and timed to the out, at the strip size: cut out
    picks = [min(round((a.start + k * a.speed / fps) * tfps), len(take) - 1) for k in range(n)]
    tstrip = [cv2.resize(take[i], tall, interpolation=cv2.INTER_AREA) for i in picks]
    tclip = Path(str(work) + "_strip.mp4")
    write(tclip, tstrip, fps)
    tm = matte(tclip, str(work) + "_strip_matte.mp4")
    # the old figure in the base, inside the box: cut out the same way (from the box enlarged, for the cut-out model)
    pad = 0.15 * (x1 - x0)
    bb = [x0 - pad, y0 - pad * 16 / 9, x1 + pad, y1 + pad * 16 / 9]
    offs = track(base, b, n) if a.track else [(0.0, 0.0)] * n
    bsize = (tall[0], round(tall[0] * (bb[3] - bb[1]) / (bb[2] - bb[0])) // 2 * 2)
    bstrip = [crop(base[min(k, len(base) - 1)],
                   [bb[0] + offs[k][0], bb[1] + offs[k][1], bb[2] + offs[k][0], bb[3] + offs[k][1]], bsize)
              for k in range(n)]
    bclip = Path(str(work) + "_old.mp4")
    write(bclip, bstrip, fps)
    om = matte(bclip, str(work) + "_old_matte.mp4")
    plate = plate_frames(a, base, (W, H))
    res, sheet = [], []
    for k in range(n):
        src = base[min(k, len(base) - 1)]
        img = src.astype(np.float32).copy()
        dx, dy = offs[k]
        # the old figure's matte back in frame space
        sx, sy = (bb[2] - bb[0]) / bsize[0], (bb[3] - bb[1]) / bsize[1]
        mo = np.float32([[sx, 0, bb[0] + dx + sx / 2 - 0.5], [0, sy, bb[1] + dy + sy / 2 - 0.5]])
        old = cv2.warpAffine(om[min(k, len(om) - 1)], mo, (W, H), flags=cv2.INTER_LINEAR)
        # the new figure, shrunk into the box
        sx, sy = (x1 - x0) / tall[0], (y1 - y0) / tall[1]
        mn = np.float32([[sx, 0, x0 + dx + sx / 2 - 0.5], [0, sy, y0 + dy + sy / 2 - 0.5]])
        new = cv2.warpAffine(tstrip[k].astype(np.float32), mn, (W, H), flags=cv2.INTER_AREA)
        nm = cv2.warpAffine(tm[min(k, len(tm) - 1)], mn, (W, H), flags=cv2.INTER_AREA)
        if a.soft:
            new = cv2.GaussianBlur(new, (0, 0), a.soft)
        # paint out the old figure where the new one does not cover it
        hole = cv2.dilate((old > 0.25).astype(np.uint8), np.ones((2 * a.grow + 1,) * 2, np.uint8)) > 0
        cover = nm > 0.5
        fill = hole & ~cover
        if fill.any() and plate is not None:
            if plate[0] == "still":
                pk = cv2.warpAffine(plate[1], np.float32([[1, 0, dx], [0, 1, dy]]), (W, H),
                                    borderMode=cv2.BORDER_REPLICATE)
            else:
                pk = plate[1][min(k, len(plate[1]) - 1)]
            ring = (cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~hole
            if ring.sum() > 20:                      # the plate's light matched to the base just round the hole
                pk = pk * ((img[ring].mean(0) + 2) / (pk[ring].mean(0) + 2))
            fa = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2.0)[..., None]
            img = img * (1 - fa) + pk * fa
        elif fill.any():
            img = cv2.inpaint(np.clip(img, 0, 255).astype(np.uint8), fill.astype(np.uint8) * 255, 4,
                              cv2.INPAINT_TELEA).astype(np.float32)
        # the light of the shot: pull the new figure's mean colour toward the old one's
        if a.match and (old > 0.5).sum() > 20 and (nm > 0.5).sum() > 20:
            m_old = src[old > 0.5].reshape(-1, 3).astype(np.float32).mean(0)
            m_new = new[nm > 0.5].reshape(-1, 3).mean(0)
            new = new * (1 + a.match * ((m_old + 2) / (m_new + 2) - 1))
        al = cv2.GaussianBlur(nm, (0, 0), 0.6)[..., None]
        img = img * (1 - al) + new * al
        res.append(img)
        if a.check and k in (0, n // 2, n - 1):
            cb = [int(max(bb[0] + dx, 0)), int(max(bb[1] + dy, 0)), int(min(bb[2] + dx, W)), int(min(bb[3] + dy, H))]
            pair = [src[cb[1]:cb[3], cb[0]:cb[2]], np.clip(img, 0, 255).astype(np.uint8)[cb[1]:cb[3], cb[0]:cb[2]]]
            sheet.append(np.hstack([cv2.resize(p, (p.shape[1] * 3, p.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
                                    for p in pair]))
    write(out, res, fps)
    if a.check and sheet:
        cv2.imwrite(a.check, np.vstack(sheet))
    print(out, n, "frames; box", [round(v) for v in b], "track" if a.track else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("crop", help="cut the strip out of the shot's frame")
    p.add_argument("video")
    p.add_argument("second", type=float)
    p.add_argument("geom", help="cx,cy,h: the strip's centre and height in the video's pixels")
    p.add_argument("out")
    p.add_argument("--strip", type=size_arg, default=(704, 1248), help="WxH the strip is enlarged to")
    config.add_args(p, only={"fps"})
    p = sp.add_parser("put", help="lay the strip's take back into the shot")
    p.add_argument("base")
    p.add_argument("take")
    p.add_argument("geom", help="the .json crop wrote")
    p.add_argument("out")
    p.add_argument("--from", dest="start", type=float, default=0.0, help="second of the strip take to start at")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--frames", type=int, default=0, help="frames to write (default: the base's length)")
    p.add_argument("--track", action="store_true", help="follow the figure in a handheld base")
    p.add_argument("--grow", type=int, default=3, help="pixels the old figure's hole is grown by")
    p.add_argument("--soft", type=float, default=0.0, help="blur of the new figure, to the base's sharpness")
    p.add_argument("--match", type=float, default=0.8, help="0..1: the new figure's colour pulled to the old one's")
    p.add_argument("--check", help="a sheet of before/after crops")
    p.add_argument("--plate", help="the place without the old figure: a still (lined up automatically) or a take")
    p.add_argument("--strip", type=size_arg, default=(704, 1248), help="strip size, if the .json does not say")
    config.add_args(p, only={"fps", "root", "comfy_url"})
    a = ap.parse_args()
    config.from_args(a)
    {"crop": cmd_crop, "put": cmd_put}[a.cmd](a)


if __name__ == "__main__":
    main()
