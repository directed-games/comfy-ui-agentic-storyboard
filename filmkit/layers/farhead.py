"""A face for someone far away in a take: their head, rendered large from the reference, laid over the small figure.

Diffusion loses faces that far out: render the face first, then put it on the distant figure. A video model draws a
head that is 20 pixels tall as a pale blob with dark spots (a singer an eighth of the frame tall in a wide shot), and
nothing in the take can be repaired at that size. So:

  1. render the head on black, large, from the reference, at the angle and in the light of the shot (GPT image through
     frames/codex_image.py: front view, "plain pure black background", the place's light described; the whole head,
     hair and ears in frame)
  2. python -m filmkit.layers.farhead <take.mp4> <head.png> <out.mp4> --head x0,y0,x1,y1 --to cx,top,chin
                                      --body x0,y0,x1,y1 [--match 0.7] [--soft 0.6] [--check sheet.jpg]

--head  the box of the head in the render (top of the head to under the chin, ear to ear, a little neck below).
--to    where it goes in the take's FIRST frame: the centre line of the face (x), the top of the head (y), the chin (y).
        The size comes from top-to-chin, so the head is exactly as big as the one it replaces: never bigger.
--body  a box on the chest and shoulders in the first frame. It is followed through the take (an arm may cross the
        head, the chest it does not), and the head rides on it, so a handheld take keeps its shake.
--match how far the head's brightness and colour are pulled to the head it replaces (0 = as rendered, 1 = all the way).
--soft  blur in take pixels, so it is no sharper than the figure it sits on.
The old head is painted out with what is round it first, so none of it shows past the new one. --check writes an
enlarged before/after sheet: look at it; a pasted head shows as a hard edge or a wrong brightness. A whole far figure
that still reads as pasted needs more than a head: render the whole figure tall and lay it back at size.
"""
import argparse
import subprocess

import cv2
import numpy as np

from filmkit import config
from filmkit.layers.common import frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("head")
    ap.add_argument("out")
    ap.add_argument("--head", dest="box", required=True)
    ap.add_argument("--to", required=True)
    ap.add_argument("--body", required=True)
    ap.add_argument("--match", type=float, default=0.7)
    ap.add_argument("--soft", type=float, default=0.6)
    ap.add_argument("--check")
    config.add_args(ap, only={"root"})                # file in, file out: nothing else to find
    a = ap.parse_args()
    config.from_args(a)
    F = frames(a.take)
    h, w = F[0].shape[:2]
    hx0, hy0, hx1, hy1 = (int(v) for v in a.box.split(","))
    cx, top, chin = (float(v) for v in a.to.split(","))
    bx0, by0, bx1, by1 = (int(v) for v in a.body.split(","))
    src = cv2.imread(a.head)[hy0:hy1, hx0:hx1].astype(np.float32)
    lum = src.max(2)
    m = np.uint8(lum > 16) * 255                                        # on black: the head is whatever is not black...
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(m)
    cv2.drawContours(m, [max(cnt, key=cv2.contourArea)], -1, 255, -1)  # ...with its holes (the mouth) filled
    m = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
    sh = src.shape[0]
    fade = np.clip((sh - np.arange(sh, dtype=np.float32)) / (0.14 * sh), 0, 1)[:, None]
    m = m * fade                                                         # the neck fades into the take's own
    # the render's own top of the head and chin: the rows where the mask starts, and 0.86 of the way down (the rest is
    # neck)
    rows = np.where(m.max(1) > 0.5)[0]
    r_top = float(rows[0])
    r_chin = r_top + 0.86 * (rows[-1] - r_top)
    cols = np.where(m[int(r_top):int(r_chin)].max(0) > 0.5)[0]
    r_cx = 0.5 * (cols[0] + cols[-1])
    s = (chin - top) / (r_chin - r_top)
    k = max(0.01, 0.5 / s)                                               # blur before shrinking: an area average
    src_b = cv2.GaussianBlur(src, (0, 0), k)
    m_b = cv2.GaussianBlur(m, (0, 0), k)
    # follow the chest
    g0 = cv2.cvtColor(F[0], cv2.COLOR_BGR2GRAY)
    tpl = g0[by0:by1, bx0:bx1]
    off = []
    px, py = bx0, by0
    for f in F:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        R = 8
        x0, y0 = max(0, px - R), max(0, py - R)
        win = g[y0:py + (by1 - by0) + R, x0:px + (bx1 - bx0) + R]
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(r)
        fx, fy = float(loc[0]), float(loc[1])
        if 0 < loc[0] < r.shape[1] - 1:                                  # to a fraction of a pixel
            lf, c, rt = r[loc[1], loc[0] - 1], r[loc[1], loc[0]], r[loc[1], loc[0] + 1]
            fx += 0.5 * (lf - rt) / (lf - 2 * c + rt - 1e-9)
        if 0 < loc[1] < r.shape[0] - 1:
            u, c, d = r[loc[1] - 1, loc[0]], r[loc[1], loc[0]], r[loc[1] + 1, loc[0]]
            fy += 0.5 * (u - d) / (u - 2 * c + d - 1e-9)
        off.append((x0 + fx - bx0, y0 + fy - by0, sc))
        px, py = int(round(x0 + fx)), int(round(y0 + fy))
    off = np.array(off, np.float32)
    ker = np.array([1, 2, 1], np.float32) / 4
    dx = np.convolve(np.pad(off[:, 0], 1, mode="edge"), ker, "valid")
    dy = np.convolve(np.pad(off[:, 1], 1, mode="edge"), ker, "valid")
    print(f"chest followed: moves {dx.min():+.1f}..{dx.max():+.1f} px across, "
          f"{dy.min():+.1f}..{dy.max():+.1f} px down; "
          f"worst match {off[:, 2].min():.2f}")
    # the old head's colour (first frame), for the match
    hh = chin - top
    ell = np.zeros((h, w), np.uint8)
    cv2.ellipse(ell, (int(round(cx)), int(round(top + 0.5 * hh))), (int(round(0.42 * hh)), int(round(0.5 * hh))),
                0, 0, 360, 255, -1)
    old = np.array(cv2.mean(F[0], ell)[:3], np.float32)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                            "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "slow",
                            "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    gain = None
    out = []
    for i, f in enumerate(F):
        ox, oy = float(dx[i]), float(dy[i])
        M = np.float32([[s, 0, cx + ox - s * r_cx], [0, s, top + oy - s * r_top]])
        head = cv2.warpAffine(src_b, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        al = cv2.warpAffine(m_b, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        if a.soft > 0:
            head = cv2.GaussianBlur(head, (0, 0), a.soft)
            al = cv2.GaussianBlur(al, (0, 0), a.soft)
        if gain is None:
            new = (head * al[..., None]).sum((0, 1)) / max(1e-6, float(al.sum()))
            gain = 1 + a.match * (np.clip(old / np.maximum(new, 1), 0.5, 2.6) - 1)
            print("head brightness x", np.round(gain, 2), "(B,G,R)")
        # paint the old head out with what is round it
        e = np.zeros((h, w), np.uint8)
        cv2.ellipse(e, (int(round(cx + ox)), int(round(top + oy + 0.48 * hh))),
                    (int(round(0.62 * hh)), int(round(0.62 * hh))), 0, 0, 360, 255, -1)
        e[int(round(chin + oy)):] = 0                                    # not the neck and shoulders
        base = cv2.inpaint(f, e, 3, cv2.INPAINT_TELEA).astype(np.float32)
        keep = cv2.GaussianBlur(e.astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
        base = f.astype(np.float32) * (1 - keep) + base * keep
        res = np.uint8(np.clip(base * (1 - al[..., None]) + np.clip(head * gain, 0, 255) * al[..., None], 0, 255))
        out.append(res)
        enc.stdin.write(res.tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"{a.take} -> {a.out}: {len(F)} frames, head {hh:.0f} px tall (x{s:.3f} of the render)")
    if a.check:
        z = 7
        pad = int(2.2 * hh)
        X0, Y0, X1, Y1 = int(cx - pad), int(top - pad * 0.8), int(cx + pad), int(chin + pad * 1.6)
        t = []
        for i in np.linspace(0, len(F) - 1, 6).astype(int):
            for src_f, lab in ((F[i], "take"), (out[i], "head put on")):
                c = cv2.resize(src_f[Y0:Y1, X0:X1], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
                cv2.putText(c, f"{lab} f{i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2)
                t.append(c)
        cv2.imwrite(a.check, np.vstack([np.hstack(t[:6]), np.hstack(t[6:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
