"""Lettering on a lit sign in a take: flat art, followed through the shot, behind whatever passes in front of it.

A video model cannot spell, so sign text is never asked of the take: the take gets a blank lit sign (a plain panel of
light with nothing on it) and the words go on here. A board note that asks for lettering "in the edit" does nothing
by itself; this is the tool that draws it.

  python -m filmkit.layers.signtext track  <take.mp4> <track.json> --quad x,y,x,y,x,y,x,y --at <frame> [--thresh 232]
                                           [--curve 0] [--check sheet.jpg]
  python -m filmkit.layers.signtext art    <art.png> --line "FIRST LINE" [--line "SECOND LINE"] [--aspect 5.8]
                                           [--small "IN SMALL" --small "PRINT"] [--mark logo.png ...] [--font F.ttf]
  python -m filmkit.layers.signtext render <take.mp4> <art.png> <track.json> <out.mp4> [--ink 1.0] [--soft 0.9]
                                           [--frames N] [--check sheet.jpg]

track   --quad is the sign's four corners (top-left, top-right, bottom-right, bottom-left) in frame --at, a frame where
        nothing covers it. Each edge is then found again in every frame, outward from --at, among the bright pixels
        within a few pixels of where it was (so a van roof crossing the sign is not taken for its edge). The corner
        paths are then fitted to --curve: 0 for a locked-off take (one place, from the frames where the corner shows),
        1 for a drift, more for a move. Hidden corners take the fit; they must not be left to wander. It prints the
        sign's aspect (width over height): draw the art at that shape.
art     the flat artwork: dark capitals on white, one --line per line, at the sign's aspect; optional small print and
        mark pictures (files you supply) stand on the last line's foot at the right. Made-up marks only: never copy a
        real seal, flag or logo.
render  the art (dark lettering on white, drawn flat at the sign's real shape) is laid on by the four corners, and
        only where the take is still sign-white: a van, a wiper, a pole in front of the sign stays in front.
        The letters are not black. They take the brightness of the dark things beside the sign in that frame, so spray
        and haze lift them as they lift the wall, and the sign's glow eats their edges a little.
"""
import argparse
import json
import subprocess

import cv2
import numpy as np

from filmkit import config


def frames(p):
    c = cv2.VideoCapture(str(p))
    o = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        o.append(f)
    return o


def line_through(p, q):
    """A line as (a, b, c) with a*x + b*y + c = 0, a*a + b*b = 1."""
    a, b = q[1] - p[1], p[0] - q[0]
    n = np.hypot(a, b)
    return np.array([a / n, b / n, -(a * p[0] + b * p[1]) / n])


def meet(l1, l2):
    p = np.cross(l1, l2)
    return p[:2] / p[2]


def refit(pts, prior, reach):
    """The line through the points that lie within `reach` pixels of the prior line; None when too few do."""
    if len(pts) < 8:
        return None, 0
    d = np.abs(pts @ prior[:2] + prior[2])
    keep = pts[d < reach]
    if len(keep) < 8:
        return None, len(keep)
    vx, vy, x0, y0 = cv2.fitLine(keep.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return line_through((x0, y0), (x0 + vx, y0 + vy)), len(keep)


def edges(gray, quad, thresh, reach=5.0):
    """The sign's four edge lines in this frame, each looked for near where `quad` says it is."""
    h, w = gray.shape
    m = gray >= thresh
    tl, tr, br, bl = quad
    out = []
    spec = [("top", tl, tr), ("right", tr, br), ("bottom", br, bl), ("left", bl, tl)]
    inside = np.mean(quad, axis=0)
    for _name, p, q in spec:
        prior = line_through(p, q)
        if prior[:2] @ inside + prior[2] > 0:           # normal points away from the sign's inside
            prior = -prior
        n = max(2, int(np.hypot(*(q - p))))
        pts = []
        for t in np.linspace(0.04, 0.96, n):
            c = p + (q - p) * t
            # walk across the edge from outside (+) to inside (-): the edge is where the sign's white starts
            prev = None
            for s in np.arange(reach + 3, -(reach + 3) - 0.5, -0.5):
                x, y = c + prior[:2] * s
                xi, yi = int(round(x)), int(round(y))
                if not (0 <= xi < w and 0 <= yi < h):
                    prev = None
                    continue
                on = m[yi, xi]
                if on and prev is False:
                    # white must go on inward for a few pixels, or it is a raindrop
                    xs, ys = c + prior[:2] * (s - 3)
                    xj, yj = int(round(xs)), int(round(ys))
                    if 0 <= xj < w and 0 <= yj < h and m[yj, xj]:
                        pts.append((x, y))
                    break
                prev = bool(on)
        pts = np.array(pts, dtype=np.float64).reshape(-1, 2)
        line, k = refit(pts, prior, reach)
        out.append((line, k / n))
    return out


def track(a):
    fr = frames(a.take)
    n = len(fr)
    if not n:
        raise SystemExit(f"nothing to read in {a.take}")
    q0 = np.array([float(v) for v in a.quad.split(",")]).reshape(4, 2)
    raw = np.full((n, 4, 2), np.nan)
    seen = np.zeros((n, 4))
    for order in (range(a.at, n), range(a.at - 1, -1, -1)):
        quad = q0.copy()
        for i in order:
            g = cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY)
            ls = edges(g, quad, a.thresh)
            pr = [line_through(quad[k], quad[(k + 1) % 4]) for k in range(4)]
            use = [ln if (ln is not None and share >= a.share) else pr[k] for k, (ln, share) in enumerate(ls)]
            seen[i] = [share if ln is not None else 0 for ln, share in ls]
            # corners: top-left = left x top, top-right = top x right, bottom-right = right x bottom, bottom-left
            new = np.array([meet(use[3], use[0]), meet(use[0], use[1]), meet(use[1], use[2]), meet(use[2], use[3])])
            if np.abs(new - quad).max() < 12:                  # a jump is a mistake, not a camera
                quad = new
            raw[i] = quad
    # a corner is only as good as the two edges that make it
    w = np.stack([np.minimum(seen[:, 3], seen[:, 0]), np.minimum(seen[:, 0], seen[:, 1]),
                  np.minimum(seen[:, 1], seen[:, 2]), np.minimum(seen[:, 2], seen[:, 3])], axis=1)
    t = np.arange(n) / max(1, n - 1)
    smooth = np.zeros_like(raw)
    w = np.where(w >= 0.5, w, 0.0)                              # a corner counts only where both its edges were seen
    for k in range(4):
        if w[:, k].sum() <= 0:
            raise SystemExit(f"corner {k} is never seen: pick another --at or --thresh")
        for d in range(2):
            deg = min(a.curve, n - 1)
            co = np.polyfit(t, raw[:, k, d], deg, w=np.maximum(w[:, k], 1e-4))
            smooth[:, k, d] = np.polyval(co, t)
    dev = np.abs(raw - smooth).max(axis=(1, 2))
    q = smooth[a.at]
    width = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
    height = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
    print(f"{n} frames; edges seen (share of each edge found, mean): top {seen[:, 0].mean():.2f} "
          f"right {seen[:, 1].mean():.2f} bottom {seen[:, 2].mean():.2f} left {seen[:, 3].mean():.2f}")
    print("corner travel over the shot (px):", np.round(np.abs(smooth[-1] - smooth[0]).max(axis=1), 1).tolist())
    print("raw against smooth, worst px per frame:", " ".join(f"{v:.0f}" for v in dev))
    print(f"the sign is about {width / max(height, 1e-6):.2f} times as wide as it is tall (as seen: a sign seen at an "
          "angle looks narrower than it is): draw the art at its real shape")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"take": str(a.take), "frames": n, "size": [fr[0].shape[1], fr[0].shape[0]], "thresh": a.thresh,
                   "quads": np.round(smooth, 3).tolist(), "raw": np.round(raw, 2).tolist(),
                   "seen": np.round(seen, 2).tolist()}, fh, indent=1)
    if a.check:
        pick = np.linspace(0, n - 1, 8).round().astype(int)
        tiles = []
        for i in pick:
            f = fr[i].copy()
            cv2.polylines(f, [raw[i].astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.polylines(f, [smooth[i].astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(f, f"f{i}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
            tiles.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
        rows = [np.hstack(tiles[r:r + 4]) for r in (0, 4)]
        cv2.imwrite(a.check, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


# ------------------------------------------------------------------------------------------------------- the art
INK = (10, 10, 12)


def art_font(path, size, style=None):
    from PIL import ImageFont
    f = ImageFont.truetype(path, size)
    if style:
        try:
            f.set_variation_by_name(style)              # a variable font (e.g. a condensed bold): pick the cut
        except (OSError, ValueError):
            pass
    return f


def caps(d, xy, text, f, track_px=0, anchor_right=False):
    """Capitals with their top at xy[1]; returns the right (or left) end."""
    top = f.getbbox("H")[1]
    widths = [f.getlength(c) + track_px for c in text]
    total = sum(widths) - track_px
    x = xy[0] - total if anchor_right else xy[0]
    for c, w in zip(text, widths):
        d.text((x, xy[1] - top), c, font=f, fill=INK)
        x += w
    return xy[0] - total if anchor_right else xy[0] + total


def art(a):
    """Flat sign art: big capitals, line under line, left-aligned; small print and marks at the right, standing on
    the last line's foot. Fits the big type to the sign's height and checks nothing overlaps."""
    from PIL import Image, ImageDraw
    if not a.line:
        raise SystemExit("give the sign's words with --line (one per line)")
    H = a.height
    W = int(round(H * a.aspect))
    font = a.font or config.get().font
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    n = len(a.line)
    gap_k = 0.235                                           # gap between lines, in cap heights
    size = max(12, int(H * 0.41 * 2 / n))                   # start big, shrink until the block and the width fit
    while True:
        big = art_font(font, size, a.style)
        cap = big.getbbox("H")[3] - big.getbbox("H")[1]
        widest = max(sum(big.getlength(c) + a.track for c in t) for t in a.line)
        if (n * cap + (n - 1) * cap * gap_k <= H * 0.82 and widest <= W - 2 * a.margin) or size <= 10:
            break
        size -= 2
    gap = int(cap * gap_k)
    top = (H - (n * cap + (n - 1) * gap)) // 2
    end = 0
    for k, t in enumerate(a.line):
        end = caps(d, (a.margin, top + k * (cap + gap)), t, big, track_px=a.track)
    foot = top + n * cap + (n - 1) * gap                    # the last line's foot: the marks stand on it
    right = W - a.margin
    m = int(cap * 0.63)
    x = right
    for path in reversed(a.mark or []):
        mk = Image.open(path).convert("RGB").resize((m, m), Image.LANCZOS)
        im.paste(mk, (x - m, foot - m))
        x -= m + int(m * 0.24)
    if a.small:
        small = art_font(font, max(8, int(size * 0.28)), a.small_style or a.style)
        sc = small.getbbox("H")[3] - small.getbbox("H")[1]
        mid = foot - m / 2
        k = len(a.small)
        tx = x - int(m * 0.03)
        starts = []
        for j, t in enumerate(a.small):
            y = mid - (k * sc + (k - 1) * 18) / 2 + j * (sc + 18)
            starts.append(caps(d, (tx, y), t, small, track_px=7, anchor_right=True))
        x = min(starts)
    if a.mark or a.small:
        if x <= end + 40:
            raise SystemExit(f"the small print and marks run into the last line (it ends at {end:.0f} px, they start "
                             f"at {x:.0f}): fewer words, a wider --aspect or smaller marks")
    im.save(a.out)
    print(f"{W}x{H}; capitals {cap} px at size {size}; last line ends {end:.0f}" +
          (f", small print / marks start {x:.0f}" if (a.mark or a.small) else "") + f" -> {a.out}")


# ----------------------------------------------------------------------------------------------------- the render
def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def render(a):
    fr = frames(a.take)
    with open(a.track, encoding="utf-8") as fh:
        tr = json.load(fh)
    quads = np.array(tr["quads"])
    if len(quads) != len(fr):
        raise SystemExit("the track is for another take (its frame count differs)")
    art_img = cv2.imread(a.art, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
    ah, aw = art_img.shape[:2]
    cover = 1.0 - art_img.min(axis=2)                   # how much ink: white paper = 0
    hue = np.where(cover[..., None] > 0.02, (art_img - (1 - cover[..., None])) / np.maximum(cover[..., None], 0.02), 0)
    hue = np.clip(hue, 0, 1)                            # the ink's own colour with the paper taken out
    src = np.array([[0, 0], [aw, 0], [aw, ah], [0, ah]], np.float32)
    h, w = fr[0].shape[:2]
    out = []
    for i, f in enumerate(fr):
        H = cv2.getPerspectiveTransform(src, quads[i].astype(np.float32))
        cov = cv2.warpPerspective(cover, H, (w, h), flags=cv2.INTER_AREA)
        col = cv2.warpPerspective(hue, H, (w, h), flags=cv2.INTER_AREA)
        if a.soft > 0:
            cov = cv2.GaussianBlur(cov, (0, 0), a.soft)
            col = cv2.GaussianBlur(col, (0, 0), a.soft)
        ff = f.astype(np.float32) / 255.0
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gs = cv2.GaussianBlur(g, (0, 0), 1.2)
        key = smoothstep(gs, a.key - 45, a.key)          # sign-white stays, a van in front goes dark
        # the darks beside the sign, spread across it: what "black" is at that distance in this frame
        signm = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(signm, quads[i].astype(np.int32), 255)
        ring = cv2.dilate(signm, np.ones((61, 61), np.uint8)) - cv2.dilate(signm, np.ones((13, 13), np.uint8))
        dark = (ring > 0) & (g < 215)
        wgt = cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 38)
        floor = cv2.GaussianBlur(np.where(dark[..., None], ff, 0), (0, 0), 38) / np.maximum(wgt[..., None], 1e-4)
        floor = np.clip(floor, 0, 0.8)
        ink = floor + (1 - floor) * col * 0.9          # black ink sits at the scene's own black; a colour sits above it
        al = np.clip(cov * a.ink, 0, 1) * key
        res = ff * (1 - al[..., None]) + ink * al[..., None]
        # the sign's glow eats into the letters
        glow = cv2.GaussianBlur(res, (0, 0), 5.0)
        res = res + (glow - res) * (0.22 * al[..., None])
        out.append(np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8))
    while len(out) < a.frames:                           # the film's slot may be a frame longer than the trim
        out.append(out[-1])
    fps = a.fps or config.get().fps
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", a.out],
                         stdin=subprocess.PIPE)
    for f in out:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    print(f"{len(out)} frames -> {a.out}")
    if a.check:
        pick = np.linspace(0, len(out) - 1, 6).round().astype(int)
        cv2.imwrite(a.check, np.vstack([np.hstack([out[i] for i in pick[r:r + 2]]) for r in (0, 2, 4)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("track", help="follow the sign's four corners through the take")
    t.add_argument("take")
    t.add_argument("out")
    t.add_argument("--quad", required=True, help="x,y x4: top-left, top-right, bottom-right, bottom-left in --at")
    t.add_argument("--at", type=int, required=True, help="a frame where nothing covers the sign")
    t.add_argument("--thresh", type=int, default=232, help="brightness (0-255) of the sign's white")
    t.add_argument("--share", type=float, default=0.2, help="an edge counts when this share of it was found")
    t.add_argument("--curve", type=int, default=0,
                   help="how a corner's path may bend: 0 = the sign stands still (locked-off camera), "
                        "1 = a steady drift, 2-3 = a move")
    t.add_argument("--check")
    r = sub.add_parser("art", help="draw flat sign art: capitals on white")
    r.add_argument("out")
    r.add_argument("--line", action="append", default=[], help="one line of capitals (repeat for more lines)")
    r.add_argument("--aspect", type=float, default=4.0, help="width over height of the sign (track prints it)")
    r.add_argument("--height", type=int, default=480, help="height of the art in pixels")
    r.add_argument("--small", action="append", default=[], help="a line of small print at the right (repeat)")
    r.add_argument("--mark", action="append", default=[], help="a square mark picture at the right (repeat)")
    r.add_argument("--font", help="a .ttf (default FILMKIT_FONT / the config's font)")
    r.add_argument("--style", help="a variable font's style name, e.g. 'Bold SemiCondensed'")
    r.add_argument("--small-style", help="the small print's style name")
    r.add_argument("--track", type=int, default=4, help="extra pixels between capitals")
    r.add_argument("--margin", type=int, default=130, help="pixels left and right of the type")
    r = sub.add_parser("render", help="lay the art on the take by the tracked corners")
    r.add_argument("take")
    r.add_argument("art")
    r.add_argument("track")
    r.add_argument("out")
    r.add_argument("--ink", type=float, default=1.0)
    r.add_argument("--soft", type=float, default=0.9)
    r.add_argument("--key", type=float, default=228, help="brightness (0-255) at which the take counts as sign-white")
    r.add_argument("--frames", type=int, default=0, help="hold the last frame until the clip is this long")
    r.add_argument("--fps", type=float, default=0, help="frame rate of the written clip (default the film's)")
    r.add_argument("--check")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    {"track": track, "art": art, "render": render}[a.cmd](a)


if __name__ == "__main__":
    main()
