"""A wall of screens in a room, every screen playing footage, built in the edit: screens that come on in time with the
song, one big picture across a block of them, and changes that ripple across the wall - laid into the room with the
wall's own perspective, with a person standing in front kept in front.

  python -m filmkit.layers.screenwall <wall.json> [--check sheet.jpg]     (run with COMFY_PYTHON if wall.from_faces or
                                                                           block.fit = face: they need InsightFace)

Why it is built and not rendered: a video model asked for a wall of screens gives screens that read as stills (they
do not look like screens, just still pictures), and it cannot hold forty small pictures and their timing at once.
Here every screen plays a short clip of its own (a movement take of its picture, see takes/extras.py; a still is used
until the clip exists), with a slow drift inside it, a cold look, scan lines, a slow hum bar and the wall's own glow.

How it goes, all in one continuous move (`outputs`: several consecutive shots written from one run, so the cut
between them is only the screens changing, with one slow push running through all of them):
- the wall is a grid of `cols` x `rows` screens, drawn flat (one rectangle per screen, real bezels) and laid into the
  room by a homography: from the wall's four corners (`wall.quad`), or found from faces already on the room's screens
  (`wall.from_faces`: the faces say roughly where the screens are). Then the grid is slid and stretched until its lines
  sit on the room's own dark bezels (else a face is cut by a line and the room's bezel shows inside a screen);
- `block`: one clip (a singer's lipsync take, from its lead-in) across a block of screens, four metres high; with
  fit = face it is scaled so the face fills the block (head_span eye-distances across), else the frame covers it;
- `timing`: the block is on from `start`; the other screens come on in random order one per step (`single` of them),
  then `then` per step, so the whole wall is up with time left to read it. step = "16th" puts the steps on the song's
  16th notes (beats.json; give the song time of frame 0 as `song_in`), or a number of seconds;
- `switch_to`: once the wall is up, a few screens cut to another camera (a two-frame roll);
- `changes`: at a moment, the screens change, rippling outward from the block or from a point: to what the room's own
  screens show (`to: plate`, read from `plate_take` - e.g. faces on the wall in the room's own take), or to one
  picture spread across the whole wall (`to: picture`), which locks on with a sideways slip;
- `foreground`: a person standing in front of the wall is cut out (GrabCut in `rect`, followed through `plate_take`;
  CPU, so ComfyUI stays free) or given as a still `matte`, and kept in front. The floor in front of the wall is
  lit by the wall: it darkens when the wall is dark.
No two screens side by side play the same camera. Input paths in the config are relative to the config file's folder,
then the board's output folder, then the root; output paths are relative to the board's output folder. List `changes`
in time order: on a screen the latest change that has reached it wins. See the README for the full schema.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from filmkit import config


def resolver(base):
    cfg = config.get()
    dirs = [base]
    try:
        dirs.append(cfg.out)
    except SystemExit:                                  # no board set: the config's folder and the root only
        pass
    dirs.append(cfg.root)

    def resolve(p):
        p = Path(p)
        if p.is_absolute():
            return p
        for d in dirs:
            if (d / p).exists():
                return d / p
        return base / p
    return resolve


def load_clip(path, width=None, skip=0):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if width:
            f = cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA)
        out.append(f)
    return out[skip:] if len(out) > skip else out


def picture_or_clip(path, width=None, skip=0):
    if str(path).lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        im = cv2.imread(str(path))
        if im is None:
            raise SystemExit(f"cannot read {path}")
        return [im]
    fr = load_clip(path, width, skip)
    if not fr:
        raise SystemExit(f"cannot read {path}")
    return fr


def kbands(vals, k):
    """Which of k rows (or columns) each value is in: split the sorted values at the k-1 widest gaps."""
    o = np.argsort(vals)
    gaps = np.diff(vals[o])
    cuts = set(np.argsort(gaps)[-(k - 1):].tolist()) if k > 1 else set()
    band, b = np.zeros(len(vals), int), 0
    for rank, idx in enumerate(o):
        band[idx] = b
        if rank in cuts:
            b += 1
    return band


def face_points(img, app, scales=(1.0, 0.6, 0.4, 0.28)):
    """kps of the biggest face; a face that fills the frame is too big for the detector, so the frame is also looked
    at smaller, on black, until it is found."""
    H, W = img.shape[:2]
    for sc in scales:
        canvas = np.zeros_like(img)
        sm = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
        ox, oy = (W - sm.shape[1]) // 2, (H - sm.shape[0]) // 2
        canvas[oy:oy + sm.shape[0], ox:ox + sm.shape[1]] = sm
        found = app.get(canvas)
        if found:
            big = max(found, key=lambda f: f.bbox[2] - f.bbox[0])
            return (big.kps - np.array([ox, oy], np.float32)) / sc
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wall", help="the wall's config (JSON)")
    ap.add_argument("--check", help="a sheet of nine frames across the outputs")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    wall_cfg = Path(a.wall)
    C = json.loads(wall_cfg.read_text(encoding="utf-8"))
    R = resolver(wall_cfg.resolve().parent)
    FPS = cfg.fps
    W, H = C.get("size", [1280, 720])
    wake = int(C.get("wake", 12))                     # frames at the head of an H3 clip, where it is still waking up
    outs = C["outputs"]
    total = sum(int(o["frames"]) for o in outs)
    starts = np.cumsum([0] + [int(o["frames"]) for o in outs])

    plate = cv2.resize(picture_or_clip(R(C["plate"]))[0], (W, H), interpolation=cv2.INTER_AREA)
    room = ([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in load_clip(R(C["plate_take"]), skip=wake)]
            if C.get("plate_take") else [plate])
    print("the room:", C.get("plate_take") or C["plate"], "-", len(room), "frames")

    wc = C["wall"]
    COLS, ROWS = int(wc["cols"]), int(wc["rows"])
    CW, BEZ = int(wc.get("cell", 160)), int(wc.get("bezel", 4))
    app = None

    def faces_app():
        nonlocal app
        if app is None:
            from filmkit import faces
            app = faces.load(["detection"], det_size=(1280, 1280))
        return app
    # --- the wall: where its screens are in the room
    if wc.get("from_faces"):
        bottom = wc.get("bottom", H)
        found = [f for f in faces_app().get(plate) if f.bbox[1] < bottom - 40]
        if wc.get("exclude"):
            ex, ey, ew, eh = wc["exclude"]
            found = [f for f in found if not (ex < (f.bbox[0] + f.bbox[2]) / 2 < ex + ew and ey < f.bbox[1] < ey + eh)]
        if len(found) < 4:
            raise SystemExit(f"{len(found)} faces on the wall: give wall.quad instead")
        pc = np.float32([[(f.kps[0][0] + f.kps[1][0]) / 2,
                          (f.kps[0][1] + f.kps[1][1]) / 2 + 0.35 * float(np.linalg.norm(f.kps[1] - f.kps[0]))]
                         for f in found])
        col, row = kbands(pc[:, 0], COLS), kbands(pc[:, 1], ROWS)
        dx = float(np.median(np.diff([np.median(pc[col == c, 0]) for c in range(COLS)])))
        dy = float(np.median(np.diff([np.median(pc[row == r, 1]) for r in range(ROWS)])))
        CH = int(round(CW * dy / dx))
        wall_pts = np.float32([[(c + 0.5) * CW, (r + 0.5) * CH] for c, r in zip(col, row)])
        Hm, _ = cv2.findHomography(wall_pts, pc, cv2.RANSAC, 14.0)
        print(len(found), "faces on the wall")
    else:
        q = np.float32(wc["quad"])                         # TL, TR, BR, BL of the whole wall in the room
        qw = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
        qh = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
        CH = int(round(CW * (qh / ROWS) / (qw / COLS)))
        flat_rect = np.float32([[0, 0], [COLS * CW, 0], [COLS * CW, ROWS * CH], [0, ROWS * CH]])
        Hm = cv2.getPerspectiveTransform(flat_rect, q)
    WW, WH = COLS * CW, ROWS * CH
    if wc.get("fit_bezels", True):
        # the grid says roughly where the screens are; the bezels say exactly
        pad = CW
        Tp = np.float32([[1, 0, pad], [0, 1, pad], [0, 0, 1]])
        fl = cv2.warpPerspective(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), Tp @ np.linalg.inv(Hm),
                                 (WW + 2 * pad, WH + 2 * pad), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        px, py = fl[pad:pad + WH].mean(axis=0), fl[:, pad:pad + WW].mean(axis=1)

        def fit(prof, step, n):
            best = (1e9, 1.0, 0.0)
            for sc in np.linspace(0.95, 1.05, 81):
                for o in np.arange(-step / 2, step / 2, 0.5):
                    xs_ = pad + sc * step * np.arange(0, n + 1) + o
                    if xs_.min() < 2 or xs_.max() > len(prof) - 3:
                        continue
                    v = float(np.mean([prof[int(round(x)) - 1:int(round(x)) + 2].mean() for x in xs_]))
                    if v < best[0]:
                        best = (v, float(sc), float(o))
            return best
        (vx_, ax_, bx_), (vy_, ay_, by_) = fit(px, CW, COLS), fit(py, CH, ROWS)
        print(f"grid set on the bezels: x scale {ax_:.3f} shift {bx_:+.1f} (bezel {vx_:.0f} against {px.mean():.0f}); "
              f"y scale {ay_:.3f} shift {by_:+.1f} (bezel {vy_:.0f} against {py.mean():.0f})")
        Hm = Hm @ np.float32([[ax_, 0, bx_], [0, ay_, by_], [0, 0, 1]])
    Hinv = np.linalg.inv(Hm)
    print(f"wall: {COLS} x {ROWS} screens; flat picture {WW} x {WH}")

    def to_plate(img, interp=cv2.INTER_AREA):
        return cv2.warpPerspective(img, Hm, (W, H), flags=interp, borderValue=0)

    def to_flat(img):
        return cv2.warpPerspective(img, Hinv, (WW, WH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    wallmask = cv2.GaussianBlur(to_plate(np.ones((WH, WW), np.float32)), (0, 0), 0.8)[..., None]
    bottom = wc.get("bottom")
    if bottom is None:
        corners = cv2.perspectiveTransform(np.float32([[[0, WH], [WW, WH]]]), Hm)[0]
        bottom = int(corners[:, 1].max())
    tiles = [(c, r) for r in range(ROWS) for c in range(COLS)]
    geo = [tuple(cv2.perspectiveTransform(np.float32([[[(c + 0.5) * CW, (r + 0.5) * CH]]]), Hm)[0, 0])
           for c, r in tiles]                                      # every screen's centre in the room

    # --- the block: one clip across several screens
    bk = C.get("block")
    block, take, lead, M_block = [], None, 0, None
    if bk:
        bc0, bc1 = bk["cols"]
        br0, br1 = bk["rows"]
        block = [i for i, (c, r) in enumerate(tiles) if bc0 <= c <= bc1 and br0 <= r <= br1]
        src = R(bk["src"])
        take = [cv2.resize(f, (W, H)) for f in picture_or_clip(src)]
        lead = 0 if len(take) == 1 else round(FPS * float(bk.get("lead_in", 0) or 0))
        bx0, bx1, by0, by1 = bc0 * CW, (bc1 + 1) * CW, br0 * CH, (br1 + 1) * CH
        if bk.get("fit", "cover") == "face":
            kps = None
            for fidx in (lead, lead + 6, lead + 12, 0):
                kps = face_points(take[min(fidx, len(take) - 1)], faces_app())
                if kps is not None:
                    break
            if kps is None:
                raise SystemExit(f"no face found in the block's clip: {src}")
            hx, hy = (kps[0] + kps[1]) / 2                         # between the eyes
            hw = float(np.linalg.norm(kps[1] - kps[0]))
            sc_b = (bx1 - bx0) / (float(bk.get("head_span", 3.3)) * hw)
            M_block = np.float32([[sc_b, 0, (bx0 + bx1) / 2 - sc_b * hx],
                                  [0, sc_b, by0 + float(bk.get("eye_y", 0.36)) * (by1 - by0) - sc_b * hy]])
        else:
            sc_b = max((bx1 - bx0) / W, (by1 - by0) / H)
            M_block = np.float32([[sc_b, 0, (bx0 + bx1) / 2 - sc_b * W / 2], [0, sc_b, (by0 + by1) / 2 - sc_b * H / 2]])
        print("block:", len(block), "screens; its picture x", round(float(M_block[0, 0]), 2))
    others = [i for i in range(len(tiles)) if i not in block]

    # --- the feeds: one camera to a screen, no two side by side from the same camera
    feeds_cfg = [dict(f) for f in C.get("feeds", [])]
    if not feeds_cfg:
        raise SystemExit("no feeds: give the screens something to play")
    pool = [feeds_cfg[k % len(feeds_cfg)] for k in range(max(len(others), len(feeds_cfg)))]
    best_perm, best_bad = None, 1e9
    for seed_ in range(400):
        perm = np.random.default_rng(seed_).permutation(len(pool))[:len(others)]
        bad = sum(1 for a_, ia in enumerate(others) for b_, ib in enumerate(others[:a_])
                  if abs(tiles[ia][0] - tiles[ib][0]) + abs(tiles[ia][1] - tiles[ib][1]) == 1
                  and pool[perm[a_]]["src"] == pool[perm[b_]]["src"])
        if bad < best_bad:
            best_perm, best_bad = perm, bad
        if bad == 0:
            break
    srcs, moving = {}, [0]

    def feed_of(name):
        if name not in srcs:
            fr = picture_or_clip(R(name), width=640, skip=wake)
            srcs[name] = fr
            moving[0] += len(fr) > 1
        return srcs[name]
    tw, th = CW - 2 * BEZ, CH - 2 * BEZ
    rs = np.random.default_rng(21)
    feed = {i: pool[best_perm[k_]] for k_, i in enumerate(others)}
    drift = {i: (rs.uniform(0.02, 0.05) * rs.choice([-1, 1]), rs.uniform(-0.008, 0.008), rs.uniform(-0.006, 0.006))
             for i in others}
    switch_to = C.get("switch_to", [])
    cam_at = {}                                                    # where in its clip each camera is at frame 0
    for e in list(feed.values()) + list(switch_to):
        cam_at.setdefault(e["src"], int(rs.integers(0, 8)))
        feed_of(e["src"])
    look = C.get("look", {})
    grey = float(look.get("grey", 0.5))
    tint_bgr = np.array(look.get("tint", [1.06, 1.0, 0.92]), np.float32)

    def screen(entry, k, u, dr):
        """One screen: the part of its camera's picture it shows at frame k, in the wall's look."""
        fr = feed_of(entry["src"])
        im = fr[min(cam_at[entry["src"]] + k, len(fr) - 1)]
        ih, iw = im.shape[:2]
        z = float(entry.get("zoom", 1.0)) * (1 + dr[0] * (u if dr[0] > 0 else u - 1))
        k_ = max(tw / iw, th / ih) * z
        cw, ch = tw / k_, th / k_
        cx_ = float(np.clip((float(entry.get("fx", 0.5)) + dr[1] * u) * iw, cw / 2, iw - cw / 2))
        cy_ = float(np.clip((float(entry.get("fy", 0.5)) + dr[2] * u) * ih, ch / 2, ih - ch / 2))
        M = np.float32([[k_, 0, tw / 2 - k_ * cx_], [0, k_, th / 2 - k_ * cy_]])
        t_ = cv2.warpAffine(im, M, (tw, th), flags=cv2.INTER_AREA if k_ < 1 else cv2.INTER_CUBIC).astype(np.float32)
        return (t_ * (1 - grey) + t_.mean(axis=2, keepdims=True) * grey) * tint_bgr
    print(len(others), "screens from", len({e["src"] for e in feed.values()}), "cameras,", moving[0],
          "of them moving footage; same camera side by side:", best_bad)
    vy, vx = np.mgrid[0:th, 0:tw].astype(np.float32)
    vign = (1 - 0.28 * (((vx - tw / 2) / (tw / 2)) ** 2 * 0.5 + ((vy - th / 2) / (th / 2)) ** 2 * 0.5))[..., None]
    off = np.full((th, tw, 3), (13, 11, 10), np.float32) * (0.75 + 0.5 * (1 - vy / th))[..., None]   # switched off

    # --- the person in front
    fg = C.get("foreground") or {}
    still_m = None
    if fg.get("matte"):
        still_m = (cv2.resize(cv2.imread(str(R(fg["matte"])), 0), (W, H)) > 127).astype(np.uint8)
    elif fg.get("rect"):
        gm = np.zeros((H, W), np.uint8)
        cv2.grabCut(plate, gm, tuple(int(v) for v in fg["rect"]), np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 6, cv2.GC_INIT_WITH_RECT)
        still_m = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
    if still_m is not None:
        sure = cv2.erode(still_m, np.ones((9, 9), np.uint8))
        near = cv2.dilate(still_m, np.ones((25, 25), np.uint8))

    def person_of(frame):
        if still_m is None:
            return None
        if len(room) == 1 or fg.get("matte"):
            m = still_m
        else:                                                      # followed through the room's take
            g_ = np.full((H, W), cv2.GC_BGD, np.uint8)
            g_[near > 0] = cv2.GC_PR_BGD
            g_[still_m > 0] = cv2.GC_PR_FGD
            g_[sure > 0] = cv2.GC_FGD
            cv2.grabCut(frame, g_, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 2,
                        cv2.GC_INIT_WITH_MASK)
            m = ((g_ == cv2.GC_FGD) | (g_ == cv2.GC_PR_FGD)).astype(np.uint8)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)[..., None]

    # --- when each screen comes on (seconds from frame 0)
    tm = C.get("timing", {})
    t_start = float(tm.get("start", 0.0))
    step = tm.get("step", 0.125)
    if step == "16th":
        bt = json.loads(cfg.beats_file.read_text(encoding="utf-8"))
        six = bt["beat_s"] / 4
        song_in = float(tm["song_in"])
        grid0 = bt["first_beat_s"] - song_in                       # the song's beat grid in shot seconds

        def snap(t, back=0.0):
            return grid0 + np.ceil((t - grid0) / six - back) * six
    else:
        six = float(step)

        def snap(t, back=0.0):
            return t
    single, then = int(tm.get("single", 6)), max(1, int(tm.get("then", 3)))
    g0 = snap(t_start)
    order = [int(i) for i in np.random.default_rng(3).permutation(len(tiles)) if int(i) not in block]
    on_at = {int(i): t_start for i in block}
    for k, i in enumerate(order):
        on_at[i] = g0 + six * (k if k < single else single + (k - single) // then)
    last_on = max(on_at.values())
    print("last screen on at", round(last_on, 3), "s")
    sw = {}
    for k, i in enumerate(np.random.default_rng(8).permutation(others)[:len(switch_to)]):
        sw[int(i)] = (last_on + six * (2 + 2 * k), switch_to[k])
    # --- the changes
    changes = []                                                   # (per-screen times, kind, data)
    for ch_ in C.get("changes", []):
        at = snap(float(ch_["at"]), 0.25) if ch_.get("snap") else float(ch_["at"])
        per, k_mul = int(ch_.get("per_step", 10)), float(ch_.get("step_k", 1.0))
        frm = ch_.get("from", "block")
        if frm == "block" and block:
            bcx = np.mean([(tiles[i][0] + 0.5) * CW for i in block])
            bcy = np.mean([(tiles[i][1] + 0.5) * CH for i in block])
            rest = sorted(others, key=lambda i: np.hypot((tiles[i][0] + 0.5) * CW - bcx,
                                                         (tiles[i][1] + 0.5) * CH - bcy))
            times = {int(i): at for i in block}
            for k, i in enumerate(rest):
                times[int(i)] = at + six * (1 + k // per) * k_mul
        else:
            px_, py_ = frm if isinstance(frm, (list, tuple)) else (W / 2, H / 2)
            rest = sorted(range(len(tiles)), key=lambda i: np.hypot(geo[i][0] - px_, geo[i][1] - py_))
            times = {int(i): at + six * (k // per) * k_mul for k, i in enumerate(rest)}
        if ch_["to"] == "picture":
            pic = cv2.imread(str(R(ch_["src"])))
            kk = max(WW / pic.shape[1], WH / pic.shape[0])
            pic = cv2.resize(pic, (round(pic.shape[1] * kk), round(pic.shape[0] * kk)), interpolation=cv2.INTER_AREA)
            oy, ox = (pic.shape[0] - WH) // 2, (pic.shape[1] - WW) // 2
            big = pic[oy:oy + WH, ox:ox + WW].astype(np.float32)
            big = (big * 0.35 + big.mean(axis=2, keepdims=True) * 0.65) * np.array([1.08, 1.0, 0.9], np.float32) * 1.05
            changes.append((times, "picture", big))
        else:
            changes.append((times, "plate", None))
        print(f"change to {ch_['to']} from {round(min(times.values()), 3)} to {round(max(times.values()), 3)} s")

    rng = np.random.default_rng(11)
    lines = np.ones((H, 1, 1), np.float32)
    lines[::3] = 0.9                                               # screen lines
    tint = np.random.default_rng(5).uniform(0.92, 1.05, len(tiles))
    hum_y = np.arange(WH, dtype=np.float32)[:, None, None] / WH
    floor = np.clip((np.arange(H, dtype=np.float32) - (bottom + 4)) / 10, 0, 1)[:, None, None]   # 1 on the floor
    push = C.get("push", {})
    zoom = float(push.get("zoom", 1.0))
    centre = tuple(float(v) for v in push.get("centre", [W / 2, H / 2]))

    def writer(path):
        path = Path(path) if Path(path).is_absolute() else cfg.out / path      # outputs: under the board's output
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                                       f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "14",
                                       "-preset", "slow", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def come_on(tile, age):                                        # a screen changing: a flash, the picture rolling in
        if age < 1 / FPS:
            return np.roll(tile, int(th * 0.5), axis=0) * 0.6 + 120
        if age < 2 / FPS:
            return np.roll(tile, int(th * 0.15), axis=0) * 1.25 + 25
        return tile
    lum_full = None
    sheet_at = set(np.linspace(0, total - 1, 9).round().astype(int).tolist())
    sheet = []
    cur, wtr, written = -1, None, []
    for f in range(total):
        oi = int(np.searchsorted(starts, f, side="right") - 1)
        if oi != cur:
            if wtr:
                wtr[1].stdin.close()
                wtr[1].wait()
                written.append(wtr[0])
            wtr, cur = writer(outs[oi]["path"]), oi
        t = f / FPS
        u = f / max(1, total - 1)
        rm = room[min(f, len(room) - 1)]
        pf = rm.astype(np.float32)
        room_flat = None
        big_block = None
        flat = np.full((WH, WW, 3), 3.0, np.float32)               # the wall, flat: bezels nearly black
        for i, (c, r) in enumerate(tiles):
            y0_, x0_ = r * CH + BEZ, c * CW + BEZ
            tile = None
            for times, kind, data in reversed(changes):            # the latest change that has reached this screen
                if t >= times[i]:
                    if kind == "picture":
                        tile = data[y0_:y0_ + th, x0_:x0_ + tw]
                        if t - times[i] < 2 / FPS:                 # locks on: slips sideways for two frames
                            tile = np.roll(tile, int(rng.normal(0, tw * 0.15)), axis=1)
                    else:
                        if room_flat is None:
                            room_flat = to_flat(rm).astype(np.float32)
                        tile = come_on(room_flat[y0_:y0_ + th, x0_:x0_ + tw], t - times[i])
                    break
            if tile is None:
                if t < on_at[i]:
                    tile = off
                else:
                    if i in block:                                 # the block's clip, across several screens
                        if big_block is None:
                            src_f = take[min(lead + f, len(take) - 1)].astype(np.float32)
                            big_block = cv2.warpAffine(src_f, M_block, (WW, WH), flags=cv2.INTER_CUBIC,
                                                       borderValue=(6, 6, 8))
                        tile = big_block[y0_:y0_ + th, x0_:x0_ + tw]
                    else:
                        cut_ = i in sw and t >= sw[i][0]
                        tile = screen(sw[i][1] if cut_ else feed[i], f, u, drift[i]) * tint[i]
                        if cut_ and t - sw[i][0] < 2 / FPS:        # the cut to another camera: a two-frame roll
                            tile = np.roll(tile, int(th * 0.4), axis=0)
                    tile = come_on(tile * vign, t - on_at[i])
            flat[y0_:y0_ + th, x0_:x0_ + tw] = tile
        flat *= 1 + 0.035 * np.sin(2 * np.pi * (hum_y * 1.5 - t * 0.9))   # a slow hum bar
        wall_img = to_plate(np.clip(flat, 0, 255)) * lines
        lum = float((wall_img * wallmask).mean())
        if lum_full is None:                       # how bright the room's own wall is: the floor was lit by it
            lum_full = float((pf * wallmask).mean())
        base = pf * (1 - floor * (1 - np.clip(0.45 + 0.55 * lum / max(lum_full, 1e-3), 0.4, 1.1)))
        img = base * (1 - wallmask) + wall_img * wallmask
        img = img + cv2.GaussianBlur(wall_img * wallmask, (0, 0), 14) * 0.10      # the screens' own glow
        person = person_of(rm)
        if person is not None:
            img = img * (1 - person) + pf * person
        z = 1 + (zoom - 1) * (f / max(1, total - 1))
        M = cv2.getRotationMatrix2D(centre, 0, z)
        out = cv2.warpAffine(np.clip(img, 0, 255).astype(np.uint8), M, (W, H), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT)
        wtr[1].stdin.write(out.tobytes())
        if a.check and f in sheet_at:
            sheet.append(cv2.resize(out, (640, 360)))
    wtr[1].stdin.close()
    wtr[1].wait()
    written.append(wtr[0])
    for p, o in zip(written, outs):
        print("wrote", p, o["frames"], "frames")
    if a.check and sheet:
        while len(sheet) % 3:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(a.check, np.vstack([np.hstack(sheet[k:k + 3]) for k in range(0, len(sheet), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
