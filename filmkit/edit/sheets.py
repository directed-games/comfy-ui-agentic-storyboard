"""Contact sheets: pictures of clips and frames to look at instead of playing them. Reading sheets is the cheap way to
see a take or the film; pace and lipsync are not on a sheet (they are measured, or watched).

  python -m filmkit.edit.sheets clips    <out.jpg> <clip> [<clip> ...] [--n 6] [--tile 420] [--crop cx,cy,half]
      n frames across each clip, one row per clip, each tile labelled with its time. --crop adds a row under each
      clip with that square enlarged (fractions of the width, the height and the width): a face, a hand, the corner
      where something drifted in. Answers "what happens in this take" and "is it still the same person".
  python -m filmkit.edit.sheets takes    <out.jpg> <ID> [<ID> ...] [--since HHMM]
      the newest take of each shot (takes/<ID>_*.mp4, not edit cards): its start frame, then 7 frames from first to
      last. Prints the shot's times, action and beats, the change per half second and the brightness, so a cut point
      can be chosen before any frame is opened. --since: only takes stamped today at or after that time.
  python -m filmkit.edit.sheets film     <out.jpg> <from sec> <to sec> [--film cut/<board>_fx.mp4] [--w 400] [--n 3]
                                         [--rows 8]
      the built film, shot by shot: each row is one shot (its id, times, kind), then n frames (two frames in, the
      middle, two frames before its end), so the last tile of one row and the first of the next are the two sides of a
      cut. A longer stretch is written as <out>_2.jpg, <out>_3.jpg ...
  python -m filmkit.edit.sheets frames   <out.jpg> <clip> <f,f,f,...|N> [--w 632] [--cols 4] [--crop x0,y0,x1,y1]
      chosen frames of one clip, big, with gaps between the tiles. N alone = N frames evenly from first to last.
      --crop is in fractions of the picture.
  python -m filmkit.edit.sheets versions <out.jpg> <dir>[,<dir2>...] <ID,ID,...> [--w 560] [--cols 3]
      each shot's picture <dir>/<ID>.png from every folder given (side by side, folder name under it), labelled with
      the shot id, its time and the start of its action: a frame judged against what the shot is meant to be.
  python -m filmkit.edit.sheets picks    <out.jpg> <folder>=<label> [<folder>=<label> ...] [--approved a/1,b/2]
                                         [--skip a/3] [--cell 448x564] [--cols 6]
      labelled candidates to pick from: every s<N>.png in each folder (the layout frames/cast tools write:
      <folder>/s<seed>.png), "<label> - take N". --approved marks picks already made (folder name/N) with a green
      frame; --skip leaves out a take that was looked at and is off-model.
"""
import argparse
import glob
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from filmkit import boardio, clips, config


# ------------------------------------------------------------------------------------------------------------ clips
def clips_sheet(a):
    crop = [float(v) for v in a.crop.split(",")] if a.crop else None
    font, rows = clips.label_font(13), []
    for clip in a.clip:
        info = clips.probe(clip)
        frames = clips.read(clip)
        w, h, tile = info["width"], info["height"], a.tile
        th = int(tile * h / w)
        row = Image.new("RGB", (tile * a.n, th + 16 + (tile if crop else 0)), (18, 18, 18))
        d = ImageDraw.Draw(row)
        for k in range(a.n):
            i = int(round(k * (len(frames) - 1) / max(1, a.n - 1)))
            im = Image.fromarray(frames[i])
            row.paste(im.resize((tile, th)), (k * tile, 16))
            d.text((k * tile + 4, 1), f"{Path(clip).name[:34]} {i / info['fps']:.2f}s", fill=(255, 230, 120), font=font)
            if crop:
                cx, cy, half = crop[0] * w, crop[1] * h, crop[2] * w
                box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
                row.paste(im.crop(box).resize((tile, tile), Image.LANCZOS), (k * tile, 16 + th))
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (18, 18, 18))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(a.out, quality=90)
    print(f"{a.out}: {sheet.width}x{sheet.height}, {len(rows)} clip(s)")


# ------------------------------------------------------------------------------------------------------------ takes
def _lab(im, t):
    im = cv2.resize(im, (312, 176))
    im = cv2.copyMakeBorder(im, 2, 2, 4, 4, cv2.BORDER_CONSTANT, value=(70, 70, 70))
    return cv2.putText(im, t, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 255), 1)


def takes_sheet(a):
    cfg = config.get()
    sh = boardio.by_id()
    rows = []
    for sid in a.ids:
        s = sh[sid]
        g = sorted(p for p in glob.glob(str(cfg.takes / f"{sid}_*.mp4"))
                   if "_edit_" not in p and p[-10:-6] >= a.since)
        if not g:
            print(sid, "no take yet")
            continue
        print(sid, s.get("song_in"), s.get("song_out"), round(s.get("song_out", 0) - s.get("song_in", 0), 2), "s",
              s.get("kind", ""), "hit", s.get("hit"), "|", (s.get("action") or "")[:520])
        if s.get("beats"):
            print("    beats:", s["beats"])
        cap = cv2.VideoCapture(g[-1])
        G = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            G.append(f)
        cap.release()
        n = len(G)
        if not n:
            print("   ", Path(g[-1]).name, "cannot be read")
            continue
        gr = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in G]
        mv = [float(np.abs(gr[i] - gr[i - 1]).mean()) for i in range(1, n)]
        print("   ", Path(g[-1]).name, n, "frames; change per half second:",
              [round(float(np.mean(mv[i:i + 12])), 1) for i in range(0, n - 1, 12)],
              "brightness", [int(x.mean()) for x in gr[::12]])
        first = cv2.imread(str(cfg.at_root(s["start_frame"]))) if s.get("start_frame") else None
        if first is None:
            first = np.zeros_like(G[0])
        rows.append(np.hstack([_lab(first, sid + " frame")] +
                              [_lab(G[min(n - 1, int(n * k / 7))], f"{sid} {int(n * k / 7) / cfg.fps:.2f}")
                               for k in range(7)]))
    if rows:
        cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86])
        print(a.out)


# ------------------------------------------------------------------------------------------------------------- film
def film_sheet(a):
    cfg = config.get()
    film = a.film or str(cfg.cut / f"{cfg.board}_fx.mp4")
    shots = [s for s in boardio.shots() if s["song_out"] > a.t0 and s["song_in"] < a.t1]
    cap = cv2.VideoCapture(film)
    fps = cap.get(cv2.CAP_PROP_FPS) or float(cfg.fps)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h, lab = a.w, a.w * 9 // 16, 150

    def grab(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, i)))
        ok, f = cap.read()
        return cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if ok else np.zeros((h, w, 3), np.uint8)

    rows = []
    for s in shots:
        f0, f1 = int(round(s["song_in"] * fps)), int(round(s["song_out"] * fps)) - 1
        if f1 - f0 < 6:
            idx = [f0, (f0 + f1) // 2, f1]
        else:
            idx = [int(round(v)) for v in np.linspace(f0 + 2, f1 - 2, a.n)]
        card = np.full((h, lab, 3), 24, np.uint8)
        cv2.putText(card, s["id"], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(card, f"{s['song_in']:.2f}", (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1,
                    cv2.LINE_AA)
        cv2.putText(card, f"{s['song_out'] - s['song_in']:.2f} s", (8, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(card, s.get("kind", ""), (8, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        tiles = [card]
        for i in idx:
            t = grab(i)
            cv2.putText(t, f"{i / fps:.2f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 255), 1, cv2.LINE_AA)
            tiles += [np.full((h, 6, 3), 60, np.uint8), t]
        rows.append(np.hstack(tiles))
    cap.release()
    out = Path(a.out)
    for k in range(0, len(rows), a.rows):
        part = rows[k:k + a.rows]
        sheet = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 60, np.uint8)]) for r in part])
        p = out if k == 0 else out.with_name(f"{out.stem}_{k // a.rows + 1}{out.suffix}")
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
        print(p, [s["id"] for s in shots[k:k + a.rows]])


# ----------------------------------------------------------------------------------------------------------- frames
def frames_sheet(a):
    fps = config.get().fps
    cap = cv2.VideoCapture(a.clip)
    F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    cap.release()
    n = len(F)
    if not n:
        raise SystemExit(f"cannot read {a.clip}")
    which = a.which
    idx = ([int(x) for x in which.split(",")] if "," in which
           else [round(k * (n - 1) / max(1, int(which) - 1)) for k in range(int(which))])
    tiles = []
    for i in idx:
        f = F[min(n - 1, i)]
        if a.crop:
            x0, y0, x1, y1 = (float(v) for v in a.crop.split(","))
            H, W = f.shape[:2]
            f = f[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
        f = cv2.resize(f, (a.w, int(a.w * f.shape[0] / f.shape[1])))
        f = cv2.copyMakeBorder(f, 2, 2, 4, 4, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        tiles.append(cv2.putText(f, f"f{i} {i / fps:.2f}s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 2))
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(n, "frames ->", a.out)


# --------------------------------------------------------------------------------------------------------- versions
def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def versions_sheet(a):
    S = boardio.by_id()
    dirs = [Path(d) for d in a.dirs.split(",")]
    cells = []
    for sid in boardio.ids(a.ids):
        for d in dirs:
            p = d / f"{sid}.png"
            if p.is_file():
                cells.append((sid, d.name, p))
    if not cells:
        raise SystemExit("no <dir>/<ID>.png found")
    w = a.w
    h, cap = w * 9 // 16, 54
    font = _font(config.get().font, 13)
    rows = (len(cells) + a.cols - 1) // a.cols
    im = Image.new("RGB", (a.cols * w, rows * (h + cap)), (14, 14, 16))
    dr = ImageDraw.Draw(im)
    for k, (sid, dn, p) in enumerate(cells):
        x, y = (k % a.cols) * w, (k // a.cols) * (h + cap)
        im.paste(Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
        s = S.get(sid, {})
        head = (f"{sid} [{dn}] {s.get('song_in', 0):.1f}-{s.get('song_out', 0):.1f} {s.get('kind', '')} "
                f"{(s.get('lyric') or '')[:30]}")
        dr.text((x + 4, y + h + 2), head, fill=(255, 220, 90), font=font)
        for j, line in enumerate(textwrap.wrap(s.get("action", ""), w // 7)[:2]):
            dr.text((x + 4, y + h + 18 + j * 16), line, fill=(200, 200, 200), font=font)
    im.save(a.out, quality=86)
    print(a.out, im.size, len(cells))


# ------------------------------------------------------------------------------------------------------------ picks
def picks_sheet(a):
    approved = set(boardio.ids(a.approved))
    skip = set(boardio.ids(a.skip))
    cw, ch = (int(v) for v in a.cell.split("x"))
    cells = []
    for spec in a.groups:
        folder, _, label = spec.partition("=")
        folder = Path(folder)
        label = label or folder.name
        for p in sorted(folder.glob("s*.png"), key=lambda q: int(q.stem[1:]) if q.stem[1:].isdigit() else 0):
            key = f"{folder.name}/{p.stem[1:]}"
            if key not in skip:
                cells.append((f"{label} - take {p.stem[1:]}", p, key in approved))
    if not cells:
        raise SystemExit("no s<N>.png in the folders given")
    pad, lab = 10, 34
    cols = a.cols
    rows = (len(cells) + cols - 1) // cols
    im = Image.new("RGB", (cols * (cw + pad) + pad, rows * (ch + lab + pad) + pad), (20, 20, 22))
    d = ImageDraw.Draw(im)
    font = _font(config.get().font, 19)
    for i, (label, p, ok) in enumerate(cells):
        x, y = pad + (i % cols) * (cw + pad), pad + (i // cols) * (ch + lab + pad)
        t = Image.open(p).convert("RGB")
        t.thumbnail((cw, ch), Image.LANCZOS)
        im.paste(t, (x + (cw - t.width) // 2, y + lab + (ch - t.height) // 2))
        if ok:
            d.rectangle((x - 3, y + lab - 3, x + cw + 2, y + lab + ch + 2), outline=(90, 220, 120), width=5)
        d.text((x + 4, y + 5), label + ("  - APPROVED" if ok else ""), fill=(120, 235, 150) if ok else (240, 240, 240),
               font=font)
    im.save(a.out, quality=90)
    print(a.out, im.size, len(cells), "pictures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("clips", help="n frames across each clip")
    p.add_argument("out")
    p.add_argument("clip", nargs="+")
    p.add_argument("--n", type=int, default=6, help="frames per clip")
    p.add_argument("--tile", type=int, default=420, help="tile width in pixels")
    p.add_argument("--crop", help="cx,cy,half: an enlarged square under each frame")
    p.set_defaults(fn=clips_sheet)
    p = sub.add_parser("takes", help="the newest take of each shot, with its numbers")
    p.add_argument("out")
    p.add_argument("ids", nargs="+")
    p.add_argument("--since", default="0000", help="HHMM: only takes stamped at or after this time")
    p.set_defaults(fn=takes_sheet)
    p = sub.add_parser("film", help="the built film, shot by shot")
    p.add_argument("out")
    p.add_argument("t0", type=float)
    p.add_argument("t1", type=float)
    p.add_argument("--film", help="default cut/<board>_fx.mp4")
    p.add_argument("--w", type=int, default=400)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--rows", type=int, default=8, help="shots per sheet")
    p.set_defaults(fn=film_sheet)
    p = sub.add_parser("frames", help="chosen frames of one clip, big")
    p.add_argument("out")
    p.add_argument("clip")
    p.add_argument("which", help="f,f,f,... or N")
    p.add_argument("--w", type=int, default=632)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--crop", help="x0,y0,x1,y1 in fractions of the picture")
    p.set_defaults(fn=frames_sheet)
    p = sub.add_parser("versions", help="each shot's picture from several folders")
    p.add_argument("out")
    p.add_argument("dirs")
    p.add_argument("ids")
    p.add_argument("--w", type=int, default=560)
    p.add_argument("--cols", type=int, default=3)
    p.set_defaults(fn=versions_sheet)
    p = sub.add_parser("picks", help="labelled candidates to pick from")
    p.add_argument("out")
    p.add_argument("groups", nargs="+", help="<folder>=<label>")
    p.add_argument("--approved", default="", help="folder/N,... already picked")
    p.add_argument("--skip", default="", help="folder/N,... left out")
    p.add_argument("--cell", default="448x564")
    p.add_argument("--cols", type=int, default=6)
    p.set_defaults(fn=picks_sheet)
    for p in sub.choices.values():
        config.add_args(p)
    a = ap.parse_args()
    config.from_args(a)
    a.fn(a)


if __name__ == "__main__":
    main()
