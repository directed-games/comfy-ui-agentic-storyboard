"""Which shots hold a photograph somewhere in the frame: parts of the lit picture that do not change at all.
The rule it checks: every background moves.

  python -m filmkit.measure.stillscan [--all] [--tail 10]
  python -m filmkit.measure.stillscan --take <clip> [<clip> ...] [--from 0.8] [--to 4.5] [--grid]
                                       is a background take alive enough? (--grid prints the change in each of the
                                       8 x 6 blocks, * = dark or covered: for a wide, read where it moves - the crowd
                                       must, the steel above it need not)
  CPU, plain Python.

--take: how much a take moves, for background takes BEFORE they are composited. The film-wide scan below misses them:
an H3 background that "freezes" still shimmers a little, so no block is perfectly still. Here each frame is shrunk and
blurred, and the change from frame to frame is averaged per block of an 8 x 6 grid. Calibrated on takes the director
judged: those called not animated had a median block change under 0.5 and a quarter to all of their blocks under
0.25; the one made again to "move more" had a median of 1.8 and no quiet block. So: under 0.4 of the lit blocks moving
(change 0.5 or more) = STILL, make it again with the motion LoRA and concrete, larger actions (no "slowly",
"slightly", "shimmer"). Moving, with more than a quarter quiet = alive with quiet parts (lamps in the top corners, a
wall): fine when they sit behind the cut-out or are things that stand still. A locked-off wide of real streets has
quiet blocks (buildings do not move).

Without --take: reads every shot's clip as the edit uses it (cut/post/<ID>.mp4, else cut/shots/<ID>.mp4 from the last
edit/cut.py run), before the effects pass adds grain, and measures the change from frame to frame in an 8 x 6 grid of
blocks. A block that is lit (not black) and whose change stays under 0.06 of 255 is a still: a plate that was never
set in motion, a composite that ends on its plate, a held frame. Lists the shots where more than a tenth of the lit
picture is still for the whole clip, or more than a fifth for the last --tail frames; picked shots only with --all
(they are done).

Why: a vanish effect ended on the clean plate of the empty room, a photograph for its last 15 frames, and nobody saw
it on a contact sheet - a sheet cannot show that nothing moves. This did (tail 0.75). What it cannot tell: a fade to
black and a dark empty corridor score the same as a dead plate, so look at each shot it names.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config


def alive(path, t0=0.0, t1=None, fps=24, cover=None, grid=False):
    """(frames, lit blocks, median block change, share of lit blocks that are quiet, share that move) of a take between
    t0 and t1. `cover`: a cut-out's matte clip; blocks it hides by more than half are left out (nobody sees them)."""
    cap = cv2.VideoCapture(str(path))
    F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        F.append(cv2.GaussianBlur(g, (0, 0), 2))
    cap.release()
    F = F[int(round(t0 * fps)):(int(round(t1 * fps)) if t1 else None)]
    if len(F) < 6:
        return len(F), 0, 0.0, 1.0, 0.0
    A = np.stack(F)
    d = np.abs(np.diff(A, axis=0)).mean(0).reshape(6, 30, 8, 40).mean((1, 3))
    lit = A.mean(0).reshape(6, 30, 8, 40).mean((1, 3)) > 16
    if cover is not None:
        mc = cv2.VideoCapture(str(cover))
        ok, m = mc.read()
        mc.release()
        if ok:
            m = cv2.resize(cv2.cvtColor(m, cv2.COLOR_BGR2GRAY), (320, 180)).astype(np.float32)
            lit &= m.reshape(6, 30, 8, 40).mean((1, 3)) / 255 < 0.5
    v = d[lit]
    if grid:                    # where it moves: a wide of a hall is still above (steel) and must move below
        for y in range(6):
            print("    " + " ".join(f"{d[y, x]:5.2f}{' ' if lit[y, x] else '*'}" for x in range(8)))
    if not v.size:
        return len(F), 0, 0.0, 1.0, 0.0
    return len(F), int(v.size), float(np.median(v)), float((v < 0.25).mean()), float((v >= 0.5).mean())


def verdict(med, quiet, moving):
    """STILL when under 0.4 of what can be seen moves. Calibrated on takes the director judged: those called not
    animated had 0-0.25 of their lit blocks moving; the one accepted as moving had all of them; a dark hall with a few
    lit patches that all move passes although most of its blocks are black."""
    if moving < 0.4:
        return "STILL: make it again"
    return "alive, with quiet parts" if quiet > 0.25 else "alive"


def scan(tail, include_picked):
    """[(worst, id, status, frames, whole-clip still share, tail still share, folder)], worst first."""
    cfg = config.get()
    rows = []
    for s in boardio.shots():
        if boardio.is_picked(s) and not include_picked:
            continue
        p = cfg.post / f"{s['id']}.mp4"
        if not p.is_file():
            p = cfg.cut / "shots" / f"{s['id']}.mp4"
        if not p.is_file():
            continue
        cap = cv2.VideoCapture(str(p))
        F = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            F.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (480, 270),
                                interpolation=cv2.INTER_AREA).astype(np.float32))
        cap.release()
        n = len(F)
        if n < 6:
            continue
        G = np.stack([np.abs(F[i] - F[i - 1]) for i in range(1, n)]).reshape(n - 1, 6, 45, 8, 60).mean((2, 4))
        lit = np.stack(F).reshape(n, 6, 45, 8, 60).mean((0, 2, 4)) > 12
        whole = float(((np.median(G, 0) < 0.06) & lit).mean())
        tl = float(((np.median(G[-tail:], 0) < 0.06) & lit).mean())
        rows.append((max(whole, tl), s["id"], s.get("status", ""), n, whole, tl, p.parent.name))
    rows.sort(reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tail", type=int, default=10)
    ap.add_argument("--take", nargs="+")
    ap.add_argument("--from", dest="t0", type=float, default=0.8)
    ap.add_argument("--to", dest="t1", type=float)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--cover", help="--take: a matte clip of what will sit in front (its blocks are left out)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.take:
        for p in a.take:
            n, lit, med, quiet, moving = alive(p, a.t0, a.t1, fps=cfg.fps, cover=a.cover, grid=a.grid)
            print(f"{Path(p).name:46} {n:3} frames  median change {med:.2f}  quiet {quiet:.2f}  moving {moving:.2f}  "
                  f"{verdict(med, quiet, moving)}")
        return
    rows = scan(a.tail, a.all)
    hit = [r for r in rows if r[4] > 0.10 or r[5] > 0.20]
    print(f"{len(rows)} shots read; share of the lit picture that does not change at all:")
    for _, sid, st, n, whole, tail, src in hit:
        print(f"  {sid:7} {st:9} {n:4} frames  whole clip {whole:.2f}  last {a.tail} frames {tail:.2f}  ({src})")
    if not hit:
        print("  none")


if __name__ == "__main__":
    main()
