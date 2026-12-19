"""One part of a take put into a finished shot from a given frame on, under the people who stand in front of it.

For when one figure in a finished stack should do something the stack's own take never did (an officer in the back
breaks apart like the one beside him did by himself), while the people in front stay exactly as approved. Render a
take from frame F of the finished shot with the front people painted out (so the take's picture behind them is the
place, not a second copy of them moving differently); then, from frame F on, the columns x0..x1 (frame fractions,
feathered) come from the take, and the people in --keep (a grey matte clip, white = keep the shot's own picture) stay
on top.

  python -m filmkit.layers.regionswap <base.mp4> <take.mp4> --from F --region x0,x1 (--shot <ID> | --out <file>)
                                      [--keep matte.mp4] [--feather 0.04] [--speed 1.0] [--blend 4] [--check sheet.jpg]

- The take's light is matched to the shot once, on frame F, over the swapped part outside --keep (a gain per
  channel): a take re-exposes its first frame a little, and a seam column shows it.
- --blend crossfades the first frames, so the take's slightly different first picture does not pop.
- --speed reads the take faster (2 = every second frame): the event in the take lands where the music wants it.
- The keep matte has to hold every person in front, hands included, for the whole shot. A matte built by subtracting
  an old cut-out loses whatever the old cut-out covered (a second person's hands at her waist disappeared): track each
  front person again by name (layers/samtrack.py) and take the maximum of their mattes.
- Check the result where the front people's edges cross the swapped part (hands, hair) on a sheet before it goes on
  the board.
"""
import argparse

import numpy as np

from filmkit import config
from filmkit.layers import cvio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the finished shot")
    ap.add_argument("take", help="the take rendered from frame F of the shot (front people painted out)")
    ap.add_argument("--from", dest="start", type=int, required=True, help="the shot's frame the take starts on")
    ap.add_argument("--region", required=True, help="x0,x1: the columns taken from the take, as frame fractions")
    ap.add_argument("--feather", type=float, default=0.04, help="softness of the region's sides, a fraction of width")
    ap.add_argument("--keep", help="grey matte clip: white = the shot's own picture stays (the people in front)")
    ap.add_argument("--speed", type=float, default=1.0, help="take frames per shot frame")
    ap.add_argument("--blend", type=int, default=4, help="frames crossfaded at the start of the swap")
    ap.add_argument("--check", help="a sheet of eight frames from just before F to the end")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    dst, _, _ = cvio.target(a, need_frames=False)

    base = cvio.read(a.base)
    H, W = base[0].shape[:2]
    n = len(base)
    if not 0 <= a.start < n:
        raise SystemExit(f"--from {a.start} is outside the shot's {n} frames")
    take = cvio.read(a.take, size=(W, H))
    keep = ([m.astype(np.float32) / 255 for m in cvio.read(a.keep, size=(W, H), grey=True, count=n, hold=True)]
            if a.keep else [np.zeros((H, W), np.float32)] * n)

    x0, x1 = (float(v) for v in a.region.split(","))
    col = np.zeros(W, np.float32)
    col[int(x0 * W):int(x1 * W)] = 1
    f = max(1, int(a.feather * W))
    col = np.convolve(col, np.ones(2 * f + 1) / (2 * f + 1), mode="same").astype(np.float32)
    reg = np.repeat(col[None, :], H, axis=0)

    m0 = (reg > 0.9) & (keep[a.start] < 0.1)
    if not m0.any():
        raise SystemExit("the region is all covered by --keep on frame F: nothing to match the light on")
    b0, t0 = base[a.start].astype(np.float32), take[0].astype(np.float32)
    gain = np.array([(b0[..., c][m0].mean() + 1) / (t0[..., c][m0].mean() + 1) for c in range(3)], np.float32)
    print("take light x", np.round(gain, 3))

    out = []
    for k in range(n):
        if k < a.start:
            out.append(base[k])
            continue
        j = min(len(take) - 1, int(round((k - a.start) * a.speed)))
        t = np.clip(take[j].astype(np.float32) * gain, 0, 255)
        w = reg * (1 - keep[k])
        if a.blend and k - a.start < a.blend:
            w = w * (k - a.start + 1) / (a.blend + 1)
        out.append((t * w[..., None] + base[k].astype(np.float32) * (1 - w[..., None])).astype(np.uint8))
    cvio.write(dst, out, crf=14)
    if a.shot and not a.out:
        cvio.mark(dst, "regionswap")
    print(f"{dst}: {n} frames; from {a.start} the columns {a.region} come from the take")
    if a.check:
        cvio.sheet(a.check, out, np.linspace(max(0, a.start - 2), n - 1, 8).astype(int), tile=(480, 270))


if __name__ == "__main__":
    main()
