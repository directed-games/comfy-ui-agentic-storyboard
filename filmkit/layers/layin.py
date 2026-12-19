"""One part of the frame laid in from its own take, at its own speed, joined to the main take across a soft seam.

  python -m filmkit.layers.layin <main take> <part take> <out.mp4> --frames N [--seam 0.655,0.700] [--side after]
        [--axis x] [--speed 1.5] [--main-start 0] [--part-start 0] [--size 1280x720]

When a shot holds two actions that a video model will not do together at their real pace - two people walking through a
doorway at walking speed and, beside them, a heavy cabinet falling - each gets its own take from the same start frame
(or the same blocking), and the frame is split between them where nothing crosses: a dark wall, a door frame, a pillar.
The main take plays at real speed from --main-start (a blocked walk is real time). The part plays at --speed: a video
model lets a heavy thing hang, then fall in a second, where a 1.35 m steel cabinet goes down in about 0.7 s, so output
frame k shows the part's frame speed x k.

--seam a,b: the join, as fractions of the width (--axis x) or the height (--axis y): the main take before a, the part
after b (--side after; --side before swaps them), a smoothstep between. The part's light is matched to the main take's,
per colour, in the band round the seam on the first frame (two takes of one frame drift a little apart in light).
"""
import argparse

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main")
    ap.add_argument("part")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--seam", default="0.655,0.700")
    ap.add_argument("--side", choices=["after", "before"], default="after",
                    help="the part is after the seam (right, or below with --axis y) or before it")
    ap.add_argument("--axis", choices=["x", "y"], default="x")
    ap.add_argument("--speed", type=float, default=1.5, help="the part's playback speed")
    ap.add_argument("--main-start", type=float, default=0.0, help="seconds into the main take")
    ap.add_argument("--part-start", type=float, default=0.0, help="seconds into the part's take")
    ap.add_argument("--size", default="1280x720")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    W, H = cvio.size_arg(a.size)
    main_t = cvio.read(a.main, (W, H), start_sec=a.main_start, interp=cv2.INTER_LANCZOS4)
    part_t = cvio.read(a.part, (W, H), start_sec=a.part_start, interp=cv2.INTER_LANCZOS4)
    s0, s1 = (float(v) for v in a.seam.split(","))
    length = W if a.axis == "x" else H
    pos = np.arange(length) / length
    m = np.clip((pos - s0) / (s1 - s0), 0, 1)
    m = m * m * (3 - 2 * m)                                            # 0 = the main take, 1 = the part
    if a.side == "before":
        m = 1 - m
    m = (m[None, :, None] if a.axis == "x" else m[:, None, None]).astype(np.float32)
    # match the part's light to the main take's, measured in the band where they meet (first frame)
    band = (pos > s0 - 0.03) & (pos < s1 + 0.03)
    if a.axis == "x":
        mb, pb = main_t[0][:, band], part_t[0][:, band]
    else:
        mb, pb = main_t[0][band], part_t[0][band]
    g = (mb.reshape(-1, 3).astype(np.float32).mean(0) + 1) / (pb.reshape(-1, 3).astype(np.float32).mean(0) + 1)
    print("part layer gain (B, G, R):", np.round(g, 3))
    out = []
    for k in range(a.frames):
        w = main_t[min(k, len(main_t) - 1)].astype(np.float32)
        c = np.clip(part_t[min(round(k * a.speed), len(part_t) - 1)].astype(np.float32) * g, 0, 255)
        out.append((w * (1 - m) + c * m + 0.5).astype(np.uint8))
    cvio.write(a.out, out, fps=cfg.fps, crf=14, preset="slow")
    print(a.out, a.frames, "frames")


if __name__ == "__main__":
    main()
