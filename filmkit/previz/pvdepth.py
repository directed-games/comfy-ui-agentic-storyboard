"""The control video for a blocked take: Blender's depth frames (previz/pv.py -> <out>/depth/####.png), lifted and
encoded.

  python -m filmkit.previz.pvdepth <previz out dir> <control.mp4> [--size 1024x576] [--fps 24]

The lift (v * 1.614, clipped, to the power 0.8) spreads the near figures over more of the grey range: as rendered they
sit in a dark band and the control model reads them less firmly (measured on a sprint blocking). Needs ffmpeg.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import config


def encode(depth_dir, dst, size=(1024, 576), fps=24):
    files = sorted(Path(depth_dir).glob("*.png"))
    if not files:
        sys.exit(f"no depth frames in {depth_dir}")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                          f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10",
                          "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    for f in files:
        v = cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_AREA)
        v = v.astype(np.float32) / 255.0
        p.stdin.write(np.uint8(np.clip(v * 1.614, 0, 1) ** 0.8 * 255).tobytes())
    p.stdin.close()
    p.wait()
    print(dst, len(files), "frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("previz", help="the folder previz/pv.py rendered into (it holds depth/)")
    ap.add_argument("out", help="the control video to write")
    ap.add_argument("--size", default="1024x576")
    config.add_args(ap, only={"fps"})
    a = ap.parse_args()
    cfg = config.from_args(a)
    encode(Path(a.previz) / "depth", a.out, tuple(int(v) for v in a.size.split("x")), cfg.fps)


if __name__ == "__main__":
    main()
