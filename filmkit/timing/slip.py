"""Delay a finished clip's picture by a few frames without changing its length: the first frame is held k frames and
the last k frames are dropped. For a sung shot whose mouth runs AHEAD of the voice (measure/syncfilm_sn.py): the same
frames, k frames later. At a cut a hold of up to 4 frames is not seen; more than that needs the take read from earlier
instead.

  python -m filmkit.timing.slip <in.mp4> <out.mp4> <k frames>

measure/lipshift.py applies a whole film's lipsync correction through this. CPU, plain Python.
"""
import argparse
import subprocess
import sys

import cv2

MAXSLIP = 4


def slip(src, dst, k):
    """Write src to dst with the picture k frames later (0..MAXSLIP); returns the number of frames written."""
    cap = cv2.VideoCapture(str(src))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.release()
    if not 0 <= k <= MAXSLIP or k >= len(fr):
        sys.exit(f"slip of {k} frames refused (0-{MAXSLIP})")
    out = ([fr[0]] * k + fr)[:len(fr)]
    h, w = fr[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                          str(dst)], stdin=subprocess.PIPE)
    for f in out:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    return len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("k", type=int, help=f"frames to delay the picture by (0-{MAXSLIP})")
    a = ap.parse_args()
    n = slip(a.src, a.dst, a.k)
    print(f"{a.dst}: {n} frames, picture {a.k} frame(s) later")


if __name__ == "__main__":
    main()
