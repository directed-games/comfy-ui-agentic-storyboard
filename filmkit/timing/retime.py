"""Real-speed timing for an action take.

What is wrong with a diffusion take of fast action is its TIMING, not its pictures: it waits before it starts, it moves
at half speed, and it stops and holds between one pose and the next. A person does none of that (a person who should
react at once reacts late: the "delayed reaction" typical of video diffusion). This re-times a take the way an editor
re-times slow-motion footage, but frame by frame from the take's own movement:

  1. measure how much the picture moves between each pair of frames (optical flow);
  2. play the take faster where little moves (the wait, the holds) and near real speed where a lot moves, so the action
     runs through without stopping, and the whole thing fits the shot's length;
  3. make each new frame from the frames it skips (flow-interpolated, averaged over a 180 degree shutter), so a fast
     move has the motion blur a camera would give it instead of strobing.

  python -m filmkit.timing.retime <take.mp4> <out.mp4> --frames N [--start S] [--end S] [--gamma 0.7] [--smin 1.0]
                                  [--smax 4.0] [--shutter 0.5] [--even]
    --frames   length of the result in frames (the shot's length at the film's frame rate)
    --start/--end  the part of the take to use, in seconds (default: all of it)
    --gamma    0 = one even speed; 1 = every frame of the result moves the same amount. 0.6-0.8 keeps accents.
    --smin/--smax  slowest and fastest playback allowed (1 = the take's own speed)
    --even     shorthand for --gamma 0 (a plain speed-up with shutter blur)
Prints the speed it used through the take. Video only (the cut lays the song under it). CPU, plain Python.

A take with in-between frames (timing/inbetween.py: 96 frames a second) is read as what it is: --start/--end stay in
seconds, and the shutter is counted from the blur its frames already carry, so a part at the take's own speed gets no
extra blur and a part at 2.6x gets thirteen positions averaged instead of four sharp copies.

timing/actioncut.py calls this once per part of a shot.
"""
import argparse
import subprocess

import cv2
import numpy as np

from filmkit import config


def read(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    cap.release()
    return F, fps


def motion(F):
    g = [cv2.cvtColor(cv2.resize(f, (416, round(416 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY) for f in F]
    m = []
    for a, b in zip(g, g[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        m.append(float(np.percentile(np.hypot(fl[..., 0], fl[..., 1]), 90)))
    m = np.array(m, np.float32)
    k = np.array([1, 2, 3, 2, 1], np.float32)
    k /= k.sum()
    return np.convolve(np.pad(m, 2, mode="edge"), k, mode="valid")


def time_map(m, a, b, n_out, gamma, smin, smax):
    """Source position (in frames) of each output frame. m[i] = movement between source frames i and i+1."""
    seg = m[a:b]
    ref = float(np.percentile(seg, 80)) + 1e-6
    raw = (ref / (seg + 0.15 * ref)) ** gamma

    def length(k):
        return float(np.sum(1.0 / np.clip(k * raw, smin, smax)))
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if length(mid) > n_out - 1:
            lo = mid
        else:
            hi = mid
    s = np.clip(hi * raw, smin, smax)
    T = np.concatenate([[0.0], np.cumsum(1.0 / s)])                 # output time at each source frame a..b
    T *= (n_out - 1) / T[-1]
    pos = np.interp(np.arange(n_out), T, np.arange(a, b + 1, dtype=np.float32))
    return pos, s


class Mid:
    """Frames between two source frames, by optical flow both ways."""

    def __init__(self, F):
        self.F, self.flows = F, {}
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        h, w = F[0].shape[:2]
        self.grid = np.dstack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))

    def flow(self, i):
        if i not in self.flows:
            a = cv2.cvtColor(self.F[i], cv2.COLOR_BGR2GRAY)
            b = cv2.cvtColor(self.F[i + 1], cv2.COLOR_BGR2GRAY)
            self.flows[i] = (self.dis.calc(a, b, None), self.dis.calc(b, a, None))
            for k in [k for k in self.flows if k < i - 6]:
                del self.flows[k]
        return self.flows[i]

    def at(self, p):
        i = int(np.floor(p))
        f = float(p - i)
        if i >= len(self.F) - 1:
            return self.F[-1].astype(np.float32)
        if f < 0.02:
            return self.F[i].astype(np.float32)
        fw, bw = self.flow(i)
        m0 = self.grid - f * fw
        m1 = self.grid - (1 - f) * bw
        a = cv2.remap(self.F[i], m0[..., 0], m0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(self.F[i + 1], m1[..., 0], m1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return a.astype(np.float32) * (1 - f) + b.astype(np.float32) * f


def retime(take, out, frames, start=0.0, end=0.0, gamma=0.7, smin=1.0, smax=4.0, shutter=0.5, even=False, fps_out=None):
    """Write `frames` frames of `take` (from start to end seconds) to `out`, re-timed; returns a one-line summary."""
    fps_out = fps_out or config.get().fps
    F, fps = read(take)
    m = motion(F)
    i0 = int(round(start * fps))
    i1 = min(len(F) - 1, int(round(end * fps)) if end else len(F) - 1)
    pos, s = time_map(m, i0, i1, frames, 0.0 if even else gamma, smin, smax)
    h, w = F[0].shape[:2]
    mid = Mid(F)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                            "-r", str(fps_out), "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "slow",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    step = np.gradient(pos)
    fine = max(1, int(round(fps / float(fps_out))))      # in-between frames per film frame (1 = an ordinary take)
    for j, p in enumerate(pos):
        d = float(step[j]) * shutter                             # how much take the shutter is open across
        if fine > 1:                                             # its frames already carry one film frame's shutter
            d = max(0.0, float(step[j]) - fine) * shutter
        k = max(1, int(np.ceil(d / 0.4))) if d > 0.6 else 1      # the take's own frames already carry ~half a frame
        if k == 1:
            img = mid.at(p)
        else:
            acc = 0
            for q in np.linspace(p - d / 2, p + d / 2, k):
                acc = acc + (np.clip(mid.at(float(np.clip(q, i0, i1))), 0, 255) / 255.0) ** 2.2
            img = (acc / k) ** (1 / 2.2) * 255.0
        enc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    sp = step / fine
    return (f"{out}: {frames} frames from {i0}-{i1} of {len(F)} (average x{(i1 - i0) / fine / (frames - 1):.2f}); "
            f"speed through the result, every 6th frame: " + " ".join(f"{x:.1f}" for x in sp[::6]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--smin", type=float, default=1.0)
    ap.add_argument("--smax", type=float, default=4.0)
    ap.add_argument("--shutter", type=float, default=0.5)
    ap.add_argument("--even", action="store_true")
    config.add_args(ap, only={"fps"})
    a = ap.parse_args()
    config.from_args(a)
    print(retime(a.take, a.out, a.frames, a.start, a.end, a.gamma, a.smin, a.smax, a.shutter, a.even))


if __name__ == "__main__":
    main()
