"""A sung shot's mouth against its voice as two rows of digits, one digit per film frame - sync read as text, with no
picture to look at (pictures cost the most to review: use this first, and pictures only when it is not enough).

  python -m filmkit.measure.mouthrow <ID> <clip>[@frames] [<clip>[@frames] ...]     (COMFY_PYTHON: insightface, CPU)

The clip is read as the shot: its frame 0 is the shot's first frame; `@N` reads it from frame N (a raw take with a
lead-in of 0.6 s is `@14`). Row "voice": the isolated voice at the shot's place in the song, 0 = silence, 9 = loudest
in the shot. Row "mouth": how far the mouth is open, 0 = closed (the least in the clip), 9 = widest. A mouth that
opens before the voice starts is early. The last column gives the lag at which the two rows agree best (positive: the
mouth is late) and how well they agree there (r); under r 0.35 the mouth is not following the loudness at all.
Loudness is not the words: an s or an m is quiet with the mouth nearly shut, so use this for onsets and silences, and
SyncNet (syncnet.py, syncfilm_sn.py) for the rest. When the two disagree, neither is proof: look (mouthspec.py).
"""
import argparse
import subprocess

import numpy as np

from filmkit import boardio, config
from filmkit.measure import syncheck as sc


def voice(t0, n, fps=sc.FPS):
    """RMS of the isolated voice per film frame, for n frames from song time t0."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.4f}", "-t", f"{n / fps + 0.05:.4f}", "-i",
                          str(config.get().vocals), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    hop = 16000 / fps
    return np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < len(x) else 0.0
                     for i in range(n)])


def digits(v, lo, hi):
    return "".join(str(int(np.clip((x - lo) / max(hi - lo, 1e-6) * 9.999, 0, 9))) for x in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("clips", nargs="+", metavar="clip[@frames]")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    s = boardio.shot(a.id)
    f0, f1 = round(s["song_in"] * fps), round(s["song_out"] * fps)
    n = f1 - f0
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106"])
    e = voice(f0 / fps, n, fps)
    db = 20 * np.log10(e + 1e-4)
    print(f"{a.id}  {s['song_in']}-{s['song_out']}  {n} frames; a tick every {fps // 2} frames (0.5 s)")
    print("       " + "".join("|" if i % (fps // 2) == 0 else " " for i in range(n)))
    print("voice  " + digits(db, db.max() - 36, db.max()))
    for c in a.clips:
        path, _, sh = c.partition("@")
        sh = int(sh or 0)
        m = sc.mouth(app, path)[sh:sh + n]
        if len(m) < n:
            m = np.concatenate([m, np.full(n - len(m), np.nan)])
        if np.isnan(m).all():
            print("mouth  (no face found)  " + path[-46:])
            continue
        mm = np.nan_to_num(m, nan=np.nanmin(m))
        best = max((float(np.corrcoef(db[max(0, -lag):n - max(0, lag)], mm[max(0, lag):n - max(0, -lag)])[0, 1]), lag)
                   for lag in range(-12, 13))
        print("mouth  " + digits(mm, np.nanpercentile(m, 3), np.nanpercentile(m, 99))
              + f"   lag {best[1]:+d} fr  r {best[0]:.2f}   {path[-44:]}{'@' + str(sh) if sh else ''}")


if __name__ == "__main__":
    main()
