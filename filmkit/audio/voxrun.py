"""A sung shot's voice file that RUNS ON past the cut, so the mouth is still singing when the picture leaves the singer.

  python -m filmkit.audio.voxrun <ID>[,<ID>...] [--run 0.7]   audio/vocal/<ID>_vocal.wav = the stem from song_in to
                                                               song_out + run
  python -m filmkit.audio.voxrun --state                       which shots have a running-on voice file, and how long

Why: each shot's voice file was cut exactly at the shot's end, and the lipsync workflow adds silence after it. The line
does not end there - the note is held into the next shot - but the model hears it stop, and it draws the mouth a
little ahead of the sound, so the mouth shuts 0.1-0.5 s BEFORE the cut while the voice is still ringing; the last word
of a held line then reads as out of sync. measure/lipends.py found it on 9 of 26 sung shots. A take is longer than its
shot at both ends for exactly this reason (trim room); the voice must be too. A line longer than 4.4 s runs on at most
0.5 s, so the take still fits the card.

The old file is kept once in audio/vocal/_cut_at_shot/. The board is not touched: the `audio` path stays the same, the
take just comes out `run` seconds longer and the edit still reads it from its lead-in. Then: takes/lip.py <ID> for a
new take (takes/liptry.py sets the workflow's silent tail to 0 for such a voice).
"""
import argparse
import shutil
import subprocess
import sys

from filmkit import boardio, config


def dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="")
    ap.add_argument("--run", type=float, default=0.7, help="seconds the voice runs on past the cut")
    ap.add_argument("--state", action="store_true")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    shots = boardio.by_id()
    vox = cfg.vocal_dir
    keep = vox / "_cut_at_shot"
    if a.state:
        for sid, s in shots.items():
            f = vox / f"{sid}_vocal.wav"
            if boardio.is_sung(s) and f.is_file():
                t0, t1 = boardio.span(s)
                over = dur(f) - (t1 - t0)
                print(f"{sid:6} {s.get('status', ''):8} voice file runs {over:+.2f} s past the cut"
                      f"{'' if over > 0.05 else '   <- stops at the cut'}")
        return
    keep.mkdir(parents=True, exist_ok=True)
    for sid in boardio.ids(a.ids):
        s = shots[sid]
        if not boardio.is_sung(s):
            print(sid, "is not a sung shot: skipped")
            continue
        f = vox / f"{sid}_vocal.wav"
        if f.is_file() and not (keep / f.name).exists():
            shutil.copyfile(f, keep / f.name)
        t0, t1 = boardio.span(s)
        run = a.run if (t1 - t0) <= 4.4 else min(a.run, 0.5)          # a long line: keep the take inside the card
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.4f}", "-t", f"{t1 - t0 + run:.4f}", "-i",
                            str(cfg.vocals), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(f)],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{sid}: {r.stderr[-300:]}")
        print(f"{sid}: voice {t0:.2f}-{t1 + run:.2f} ({dur(f):.2f} s, the shot is {t1 - t0:.2f} s): runs on "
              f"{run:.2f} s past the cut")


if __name__ == "__main__":
    main()
