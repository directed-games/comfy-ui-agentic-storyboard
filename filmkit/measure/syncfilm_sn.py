"""The singer's mouth against the voice AS THE FILM PLAYS IT, measured with SyncNet. Run it as a full pass over every
sung shot whenever the lipsync is reported off: in the film this was written for, most shots turned out to be early.

  python -m filmkit.measure.syncfilm_sn [IDs] [--film <cut.mp4>] [--json <out>/cut/syncfilm_sn.json]
                                        [--clip <file> --shift <frames>]
  (ComfyUI's Python: COMFY_PYTHON - torch, scipy, insightface. CPU.)

For every sung shot: the frames the film shows in that shot's place, with the isolated voice (the stems' vocals.wav)
from the same place in the song laid under them, measured the way syncnet.py measures a take. syncnet.py scores a take
against the take's own sound; this scores what is on screen, so it also catches a clip built from the wrong second of
its take.
  offset  frames at 25 fps the MOUTH RUNS BEHIND the voice (negative: ahead). Good: -2..+1 (SyncNet reads real
          footage as -1).
  conf    how clearly the mouth follows the voice there. Sung lines score lower than speech: 4+ is good, 3-4 fair,
          under 3 the mouth is not following the words.
A shot under 1.5 s is too short to measure. --clip <file> measures one clip in a shot's place instead of the film
(--shift <frames>: the clip read that many frames later).

The --json it writes (by default <out>/cut/syncfilm_sn.json) is what measure/lipshift.py plans the film's
correction from.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from filmkit import boardio, config
from filmkit.measure import syncnet as sn
from filmkit.measure.syncheck import film_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--film", help="the assembled cut (default <out>/cut/<board>_cut.mp4)")
    ap.add_argument("--json", help="write the rows here (default <out>/cut/syncfilm_sn.json when no ids are given)")
    ap.add_argument("--clip")
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--model", help="the SyncNet weights (default <models>/lipsync_eval/syncnet_v2.model)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    ids = set(boardio.ids(a.ids))
    film = a.film or str(film_path())
    out_json = a.json or (None if ids or a.clip else str(cfg.cut / "syncfilm_sn.json"))
    net = sn.load_net(a.model)
    from filmkit import faces
    app = faces.load(["detection"])
    rows = []
    for s in boardio.shots():
        if not boardio.is_sung(s) or (ids and s["id"] not in ids):
            continue
        f0, f1 = round(s["song_in"] * fps), round(s["song_out"] * fps)
        n = f1 - f0
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "shot.mkv"
            if a.clip:
                src = ["-ss", f"{a.shift / fps:.4f}", "-i", a.clip]
            else:
                src = ["-ss", f"{f0 / fps:.4f}", "-i", film]
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-ss", f"{f0 / fps:.4f}", "-i", str(cfg.vocals),
                                "-map", "0:v:0", "-map", "1:a:0", "-frames:v", str(n), "-t", f"{n / fps:.4f}",
                                "-c:v", "libx264", "-crf", "12", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1",
                                str(clip)], capture_output=True, text=True)
            if r.returncode:
                print(s["id"], "FAILED", r.stderr[-300:])
                continue
            crops, audio = sn.faces_25(app, clip, tmp)
            if crops is None:
                print(f"{s['id']:7} {n / fps:4.1f}s  no face")
                continue
            r = sn.evaluate(net, crops, audio)
        if r is None:
            print(f"{s['id']:7} {n / fps:4.1f}s  too short to measure")
            continue
        off, conf, dmin, fconf = r
        word = "good" if conf >= 4 else ("fair" if conf >= 3 else "NOT FOLLOWING")
        if conf >= 3 and not -2 <= off <= 1:
            word += f", OFF {off / 25:+.2f}s"
        status = s.get("status", "")
        print(f"{s['id']:7} {n / fps:4.1f}s  {status:8} offset {off:+3d} ({off / 25:+.2f}s)  conf {conf:5.2f}  {word}")
        sys.stdout.flush()
        rows.append({"id": s["id"], "status": status, "secs": round(n / fps, 2), "offset": off,
                     "conf": round(conf, 2)})
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print("->", out_json)


if __name__ == "__main__":
    main()
