"""Tell the board which clip the film plays for each shot, so the board's playback shows what the film shows, in step
with the song.

  python -m filmkit.edit.filmclips            after a FULL edit/cut.py run (a --draft or --from/--to run rewrites
                                              cut/edit.json with part of the film)

Why: notes that "the lipsync is off" turned out to be the board page playing clips out of step with the song (a raw
lipsync take played from its silent lead-in, a clip started whenever it loaded). The film file is the truth; the board
should play the same frames at the same song time.

Writes the board's film_clips.json: for each shot in the edit, the exact clip the film plays (cut/shots/<ID>.mp4 or
cut/post/<ID>.mp4: the shot's own frames, its first to its last) and the board's pick at that moment. The board page
plays that clip from the shot's first frame, held at the song's time, while the shot's pick is still the same; a shot
re-picked since falls back to its pick, read from its lead-in.

Shots whose look is drawn onto the finished film by edit/fx.py (a super, an outside camera's boxes) do not have it in
their cut/ clips. For those the board plays the shot's edit card (takes/edit/<ID>_edit_*.mp4, cut from the finished
film by board/boardsync.py) when it is the pick and is not older than the newest finished film
(cut/<board>_film_*.mp4 or cut/<board>_fx.mp4). The list is film.json "filmclips": {"from_film": [IDs]}, by default
every shot fx.py draws on.
"""
import argparse
import json
import sys
import time

import cv2

from filmkit import boardio, config
from filmkit.edit import fx


def rel(cfg, p):
    try:
        return cfg.rel(p)
    except ValueError:
        return p.resolve().as_posix()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    edit = json.loads((cfg.cut / "edit.json").read_text(encoding="utf-8"))
    board = boardio.read()
    by_id = boardio.by_id(board)
    from_film = set(config.film("filmclips").get("from_film") or fx.drawn_shots())
    films = sorted(list(cfg.cut.glob(f"{cfg.board}_film_*.mp4")) + list(cfg.cut.glob(f"{cfg.board}_fx.mp4")),
                   key=lambda q: q.stat().st_mtime)
    shots, odd = {}, []
    for e in edit["shots"]:
        if not e.get("clip"):
            continue
        clip = cfg.cut / e["clip"]
        sid = clip.stem
        s = by_id.get(sid)
        if not s or not clip.is_file():
            odd.append(f"{sid}: {'not on the board' if not s else 'no clip ' + e['clip']}")
            continue
        want = round(s["song_out"] * cfg.fps) - round(s["song_in"] * cfg.fps)
        c = cv2.VideoCapture(str(clip))
        have = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        c.release()
        if abs(have - want) > 1:
            odd.append(f"{sid}: clip has {have} frames, the shot {want}")
        path = rel(cfg, clip)
        pk = s.get("pick") or ""
        if sid in from_film and "/takes/edit/" in pk and cfg.at_root(pk).is_file():
            if films and cfg.at_root(pk).stat().st_mtime >= films[-1].stat().st_mtime:
                path = pk                                 # cut from the newest finished film: it has the drawn-on look
            else:
                odd.append(f"{sid}: its look is drawn on the finished film; its card is older than the newest film")
        shots[sid] = {"clip": path, "pick": pk, "from": 0}
    missing = [s["id"] for s in board["shots"] if s["id"] not in shots]
    if len(shots) < 0.9 * len(board["shots"]):
        sys.exit(f"filmclips: the edit lists {len(shots)} of {len(board['shots'])} shots: a draft cut? "
                 "run a full edit/cut.py first")
    out = cfg.film_clips
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "edit": rel(cfg, cfg.cut / "edit.json"),
                               "shots": shots}, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    print(f"filmclips: {len(shots)} shots -> {out}")
    for o in odd:
        print("  check:", o)
    if missing:
        print("  not in the edit:", ", ".join(missing))


if __name__ == "__main__":
    main()
