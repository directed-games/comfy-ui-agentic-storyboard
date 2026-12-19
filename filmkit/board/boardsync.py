"""Put the film's current version of each made shot on the board, so the board shows progress: the board is where
the director follows the film and approves it, so a shot rebuilt in the edit has to reach it.

  python -m filmkit.board.boardsync [IDs ...] [--drop ID:part-of-a-take-path ...]
  python -m filmkit.board.boardsync --timing ID [ID ...]

A shot the edit builds itself (cut/post/<ID>.mp4: titles, layered composites, effects shots) is copied to
takes/edit/<ID>_edit_<time>.mp4 with the song under it, listed on the board as an 'edit' take and set as what the
board shows (the shot's pick; its status is left alone unless it had no take at all - 'picked' stays the director's
mark). The take it was built from stays in `source_take` (filmkit.boardio.source_take). An older edit take of the shot
is removed. Shots marked picked are not touched. --drop takes a rejected take off the board (the file stays).

--timing: for APPROVED shots whose made clip was only moved in time (measure/lipshift.py: the same frames a few
frames later, a film-wide lipsync correction). The board then shows the shot as the film now plays it; the shot stays
picked, and the version that was approved is kept in <work>/_keep/<ID>/. Only for a picked shot whose pick is already
an edit take. Never use it to show a re-render: that is a comparison (edit/sidebyside.py).

A shot the edit only CUTS from a take (a movement take: cut/shots/<ID>.mp4, written by the last edit/cut.py run) is
synced the same way when its ID is given by name: the board then shows the part of the take that is in the film, at
the film's speed, with the song, instead of the whole take. Run the cut over that stretch first.

Needs ffmpeg. Shots need `song_in` / `song_out`.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from filmkit import boardio, config

LABEL = "in the film now (with the song)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--drop", nargs="+", default=[], metavar="ID:PART", help="take a rejected take off the board")
    ap.add_argument("--timing", action="store_true", help="approved made shots that were only moved in time")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.timing and (not a.ids or a.drop):
        sys.exit("--timing needs the shot IDs, and nothing else")
    drops = [d.split(":", 1) for d in a.drop]
    ids = a.ids
    edit_dir = cfg.takes / "edit"
    edit_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    made = {}
    for s in boardio.shots():                                            # the copies first (slow) ...
        post = cfg.post / f"{s['id']}.mp4"
        if not post.is_file() and s["id"] in ids:                        # named, and the edit cuts it from a take
            post = cfg.cut / "shots" / f"{s['id']}.mp4"
        if (ids and s["id"] not in ids) or not post.is_file() or (boardio.is_picked(s) and not a.timing):
            continue
        old = [t for t in s.get("takes") or [] if boardio.is_edit(t)]
        if a.timing and not (boardio.is_picked(s) and old and s.get("pick") == old[-1]["path"]):
            continue                                                     # --timing is only for an approved made shot
        if old and abs(old[-1].get("of", 0) - post.stat().st_mtime) < 1 and s.get("pick") == old[-1]["path"]:
            continue                                                     # the board already shows this version
        dst = edit_dir / f"{s['id']}_edit_{stamp}.mp4"
        t0, t1 = boardio.span(s)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(post), "-ss", f"{t0:.4f}", "-t", f"{t1 - t0:.4f}",
                        "-i", str(cfg.song), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "apad", "-c:a", "aac",
                        "-b:a", "192k", "-shortest", str(dst)], check=True)
        made[s["id"]] = (cfg.rel(dst), post.stat().st_mtime)
    gone = []

    def apply(b):                                                        # ... then the board, read fresh, in one step:
        for s in b["shots"]:                                             # the director may be clicking on it meanwhile
            for sid, part in drops:
                if s["id"] == sid and not boardio.is_picked(s):
                    out = [t for t in s.get("takes") or [] if part in t["path"]]
                    s["takes"] = [t for t in s.get("takes") or [] if part not in t["path"]]
                    if s.get("pick") and part in s["pick"]:
                        del s["pick"]
                    print(sid, "dropped from the board:", [Path(t["path"]).name for t in out])
            if s["id"] not in made:
                continue
            if boardio.is_picked(s) and not a.timing:                    # picked while the copy was being made
                print(s["id"], "is picked: left alone")
                gone.append(made[s["id"]][0])
                continue
            rel, of = made[s["id"]]
            takes = s.setdefault("takes", [])
            old = [t for t in takes if boardio.is_edit(t)]
            if not s.get("source_take") and s.get("pick") and not any(t["path"] == s["pick"] for t in old):
                s["source_take"] = s["pick"]                             # what it is built from stays on record
            for t in old:
                takes.remove(t)
                if a.timing:                                             # what the director approved is kept
                    keep = cfg.keep / s["id"]
                    keep.mkdir(parents=True, exist_ok=True)
                    if (cfg.root / t["path"]).is_file():
                        (cfg.root / t["path"]).replace(keep / Path(t["path"]).name)
                else:
                    gone.append(t["path"])
            takes.append({"path": rel, "label": LABEL + (" - mouth timing corrected" if a.timing else ""),
                          "kind": "edit", "created": time.strftime("%Y-%m-%d %H:%M"), "of": of})
            s["pick"] = rel
            if s.get("status") in ("draft", "frames", "approved"):
                s["status"] = "rendered"
            print(s["id"], "->", Path(rel).name)

    boardio.edit(apply)
    for g in gone:
        (cfg.root / g).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
