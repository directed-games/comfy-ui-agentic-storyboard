"""Small edits to the storyboard file, so a board change is one command and not a fresh script.

  python -m filmkit.board.boardedit show ID [ID ...] [--fields a,b,c]
                                    print a shot's fields (takes and versions as counts)
  python -m filmkit.board.boardedit set ID field=value [field=value ...]
                                    set fields; "field=" deletes the key; values are read as JSON when they parse
                                    (numbers, lists, objects)
  python -m filmkit.board.boardedit retime ID=end [ID=end ...]
                                    new end times (song seconds) for a run of shots that follow each other; each shot
                                    starts where the one before it ends
  python -m filmkit.board.boardedit take ID <take file> [--pick] [--label "..."] [--seed 7] [--workflow NAME]
                                    add a take; --pick makes it the shot's pick
  python -m filmkit.board.boardedit insert AFTER_ID shot.json
                                    put a new shot (a JSON object, every field) after AFTER_ID
  python -m filmkit.board.boardedit stale
                                    shots whose board clip is OLDER than the clip the film plays (cut/post/<ID>.mp4),
                                    and made shots the board shows as a take

Run `stale` after every rebuild and before telling anyone "the board is updated": the board is where the director
follows the film, and a rebuilt clip that never reached it means notes are written against an old version (it
happened once with a dozen shots for four hours).

A shot marked `picked` is done: set, retime and take refuse it unless --reopened is given, which is only for a shot a
note of the director's has reopened. `motion` is a category, not wording (dialogue, ambient, action, music): the
wording goes in motion_prompt. Shots carry `song_in` / `song_out` (song seconds); every write checks that they still
follow each other without a gap, and goes through filmkit.boardio (the app's check, a history copy, an atomic write).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from filmkit import boardio, config

MOTION = ("dialogue", "ambient", "action", "music")


def shot(b, sid):
    for s in b["shots"]:
        if s["id"] == sid:
            return s
    sys.exit(f"no shot {sid} on the board")


def guard(s, reopened):
    if s.get("status") == "picked" and not reopened:
        sys.exit(f"{s['id']} is picked on the board: it is done. "
                 "--reopened only if a note of the director's reopened it.")


def brief(v):
    if isinstance(v, list) and v and isinstance(v[0], dict):
        return f"{len(v)} entries; last: {str(v[-1].get('path', v[-1]))[-70:]}"
    t = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return t if len(t) < 600 else t[:600] + " ..."


def stale(b, cfg):
    n = 0
    for s in b["shots"]:
        clip = cfg.post / f"{s['id']}.mp4"
        pick = s.get("pick") or ""
        if not clip.is_file():
            continue
        cmp_ = [t["path"].rsplit("/", 1)[-1] for t in s.get("takes", []) if t.get("kind") == "compare"]
        note = f"  (a before/after is on the board: {cmp_[-1]})" if cmp_ else ""
        shown = cfg.root / pick
        if "/takes/edit/" not in pick:
            print(f"{s['id']:5} {s.get('status', ''):8} the film plays a made clip, the board shows a take{note}")
            n += 1
        elif shown.is_file() and clip.stat().st_mtime - shown.stat().st_mtime > 90:
            print(f"{s['id']:5} {s.get('status', ''):8} board clip "
                  f"{time.strftime('%H:%M', time.localtime(shown.stat().st_mtime))}, film clip "
                  f"{time.strftime('%d %H:%M', time.localtime(clip.stat().st_mtime))}{note}")
            n += 1
    print(f"{n} shot(s) behind the film" if n else "the board shows what the film plays")


def frames_of(t0, t1, fps):
    return round(t1 * fps) - round(t0 * fps)


def change(b, a, cfg):
    """Apply the command to a fresh board; refuse (nothing written) on any problem."""
    if a.cmd == "set":
        s = shot(b, a.args[0])
        guard(s, a.reopened)
        for pair in a.args[1:]:
            k, _, v = pair.partition("=")
            if v == "":
                s.pop(k, None)
                print(f"{s['id']}: {k} removed")
                continue
            try:
                v = json.loads(v)
            except ValueError:
                pass
            if k == "motion" and v not in MOTION:
                sys.exit(f"motion is a category, one of {MOTION}; the wording goes in motion_prompt")
            if k == "cam" and isinstance(v, dict):
                s["camera"] = ", ".join(x for x in (v.get("size"), v.get("angle"), v.get("move")) if x and x != "-")
            s[k] = v
            print(f"{s['id']}: {k} = {brief(v)}")
    elif a.cmd == "retime":
        ids = [p.partition("=")[0] for p in a.args]
        ends = [float(p.partition("=")[2]) for p in a.args]
        order = [s["id"] for s in b["shots"]]
        i0 = order.index(ids[0])
        if order[i0:i0 + len(ids)] != ids:
            sys.exit("retime wants shots that follow each other on the board, in order")
        t = b["shots"][i0]["song_in"]
        for sid, end in zip(ids, ends):
            s = shot(b, sid)
            guard(s, a.reopened)
            if end <= t:
                sys.exit(f"{sid} would end at {end}, before it starts at {t}")
            s["song_in"], s["song_out"], s["duration"] = t, end, round(end - t, 2)
            print(f"{sid}: {t} - {end}  ({frames_of(t, end, cfg.fps)} frames)")
            t = end
        nxt = b["shots"][i0 + len(ids)] if i0 + len(ids) < len(b["shots"]) else None
        if nxt and abs(nxt["song_in"] - t) > 1e-6:
            sys.exit(f"the run ends at {t} but {nxt['id']} starts at {nxt['song_in']}: "
                     "include it, or end the run there")
    elif a.cmd == "take":
        s = shot(b, a.args[0])
        guard(s, a.reopened)
        p = Path(a.args[1]).resolve()
        if not p.is_file():
            sys.exit(f"no such file: {p}")
        rel = cfg.rel(p)
        if not any(t.get("path") == rel for t in s.setdefault("takes", [])):
            s["takes"].append({"path": rel, "label": a.label or f"take s{a.seed}",
                               "workflow": a.workflow or config.graph_name("movement"), "seed": a.seed,
                               "stage": "final",
                               "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))})
        if a.pick:
            s["pick"] = rel
            s.pop("source_take", None)
            if s.get("status") in ("draft", "frames", "approved"):
                s["status"] = "rendered"
        print(f"{s['id']}: take {p.name}{' (the pick)' if a.pick else ''}")
    elif a.cmd == "insert":
        new = json.loads(Path(a.args[1]).read_text(encoding="utf-8"))
        if any(s["id"] == new["id"] for s in b["shots"]):
            sys.exit(f"{new['id']} is already on the board")
        i = [s["id"] for s in b["shots"]].index(a.args[0])
        b["shots"].insert(i + 1, new)
        print(f"{new['id']} inserted after {a.args[0]}")
    timed = [s for s in b["shots"] if "song_in" in s and "song_out" in s]
    for x, y in zip(timed, timed[1:]):
        if abs(x["song_out"] - y["song_in"]) > 1e-6:
            sys.exit(f"gap between {x['id']} ({x['song_out']}) and {y['id']} ({y['song_in']}): nothing written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("show", "set", "retime", "take", "insert", "stale"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--fields")
    ap.add_argument("--reopened", action="store_true")
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--label")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workflow", help="the take's workflow name (default: the movement graph's name)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.cmd == "stale":
        stale(boardio.read(), cfg)
        return
    if a.cmd == "show":
        want = a.fields.split(",") if a.fields else None
        b = boardio.read()
        for sid in a.args:
            s = shot(b, sid)
            span = (f"{s['song_in']}-{s['song_out']}  ({frames_of(s['song_in'], s['song_out'], cfg.fps)} frames)"
                    if "song_in" in s and "song_out" in s else f"{s.get('duration', '?')} s")
            print(f"== {sid}  {span}  {s.get('status', '')}")
            for k, v in s.items():
                if want is None or k in want:
                    print(f"  {k}: {brief(v)}")
        return
    boardio.edit(lambda b: change(b, a, cfg))
    print("board saved and checked")


if __name__ == "__main__":
    main()
