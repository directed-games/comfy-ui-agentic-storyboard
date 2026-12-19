"""The shoot: first frames through GPT image (frames/codex_image.py), every person made from their reference pictures.

  python -m filmkit.frames.shoot run <IDs|all|<group>> [--jobs 3] [--redo] [--tag b] [--dry]
                                                       -> <out>/shoot/<ID>[_<tag>].png (+ .json)
  python -m filmkit.frames.shoot show <ID>             print a shot's prompt and references

Why references every time: a person drawn from words alone drifts from shot to shot (face, age, build, clothes), and
no later step can pull them back. Every person in a frame comes from their own reference picture, and the prompt
says which reference is whom ("the woman of reference image 2"). Places with nobody in them can go through the local
model instead (frames/frames.py), which is free.

The film's shots, people and look live in film.json, section "shoot" (see filmkit/README.md):
  look        appended to every prompt; "{accent}" in it is replaced by the shot's accent words
  accents     {name: words}: a colour rule per shot ("with warm amber light as the only warm colour")
  format      the picture's format words (default "wide 16:9 landscape")
  people      {ID: {"words": "...{k}...{n}...{outfit}", "refs": [pictures], "outfits": {name: {"words", "ref"}}}}
              {k} / {n} become the numbers of the person's first and last reference image in this shot; {outfit}
              becomes the chosen outfit's words (or nothing)
  groups      {name: [shot IDs]}: run a group by its name
  shots       {ID: {"prompt": "... {cast[0]} ... {cast[1]} ...", "refs": [pictures], "cast": ["ID", "ID:outfit"],
                    "accent": "name"}}
References: the shot's own refs are reference images 1..m, then each cast member's refs (and outfit ref) in order.
Relative reference paths are looked for in the board's refs/, the board folder, then the root.

What the last film taught, kept as rules:
- A distinctive head (a crest, big hair, a helmet) comes out BIGGER than the reference unless its size is written
  down in the person's words ("exactly as big as in reference image 1 and no bigger: about two and a half eye-to-mouth
  lengths above the eyes"). Check every frame of that person with measure/headcheck.py before it goes anywhere.
- A person's angle references are best made from ONE master headshot (takes/orbit.py: a 360-degree orbit of it), so
  every view keeps the master's proportions; views gathered from different renders drift from each other.
- A small mark that identifies someone (a scar, a tattoo) is written with its size and side, or it grows or vanishes.
- Every screen and sign is asked for blank: image models write gibberish, and lettering goes on in the edit
  (the sign-lettering tool).
- The prompt goes to an outside service: it describes the picture only - no names, no title, no director.
"""
import argparse
import concurrent.futures as cf
import sys

from filmkit import config
from filmkit.frames import codex_image
from filmkit.frames.common import resolve_ref


def section():
    sec = config.film("shoot")
    if not sec.get("shots"):
        sys.exit(f"no shots in the film config's \"shoot\" section ({config.get().film_file})")
    return sec


def build(sec, sid):
    """(prompt, [reference paths]) for one shot."""
    shot = sec["shots"].get(sid)
    if shot is None:
        sys.exit(f"{sid}: not in the shoot config")
    refs = [resolve_ref(r) for r in shot.get("refs", [])]
    words = []
    for entry in shot.get("cast", []):
        pid, _, outfit_name = entry.partition(":")
        person = sec.get("people", {}).get(pid)
        if person is None:
            sys.exit(f"{sid}: no person {pid} in the shoot config's people")
        prefs = [resolve_ref(r) for r in person.get("refs", [])]
        outfit = (person.get("outfits") or {}).get(outfit_name) if outfit_name else None
        if outfit_name and outfit is None:
            sys.exit(f"{sid}: {pid} has no outfit {outfit_name}")
        if outfit and outfit.get("ref"):
            prefs.append(resolve_ref(outfit["ref"]))
        k, n = len(refs) + 1, len(refs) + max(1, len(prefs))
        w = person.get("words", pid)
        w = w.replace("{k}", str(k)).replace("{n}", str(n)).replace("{outfit}", (outfit or {}).get("words", ""))
        words.append(w)
        refs += prefs
    text = shot.get("prompt", "")
    for i, w in enumerate(words):
        text = text.replace("{cast[%d]}" % i, w)
    accent = (sec.get("accents") or {}).get(shot.get("accent", ""), "")
    look = sec.get("look", "").replace("{accent}", accent)
    return (text + " " + look).strip(), refs


def run_one(sec, sid, tag, redo, fmt, dry):
    prompt, refs = build(sec, sid)
    out = config.get().shoot / (f"{sid}_{tag}.png" if tag else f"{sid}.png")
    if out.exists() and not redo:
        return f"{sid}: exists"
    miss = [str(r) for r in refs if not r.is_file()]
    if miss:
        return f"{sid}: MISSING {miss}"
    ok = codex_image.make(out, prompt, refs, fmt, codex_image.STYLE, dry=dry, alone=False)
    return f"{sid}: {'made' if ok else 'FAILED'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "show"])
    ap.add_argument("ids", help="IDs (comma separated), 'all', or a group name from the shoot config")
    ap.add_argument("--jobs", type=int, default=3, help="pictures at a time")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--format", help="the picture's format words (default: the config's, else wide 16:9)")
    ap.add_argument("--dry", action="store_true", help="print what would be sent, send nothing")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    sec = section()
    if a.cmd == "show":
        p, r = build(sec, a.ids)
        print(p)
        print([str(x) for x in r])
        return
    groups = sec.get("groups") or {}
    ids = list(sec["shots"]) if a.ids == "all" else groups.get(a.ids) or [x for x in a.ids.split(",") if x]
    fmt = a.format or sec.get("format") or codex_image.FORMAT
    with cf.ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for res in ex.map(lambda s: run_one(sec, s, a.tag, a.redo, fmt, a.dry), ids):
            print(res, flush=True)


if __name__ == "__main__":
    main()
