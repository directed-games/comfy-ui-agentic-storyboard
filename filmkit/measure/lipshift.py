"""The film-wide lipsync timing correction: delay each sung shot's picture by the lead its mouth has on the voice.

Measured on a film as cut (measure/syncfilm_sn.py, SyncNet against the isolated voice): in EVERY sung shot the mouth ran
AHEAD of the voice, by 1-5 frames at 25 fps (median 3 = 0.12 s), whichever model made the take. The lipsync models
draw the mouth a little early, and nothing in the edit puts it back. Delaying a shot's picture by that lead brought
two shots from -4 to -1 and from -5 to -1, and both then scored HIGHER on how well the mouth follows. When the
lipsync is reported off across a film, do this full pass before re-rendering anything.

  python -m filmkit.measure.lipshift plan [again]  <out>/cut/syncfilm_sn.json -> <work>/lipshift.json: frames (at the
                                                    film's rate) each sung shot's picture is delayed
  python -m filmkit.measure.lipshift apply [IDs]   made shots (cut/post/<ID>.mp4): the picture slipped that many frames
                                                    (timing/slip.py), the clip as it was kept in <work>/_keep/<ID>/; a
                                                    marker cut/post/<ID>.lipshift.json stops a second slip
  python -m filmkit.measure.lipshift state         what each sung shot has

Plain takes need no apply: the edit (edit/cut.py) reads lipshift.json and starts the take that much earlier;
layers/layers.py does the same when it rebuilds a layered shot (and writes the marker itself), so a rebuilt shot keeps
its correction. A soft, held line can lead by far more than SyncNet can see (0.42-0.45 s at confidence 2.3-2.7): there
the shift is set by eye against the spectrogram (measure/mouthspec.py) and written under "_by_eye" with the reason.
The rule: target SyncNet offset -1..0. frames = round((lead - 0.5) * fps / 25) for a shot measured with conf >= 2.4;
a shot too short or too wide to measure gets the film's median. A shot whose mouth does not follow at any offset
(conf < 3) still gets its shift, but what it needs is a new take: `plan` marks it.
"""
import argparse
import json
import shutil
import sys
import time

from filmkit import boardio, config
from filmkit.timing import slip as slipper

MEDIAN = 2                  # frames: the film's median lead, for a shot that cannot be measured
MAXSLIP = slipper.MAXSLIP   # more than this at a cut is seen: rebuild from the take instead


def plan_file():
    return config.get().work / "lipshift.json"


def measured():
    f = config.get().cut / "syncfilm_sn.json"
    if not f.is_file():
        sys.exit(f"no measurement at {f}: run python -m filmkit.measure.syncfilm_sn first")
    return {r["id"]: r for r in json.loads(f.read_text(encoding="utf-8"))}


def shifts():
    """{ID: frames} - read by edit/cut.py and layers/layers.py too. Keys starting with _ are notes."""
    f = plan_file()
    if not f.is_file():
        return {}
    return {k: int(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def marker(sid):
    return config.get().post / f"{sid}.lipshift.json"


def applied(sid):
    """Frames already in cut/post/<ID>.mp4, or 0 when the clip was rebuilt since (the marker is then stale)."""
    m, post = marker(sid), config.get().post / f"{sid}.mp4"
    if not (m.is_file() and post.is_file()):
        return 0
    d = json.loads(m.read_text(encoding="utf-8"))
    return int(d["frames"]) if abs(d.get("of", 0) - post.stat().st_mtime) < 1 else 0


def mark(sid, frames, how, before=None):
    post = config.get().post / f"{sid}.mp4"
    marker(sid).write_text(json.dumps({"frames": frames, "how": how, "of": post.stat().st_mtime, "before": before,
                                       "made": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")


def plan(again=False):
    """Written once, from a measurement of the film before any shift. `plan again`: the film was measured again with the
    plan applied, and each shot's leftover lead is added to its shift."""
    f = plan_file()
    fps = config.get().fps
    if f.is_file() and not again:
        sys.exit(f"{f} exists: `plan again` adds the leftover leads of a new measurement to it")
    rows = measured()
    old = shifts() if again else {}
    out = {"_note": "frames each sung shot's picture is delayed (measure/lipshift.py); measured leads in "
                    "cut/syncfilm_sn.json"}
    if again:                                          # notes kept: _by_eye holds the shots set from the spectrogram,
        out.update({k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items()   # where SyncNet cannot lock
                    if k.startswith("_")})
    by_eye = set(out.get("_by_eye", {}))
    for s in boardio.shots():
        if not boardio.is_sung(s):
            continue
        r = rows.get(s["id"])
        if r is None or r["conf"] < 2.4 or not -6 <= r["offset"] <= 0:
            k = 0 if again else MEDIAN                 # not measurable: the film's median, once
        else:
            k = max(0, round((-r["offset"] - 0.5) * fps / 25))
        if s["id"] in by_eye:
            k = 0                                      # set by eye: a new measurement does not move it
        out[s["id"]] = old.get(s["id"], 0) + k
        how = ("lead %d fr, conf %.2f" % (-r["offset"], r["conf"])) if r else "not measurable"
        print(f"{s['id']:7} {how:24} -> picture {out[s['id']]} frame(s) later"
              + ("   (mouth does not follow: needs a new take)" if r and r["conf"] < 3 else ""))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("->", f)


def apply(ids):
    cfg = config.get()
    for sid, k in shifts().items():
        post = cfg.post / f"{sid}.mp4"
        if (ids and sid not in ids) or not post.is_file():
            continue
        have = applied(sid)
        if have == k:
            continue
        if have > k or k - have > MAXSLIP:
            print(sid, f"has {have}, wants {k}: rebuild it from its take instead")
            continue
        keep = cfg.keep / sid
        keep.mkdir(parents=True, exist_ok=True)
        before = keep / f"{sid}_before_lipshift_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        shutil.copy2(post, before)
        tmp = post.with_name(f"{sid}.slip.tmp.mp4")
        try:
            slipper.slip(before, tmp, k - have)
        except SystemExit as e:
            print(sid, "FAILED", e)
            continue
        tmp.replace(post)
        try:
            rel = str(before.relative_to(cfg.work))
        except ValueError:
            rel = str(before)
        mark(sid, k, "slip", rel)
        print(f"{sid:7} picture {k - have} frame(s) later (total {k}); as it was: {before.name}")


def state():
    cfg = config.get()
    f = cfg.cut / "syncfilm_sn.json"
    rows = {r["id"]: r for r in json.loads(f.read_text(encoding="utf-8"))} if f.is_file() else {}
    for sid, k in shifts().items():
        post = (cfg.post / f"{sid}.mp4").is_file()
        r = rows.get(sid)
        print(f"{sid:7} wants {k}  has {applied(sid) if post else 'the edit'}  "
              + (f"last measured {r['offset']:+d} conf {r['conf']:.2f}" if r else "not measured")
              + ("   (mouth does not follow: needs a new take)" if r and r["conf"] < 3 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="state", choices=["plan", "apply", "state"])
    ap.add_argument("rest", nargs="*", help="plan: 'again'; apply: shot ids")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    if a.cmd == "plan":
        plan("again" in a.rest)
    elif a.cmd == "state":
        state()
    else:
        apply(set(boardio.ids(a.rest)))


if __name__ == "__main__":
    main()
