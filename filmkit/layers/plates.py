"""Empty background plates for the layered lipsync shots: the shot's frame with the singer painted out (GPT image
through the Codex CLI, frames/codex_image.py), so the place can be set in motion on its own and the singer laid back
over it (layers.py).

  python -m filmkit.layers.plates [IDs...]     three at a time; a plate that exists is kept;
                                               writes <out>/shoot/plates/<ID>_plate.png  [--par 3] [--subject "..."]

What to paint out and what is behind it come from film.json's "plates" section:
  {"subject": "the woman in the foreground (the one in the grey coat)",
   "shots": {"SHOT01": {"behind": "the wet brick wall of the alley and the rain falling through the lamp's light",
                        "keep": "Keep the parked van at the left exactly as it is."}}}
"keep" names whatever else must stay exactly as it is (other people, a prop, a light): an edit that is not told keeps
nothing for certain. When the image edit leaves the person in, use layers/plate.py instead (cut out first, wipe the
hole, then ask the edit only to repaint that patch).

The prompt goes to an outside service: it describes the picture only (no names, no title).
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from filmkit import boardio, config
from filmkit.layers.common import gpt_image


def one(cfg, sid, frame, subject, behind, keep):
    out = cfg.shoot / "plates" / f"{sid}_plate.png"
    if out.is_file():
        return f"{sid} kept"
    what = (f"Edit reference image 1: remove {subject} completely. Return an empty background plate of exactly the "
            f"same picture: the same place, the same lights and colours, the same darkness, lens, depth of field, "
            f"grain and framing, the same rain if it is raining. Where they were, continue what is behind them: "
            f"{behind}. {keep} Add nobody and nothing else. Photoreal.")
    r = gpt_image(out, what, [cfg.at_root(frame)])
    (out.parent / f"{sid}_plate.log").write_text((r.stdout or "")[-3000:] + (r.stderr or "")[-3000:], encoding="utf-8")
    return f"{time.strftime('%H:%M:%S')} {sid} {'ok' if out.is_file() else 'FAILED'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="shot ids (default: every shot in film.json plates.shots)")
    ap.add_argument("--subject", help="who to paint out (default: film.json plates.subject)")
    ap.add_argument("--par", type=int, default=3, help="pictures made at once (1 if the image tool cannot run "
                                                         "several at once)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    sec = config.film("plates")
    table = sec.get("shots", {})
    subject = a.subject or sec.get("subject") or "the person in the foreground"
    (cfg.shoot / "plates").mkdir(parents=True, exist_ok=True)
    ids = boardio.ids(a.ids) or list(table)
    jobs = [(s["id"], s["start_frame"]) for s in boardio.shots() if s["id"] in ids and s["id"] in table]
    for sid in ids:
        if sid not in table:
            print(sid, "has no entry in film.json plates.shots: skipped")
    with ThreadPoolExecutor(a.par) as ex:
        for line in ex.map(lambda j: one(cfg, j[0], j[1], subject, table[j[0]].get("behind", "the place behind them"),
                                         table[j[0]].get("keep", "")), jobs):
            print(line, flush=True)
    print("plates done", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
