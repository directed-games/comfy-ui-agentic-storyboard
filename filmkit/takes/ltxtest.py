"""LTX 2.5 lipsync takes of board shots, through the storyboard app's own renderer with the workflow swapped to the LTX
2.5 lipsync workflow (config.graph_name("ltx_lipsync")), so each take lands on the shot as one more take (the shot's
workflow and pick are not changed). Same start frame, vocal, lead-in and tail as the H3 takes.

  python -m filmkit.takes.ltxtest <ID>[,<ID>...] [--seed 7] [--with-words] [--hold]

Why: H3 draws better teeth, LTX 2.5 a much better expression, and neither follows every line. H3 told the words fails
every time; LTX 2.5 with the voice AND the words is worth a take. Two prompts:
  --with-words  voice + text: the board's prompt with the sung line put back in (... sings the words "...")
  (default)     the voice alone: the board's prompt as it is (no lyric)
Both get one line about the eyes (LTX shuts them for long stretches) and "closed eyes" in the negative.
--hold    a line that has to be sung INTO the lens: no blink asked for anywhere (the board's stock wording asks for
          blinks, and with it three takes in a row shut the eyes for half a second on the last word).
The take's params record which: {"words": true/false, "eyes_line": true, "hold": ...}.

The prompt edits look for the board's stock lipsync wording ("... sings ...", "with natural breaths, blinks and small
head movements", "... mouth is never covered."); a prompt without them just gets the eyes line appended.
Refuses while ComfyUI is busy (do not run alongside a batch).
"""
import argparse
import sys

from filmkit import boardio, config
from filmkit.takes import lip

NEG = ("plastic skin, waxy, airbrushed, smooth skin, CGI, 3d render, doll, mannequin, beauty filter, oversharpened, "
       "deformed teeth, extra teeth, blurry mouth, closed eyes, eyes shut, squinting, sleepy eyes")
EYES = " The eyes stay open; blinks are brief."
HOLD = (" The eyes are wide open and locked on the lens from the first frame to the last: no blinking, no looking "
        "down, the eyes never close.")
BLINKS = "with natural breaths, blinks and small head movements"


def prompt_for(shot, words, hold=False):
    p = (shot.get("motion_prompt") or "").strip()
    if hold:
        p = p.replace(BLINKS, "with natural breaths and small head movements")
    line = (shot.get("lyric") or "").replace(" / ", " ").strip()
    for sing in (". She sings ", ". He sings ", ". They sing "):
        if words and line and sing in p:
            p = p.replace(sing, f'{sing.rstrip()} the words "{line}" ', 1)
            break
    eyes = HOLD if hold else EYES
    for mark in (" Her mouth is never covered.", " His mouth is never covered.", " The mouth is never covered."):
        if mark in p:
            return p.replace(mark, mark + eyes, 1)
    return p + eyes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--with-words", action="store_true", help="put the shot's lyric in the prompt, in quotes")
    ap.add_argument("--hold", action="store_true", help="the singer holds the lens: no blink asked for anywhere")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from storyboard import render as rd
    bind = rd.wf.bind_graph

    def bind_with_prompt(entry, graph, shot, board, assets, seed, **kw):   # the board's prompt, in this take's wording
        shot = dict(shot, motion_prompt=prompt_for(shot, a.with_words, a.hold))
        return bind(entry, graph, shot, board, assets, seed, **kw)
    rd.wf.bind_graph = bind_with_prompt
    for sid in boardio.ids(a.ids):
        n = lip.busy()
        if n:
            sys.exit(f"ComfyUI has {n} job(s): stopping before {sid}")
        try:
            rd.render_shots(cfg.sb_config(), cfg.board, [sid], [a.seed],
                            workflow_override=config.graph_name("ltx_lipsync"),
                            params_override={"lead_in": lip.LEAD, "tail": lip.TAIL, "negative_prompt": NEG,
                                             "words": bool(a.with_words), "eyes_line": True, "hold": bool(a.hold)},
                            unload_between=False)
        except Exception as e:
            print(sid, "FAILED:", str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
