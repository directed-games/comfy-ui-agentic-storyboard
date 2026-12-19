"""Lipsync takes through the storyboard app's own render (the shot's workflow, normally the workflows repo's
dialogue-h3), one shot at a time so each can be looked at; and the helpers the other lipsync tools share (the side
board, frame fitting, the default settings).

  python -m filmkit.takes.lip <ID>[,<ID>...] [--seed 7] [--behind]

Skips shots that are picked, have no start frame or voice file, or are not sung (kind "LS"). Refuses while ComfyUI is
busy (--behind: queues behind it instead - only while the other jobs are H3 jobs too, never with the LTX model on the
card). Run takes/gpuwatch.ps1 alongside. A render through the board puts the shot back to `rendered` and replaces its
pick: never run this on an approved shot - takes/liptry.py renders on a side board instead.

What the lipsync shots have learned (each one cost takes):
- The voice drives the mouth: the isolated vocal stem (audio/dryvox.py makes it drier), never the mix; no sung words
  in the prompt (H3 told the words failed on every shot it was tried on).
- Room at both ends: lead_in (silence before the line, so the face settles before it sings) and tail; the edit starts
  a lipsync take at its lead_in. A voice file that runs on past the cut (audio/voxrun.py) keeps the mouth singing
  to the last frame.
- The start frame's own size is the render size: fit it to what the card holds for the take's length (lipprep.py).
"""
import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image

from filmkit import boardio, comfy, config

LEAD, TAIL = 0.6, 0.4
SIZES = ((1248, 704), (1024, 576), (896, 512))
SIDE_BUDGET = 112_000_000            # 1248x704 x 124 frames (109M) rendered clean on a 24 GB card through the board
NEGATIVE = ("dancing, dance moves, choreography, subtitles, captions, text, watermark, frozen face, closed mouth, "
            "morphing face, extra fingers, extra limbs, cartoon, anime")
DEFAULTS = {"lead_in": LEAD, "tail": TAIL, "lora_strength": 0.7, "negative_prompt": NEGATIVE}
MOUTH = (" The mouth follows the voice exactly, sound for sound: it opens wide on the open sounds, closes fully on "
         "m, b and p, and rests when the voice is silent, with natural breaths and blinks. The mouth is never covered.")


def busy():
    return comfy.busy()


def frames_for(sec, fps=24):
    """H3's frame count for this many seconds: 17k+5, at least 5."""
    n = max(5, math.ceil(sec * fps))
    return n + (5 - n % 17) % 17


def size_for(nfr, budget):
    return next(((w, h) for w, h in SIZES if w * h * nfr <= budget), SIZES[-1])


def crop_to(im, w, h):
    """Crop a picture to the w:h shape from its centre, then scale it to w x h."""
    iw, ih = im.size
    if iw / ih > w / h:
        cw = round(ih * w / h)
        im = im.crop(((iw - cw) // 2, 0, (iw - cw) // 2 + cw, ih))
    else:
        ch = round(iw * h / w)
        im = im.crop((0, (ih - ch) // 2, iw, (ih - ch) // 2 + ch))
    return im.resize((w, h), Image.LANCZOS)


def fitted(src, nsec, name, budget=SIDE_BUDGET):
    """The picture at a lipsync size that fits the card for this length -> (path, (w, h), frames). A picture already at
    one of the sizes is used as it is; others get a fitted copy in <out>/shoot/liptry/."""
    im = Image.open(src).convert("RGB")
    nfr = frames_for(nsec)
    if im.size in SIZES and im.size[0] * im.size[1] * nfr <= budget:
        return Path(src), im.size, nfr
    w, h = size_for(nfr, budget)
    d = config.get().shoot / "liptry"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name}_lip{w}.png"
    crop_to(im, w, h).save(out)
    return out, (w, h), nfr


def side_name():
    """The side board: a one-shot board beside the director's, so a render there never touches theirs."""
    return f"{config.get().board}_side"


def write_side(main_board, shot, title):
    """Write the side board with this one shot (checked by the app's validator)."""
    from storyboard import board as bd
    cfg = config.get()
    side = {k: main_board[k] for k in ("title", "kind", "fps", "width", "height", "frame_style", "audio")
            if k in main_board}
    side["title"] = title
    side["shots"] = [shot]
    bd.validate(side)
    d = cfg.boards / side_name()
    d.mkdir(parents=True, exist_ok=True)
    (d / "storyboard.json").write_text(json.dumps(side, indent=1, ensure_ascii=False), encoding="utf-8")
    return side


def render_side(shot_id, seed):
    """Render the side board's shot through the app's renderer; the take's path (absolute)."""
    from storyboard import render as rd
    cfg = config.get()
    made = rd.render_shots(cfg.sb_config(), side_name(), [shot_id], [seed], unload_between=False)
    return cfg.at_root(made[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--behind", action="store_true",
                    help="queue behind what ComfyUI is doing instead of refusing (only while the other jobs are "
                         "H3 jobs too: never with the LTX model on the card)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from storyboard import render as rd
    shots = boardio.by_id(boardio.load_checked()[0])
    for sid in boardio.ids(a.ids):
        s = shots[sid]
        if boardio.is_picked(s) or not s.get("start_frame") or not boardio.is_sung(s) or not s.get("audio"):
            print(sid, "skipped:", s.get("status"), bool(s.get("start_frame")), s.get("kind"), bool(s.get("audio")))
            continue
        n = busy()
        if n and not a.behind:
            sys.exit(f"ComfyUI has {n} job(s): stopping before {sid}")
        try:                                     # one failed shot (an interrupt, an error) must not end the batch
            rd.render_shots(cfg.sb_config(), cfg.board, [sid], [a.seed], unload_between=False)
        except Exception as e:
            print(sid, "FAILED:", str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
