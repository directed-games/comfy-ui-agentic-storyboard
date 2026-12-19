"""One LTX 2.5 lipsync take of the same picture and the same vocal as a takes/h3.py lipsync take, for a side-by-side.

  python -m filmkit.takes.ltxlip <name> <start picture> "<what the person does>" --at <song second> [--seconds 6.58]
                                 [--line "<the sung words>"] [--seed 7] [--stem vocals]

Runs the workflows repo's LTX 2.5 lipsync workflow (config.graph_name("ltx_lipsync"), default dialogue-ltx25distilled)
as it is (its own lead-in, tail and negative prompt), the board untouched. The take lands in <out>/tests/<name>.mp4
with a .json of what made it.

What the comparison showed: H3 draws better teeth, LTX 2.5 a much better expression; LTX 2.5 is the model to try the
words in the prompt with (--line, in quotes), H3 is not. LTX tends to shut the eyes for long stretches: say they stay
open (takes/ltxtest.py adds that line for board shots).
"""
import argparse
import subprocess
from pathlib import Path

from filmkit import comfy, config


def titled(g):
    """The graph's nodes by their titles (the workflows repo titles every input node in_* and the save out_video)."""
    return {n.get("_meta", {}).get("title", ""): n for n in g.values()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("start")
    ap.add_argument("action")
    ap.add_argument("--line", default="", help="the sung words, put in the prompt in quotes")
    ap.add_argument("--at", type=float, required=True, help="where the voice starts in the song (seconds)")
    ap.add_argument("--seconds", type=float, default=6.58)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stem", default="vocals", help="which stem file in the stems folder drives the mouth")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from PIL import Image
    start = Path(a.start)
    iw, ih = Image.open(start).size
    w, h = round(iw / 32) * 32, round(ih / 32) * 32
    g = comfy.load_graph(config.graph_name("ltx_lipsync"))
    by = titled(g)
    up = comfy.upload(start.read_bytes(), f"ltxlip_{a.name}_start.png")
    by["in_start_image"]["inputs"]["image"] = up
    by["in_end_image"]["inputs"]["image"] = up
    wav = cfg.comfy_input / f"ltxlip_{a.name}_voice.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.at), "-t", f"{a.seconds:.4f}", "-i",
                    str(cfg.stems / f"{a.stem}.wav"), "-ar", "48000", str(wav)], check=True)
    by["in_audio"]["inputs"]["audio"] = wav.name
    by["in_speech_seconds"]["inputs"]["value"] = a.seconds
    by["in_width"]["inputs"]["value"], by["in_height"]["inputs"]["value"] = w, h
    by["in_seed"]["inputs"]["noise_seed"] = a.seed
    prompt = f"{a.action} The singer sings straight into the lens" + (f": \"{a.line}\"" if a.line else ".")
    by["in_prompt"]["inputs"]["value"] = prompt
    by["out_video"]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", a.name)
    comfy.run_video(g, a.name, {"kind": "ltx lipsync", "start": str(start), "size": [w, h], "seed": a.seed,
                                "line": a.line, "at": a.at, "seconds": a.seconds, "prompt": prompt,
                                "lead_in": by["in_lead_in_seconds"]["inputs"]["value"],
                                "tail": by["in_tail_seconds"]["inputs"]["value"]}, cfg.tests)


if __name__ == "__main__":
    main()
