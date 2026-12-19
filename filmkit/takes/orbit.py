"""A frozen-time 360-degree camera orbit of one picture on MiniMax H3 with the 360 Orbit LoRA
(minimax_h3_flf2v_lora_v1.safetensors, in models/loras): the picture is both the first and the last frame, the LoRA's
own caption verbatim, 28 full steps, no flex LoRA.

  python -m filmkit.takes.orbit <name> <picture> [--seed 7] [--frames 73] [--size 768] [--steps 28] [--whole]
  python -m filmkit.takes.orbit <name> --frames-of [--every 6]      the orbit's frames as pictures

What it is for: every angle of a character's head at its true size, from one master headshot, when the image models
keep drawing the head too big or off-model from new angles. The frames are references for frames and likeness checks
(measure/headcheck.py). The picture is cropped to its top square (a headshot), or with --whole padded to a square on
its own edge colour.
Out: <out>/tests/<name>.mp4 (+ .json); --frames-of writes <out>/tests/<name>_frames/f###.png.
"""
import argparse
import subprocess

from PIL import Image

from filmkit import comfy, config
from filmkit.takes import h3

LORA = "minimax_h3_flf2v_lora_v1.safetensors"
N_SAMPLER_SELECT = "140:123"            # KSamplerSelect of the movement graph
CAPTION = ("One frozen instant. Only the camera moves. In a continuous 360 orbit. Preserve every person and object in "
           "exactly the same world position, orientation, shape and pose throughout the shot. Airborne objects remain "
           "suspended at the captured height and angle: no wobbling, shaking, spinning, drifting, falling or continued "
           "action. Keep faces, hands, clothing, liquids and the background motionless while retaining their natural "
           "appearance. Camera parallax is the only source of apparent movement. No cuts, zoom, morphing or added "
           "objects.")


def square(src, size, crop_top):
    im = Image.open(src).convert("RGB")
    w, h = im.size
    if crop_top and h > w:
        im = im.crop((0, 0, w, w))
    else:
        side = max(w, h)
        bg = Image.new("RGB", (side, side), im.getpixel((2, 2)))
        bg.paste(im, ((side - w) // 2, (side - h) // 2))
        im = bg
    return im.resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("picture", nargs="?")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--whole", action="store_true", help="pad the whole picture instead of cropping its top square")
    ap.add_argument("--frames-of", action="store_true", help="write every --every-th frame of the orbit as a picture")
    ap.add_argument("--every", type=int, default=6)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.frames_of:
        mp4 = cfg.tests / f"{a.name}.mp4"
        d = cfg.tests / f"{a.name}_frames"
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"select='not(mod(n\\,{a.every}))'",
                        "-fps_mode", "passthrough", str(d / "f%03d.png")], check=True)
        print(d, len(list(d.glob("*.png"))), "frames")
        return
    if not a.picture:
        ap.error("a picture is needed")
    if (a.frames - 5) % 17:
        ap.error("--frames must be 17k+5")
    sq = cfg.comfy_input / f"orbit_{a.name}_src.png"
    square(a.picture, a.size, not a.whole).save(sq)
    g = comfy.load_graph(config.graph_name("movement"))
    up = comfy.upload(sq.read_bytes(), sq.name)
    g[h3.N_START_IMAGE]["inputs"]["image"] = up
    g[h3.N_END_IMAGE]["inputs"]["image"] = up            # the same picture first and last: a full loop
    n = g[h3.N_I2V]["inputs"]
    n["width"] = n["height"] = a.size
    n["prompt"] = CAPTION
    g[h3.N_SECONDS]["inputs"]["value"] = a.frames / 24
    g[h3.N_NOISE]["inputs"]["noise_seed"] = a.seed
    g[h3.N_FLEX_LORA]["inputs"].update(lora_name=LORA, strength_model=1.0)     # the orbit LoRA in the flex LoRA's place
    g[N_SAMPLER_SELECT]["inputs"]["sampler_name"] = "res_multistep"
    for k in [k for k, v in g.items() if v["class_type"] == "ManualSigmas"]:
        g[k] = {"class_type": "BasicScheduler", "_meta": {"title": f"{a.steps} steps"},
                "inputs": {"scheduler": "simple", "steps": a.steps, "denoise": 1.0, "model": [h3.N_FLEX_LORA, 0]}}
    g[h3.N_SAVE]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", a.name)
    h3.run(g, a.name, {"kind": "orbit", "picture": str(a.picture), "size": a.size, "frames": a.frames,
                       "seed": a.seed, "steps": a.steps, "prompt": CAPTION})


if __name__ == "__main__":
    main()
