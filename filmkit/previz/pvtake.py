"""A movement take that follows a Blender blocking: H3 with its control model reading the previz's depth video.

  python -m filmkit.previz.pvtake <name> --start <frame.png> --control <depth.mp4> --action "<what happens, in order>"
        [--seconds 5] [--size 1024x576] [--seed 7] [--strength 1.0] [--until 1.0] [--lora name=w ...] [--behind]
        [--sound "..."] [--out <dir>] [--patch <control model file>]

The start frame should be painted from the same blocking (the clay render of frame 1, previz/pv.py), so picture and
control agree at frame 0. --strength above 1 only if the picture drifts off the blocking; --until 0.6 lets the last
sampling steps run free (less mannequin in the bodies). The control model needs takes of 5 s or more (124 frames,
17n+5). The take lands in --out (default <out>/tests/previz): tests stay out of the board until one is chosen.

What it fixed: a walk made as cut-out takes over a room had legs striding, bodies barely coming closer and feet off
the floor (people seemed to float onto the floor). A blocked walk - real steps at a purposeful 1.35 m/s, the stride
tied to the distance walked, a stop over the last step - gives a take whose feet stay planted. Needs ComfyUI.
"""
import argparse
import sys
from pathlib import Path

from filmkit import comfy, config
from filmkit.takes import h3

PATCH = "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--start", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--action", required=True)
    ap.add_argument("--sound", default="The room, footsteps.")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--size", default="1024x576")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--until", type=float, default=1.0)
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--behind", action="store_true", help="queue behind whatever ComfyUI is doing (one test only)")
    ap.add_argument("--out", help="where the take goes (default <out>/tests/previz)")
    ap.add_argument("--patch", default=PATCH, help="the H3 control model (a model_patches file)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    w, h = (int(x) for x in a.size.split("x"))
    nfr = int(a.seconds * h3.FPS) + 5
    if w * h * nfr > h3.BUDGET:
        sys.exit(f"{w}x{h} x {nfr} frames is over the budget that fits the card")
    g = h3.base_graph()
    h3.set_start(g, a.start, f"pv_{a.name}_start.png")
    # LoadVideo lists only the top of ComfyUI's input folder: the control video goes there, not in a subfolder
    ctl = comfy.upload(Path(a.control).read_bytes(), f"previz_{a.name}_control.mp4", subfolder="")
    n = h3.set_shape(g, w, h, seconds=a.seconds, seed=a.seed)
    h3.chain_loras(g, a.lora)
    g["PV1"] = {"class_type": "LoadVideo", "inputs": {"file": ctl}}
    g["PV2"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["PV1", 0]}}
    g["PV3"] = {"class_type": "ModelPatchLoader", "inputs": {"name": a.patch}}
    g["PV4"] = {"class_type": "MiniMaxH3FunControlNetApply",
                "inputs": {"model": g[h3.N_GUIDER]["inputs"]["model"], "model_patch": ["PV3", 0],
                           "vae": [h3.N_VAE, 0], "strength": a.strength, "start_percent": 0.0,
                           "end_percent": a.until, "control_video": ["PV2", 0]}}
    g[h3.N_GUIDER]["inputs"]["model"] = ["PV4", 0]
    # not next to its copy: ComfyUI keeps the new file open a moment
    g[h3.N_SAVE]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", "raw", f"pv_{a.name}")
    n["prompt"] = h3.prompt(a.action, a.sound)
    meta = {"kind": "previz-control", "start": a.start, "control": a.control, "size": [w, h], "seed": a.seed,
            "strength": a.strength, "until": a.until, "loras": a.lora, "prompt": n["prompt"]}
    out = h3.run(g, f"pv_{a.name}", meta, behind=a.behind, out_dir=Path(a.out) if a.out else cfg.tests / "previz")
    if out:
        print("->", out)


if __name__ == "__main__":
    main()
