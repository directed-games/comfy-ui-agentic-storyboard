"""A detail pass over a finished take: Lightricks' LTX-2.5 IC-LoRA Refine-Details (models/loras/ltx-2.5-22b-ic-lora-
refine-details-1.0.safetensors), run through their tiled-fusion graph (ComfyUI-LTXVideo's example_workflows/2.5/
LTX-2.5_V2V_TiledFusion_Upscale.json), which its card says to use at every size: 1024x576 tiles, overlap 0.5, the
8-step distilled sigmas, euler, cfg 1, LoRA 1.0, a generic prompt about the rendering and none about the subject.

  python -m filmkit.takes.refine <take.mp4> <name> [--scale 1.0] [--seed 42] [--face canvas.png] [--strength 1.0]
                                 [--example <workflow.json>] [--unet NAME] [--clip NAME] [--example-models]

Why: H3 draws better teeth but a much worse expression than LTX 2.5. The idea under test: LTX 2.5 for the
performance, this pass for the teeth and skin. The LoRA rebuilds the fine band frame for frame and does not change
framing, exposure or colour (its card), so the mouth's timing stays the take's own.

--scale: the canvas against the take (1.0 = same size; 2.0 = the card's upscale use). --face: a canvas-size grey
picture with crops of the face placed over where it is in the frame (the card's "reference image at the -1 token").
The clip is padded with copies of its last frame to 8n+1 frames, at least 8 past the end (LTX loses detail on its last
frames), and cut back after; the take's own audio is put back unchanged.

The example graph is read from <COMFY_INSTALL>/custom_nodes/ComfyUI-LTXVideo/example_workflows/2.5/ (or --example) and
flattened to an API graph with the workflows repo's tools/export_api_workflows.py. Its bf16 model files are swapped for
the int8 builds the dialogue workflows use (--unet/--clip; --example-models keeps the example's own).
Output: <out>/tests/refine_<name>.mp4 (+ .json). Waits for an empty queue, never stacks on other work.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from filmkit import comfy, config

EXAMPLE = Path("custom_nodes/ComfyUI-LTXVideo/example_workflows/2.5/LTX-2.5_V2V_TiledFusion_Upscale.json")
LORA = "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"
UNET = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
CLIP = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
POS = ("sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, "
       "high resolution footage")
NEG = "blurry, soft, plastic, smeared detail, oversharpened halos, warped faces"


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"])


def graph(example):
    """The example UI workflow flattened to an API graph by the workflows repo's exporter."""
    tool = config.get().workflows / "tools" / "export_api_workflows.py"
    spec = importlib.util.spec_from_file_location("export_api_workflows", tool)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    schemas = comfy.api("/object_info", timeout=300)
    return ex.flatten_graph(json.loads(Path(example).read_text(encoding="utf-8")), schemas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("name")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--face")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--prompt", default=POS)
    ap.add_argument("--example", default="", help="the tiled-fusion example workflow (UI json)")
    ap.add_argument("--unet", default=UNET)
    ap.add_argument("--clip", default=CLIP)
    ap.add_argument("--example-models", action="store_true", help="keep the example's own model files")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    example = Path(a.example) if a.example else (cfg.comfy_install / EXAMPLE if cfg.comfy_install else None)
    if not example or not example.is_file():
        sys.exit("No example workflow: set COMFY_INSTALL (the ComfyUI folder with custom_nodes/) or pass --example.")
    take = Path(a.take)
    w, h, n = probe(take)
    cw, ch = (round(w * a.scale / 32) * 32, round(h * a.scale / 32) * 32)
    total = ((n + 8 - 1) // 8 + 1) * 8 + 1               # 8n+1, at least 8 frames past the end
    if total > 241:
        sys.exit(f"{n} frames: longer than one extent (241); add windowed guides first")
    tw, th = (1024, 576) if cw >= ch else (576, 1024)
    with tempfile.TemporaryDirectory() as tmp:
        padded = Path(tmp) / "in.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(take), "-vf", f"tpad=stop_mode=clone:stop={total - n}",
                        "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", "-c:a", "aac", str(padded)], check=True)
        vid = comfy.upload(padded.read_bytes(), f"refine_{a.name}.mp4")
        face = comfy.upload(Path(a.face).read_bytes(), f"refine_{a.name}_face.png") if a.face else None
    g = graph(example)
    # node ids of the example graph as flattened
    g["5001"]["inputs"]["file"] = vid
    g["5508"]["inputs"]["value"] = a.prompt
    g["5509"]["inputs"]["value"] = NEG
    g["5004:5606"]["inputs"]["strength_model"] = a.strength
    if not a.example_models:
        g["5004:5602"]["inputs"]["unet_name"] = a.unet
        g["5004:5605"]["inputs"]["clip_name"] = a.clip
    for k in ("9002:9200", "9101", "5544"):               # the size helper and the two previews: literal sizes instead
        g.pop(k, None)
    # the example's prompt switches lead to a hosted text encoder and a prompt writer; this uses the local encoder,
    # fed the words as they are
    for k in ("5014:5504", "5014:5505", "5014:5557", "5014:5558", "5014:5560", "5014:9004", "5014:5556", "5004:5604"):
        g.pop(k, None)
    g["5014:2483"]["inputs"]["text"] = ["5508", 0]
    g["9002:9005"]["inputs"]["positive"] = ["5014:1241", 0]
    g["9002:9005"]["inputs"]["negative"] = ["5014:1241", 1]
    g["9002:3059"]["inputs"].update(width=cw, height=ch)
    g["9002:9201"]["inputs"].update(width=cw, height=ch)
    g["9002:5012"]["inputs"].update(use_streaming=False, tile_frames=97)
    g["5516:9100"]["inputs"].update(tile_width=tw, tile_height=th, overlap_frac=0.5, tile_frames=0, seed=a.seed)
    g["4852"]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", f"refine_{a.name}")
    # ComfyUI's default save is ~1-2 Mbit/s: it smears the very band this pass rebuilds
    g["4852"]["inputs"].update({"format": "auto", "format.codec": "h264", "format.codec.encoding": "re-encode",
                                "format.codec.encoding.crf": 8})
    if face:                                              # the face at the -1 token, chained after the clip guide
        g["9300"] = {"class_type": "LoadImage", "inputs": {"image": face}}
        g["9301"] = {"class_type": "LTXAddVideoICLoRAGuide",
                     "inputs": {"positive": ["9002:5012", 0], "negative": ["9002:5012", 1], "vae": ["5004:5601", 0],
                                "latent": ["9002:5012", 2], "image": ["9300", 0], "frame_idx": -1, "strength": 1.0,
                                "latent_downscale_factor": ["5004:5606", 1], "crop": "disabled",
                                "use_tiled_encode": False, "tile_size": 256, "tile_overlap": 64,
                                "use_streaming": False, "tile_frames": 97}}
        s = g["5516:9100"]["inputs"]
        s["positive"], s["negative"], s["latents"] = ["9301", 0], ["9301", 1], ["9301", 2]
    meta = {"take": str(take), "size": [w, h], "canvas": [cw, ch], "frames": n, "padded_to": total, "lora": LORA,
            "strength": a.strength, "seed": a.seed, "prompt": a.prompt, "face": a.face}
    out = comfy.run_video(g, f"refine_{a.name}_raw", meta, cfg.tests)
    if not out:
        sys.exit(1)
    final = out.with_name(f"refine_{a.name}.mp4")
    back = ["-vf", f"scale={w}:{h}:flags=lanczos"] if (cw, ch) != (w, h) else []   # a bigger canvas comes back to size
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-i", str(take), "-map", "0:v:0", "-map", "1:a:0?",
                    "-frames:v", str(n), *back, "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    str(final)], check=True)
    final.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("refined:", final)


if __name__ == "__main__":
    main()
