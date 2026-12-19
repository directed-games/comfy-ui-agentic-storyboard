"""MiniMax H3 takes, one at a time, straight against ComfyUI (the board is not touched), and the graph helpers every
other H3 tool uses.

  python -m filmkit.takes.h3 motion  <name> <start picture> "<what happens>" [--lora FILE=0.6 ...] [--seed 7]
                                     [--seconds 5] [--size 768x960]
  python -m filmkit.takes.h3 lipsync <name> <start picture> "<what the person does>" --at <song second> [--frames 107]
                                     [--line "<the sung words>"] [--lora FILE=0.7 ...] [--seed 7] [--size 1024x576]
                                     [--mode latentlab|guide] [--stem vocals|song]

The graph is the workflows repo's movement graph (config.graph_name("movement"), default movement-pikah3). The 6-step
flex LoRA in it stays in; --lora files are chained after it. lipsync replaces H3's own audio stream with the song's
vocal and lets the model make the picture to match it (mode latentlab: the LatentLab lip-sync node, audio kept, video
fully generated; mode guide: the core "add guide" node with the vocal anchored at frame 0).

The voice drives the mouth: leave --line out. Putting the sung words in an H3 prompt failed on every shot it was tried
on; it is kept only to compare against.

Takes land in <out>/tests/<name>.mp4 with a .json of what made them. LOOK AT EACH TAKE before queueing another.

Memory: a lipsync take at 1280x704 x 158 frames filled a 24 GB card (23.5 GB on the first take; on the second the
first step took 54 s and the machine went down). A take is refused above BUDGET (width x height x frames) unless --big
is given, and refused while ComfyUI has anything else queued. 1280x704 fits at 107 frames (4.5 s); 158 frames fits at
1024x576.

The node ids below are the movement graph's (movement-pikah3). If the workflows repo renames them, change them here.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from filmkit import comfy, config

BUDGET = 100_000_000                 # width x height x frames that fits a 24 GB card; walk tests ran at 91M
FPS = 24

# node ids of the movement graph
N_END_IMAGE = "147"                  # LoadImage of the end frame: removed (H3 otherwise walks back to its start)
N_START_IMAGE = "148"                # LoadImage of the start frame
N_I2V = "140:131"                    # MiniMaxH3ImageToVideo: width, height, length, prompt, last_frame
N_SECONDS = "140:133"                # PrimitiveFloat: seconds
N_NOISE = "140:129"                  # RandomNoise: noise_seed
N_FLEX_LORA = "140:134"              # LoraLoaderModelOnly: the 6-step flex LoRA
N_GUIDER = "140:126"                 # BasicGuider: model, conditioning
N_SAMPLER = "140:125"                # SamplerCustomAdvanced: latent_image
N_VAE = "140:119"                    # VAELoader (video)
N_AUDIO_VAE = "140:120"              # VAELoader (audio)
N_AUDIO_DECODE = "140:121"           # VAEDecodeAudio
N_CREATE_VIDEO = "140:130"           # CreateVideo: audio
N_SAVE = "92"                        # SaveVideo: filename_prefix

HEAD = ("How the reference pictures align with the target video \u2014 Picture 1 (from Shot 1) aligns with the "
        "0.00-second mark of the target video.")


def base_graph():
    """The movement graph with its end frame removed: a take from a start frame only."""
    g = comfy.load_graph(config.graph_name("movement"))
    g.pop(N_END_IMAGE, None)
    g[N_I2V]["inputs"].pop("last_frame", None)
    return g


def chain_loras(g, loras):
    """Chain LoRAs ("file.safetensors=0.6") after the flex LoRA."""
    prev = N_FLEX_LORA
    for i, spec in enumerate(loras):
        name, _, w = spec.partition("=")
        nid = f"900{i}"
        g[nid] = {"class_type": "LoraLoaderModelOnly", "_meta": {"title": f"lora {i}"},
                  "inputs": {"lora_name": name, "strength_model": float(w or 0.6), "model": [prev, 0]}}
        prev = nid
    g[N_GUIDER]["inputs"]["model"] = [prev, 0]


def size_for(frames, sizes=((1248, 704), (1024, 576), (896, 512))):
    """The largest of `sizes` that fits the card for this many frames."""
    for w, h in sizes:
        if w * h * frames <= BUDGET:
            return w, h
    raise SystemExit(f"{frames} frames does not fit the card at any size")


def set_shape(g, w, h, seconds=None, seed=None):
    n = g[N_I2V]["inputs"]
    n["width"], n["height"] = w, h
    if seconds is not None:
        g[N_SECONDS]["inputs"]["value"] = seconds
    if seed is not None:
        g[N_NOISE]["inputs"]["noise_seed"] = seed
    return n


def set_start(g, picture, upload_name):
    g[N_START_IMAGE]["inputs"]["image"] = comfy.upload(Path(picture).read_bytes(), upload_name)


def prompt(action, sound="Quiet room tone.", head=HEAD):
    """H3's own prompt layout, the way the workflow's example drives it."""
    return (f"{head}\n\nintegrated_multimodal_description: [Shot 1] {action}\n\n"
            f"overall_soundscape: {sound}\n\nnon_diegetic_music: None.")


def run(g, name, meta, behind=False, out_dir=None):
    """Run a take into <out>/tests (or out_dir). behind=True: one test goes into the queue behind the take that is
    running. Never for a batch: two batches must not interleave."""
    return comfy.run_video(g, name, meta, out_dir or config.get().tests, behind=behind)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["motion", "lipsync"])
    ap.add_argument("name")
    ap.add_argument("start")
    ap.add_argument("action")
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--size", default="")
    ap.add_argument("--line", default="", help="the sung words (measured worse than the voice alone: leave it out)")
    ap.add_argument("--at", type=float, default=0.0, help="lipsync: where the voice starts in the song (seconds)")
    ap.add_argument("--frames", type=int, default=107)
    ap.add_argument("--mode", default="latentlab", choices=["latentlab", "guide"])
    ap.add_argument("--stem", default="vocals", help="which stem file in the stems folder drives the mouth")
    ap.add_argument("--sound", default="Quiet room tone.")
    ap.add_argument("--big", action="store_true", help="allow a take above BUDGET")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from PIL import Image
    start = Path(a.start)
    iw, ih = Image.open(start).size
    if a.size:
        w, h = (int(x) for x in a.size.split("x"))
    else:
        w, h = round(iw / 32) * 32, round(ih / 32) * 32
    nfr = a.frames if a.kind == "lipsync" else int(a.seconds * FPS) + 5
    if w * h * nfr > BUDGET and not a.big:
        sys.exit(f"{w}x{h} x {nfr} frames = {w * h * nfr / 1e6:.0f}M is over the {BUDGET / 1e6:.0f}M budget that fits "
                 f"the card. Use fewer --frames or a smaller --size, or --big to insist.")
    g = base_graph()
    set_start(g, start, f"h3_{a.name}_start.png")
    n = set_shape(g, w, h, seed=a.seed)
    chain_loras(g, a.lora)
    g[N_SAVE]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", a.name)
    meta = {"kind": a.kind, "start": str(start), "size": [w, h], "seed": a.seed, "loras": a.lora}
    if a.kind == "motion":
        g[N_SECONDS]["inputs"]["value"] = a.seconds
        n["prompt"] = prompt(a.action, a.sound)
    else:
        if (a.frames - 5) % 17:
            sys.exit("--frames must be 17k+5 (107, 124, 141, 158 ...)")
        secs = a.frames / FPS
        n["length"] = a.frames
        wav = cfg.comfy_input / f"h3_{a.name}_voice.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.at), "-t", f"{secs:.4f}", "-i",
                        str(cfg.stems / f"{a.stem}.wav"), "-ar", "48000", str(wav)], check=True)
        g["A1"] = {"class_type": "LoadAudio", "inputs": {"audio": wav.name}}
        if a.mode == "latentlab":
            g["A2"] = {"class_type": "MiniMaxH3LatentLabAudioEncode",
                       "inputs": {"audio_vae": [N_AUDIO_VAE, 0], "audio": ["A1", 0], "fit_mode": "crop_or_pad_silence",
                                  "target_av": [N_I2V, 1]}}
            g["A3"] = {"class_type": "MiniMaxH3LatentLabLipSyncSetup",
                       "inputs": {"av_latent": [N_I2V, 1], "audio_latent": ["A2", 0], "fit_mode": "crop_pad",
                                  "alignment": "start", "video_denoise": 1.0, "audio_denoise": 0.0}}
            g[N_SAMPLER]["inputs"]["latent_image"] = ["A3", 0]
        else:
            g["A2"] = {"class_type": "MiniMaxH3AddGuide",
                       "inputs": {"positive": [N_I2V, 0], "latent": [N_I2V, 1], "frame_idx": 0,
                                  "audio_vae": [N_AUDIO_VAE, 0], "audio": ["A1", 0]}}
            g[N_GUIDER]["inputs"]["conditioning"] = ["A2", 0]
        g[N_CREATE_VIDEO]["inputs"]["audio"] = ["A1", 0]     # deliver the song's own vocal, not a decoded copy
        g.pop(N_AUDIO_DECODE, None)
        sung = f", singing: \"{a.line}\"" if a.line else ""
        n["prompt"] = prompt(f"{a.action} The singer sings straight into the lens, keeping eye contact with the "
                             f"viewer{sung}", "A clear singing voice, close and dry.")
        meta.update(line=a.line, at=a.at, frames=a.frames, mode=a.mode, stem=a.stem)
    meta["prompt"] = n["prompt"]
    run(g, a.name, meta)


if __name__ == "__main__":
    main()
