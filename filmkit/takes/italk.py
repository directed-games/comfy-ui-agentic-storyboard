"""A lipsync take from InfiniteTalk (Wan 2.1 image-to-video with the audio-driven patch; ComfyUI's own nodes), as a
second opinion on the H3 and LTX takes: does the mouth FOLLOW the voice better? Made when a SyncNet pass over the
whole film (measure/syncfilm_sn.py) scored several sung shots as not following their voice.

  python -m filmkit.takes.italk <ID> [--seed 7] [--size 832x480] [--lead 0.32] [--steps 6] [--shift 8]
                                [--audio-scale 1.0] [--name X] [--prompt "..."] [--frame <picture>] [--behind]

The shot's own start frame and isolated voice (the board's `start_frame` and `audio`), the voice padded with --lead
seconds of silence. Wan runs at 25 fps and InfiniteTalk in 81-frame windows: a line longer than one window is made in
windows that carry the last 9 frames over. The take lands in <out>/tests/<name>.mp4 at 25 fps with its voice (the
board is not touched). Nothing here is the film until a take is chosen by eye.

The model files are the ones ComfyUI's InfiniteTalk example uses (constants below); change them there if yours differ.
"""
import argparse
import math
import subprocess
from pathlib import Path

from filmkit import boardio, comfy, config

UNET = "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors"
DISTILL_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
CLIP_VISION = "clip_vision_h.safetensors"
AUDIO_ENCODER = "wav2vec2-chinese-base_fp16.safetensors"
PATCH = "wan2.1_infiniteTalk_multi_fp16.safetensors"
NEG = ("bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
       "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
       "drawn hands, "
       "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, "
       "cartoon, anime")


def build(prompt, image, audio, w, h, nwin, win, carry, a):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": DISTILL_LORA, "strength_model": 1.0,
                                                              "model": ["1", 0]}},
        "3": {"class_type": "ModelSamplingSD3", "inputs": {"shift": a.shift, "model": ["2", 0]}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "wan", "device": "default"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["4", 0]}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "8": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}},
        "9": {"class_type": "LoadImage", "inputs": {"image": image}},
        "10": {"class_type": "ImageScale", "inputs": {"image": ["9", 0], "upscale_method": "lanczos", "width": w,
                                                      "height": h, "crop": "center"}},
        "11": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["8", 0], "image": ["10", 0],
                                                            "crop": "none"}},
        "12": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "13": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": AUDIO_ENCODER}},
        "14": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["13", 0], "audio": ["12", 0]}},
        "15": {"class_type": "ModelPatchLoader", "inputs": {"name": PATCH}},
    }
    images = None
    for k in range(nwin):
        n = 20 + k * 10
        ins = {"mode": "single_speaker", "model": ["3", 0], "model_patch": ["15", 0], "positive": ["5", 0],
               "negative": ["6", 0], "vae": ["7", 0], "width": w, "height": h, "length": win,
               "audio_encoder_output_1": ["14", 0], "motion_frame_count": carry, "audio_scale": a.audio_scale,
               "clip_vision_output": ["11", 0], "start_image": ["10", 0]}
        if images:
            ins["previous_frames"] = images
        g[str(n)] = {"class_type": "WanInfiniteTalkToVideo", "inputs": ins}
        g[str(n + 1)] = {"class_type": "KSampler", "inputs": {
            "seed": a.seed + k, "steps": a.steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "denoise": 1.0, "model": [str(n), 0], "positive": [str(n), 1], "negative": [str(n), 2],
            "latent_image": [str(n), 3]}}
        g[str(n + 2)] = {"class_type": "VAEDecode", "inputs": {"samples": [str(n + 1), 0], "vae": ["7", 0]}}
        if images:
            g[str(n + 3)] = {"class_type": "ImageFromBatch", "inputs": {"image": [str(n + 2), 0],
                                                                        "batch_index": [str(n), 4], "length": 4096}}
            g[str(n + 4)] = {"class_type": "ImageBatch", "inputs": {"image1": images, "image2": [str(n + 3), 0]}}
            images = [str(n + 4), 0]
        else:
            images = [str(n + 2), 0]
    g["90"] = {"class_type": "CreateVideo", "inputs": {"fps": 25, "bit_depth": "auto", "color_space": "sRGB",
                                                       "chroma_subsampling": "auto", "codec": "none", "images": images,
                                                       "audio": ["12", 0]}}
    g["92"] = {"class_type": "SaveVideo", "inputs": {
        "filename_prefix": "", "format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode",
        "format.codec.encoding.crf": 15, "codec": "auto", "video": ["90", 0]}}
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sid")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", default="832x480")
    ap.add_argument("--lead", type=float, default=0.32, help="seconds of silence before the voice")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--audio-scale", type=float, default=1.0)
    ap.add_argument("--name")
    ap.add_argument("--prompt", help="default: the shot's motion_prompt")
    ap.add_argument("--frame", help="default: the shot's start_frame")
    ap.add_argument("--behind", action="store_true", help="queue behind what ComfyUI is doing")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    s = boardio.shot(a.sid)
    w, h = (int(v) for v in a.size.split("x"))
    t0, t1 = boardio.span(s)
    total = a.lead + (t1 - t0) + 0.3
    win, carry = 81, 9
    nwin = 1 if total * 25 <= win else 1 + math.ceil((total * 25 - win) / (win - carry))
    frames = win + (nwin - 1) * (win - carry)
    name = a.name or f"italk_{a.sid}_s{a.seed}"
    wav = cfg.comfy_input / "filmkit_italk" / f"{name}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cfg.at_root(s["audio"])), "-af",
                    f"adelay={round(a.lead * 1000)}:all=1,apad=whole_dur={frames / 25 + 0.2:.3f}", "-ar", "48000",
                    "-ac", "1", str(wav)], check=True)
    frame = Path(a.frame) if a.frame else cfg.at_root(s["start_frame"])
    prompt = a.prompt or s["motion_prompt"]
    image = comfy.upload(frame.read_bytes(), f"italk_{name}_start{frame.suffix or '.png'}")
    g = build(prompt, image, f"filmkit_italk/{wav.name}", w, h, nwin, win, carry, a)
    g["92"]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", name)
    meta = {"shot": a.sid, "model": "wan2.1 i2v 480p + infinitetalk (multi patch, single speaker) + lightx2v",
            "seed": a.seed, "size": a.size, "lead": a.lead, "windows": nwin, "frames": frames, "steps": a.steps,
            "shift": a.shift, "audio_scale": a.audio_scale, "frame": str(frame), "prompt": prompt}
    print(f"{name}: {nwin} window(s), {frames} frames at 25 fps ({frames / 25:.2f} s), {a.size}", flush=True)
    comfy.run_video(g, name, meta, cfg.tests, behind=a.behind)


if __name__ == "__main__":
    main()
