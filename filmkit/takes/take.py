"""Movement takes on MiniMax H3 + Pika Flex, from each shot's approved/attached start frame, with the action written as
timed beats in H3's own prompt layout - the way the workflow's own example drives it.

  python -m filmkit.takes.take <ID>[,<ID>...] [--seed 7] [--dry] [--no-extra]   render, then add each take to its shot

Why not the board's own render: it sends the motion text raw (no H3 layout, no beats, no motion LoRA) and makes people
drift through an action at half speed. Diffusion models move people slowly, without urgency or emotion, so action is
written as beats with times, and the edit may play the take back faster. Per shot, in film.json "takes":
  secs    how long to render, at least the shot (x speed) + LEAD + TAIL: room at both ends; the cut (edit/cut.py)
          picks the window where the motion is best. Takes always get room at the beginning and the end.
  speed   for action: the beats are written for a longer clip and the edit plays it back faster by this factor
          (undercranking, the old way to make a fight read fast). Stored on the take as `retime`.
  loras   a motion LoRA (people moving with weight, film.json "motion_lora") at ~0.6 for anything with a body in
          motion, ~0.4 for calmer movement; none for lights, screens and still faces.
  beats   what happens, with times in seconds from the first frame ("At about one second ..."). Start with
          "Instantly ..." / "From the first frame ..." for anything that must not wait; end with "The camera is locked
          off." unless the shot moves.
  (a number in "loras" means the motion LoRA, film.json "motion_lora", at that weight; a string is "file=weight")
Shots not in "takes" render their board motion_prompt, secs = shot + 2, no extra LoRA. Shots in "look_shots" (a person
looks into the lens and does one small thing) render the board's wording with no motion LoRA. film.json "style" is the
look sentence every take's prompt starts with; "sound" is H3's soundscape line (it shapes the take's own audio only).

Rules the beats follow (each one cost takes):
- No falling rain in frames or beats: frames are dry (frames/dry.py) and rain goes on as its own layer (layers/rain.py).
  Water an action throws off wet clothes or a helmet is part of the action and stays.
- A torch beam "hitting a face" burns the skin to a flat white shape: say the skin keeps its lines and colour, and keep
  the face in the shadow of a raised hand, lit along one side.
- A start frame that already shows the end of the action gives a take with nothing to do: start before it happens.
- A small light should be described as small ("a small red point of light deep inside the lens"), or the model lights
  the whole object; a drop should be called a drop ("swings down sharply until it hangs straight down").

Control files in the work folder: take_hold.txt (shot ids whose frame is being redone: skipped), take.stop (stop
before the next shot), take_pre_lip.txt (lipsync shots to render first, see takes/lip.py). take_extra.json holds
extra jobs (takes/extras.py) that run before the shots. Refuses while ComfyUI has anything queued (h3.run).
Run takes/gpuwatch.ps1 alongside. LOOK at each take.
"""
import argparse
import datetime as dt
import json
import shutil
import sys

from filmkit import boardio, comfy, config
from filmkit.takes import h3

LEAD, TAIL = 1.5, 1.2
MOTION_LORA = "better_motion_h3_lora_v1_500.safetensors"
STYLE = ("Photorealistic live-action feature film, shot on 35mm film, anamorphic, hard practical light, film grain. "
         "Real people moving with real weight and speed.")
SOUND = "The room."


def style():
    return config.film("style", STYLE) or STYLE


def plan_for(sh):
    """(secs, speed, loras, beats) of a shot: its film.json "takes" entry, else the board's own wording."""
    sid = sh["id"]
    if sid in set(config.film("look_shots", [])):           # a look, not an action: no motion LoRA, the board's wording
        return 3.4, 1.0, [], sh.get("motion_prompt", "")
    t = config.film("takes").get(sid)
    if not t:
        return round(float(sh["duration"]) + 2, 2), 1.0, [], sh.get("motion_prompt", "")
    lora = config.film("motion_lora", MOTION_LORA) or MOTION_LORA
    # a number in "loras" is the motion LoRA at that weight; a string is "file.safetensors=weight"
    loras = [f"{lora}={x}" if isinstance(x, (int, float)) else str(x) for x in t.get("loras", [])]
    return float(t["secs"]), float(t.get("speed", 1.0)), loras, t.get("beats", sh.get("motion_prompt", ""))


def render(sh, seed, dry=False, behind=False):
    cfg = config.get()
    sid = sh["id"]
    secs, speed, loras, beats = plan_for(sh)
    # Room at both ends: H3 spends its first moments waking the still and drifts at the end, so every take gets LEAD
    # before and TAIL after the length the shot uses, and the cut picks the window.
    secs = max(secs, round(float(sh["duration"]) * speed + LEAD + TAIL, 2))
    start = cfg.at_root(sh["start_frame"])
    frames = int(secs * h3.FPS) + 5
    w, h = h3.size_for(frames)
    g = h3.base_graph()
    n = h3.set_shape(g, w, h, seconds=secs, seed=seed)
    h3.chain_loras(g, loras)
    name = f"{sid}_h3_s{seed}"
    g[h3.N_SAVE]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", name)
    n["prompt"] = h3.prompt(f"{style()} The shot begins exactly on Picture 1. {beats}", config.film("sound", SOUND))
    meta = {"shot": sid, "start": str(start), "size": [w, h], "seconds": secs, "retime": speed, "seed": seed,
            "loras": loras, "prompt": n["prompt"]}
    print(f"{sid}: {w}x{h} {secs}s ({frames} fr) speed x{speed} loras {loras}", flush=True)
    if dry:
        print(n["prompt"][:900])
        return None
    h3.set_start(g, start, f"take_{sid}_start.png")
    out = h3.run(g, name, meta, behind=behind)
    if not out:
        return None
    cfg.takes.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = cfg.takes / f"{sid}_h3beats_s{seed}_{stamp}.mp4"
    shutil.copyfile(out, dst)
    made = json.loads(out.with_suffix(".json").read_text(encoding="utf-8")).get("seconds_to_make")

    def add(b):
        s = next(x for x in b["shots"] if x["id"] == sid)
        s.setdefault("takes", []).append({
            "path": cfg.rel(dst), "label": f"h3 beats s{seed}" + (f" x{speed}" if speed != 1 else ""),
            "workflow": config.graph_name("movement"), "seed": seed, "seconds": made, "stage": "final",
            "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "params": {"beats": beats, "loras": loras, "render_seconds": secs, "retime": speed}})
    boardio.edit(add)
    print(sid, "take added:", dst.name, flush=True)
    return dst


def extra_file():
    return config.get().work / "take_extra.json"


def extra_jobs():
    f = extra_file()
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []


def render_extra(job, seed, behind=False):
    """A take that is not a board shot's own: a layer of a composite (a clean plate, a figure to cut out) or a
    candidate picture. job = {name, start (path from the root), secs, beats, loras?, sound?, size?, guides?}. Written
    to takes/extra/<name>_s<seed>_<time>.mp4; the board is not touched."""
    cfg = config.get()
    secs = float(job["secs"])
    frames = int(secs * h3.FPS) + 5
    w, h = job.get("size") or h3.size_for(frames)        # "size": a small picture for footage shown on a screen in shot
    g = h3.base_graph()
    n = h3.set_shape(g, w, h, seconds=secs, seed=seed)
    h3.chain_loras(g, job.get("loras", []))
    name = f"{job['name']}_h3_s{seed}"
    g[h3.N_SAVE]["inputs"]["filename_prefix"] = cfg.comfy_prefix("tests", name)
    # keyframes: job["guides"] = [[picture, seconds], ...], each anchored at its moment with MiniMaxH3AddGuide on the
    # same model. Blocking: the action happens WHEN we say, not when H3 gets round to it.
    head = h3.HEAD
    guides = job.get("guides") or []
    if guides:
        marks = ["Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video"]
        prev = [h3.N_I2V, 0]
        for k, (pic, at) in enumerate(guides, start=2):
            g[f"kg{k}"] = {"class_type": "LoadImage", "inputs": {"image": comfy.upload(
                cfg.at_root(pic).read_bytes(), f"take_x_{job['name']}_k{k}.png")}}
            g[f"ks{k}"] = {"class_type": "ImageScale", "inputs": {"image": [f"kg{k}", 0], "upscale_method": "lanczos",
                                                                  "width": w, "height": h, "crop": "center"}}
            g[f"ag{k}"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
                "positive": prev, "latent": [h3.N_I2V, 1], "vae": [h3.N_VAE, 0], "audio_vae": [h3.N_AUDIO_VAE, 0],
                "image": [f"ks{k}", 0], "frame_idx": int(round(float(at) * h3.FPS))}}
            prev = [f"ag{k}", 0]
            marks.append(f"Picture {k} (from Shot 1) aligns with the {float(at):.2f}-second mark of the target video")
        g[h3.N_GUIDER]["inputs"]["conditioning"] = prev
        head = "How the reference pictures align with the target video \u2014 " + "; ".join(marks) + "."
    n["prompt"] = h3.prompt(f"{style()} The shot begins exactly on Picture 1. {job['beats']}",
                            job.get("sound", SOUND), head=head)
    start = cfg.at_root(job["start"])
    meta = {"extra": job["name"], "start": str(start), "size": [w, h], "seconds": secs, "seed": seed,
            "loras": job.get("loras", []), "prompt": n["prompt"]}
    print(f"extra {job['name']}: {w}x{h} {secs}s ({frames} fr)", flush=True)
    h3.set_start(g, start, f"take_x_{job['name']}_start.png")
    out = h3.run(g, name, meta, behind=behind)
    if not out:
        return None
    d = cfg.extra_takes
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{job['name']}_s{seed}_{dt.datetime.now():%Y%m%d_%H%M%S}.mp4"
    shutil.copyfile(out, dst)
    print("extra take:", dst.name, flush=True)
    return dst


def run_extras(seed):
    """Run take_extra.json's jobs that have no take yet (first in a batch: the director's open notes go first)."""
    d = config.get().extra_takes
    for job in extra_jobs():
        if list(d.glob(f"{job['name']}_s{job.get('seed', seed)}_*.mp4")):
            continue
        try:                                             # a refused graph must not end the batch
            render_extra(job, job.get("seed", seed))
        except Exception as e:
            print("extra", job["name"], "FAILED:", str(e)[:400], flush=True)


def pre_lip(seed):
    """Lipsync shots whose frame changed while a batch was running (take_pre_lip.txt), rendered before the takes."""
    pre = config.get().work / "take_pre_lip.txt"
    if not pre.is_file():
        return
    ids = ",".join(pre.read_text().split())
    pre.rename(pre.with_suffix(".started"))
    if ids:
        print("lipsync first:", ids, flush=True)
        config.run_tool("takes.lip", [ids, "--seed", seed])
        comfy.free_when_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry", action="store_true", help="print the plan and prompt, render nothing")
    ap.add_argument("--no-extra", action="store_true", help="skip take_extra.json")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    shots = boardio.by_id(boardio.load_checked()[0])
    hold_f = cfg.work / "take_hold.txt"
    hold = set(hold_f.read_text().split()) if hold_f.is_file() else set()
    if not a.dry and not a.no_extra:
        pre_lip(a.seed)
        run_extras(a.seed)
    for sid in boardio.ids(a.ids):
        if (cfg.work / "take.stop").is_file():
            print("take.stop: stopping before", sid)
            break
        if sid not in shots:
            print(sid, "is not on the board")
            continue
        now = boardio.by_id().get(sid, shots[sid])           # picked meanwhile? a fresh read
        sh = dict(shots[sid], status=now.get("status"), start_frame=now.get("start_frame"))
        if sid in hold:
            print(sid, "on hold (take_hold.txt): its frame is being redone")
            continue
        if boardio.is_picked(sh):
            print(sid, "is picked: never re-rendered")
            continue
        if not sh.get("start_frame"):
            print(sid, "has no start frame yet")
            continue
        render(sh, a.seed, a.dry)


if __name__ == "__main__":
    sys.exit(main())
