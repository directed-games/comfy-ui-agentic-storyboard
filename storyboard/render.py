"""Direct video rendering, ElevenLabs v4 TTS generation, and ffmpeg cut assembly.

All renders run directly against ComfyUI using API graphs from `comfy-ui-ai-video-3d-workflows` (via `workflows.py`),
saving outputs inside the board's own folder (`takes/`, `audio/`, `renders/`) and atomically updating
`storyboard.json`. Stdlib only (plus `ffmpeg` on PATH when cutting board audio or assembling cuts).
"""
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from . import board as bd
from . import frames as fr
from . import packs as pk
from . import workflows as wf

SECONDARY_SUFFIX = {
    "stage_a": "stageA",
    "compare": "compare",
    "global_preview": "global_preview",
    "lightball": "lightball",
}


def speaker_voice_id(cfg, board, shot):
    """Resolve a shot's speaker voice_id from board characters or the character's pack."""
    spk = shot.get("speaker")
    if not spk:
        return None
    char = next((c for c in board.get("characters", []) if c.get("id") == spk), None)
    if not char:
        return None
    if char.get("voice_id"):
        return char["voice_id"]
    if char.get("pack"):
        pack = pk.load(cfg, char["pack"])
        if pack and pack.get("voice_id"):
            return pack["voice_id"]
    return None


def _require_path(cfg, rel, label):
    p = cfg.resolve(rel) if rel else None
    if not p or not p.is_file():
        raise ValueError(f"missing {label}: {rel or '(not set)'}")
    return p


def _cut_board_audio(track_path, t0, t1, dst_wav):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to cut the board audio track for this shot")
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-ss", f"{float(t0):.3f}", "-to", f"{float(t1):.3f}",
         "-i", str(track_path), "-ar", "48000", "-ac", "2", str(dst_wav)],
        check=True,
    )
    return dst_wav


def _has_audio_stream(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    r = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    return r.returncode == 0 and bool(r.stdout.strip())


def _safe_child(parent_dir, filename):
    base = parent_dir.resolve()
    out = (base / filename).resolve()
    if not out.is_relative_to(base):
        raise ValueError(f"output path {filename!r} escapes {base}")
    return out


def render_shots(cfg, name, shot_ids, seeds, workflow_override=None, params_override=None,
                 unload_between=True, log=print, comfy=None, checker=None):
    """Render one or more storyboard shots directly through ComfyUI using comfy-ui-ai-video-3d-workflows.

    Saves `<board>/takes/<shot>_<wf>_s<seed>_<ts>.mp4`, a `.json` sidecar, and any secondary outputs (`_stageA`,
    `_compare`, etc.), then atomically reloads `storyboard.json` and appends each take to `shot["takes"]`.
    """
    if not cfg.workflows_dir or not wf.is_valid_workflows_dir(cfg.workflows_dir):
        raise ValueError("video workflows directory is not configured (set --workflows or STORYBOARD_WORKFLOWS)")
    manifest = wf.load_manifest(cfg.workflows_dir)["workflows"]
    b, _ = bd.load(cfg, name, check=True)
    by_id = {s["id"]: s for s in b["shots"]}
    want_ids = list(shot_ids) if shot_ids else [s["id"] for s in b["shots"] if s.get("workflow")]
    if not want_ids:
        raise ValueError("no shots selected to render")
    shots = []
    for sid in want_ids:
        if sid not in by_id:
            raise ValueError(f"no shot {sid!r}")
        shots.append(by_id[sid])
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("at least one seed is required")

    wf_picks = {}
    for s in shots:
        wf_id = workflow_override or s.get("workflow")
        if not wf_id:
            raise ValueError(f"shot {s['id']} has no workflow set")
        if wf_id not in manifest:
            raise ValueError(f"unknown workflow {wf_id!r} on shot {s['id']}")
        wf_picks[s["id"]] = wf_id

    chk = checker or wf.WorkflowChecker(cfg.comfy_url, cfg.workflows_dir, ttl=0)
    chk.require(sorted(set(wf_picks.values())))

    # Preflight required assets for every shot before running GPU work
    track_rel = (b.get("audio") or {}).get("file")
    track_path = cfg.resolve(track_rel) if track_rel else None
    for s in shots:
        entry = manifest[wf_picks[s["id"]]]
        req_inputs = [x for x in (entry.get("inputs") or []) if not x.endswith("?")]
        if "start_frame" in req_inputs:
            _require_path(cfg, s.get("start_frame"), f"{s['id']} start_frame")
        if "audio" in req_inputs:
            if s.get("audio"):
                _require_path(cfg, s.get("audio"), f"{s['id']} audio")
            elif not (track_path and track_path.is_file()):
                raise ValueError(f"shot {s['id']} needs audio (shot audio or board track) for {entry['id']}")
        if "reference_video" in req_inputs:
            ref_rel = s.get("reference_video")
            if not ref_rel and entry.get("category") == "look":
                takes = s.get("takes") or []
                ref_rel = s.get("pick") or (takes[-1]["path"] if takes else None)
            _require_path(cfg, ref_rel, f"{s['id']} reference_video")

    client = comfy or fr.Comfy(cfg.comfy_url, timeout=3600)
    timings_map = {s["id"]: t for s, t in zip(b["shots"], bd.timings(b))}
    takes_dir = cfg.board_dir(name) / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    uploaded = {}
    made = []
    last_vram = None
    total = len(shots) * len(seed_list)
    step = 0

    def upload_once(local_path, tag):
        key = str(Path(local_path).resolve())
        if key not in uploaded:
            p = Path(local_path)
            up_name = f"{name}_{tag}_{len(uploaded)}{p.suffix.lower() or '.bin'}"
            uploaded[key] = client.upload(p.read_bytes(), up_name)
        return uploaded[key]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for s in shots:
            wf_id = wf_picks[s["id"]]
            entry = manifest[wf_id]
            vram = entry.get("vram_family") or ""
            if unload_between and last_vram and vram and vram != last_vram:
                log(f"VRAM family change ({last_vram} -> {vram}): freeing ComfyUI memory...")
                try:
                    client.free_memory()
                except Exception as e:
                    log(f"note: could not free ComfyUI memory ({e})")
            if vram:
                last_vram = vram

            assets = {}
            if s.get("start_frame"):
                sf = cfg.resolve(s["start_frame"])
                if sf and sf.is_file():
                    assets["start_image"] = upload_once(sf, f"{s['id']}_start")
            if s.get("end_frame"):
                ef = cfg.resolve(s["end_frame"])
                if ef and ef.is_file():
                    assets["end_image"] = upload_once(ef, f"{s['id']}_end")
            if "audio" in [x.rstrip("?") for x in (entry.get("inputs") or [])]:
                if s.get("audio"):
                    af = cfg.resolve(s["audio"])
                else:
                    t0, t1 = timings_map[s["id"]]
                    af = _cut_board_audio(track_path, t0, t1, tmp / f"{s['id']}_cut.wav")
                if af and af.is_file():
                    assets["audio"] = upload_once(af, f"{s['id']}_audio")
                    dur_a = wf.audio_duration(af)
                    if dur_a:
                        assets["audio_seconds"] = dur_a
                    assets["audio_start"] = 0.0
            if "reference_video" in [x.rstrip("?") for x in (entry.get("inputs") or [])]:
                ref_rel = s.get("reference_video")
                if not ref_rel and entry.get("category") == "look":
                    takes = s.get("takes") or []
                    ref_rel = s.get("pick") or (takes[-1]["path"] if takes else None)
                rf = cfg.resolve(ref_rel) if ref_rel else None
                if rf and rf.is_file():
                    assets["reference_video"] = upload_once(rf, f"{s['id']}_ref")

            # Pack reference images for multi-ref video workflows (e.g. ref2va-minimax-h3)
            ref_imgs = []
            if assets.get("start_image"):
                ref_imgs.append(assets["start_image"])
            if assets.get("end_image"):
                ref_imgs.append(assets["end_image"])
            if ref_imgs:
                assets["reference_images"] = ref_imgs

            for seed in seed_list:
                step += 1
                log(f"PROGRESS {step}/{total} {s['id']} {wf_id} seed={seed}")
                ts = time.strftime("%Y%m%d_%H%M%S")
                prefix = f"storyboards/{name}/{s['id']}_{wf_id}_s{seed}"
                raw_graph = wf.load_graph(cfg.workflows_dir, entry)
                bound, out_map = wf.bind_graph(entry, raw_graph, s, b, assets, seed,
                                               params_override=params_override, prefix=prefix)
                target_nodes = set(out_map.values()) if out_map else None
                outs, elapsed = client.run(bound, output_nodes=target_nodes, timeout=3600)
                by_node = {}
                for item in outs:
                    by_node.setdefault(item["node_id"], []).append(item)

                primary_nid = out_map.get("primary")
                primary_item = (by_node.get(primary_nid) or [None])[0] if primary_nid else (outs[0] if outs else None)
                if not primary_item:
                    raise RuntimeError(f"{wf_id} finished without primary output for {s['id']}")

                ext = Path(primary_item.get("filename") or "").suffix.lower() or ".mp4"
                primary_file = _safe_child(takes_dir, f"{s['id']}_{wf_id}_s{seed}_{ts}{ext}")
                primary_file.write_bytes(primary_item["data"])
                rel_primary = cfg.rel(primary_file)

                saved_outputs = {"primary": rel_primary}
                for role, nid in out_map.items():
                    if role == "primary":
                        continue
                    sec_item = (by_node.get(nid) or [None])[0]
                    if not sec_item:
                        continue
                    sext = Path(sec_item.get("filename") or "").suffix.lower() or ".mp4"
                    suf = SECONDARY_SUFFIX.get(role, role)
                    sec_file = _safe_child(takes_dir, f"{s['id']}_{wf_id}_s{seed}_{ts}_{suf}{sext}")
                    sec_file.write_bytes(sec_item["data"])
                    saved_outputs[role] = cfg.rel(sec_file)

                effective_params = {**(s.get("workflow_params") or {}), **(params_override or {})}
                created = time.strftime("%Y-%m-%d %H:%M")
                sidecar = {
                    "shot": s["id"],
                    "workflow": wf_id,
                    "seed": seed,
                    "seconds": round(elapsed, 1),
                    "created": created,
                    "params": effective_params,
                    "outputs": saved_outputs,
                }
                primary_file.with_suffix(".json").write_text(json.dumps(sidecar, indent=1, ensure_ascii=False),
                                                             encoding="utf-8")

                b_now, _ = bd.load(cfg, name)
                for sh in b_now["shots"]:
                    if sh["id"] == s["id"]:
                        take = {
                            "path": rel_primary,
                            "label": f"{wf_id} s{seed}",
                            "workflow": wf_id,
                            "seed": seed,
                            "seconds": round(elapsed, 1),
                            "stage": "final",
                            "created": created,
                        }
                        if effective_params:
                            take["params"] = effective_params
                        sh.setdefault("takes", []).append(take)
                        if sh.get("status", "draft") != "picked":
                            sh["status"] = "rendered"
                        break
                bd.save(cfg, name, b_now)
                made.append(rel_primary)
                log(f"[{step}/{total}] {s['id']}: {primary_file.name} ({wf_id}, seed {seed}, {elapsed:.0f}s)")
    return made


def generate_tts(cfg, name, shot_ids=None, seed=1, params_override=None, fit_duration=False,
                 log=print, comfy=None, checker=None):
    """Generate ElevenLabs v4 TTS audio via ComfyUI for dialogue shots and save into `<board>/audio/`."""
    if not cfg.workflows_dir or not wf.is_valid_workflows_dir(cfg.workflows_dir):
        raise ValueError("video workflows directory is not configured (set --workflows or STORYBOARD_WORKFLOWS)")
    manifest = wf.load_manifest(cfg.workflows_dir)["workflows"]
    if "tts-elevenlabs-v4" not in manifest:
        raise ValueError("tts-elevenlabs-v4 is not in pipeline.json")
    entry = manifest["tts-elevenlabs-v4"]
    chk = checker or wf.WorkflowChecker(cfg.comfy_url, cfg.workflows_dir, ttl=0)
    chk.require(["tts-elevenlabs-v4"])

    b, _ = bd.load(cfg, name, check=True)
    by_id = {s["id"]: s for s in b["shots"]}
    explicit = bool(shot_ids)
    candidates = [by_id[sid] for sid in shot_ids if sid in by_id] if explicit else list(b["shots"])
    if explicit:
        missing = [sid for sid in shot_ids if sid not in by_id]
        if missing:
            raise ValueError(f"no shot {missing[0]!r}")

    todo = []
    for s in candidates:
        text = (s.get("dialogue") or "").strip()
        vid = speaker_voice_id(cfg, b, s)
        if not text or not vid:
            if explicit:
                why = "no dialogue text" if not text else f"speaker {s.get('speaker')!r} has no voice_id"
                raise ValueError(f"shot {s['id']}: {why}")
            continue
        todo.append((s, vid))
    if not todo:
        raise ValueError("no shots with both dialogue and a speaker voice_id")

    client = comfy or fr.Comfy(cfg.comfy_url, timeout=600)
    audio_dir = cfg.board_dir(name) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    made = []
    total = len(todo)
    for i, (s, vid) in enumerate(todo, start=1):
        log(f"PROGRESS {i}/{total} {s['id']} tts-elevenlabs-v4 seed={seed}")
        raw_graph = wf.load_graph(cfg.workflows_dir, entry)
        bound, out_map = wf.bind_graph(entry, raw_graph, s, b, {"voice_id": vid}, int(seed),
                                       params_override=params_override, prefix=f"storyboards/{name}/{s['id']}_tts")
        target_nodes = set(out_map.values()) if out_map else None
        outs, elapsed = client.run(bound, output_nodes=target_nodes, timeout=600)
        aud = next((o for o in outs if o["kind"] == "audio"), outs[0] if outs else None)
        if not aud:
            raise RuntimeError(f"tts-elevenlabs-v4 finished without audio output for {s['id']}")
        ts = time.strftime("%Y%m%d_%H%M%S")
        ext = Path(aud.get("filename") or "").suffix.lower() or ".wav"
        out_file = _safe_child(audio_dir, f"{s['id']}_tts_{ts}{ext}")
        out_file.write_bytes(aud["data"])
        dur = wf.audio_duration(out_file)
        rel_audio = cfg.rel(out_file)

        b_now, _ = bd.load(cfg, name)
        for sh in b_now["shots"]:
            if sh["id"] == s["id"]:
                sh["audio"] = rel_audio
                if fit_duration and dur:
                    sh["duration"] = round(dur + 0.2, 3)
                break
        bd.save(cfg, name, b_now)
        made.append(rel_audio)
        dur_txt = f"{dur:.2f}s, " if dur else ""
        log(f"[{i}/{total}] {s['id']}: {out_file.name} ({dur_txt}{elapsed:.1f}s)")
    return made


def assemble(cfg, name, out_path=None, fallback_frames=True, picked_only=False, log=print):
    """Stitch picked/latest video takes (or held still frames) + audio via ffmpeg into a cut MP4 and set board['reel']."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to assemble a cut")
    b, _ = bd.load(cfg, name, check=True)
    if not b["shots"]:
        raise ValueError("board has no shots to assemble")
    w = max(16, int(b.get("width") or 1280) // 2 * 2)
    h = max(16, int(b.get("height") or 720) // 2 * 2)
    fps = int(b.get("fps") or 24)
    track_rel = (b.get("audio") or {}).get("file")
    track_path = cfg.resolve(track_rel) if track_rel else None

    renders_dir = cfg.board_dir(name) / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    if out_path:
        out = Path(out_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out = _safe_child(renders_dir, f"{name}_cut_{ts}.mp4")

    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}"
    segments = []
    total = len(b["shots"])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, (s, (t0, t1)) in enumerate(zip(b["shots"], bd.timings(b)), start=1):
            dur = max(0.1, float(s.get("duration") or 2.0))
            vid_path = None
            img_path = None
            if s.get("pick"):
                p = cfg.resolve(s["pick"])
                if p and p.is_file():
                    vid_path = p
            if not vid_path and not picked_only:
                for t in reversed(s.get("takes") or []):
                    p = cfg.resolve(t.get("path"))
                    if p and p.is_file():
                        vid_path = p
                        break
            if not vid_path and fallback_frames and s.get("start_frame"):
                p = cfg.resolve(s["start_frame"])
                if p and p.is_file():
                    img_path = p
            if not vid_path and not img_path:
                log(f"skip {s['id']} (no take or frame)")
                continue

            log(f"PROGRESS {idx}/{total} {s['id']} assemble")
            seg = tmp / f"seg_{idx:04d}.mp4"
            shot_audio = cfg.resolve(s["audio"]) if s.get("audio") else None
            if shot_audio and not shot_audio.is_file():
                shot_audio = None

            cmd = [ffmpeg, "-v", "error", "-y"]
            if vid_path:
                cmd += ["-i", str(vid_path)]
                if shot_audio:
                    cmd += ["-i", str(shot_audio), "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]
                elif track_path and track_path.is_file():
                    cmd += ["-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(track_path),
                            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]
                elif _has_audio_stream(vid_path):
                    cmd += ["-map", "0:v:0", "-map", "0:a:0", "-t", f"{dur:.3f}"]
                else:
                    cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]
            else:
                cmd += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(img_path)]
                if shot_audio:
                    cmd += ["-i", str(shot_audio), "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]
                elif track_path and track_path.is_file():
                    cmd += ["-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(track_path),
                            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]
                else:
                    cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}"]

            cmd += ["-vf", vf, "-af", "apad", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest", str(seg)]
            subprocess.run(cmd, check=True)
            segments.append(seg)

        if not segments:
            raise ValueError("no shots with takes or frames to assemble")
        concat_file = tmp / "concat.txt"
        concat_lines = [f"file '{s.as_posix()}'" for s in segments]
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
             "-c", "copy", str(out)],
            check=True,
        )

    rel_out = None
    if out.is_relative_to(cfg.root):
        rel_out = cfg.rel(out)
        b_now, _ = bd.load(cfg, name)
        b_now["reel"] = rel_out
        bd.save(cfg, name, b_now)
    log(f"assembled {len(segments)} shot(s) -> {out.name}")
    return rel_out or str(out)
