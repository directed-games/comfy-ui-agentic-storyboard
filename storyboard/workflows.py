"""Direct video and TTS workflow catalog, availability checks, and graph binding for comfy-ui-ai-video-3d-workflows.

Reads `pipeline.json["video"]` from the configured workflows directory, validates that every API graph path stays
strictly inside that directory, checks node/model/env availability against a running ComfyUI (supporting both v1
combo lists and v3 IO.Combo), and binds shot assets and parameters onto the workflow's `in_*` / `out_*` titled nodes.
Stdlib only.
"""
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from . import board as bd
from . import models as fm


def is_valid_workflows_dir(workflows_dir):
    if not workflows_dir:
        return False
    p = Path(workflows_dir)
    mf = p / "pipeline.json"
    if not mf.is_file():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    video = data.get("video")
    return isinstance(video, dict) and isinstance(video.get("workflows"), dict)


def _contained_graph_path(workflows_dir, rel_path):
    if not isinstance(rel_path, str) or not rel_path or Path(rel_path).is_absolute():
        raise ValueError(f"workflow api_graph must be a relative path: {rel_path!r}")
    base = Path(workflows_dir).resolve()
    full = (base / rel_path).resolve()
    if not full.is_relative_to(base):
        raise ValueError(f"workflow api_graph escapes workflows directory: {rel_path!r}")
    if not full.is_file():
        raise ValueError(f"workflow api_graph not found: {rel_path!r}")
    return full


def load_manifest(workflows_dir):
    """Load pipeline.json['video'] and enforce relative-path containment for every workflow's api_graph."""
    if not workflows_dir:
        raise ValueError("workflows directory is not configured")
    base = Path(workflows_dir).resolve()
    mf = base / "pipeline.json"
    if not mf.is_file():
        raise ValueError(f"pipeline.json not found in {base}")
    data = json.loads(mf.read_text(encoding="utf-8"))
    video = data.get("video")
    if not isinstance(video, dict) or not isinstance(video.get("workflows"), dict):
        raise ValueError(f"pipeline.json in {base} has no 'video.workflows' catalog")
    workflows = {}
    for wf_id, raw in video["workflows"].items():
        if not isinstance(wf_id, str) or not bd.WORKFLOW_RE.match(wf_id):
            raise ValueError(f"invalid workflow id in manifest: {wf_id!r}")
        if not isinstance(raw, dict):
            raise ValueError(f"workflow {wf_id!r} entry must be an object")
        _contained_graph_path(base, raw.get("api_graph"))
        entry = dict(raw)
        entry["id"] = wf_id
        workflows[wf_id] = entry
    return {
        "version": video.get("version", 1),
        "setup": video.get("setup", ""),
        "workflows": workflows,
    }


def load_graph(workflows_dir, wf_entry):
    """Load a fresh API graph dict for `wf_entry`, enforcing containment inside `workflows_dir`."""
    p = _contained_graph_path(workflows_dir, wf_entry.get("api_graph"))
    return json.loads(p.read_text(encoding="utf-8"))


def audio_duration(path):
    """Return audio duration in seconds using stdlib `wave` for .wav files, falling back to `ffprobe`."""
    p = Path(path)
    if not p.is_file():
        return None
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                rate = w.getframerate()
                if rate > 0:
                    return w.getnframes() / float(rate)
        except (wave.Error, OSError, EOFError):
            pass
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            r = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                val = float(r.stdout.strip())
                if val > 0:
                    return val
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def align_size(width, height, multiple=32):
    m = max(1, int(multiple or 32))
    w = max(m, round(int(width) / m) * m)
    h = max(m, round(int(height) / m) * m)
    return int(w), int(h)


def _aspect_preset(w, h):
    ratio = float(w) / max(1.0, float(h))
    if ratio > 1.35:
        return "16:9 (Widescreen)"
    if ratio < 0.74:
        return "9:16 (Vertical)"
    return "1:1 (Square)"


def _coerce_param(raw, spec):
    ptype = spec.get("type", "str")
    if ptype == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)
    if ptype == "int":
        val = int(round(float(raw)))
        if "min" in spec:
            val = max(int(spec["min"]), val)
        if "max" in spec:
            val = min(int(spec["max"]), val)
        return val
    if ptype == "float":
        val = float(raw)
        if "min" in spec:
            val = max(float(spec["min"]), val)
        if "max" in spec:
            val = min(float(spec["max"]), val)
        return val
    return str(raw)


def _set_param_input(node, key, val):
    inp = node.setdefault("inputs", {})
    if key in inp:
        inp[key] = val
    elif key == "cfg" and "video_cfg" in inp:
        inp["video_cfg"] = val
    elif key == "value" and "steps" in inp:
        inp["steps"] = val
    elif key == "value" and "cfg" in inp:
        inp["cfg"] = val
    elif key == "value" and "text" in inp:
        inp["text"] = val
    else:
        inp[key] = val


def bind_graph(wf_entry, graph, shot, board, assets, seed, params_override=None, prefix="storyboard"):
    """Bind shot assets, metadata, seed, workflow_params overrides, and output prefixes onto a ComfyUI API graph.

    Matches nodes by `_meta.title` across the entire comfy-ui-ai-video-3d-workflows contract:
      in_start_image, in_end_image (falls back to start), in_guide_2/in_guide_3, in_audio,
      in_reference_video / in_pose_video, in_reference_image / in_reference_image_1 / in_reference_image_2,
      in_prompt, in_negative_prompt, in_width / in_height / in_size / in_resolution / in_fps,
      in_seconds / in_speech_seconds, in_audio_section, in_seed, in_latentsync, in_tts,
      manifest `params` overrides, and `out_*` filename prefixes.

    Returns (bound_graph, output_nodes_by_role).
    """
    g = json.loads(json.dumps(graph))
    assets = dict(assets or {})
    limits = wf_entry.get("limits") or {}
    mult = int(limits.get("size_multiple") or 32)
    w, h = align_size(board.get("width") or 1280, board.get("height") or 720, mult)
    fps = int(limits.get("default_fps") or board.get("fps") or 24)
    max_sec = limits.get("max_seconds")
    dur = float(shot.get("duration") or 5.0)
    if max_sec:
        dur = min(dur, float(max_sec))
    speech_sec = float(assets.get("audio_seconds") or dur)
    if max_sec:
        speech_sec = min(speech_sec, float(max_sec))
    prompt = (shot.get("motion_prompt") or shot.get("action") or shot.get("start_frame_prompt") or "").strip()
    start_img = assets.get("start_image")
    end_img = assets.get("end_image") or start_img
    ref_imgs = list(assets.get("reference_images") or [])
    merged_params = {**(shot.get("workflow_params") or {}), **(params_override or {})}
    seed_int = int(seed)

    by_title = {}
    for nid, node in g.items():
        title = (node.get("_meta") or {}).get("title", "")
        if title:
            by_title.setdefault(title, []).append((nid, node))

    for nid, node in g.items():
        title = (node.get("_meta") or {}).get("title", "")
        if not title:
            continue
        inp = node.setdefault("inputs", {})
        ct = node.get("class_type", "")

        if title == "in_start_image" and start_img:
            inp["image"] = start_img
        elif title == "in_end_image" and end_img:
            inp["image"] = end_img
        elif title == "in_guide_2":
            img = assets.get("guide_2") or start_img
            if img:
                inp["image"] = img
        elif title == "in_guide_3":
            img = assets.get("guide_3") or end_img
            if img:
                inp["image"] = img
        elif title == "in_reference_image":
            img = assets.get("reference_image") or (ref_imgs[0] if ref_imgs else start_img)
            if img:
                inp["image"] = img
        elif title == "in_reference_image_1":
            img = ref_imgs[0] if len(ref_imgs) > 0 else start_img
            if img:
                inp["image"] = img
        elif title == "in_reference_image_2":
            img = ref_imgs[1] if len(ref_imgs) > 1 else end_img
            if img:
                inp["image"] = img
        elif title == "in_audio" and assets.get("audio"):
            inp["audio"] = assets["audio"]
        elif title in ("in_reference_video", "in_pose_video") and assets.get("reference_video"):
            inp["file" if "file" in inp else "video"] = assets["reference_video"]
        elif title == "in_prompt" and prompt:
            if "value" in inp:
                inp["value"] = prompt
            elif "prompt" in inp:
                inp["prompt"] = prompt
            elif "text" in inp:
                inp["text"] = prompt
            else:
                inp["value"] = prompt
        elif title == "in_negative_prompt":
            neg = merged_params.get("negative_prompt")
            if isinstance(neg, str) and neg.strip():
                inp["text" if "text" in inp else "value"] = neg.strip()
        elif title == "in_width":
            inp["value"] = w
        elif title == "in_height":
            inp["value"] = h
        elif title == "in_size":
            inp["width"] = w
            inp["height"] = h
        elif title == "in_resolution":
            inp["aspect_ratio"] = _aspect_preset(w, h)
            inp["multiple"] = mult
        elif title == "in_fps":
            inp["value"] = fps
        elif title == "in_seconds":
            inp["value"] = int(round(dur)) if ct == "PrimitiveInt" else round(dur, 3)
        elif title == "in_speech_seconds":
            inp["value"] = round(speech_sec, 3)
        elif title == "in_audio_section" or title.startswith("in_audio_section "):
            inp["start_index"] = round(float(assets.get("audio_start", 0.0)), 3)
            inp["duration"] = round(dur, 3)
        elif title == "in_seed":
            if "noise_seed" in inp:
                inp["noise_seed"] = seed_int
            elif "seed" in inp:
                inp["seed"] = seed_int
            elif "value" in inp:
                inp["value"] = seed_int
        elif title == "in_latentsync":
            if "seed" in inp:
                inp["seed"] = seed_int
        elif title == "in_tts":
            text = (shot.get("dialogue") or shot.get("lyric") or "").strip()
            voice_id = assets.get("voice_id") or ""
            if not text:
                raise ValueError(f"shot {shot.get('id', '?')} has no dialogue text for TTS")
            if not voice_id:
                raise ValueError(f"shot {shot.get('id', '?')} has no speaker voice_id for TTS")
            inp.clear()
            inp.update({
                "text": text,
                "voice_id": voice_id,
                "seed": seed_int,
                "stability": _coerce_param(merged_params.get("stability", 0.5),
                                           {"type": "float", "min": 0.0, "max": 1.0}),
                "similarity_boost": _coerce_param(merged_params.get("similarity_boost", 0.75),
                                                  {"type": "float", "min": 0.0, "max": 1.0}),
                "speed": _coerce_param(merged_params.get("speed", 1.0),
                                       {"type": "float", "min": 0.7, "max": 1.2}),
                "shot_id": "",
            })

    # Apply manifest-defined parameter overrides (skipping empty strings so native defaults stay intact)
    for pname, spec in (wf_entry.get("params") or {}).items():
        if pname not in merged_params or merged_params[pname] is None:
            continue
        raw_val = merged_params[pname]
        if spec.get("type") == "str" and str(raw_val).strip() == "":
            continue
        val = _coerce_param(raw_val, spec)
        target_title = spec.get("title")
        target_input = spec.get("input")
        if not (target_title and target_input):
            continue
        for _, node in by_title.get(target_title, []):
            _set_param_input(node, target_input, val)

    # Map outputs and set prefixes
    outputs_spec = wf_entry.get("outputs") or {}
    primary_title = outputs_spec.get("primary")
    title_to_role = {t: r for r, t in outputs_spec.items()}
    output_nodes = {}
    for nid, node in g.items():
        title = (node.get("_meta") or {}).get("title", "")
        if not title.startswith("out_"):
            continue
        role = title_to_role.get(title)
        if role:
            output_nodes[role] = nid
        inp = node.get("inputs") or {}
        if "filename_prefix" in inp:
            if title == primary_title:
                inp["filename_prefix"] = prefix
            else:
                suffix = title.removeprefix("out_video_").removeprefix("out_")
                inp["filename_prefix"] = f"{prefix}_{suffix}"

    return g, output_nodes


class WorkflowChecker:
    """Availability checker for video & TTS workflows in `workflows_dir`, cached for `ttl` seconds."""

    def __init__(self, comfy_url, workflows_dir, ttl=30):
        self.comfy_url = comfy_url.rstrip("/")
        self.workflows_dir = Path(workflows_dir).resolve() if workflows_dir else None
        self.ttl = ttl
        self._at = 0.0
        self._cache = None
        self.setup_url = ""

    def _fetch_all_info(self, info):
        if "__all__" not in info:
            with urllib.request.urlopen(f"{self.comfy_url}/object_info", timeout=15) as r:
                data = json.loads(r.read())
            info.update(data)
            info["__all__"] = True

    def manifest(self):
        m = load_manifest(self.workflows_dir)
        self.setup_url = m.get("setup", "")
        return m

    def get(self, wf_id):
        m = self.manifest()
        if wf_id not in m["workflows"]:
            raise ValueError(f"unknown workflow {wf_id!r}")
        return m["workflows"][wf_id]

    def check(self, wf_id, entry, info, comfy_err=None):
        reasons = []
        env_key = entry.get("env") or ""
        if env_key and not os.environ.get(env_key):
            reasons.append(f"set {env_key}")
        if comfy_err:
            reasons.insert(0, comfy_err)
            return False, "; ".join(reasons), [], []
        try:
            graph = load_graph(self.workflows_dir, entry)
        except (OSError, ValueError) as e:
            return False, f"graph unreadable: {e}", [], []
        res = fm.inspect_graph(graph, info)
        miss_nodes = res["missing_nodes"]
        miss_models = res["missing_models"]
        if miss_nodes:
            reasons.append("missing nodes: " + ", ".join(miss_nodes))
        if miss_models:
            reasons.append("missing models: " + ", ".join(miss_models))
        ok = not reasons
        return ok, "; ".join(reasons), miss_nodes, miss_models

    def all(self, force=False):
        if not force and self._cache is not None and time.time() - self._at < self.ttl:
            return self._cache
        if not is_valid_workflows_dir(self.workflows_dir):
            self._cache, self._at = [], time.time()
            return []
        m = self.manifest()
        info = {}
        comfy_err = None
        try:
            self._fetch_all_info(info)
        except (urllib.error.URLError, OSError, ValueError):
            comfy_err = "ComfyUI is not reachable"
        out = []
        for wf_id, entry in m["workflows"].items():
            ok, reason, miss_nodes, miss_models = self.check(wf_id, entry, info, comfy_err=comfy_err)
            out.append({
                "id": wf_id,
                "label": entry.get("label", wf_id),
                "category": entry.get("category", "other"),
                "lanes": list(entry.get("lanes") or []),
                "kind": entry.get("kind", "video"),
                "inputs": list(entry.get("inputs") or []),
                "outputs": dict(entry.get("outputs") or {}),
                "limits": dict(entry.get("limits") or {}),
                "vram_family": entry.get("vram_family", ""),
                "est_minutes": entry.get("est_minutes", 0),
                "params": dict(entry.get("params") or {}),
                "env": entry.get("env", ""),
                "available": ok,
                "reason": reason,
                "missing_nodes": miss_nodes,
                "missing_models": miss_models,
            })
        self._cache, self._at = out, time.time()
        return out

    def require(self, wf_ids):
        """Raise ValueError naming the first workflow that is unknown or unavailable."""
        by_id = {w["id"]: w for w in self.all(force=True)}
        for wf_id in wf_ids:
            if wf_id not in by_id:
                raise ValueError(f"unknown workflow {wf_id!r}")
            if not by_id[wf_id]["available"]:
                raise ValueError(f"{by_id[wf_id]['label']} is not available: {by_id[wf_id]['reason']}")
