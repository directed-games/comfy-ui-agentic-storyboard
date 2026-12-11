"""Frame generation through a running ComfyUI (HTTP API only: POST /prompt, GET /history, GET /view).

The graphs come from the frame models (models.py). Any other text-to-image graph works too: export it from ComfyUI
with "Export (API)" and put these placeholders in its widget values: "{{prompt}}", "{{seed}}", "{{width}}",
"{{height}}" (numbers may be written as the bare strings). The first saved output image is used.
"""
import hashlib
import json
import mimetypes
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

SKETCH = ("Rough storyboard sketch, black pencil and grey marker on white paper, loose confident lines, simple shading, "
          "one single hand-drawn film storyboard panel filling the image, not a comic page, no text. ")
NO_TEXT = " No words, no letters, no labels, no captions."


def _unname(text, board):
    # one pass per character, so a description that contains the name ("a prospector, ...") is not replaced again
    for c in board.get("characters", []):
        short = (c.get("desc") or "").split(",")[0].strip() or "a person"
        names = "|".join(re.escape(n) for n in sorted({c["id"], c["id"].capitalize(), c["id"].lower()}, key=len, reverse=True))
        text = re.sub(rf"\b(?:{names})\b", lambda m: short, text)
    return text


def frame_prompt(board, shot, style, blocks=None):
    """Image prompt for a shot's start frame.

    Names, ids and lens/move words are kept out on purpose: image models draw them as text (a "KADE" title, "Push in
    24mm" notes). Characters appear as their description, framing as shot size + angle. A start frame is one moment:
    when the shot has beats it shows the first beat (an action text like "stands, then drops" otherwise gets drawn as
    two figures), with the number of people stated. A shot's own start_frame_prompt wins over all of this.
    `blocks` ({character id: text}, from character packs) replaces those characters' descriptions in photo frames.
    """
    if shot.get("start_frame_prompt"):
        base = shot["start_frame_prompt"]
    else:
        ids = shot.get("characters", [])
        chars = [c for c in board.get("characters", []) if c["id"] in ids]
        blocks = blocks if style != "sketch" else None
        people = "; ".join(f"{(c.get('desc') or '').split(',')[0].strip() or 'a person'}: "
                           f"{(blocks or {}).get(c['id']) or c.get('desc')}"
                           for c in chars if (blocks or {}).get(c["id"]) or (c.get("desc") and "," in c["desc"]))
        cam = shot.get("cam") or {}
        framing = " ".join(x for x in (cam.get("size"), cam.get("angle") and cam["angle"].lower()) if x)
        beats = shot.get("beats") or []
        if beats:
            where = shot.get("location") or ""
            count = {0: "No people.", 1: "Exactly one person in the frame."}.get(len(chars), f"Exactly {len(chars)} people in the frame.")
            moment = _unname(beats[0].get("action", ""), board)
            # the opening of the action text, cut before the sequence ("..., then suddenly drops"): one moment only
            setting = re.split(r",? (?:then|and then|before|until)\b", (shot.get("action") or "").split(".")[0])[0]
            setting = _unname(setting, board)
            base = (f"{framing} view. " if framing else "") + f"A single moment: {moment}. Setting: {setting}" +                    (f" ({where.lower()})" if where else "") + f". {count}" + (f" ({people})" if people else "")
        else:
            action = _unname(shot.get("action") or "", board)
            base = (f"{framing} view. " if framing else "") + action + (f" ({people})" if people else "")
    if style == "sketch":
        return SKETCH + base + NO_TEXT
    return f"{base} {board.get('look') or ''}".strip() + NO_TEXT


END_KEEP = ("Keep the same people, faces, hair, clothes, lighting, lens, camera position and setting as the first "
            "reference image; change only the pose, position and expression this moment needs.")


def end_prompt(board, shot, blocks=None):
    """Prompt for a shot's end frame, made as an edit of its start frame (the first reference image): the shot's own
    end_frame_prompt, else its last beat, else its action, as the moment at the end of the shot."""
    if shot.get("end_frame_prompt"):
        moment = shot["end_frame_prompt"]
    else:
        beats = shot.get("beats") or []
        moment = _unname((beats[-1].get("action") if beats else None) or shot.get("action") or "", board)
    ids = shot.get("characters", [])
    who = "; ".join(f"{b}" for cid, b in (blocks or {}).items() if cid in ids)
    return (f"The same shot a moment later, at the end of the shot: {moment}. {END_KEEP}"
            + (f" ({who})" if who else "") + NO_TEXT)


def frame_size(board, style):
    """~0.6 MP for sketches, ~1 MP for photos, keeping the board's aspect; multiples of 16."""
    w0, h0 = board.get("width", 1280), board.get("height", 720)
    area = 1024 * 576 if style == "sketch" else 1344 * 768
    s = (area / (w0 * h0)) ** 0.5
    return int(w0 * s) // 16 * 16, int(h0 * s) // 16 * 16


def shot_seed(shot_id):
    return int(hashlib.sha1(shot_id.encode()).hexdigest()[:6], 16)


SAVERS = ("SaveImage", "SaveImageAdvanced")
PRUNABLE_CONSUMERS = {
    "ResizeImageMaskNode": ("input",),
    "VAEEncode": ("pixels",),
    "ImageScale": ("image",),
    "ImageScaleBy": ("image",),
}


def template_graph(template, prompt, seed, width, height, prefix, **extra):
    """Fill an API-format workflow's {{prompt}} / {{seed}} / {{width}} / {{height}} placeholders (and any `extra` ones,
    such as {{magic_prompt}}, {{snapback}}, {{match_source_size}}, {{prefix}}, {{image_1}}). Exact placeholders keep
    their native Python type (bool, int, float, str) instead of stringifying."""
    values = {"prompt": prompt, "seed": seed, "width": width, "height": height, "prefix": prefix,
              "magic_prompt": True, "snapback": True, "match_source_size": True}
    for k, v in extra.items():
        if v is not None:
            values[k] = v

    def fill(v):
        if isinstance(v, str):
            m = re.fullmatch(r"\{\{(\w+)\}\}", v.strip())
            if m and m.group(1) in values:
                return values[m.group(1)]
            return re.sub(r"\{\{(\w+)\}\}", lambda x: str(values.get(x.group(1), x.group(0))), v)
        if isinstance(v, list):
            return [fill(x) for x in v]
        return v

    g = json.loads(json.dumps(template))
    for node in g.values():
        node["inputs"] = {k: fill(v) for k, v in node.get("inputs", {}).items()}
        if node.get("class_type") in SAVERS:
            node["inputs"]["filename_prefix"] = prefix
    return g


def edit_graph(template, prompt, seed, images, prefix, width=None, height=None,
               magic_prompt=None, snapback=None, match_source_size=None):
    """An edit graph with {{image_1}}..{{image_N}} LoadImage nodes: fill the given ComfyUI image names and recursively
    drop unused LoadImage nodes plus their dead single-purpose consumers (ResizeImageMaskNode, VAEEncode) and clean
    references to them from downstream nodes (e.g. Ideogram46MagicPrompt, ReferenceMultiLatent, TextEncodeQwenImage21)."""
    w = int(width) if width else 1024
    h = int(height) if height else 1024
    mp = False if magic_prompt is None else bool(magic_prompt)
    sb = True if snapback is None else bool(snapback)
    mss = True if match_source_size is None else bool(match_source_size)
    g = template_graph(template, prompt, seed, w, h, prefix,
                       magic_prompt=mp, snapback=sb, match_source_size=mss,
                       **{f"image_{i + 1}": n for i, n in enumerate(images)})
    to_drop = {k for k, n in g.items() if n.get("class_type") == "LoadImage"
               and isinstance(n.get("inputs", {}).get("image"), str) and n["inputs"]["image"].startswith("{{")}
    while to_drop:
        for k in to_drop:
            g.pop(k, None)
        next_drop = set()
        for nid, n in g.items():
            inp = n.get("inputs", {})
            removed = [name for name, v in inp.items() if isinstance(v, list) and v and v[0] in to_drop]
            for name in removed:
                del inp[name]
            req_keys = PRUNABLE_CONSUMERS.get(n.get("class_type"))
            if req_keys and any(k in removed for k in req_keys):
                next_drop.add(nid)
        to_drop = next_drop
    return g


def ref_graph(template, prompt, seed, images, width, height, prefix,
              magic_prompt=None, snapback=False, match_source_size=False):
    """A new frame from reference images (character packs or end frames): the edit graph, with its target size set to
    the board's frame size instead of matching the first reference image and snapback disabled by default. In the
    Qwen-Image 2.1 edit graph a ComfySwitchNode picks the latent: on_false = the encoder's latent at the reference's
    size, on_true = the empty latent; it is switched to the empty latent here."""
    mp = True if magic_prompt is None else bool(magic_prompt)
    sb = False if snapback is None else bool(snapback)
    mss = False if match_source_size is None else bool(match_source_size)
    g = edit_graph(template, prompt, seed, images, prefix, width=width, height=height,
                   magic_prompt=mp, snapback=sb, match_source_size=mss)
    empties = set()
    for k, n in g.items():
        if n.get("class_type", "").startswith("Empty") and "Latent" in n["class_type"]:
            if not isinstance(n["inputs"].get("width"), list):
                n["inputs"]["width"] = width
            if not isinstance(n["inputs"].get("height"), list):
                n["inputs"]["height"] = height
            empties.add(k)
    for n in g.values():
        if n.get("class_type") == "ComfySwitchNode":
            src = n["inputs"].get("on_true")
            if isinstance(src, list) and src and src[0] in empties:
                n["inputs"]["switch"] = True
    return g


def inpaint_graph(template, prompt, seed, image, mask, denoise, prefix):
    """Turn a text-to-image graph into img2img: the empty latent becomes the encoded `image` (a ComfyUI image name),
    masked by `mask` when given (an image whose transparent pixels mark the area to repaint; LoadImage turns
    transparency into mask = 1), and the sampler starts at `denoise`."""
    g = template_graph(template, prompt, seed, 0, 0, prefix)
    empty = next((k for k, n in g.items() if n["class_type"].startswith("Empty") and "Latent" in n["class_type"]), None)
    vae = next((k for k, n in g.items() if n["class_type"] == "VAELoader"), None)
    samplers = [n for n in g.values() if n["class_type"] in ("KSampler", "KSamplerAdvanced")]
    if not (empty and vae and samplers):
        raise ValueError("this graph cannot inpaint (needs an Empty...Latent node, a VAELoader and a KSampler)")
    g["src"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    latent = ["enc", 0]
    g["enc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["src", 0], "vae": [vae, 0]}}
    if mask:
        g["msk"] = {"class_type": "LoadImage", "inputs": {"image": mask}}
        g["noise_mask"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["enc", 0], "mask": ["msk", 1]}}
        latent = ["noise_mask", 0]
    for n in g.values():
        for k, v in n["inputs"].items():
            if isinstance(v, list) and v and v[0] == empty:
                n["inputs"][k] = latent
    g.pop(empty)
    for n in samplers:
        n["inputs"]["denoise"] = denoise
    return g


def composite_graph(original, edited, mask, prefix):
    """Paste `edited` onto `original` only where `mask` is transparent (soft edges kept), so the rest of the frame
    stays pixel-identical. All three are ComfyUI image names; the edit is scaled to the original's size."""
    return {
        "o": {"class_type": "LoadImage", "inputs": {"image": original}},
        "e": {"class_type": "LoadImage", "inputs": {"image": edited}},
        "m": {"class_type": "LoadImage", "inputs": {"image": mask}},
        "c": {"class_type": "ImageCompositeMasked", "inputs": {"destination": ["o", 0], "source": ["e", 0], "x": 0, "y": 0,
                                                             "resize_source": True, "mask": ["m", 1]}},
        "s": {"class_type": "SaveImage", "inputs": {"images": ["c", 0], "filename_prefix": prefix}},
    }


class Comfy:
    def __init__(self, url, timeout=1800):
        self.url, self.timeout, self.client_id = url.rstrip("/"), timeout, uuid.uuid4().hex
        self._object_info_all = None
        self._object_info_cls = {}

    def _req(self, path, data=None, timeout=60):
        req = urllib.request.Request(self.url + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def upload(self, data, name, subfolder="storyboard", content_type=None):
        """Put media bytes (PNG, JPG, WAV, MP4, MOV, ...) into ComfyUI's input folder; returns the loader filename."""
        b = uuid.uuid4().hex
        ctype = content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
        parts = []
        if subfolder:
            parts.append(f'--{b}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n{subfolder}\r\n'.encode())
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode())
        parts.append((f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                      f"Content-Type: {ctype}\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode())
        req = urllib.request.Request(self.url + "/upload/image", data=b"".join(parts),
                                     headers={"Content-Type": f"multipart/form-data; boundary={b}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read())
        return f"{d['subfolder']}/{d['name']}" if d.get("subfolder") else d["name"]

    def queue_length(self):
        """Number of running + pending prompts in ComfyUI's queue."""
        d = json.loads(self._req("/queue", timeout=15))
        return len(d.get("queue_running", [])) + len(d.get("queue_pending", []))

    def free_memory(self):
        """Ask ComfyUI to unload models and free VRAM between incompatible model families."""
        self._req("/free", {"unload_models": True, "free_memory": True}, timeout=30)
        return True

    def interrupt(self):
        """Ask ComfyUI to interrupt the currently running prompt."""
        self._req("/interrupt", {}, timeout=15)
        return True

    def object_info(self, node_class=None, timeout=15, refresh=False):
        """Fetch and cache ComfyUI /object_info (full catalog or a single node class)."""
        if node_class is None:
            if self._object_info_all is None or refresh:
                self._object_info_all = json.loads(self._req("/object_info", timeout=timeout))
            return self._object_info_all
        if node_class not in self._object_info_cls or refresh:
            if self._object_info_all is not None and not refresh:
                self._object_info_cls[node_class] = self._object_info_all.get(node_class, {})
            else:
                d = json.loads(self._req(f"/object_info/{urllib.parse.quote(node_class, safe='')}", timeout=timeout))
                self._object_info_cls[node_class] = d.get(node_class, {})
        return self._object_info_cls[node_class]

    def run(self, graph, output_nodes=None, timeout=3600, poll=0.5, on_progress=None):
        """Queue any API graph, wait for completion, download outputs (videos, gifs, images, audio).

        Accepts type=='output' for all media, plus type=='temp' for audio nodes (e.g. PreviewAudio in
        tts-elevenlabs-v4) or explicitly named output_nodes. Returns (outputs_list, elapsed_seconds), where each item
        is {node_id, kind, filename, subfolder, type, data}.
        """
        want = set(output_nodes) if output_nodes is not None else None
        try:
            pid = json.loads(self._req("/prompt", {"prompt": graph, "client_id": self.client_id}))["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"ComfyUI rejected the graph: {e.read().decode(errors='replace')[:800]}") from e
        t0 = time.time()
        limit = timeout if timeout is not None else self.timeout
        while time.time() - t0 < limit:
            h = json.loads(self._req(f"/history/{pid}")).get(pid)
            if on_progress:
                on_progress(time.time() - t0, h)
            if h:
                st = h.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error: {json.dumps(st.get('messages'))[:800]}")
                outputs_map = h.get("outputs", {})
                collected = []
                for nid, o in outputs_map.items():
                    if want is not None and nid not in want:
                        continue
                    for kind in ("videos", "gifs", "images", "audio"):
                        for item in o.get(kind, []) or []:
                            itype = item.get("type", "output")
                            if itype == "output" or (itype == "temp" and (kind == "audio" or want is not None)):
                                q = urllib.parse.urlencode({k: item.get(k, "") for k in ("filename", "subfolder", "type")})
                                collected.append({
                                    "node_id": nid,
                                    "kind": kind,
                                    "filename": item.get("filename", ""),
                                    "subfolder": item.get("subfolder", ""),
                                    "type": itype,
                                    "data": self._req("/view?" + q, timeout=180),
                                })
                if collected:
                    return collected, time.time() - t0
                if st.get("completed"):
                    raise RuntimeError("graph finished without an output")
            time.sleep(poll)
        raise RuntimeError("timed out waiting for ComfyUI")

    def run_image(self, graph):
        """Queue a graph, wait for it, return the bytes of its first output image."""
        outs, elapsed = self.run(graph, timeout=self.timeout)
        imgs = [o for o in outs if o["kind"] == "images" and o["type"] == "output"]
        if not imgs:
            raise RuntimeError("graph finished without an output image")
        return imgs[0]["data"], elapsed
