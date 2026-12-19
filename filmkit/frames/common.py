"""Shared by the frame tools: where a reference picture named in a config is, and the local image client (the
storyboard app's own ComfyUI client and image graphs, with the stall patch applied). Not a tool on its own.
"""
import io
from pathlib import Path

from filmkit import config


def resolve_ref(p):
    """A reference path from a config: absolute as is; else looked for in the board's refs/, the board folder, the root
    (in that order). Returns the first that exists, else the refs/ path (so a missing file names a sensible place)."""
    p = Path(p)
    if p.is_absolute():
        return p
    cfg = config.get()
    for base in (cfg.refs, cfg.board_dir, cfg.root):
        if (base / p).is_file():
            return base / p
    return cfg.refs / p


def image_client():
    """(storyboard.frames, storyboard.models, a Comfy client on COMFY_URL) with the stall patch applied."""
    from storyboard import frames as fr
    from storyboard import models as fm
    from filmkit.frames import patient
    patient.patch(fr)
    return fr, fm, fr.Comfy(config.get().comfy_url)


def model_entry(fm, name):
    reg = fm.registry()
    if name not in reg:
        raise SystemExit(f"no image model {name!r}; known: {', '.join(sorted(reg))}")
    return reg[name]


def png(im):
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()
