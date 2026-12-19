"""Draft frames on the local image model (Ideogram 4.6 Dev by default), with the references each shot names.

  python -m filmkit.frames.frames draft <IDs> [--seed 1] [--out <dir>] [--redo] [--no-mp] [--model ideogram46]
                                        [--pack <character pack>]
        the prompt the storyboard app itself would send (the shot's frame prompt + the board's look + "no text") and
        the shot's references -> <out>/<ID>.png (+ .json). The board is NOT touched: these are drafts to try an edit or
        a look on. --no-mp: Magic Prompt off, for a shot where it invents people or writing. LOOK AT EACH ONE before
        making more. Default <out>: <out>/drafts
  python -m filmkit.frames.frames sheet <out.jpg> [<dir>] [--cols 7]
        contact sheet of a folder of drafts, in board order

A shot's `frame_refs` (a board field) become @Image1.. in order:
  pack:master | pack:wardrobe:<name> | pack:expr:<name>   from the character pack (--pack, or film.json frames.pack)
  cast:<ID>                                               the board's refs/<ID>.png
  shot:<ID>                                               a draft of that shot in the same folder, if there is one
  file:<root-relative path>                               any picture

Free and local, so it comes before GPT image (frames/codex_image.py, frames/shoot.py). Needs ComfyUI.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from filmkit import boardio, config
from filmkit.frames.common import image_client, model_entry


def ref_path(spec, out, pack):
    cfg = config.get()
    kind, _, rest = spec.partition(":")
    if kind == "pack":
        if not pack:
            return None
        what, _, name = rest.partition(":")
        rel = {"master": pack.get("master_headshot"), "wardrobe": (pack.get("wardrobe") or {}).get(name),
               "expr": (pack.get("expressions") or {}).get(name)}.get(what)
        p = Path(pack["dir"]) / rel if rel else None
    elif kind == "cast":
        p = cfg.refs / f"{rest}.png"
    elif kind == "shot":
        p = out / f"{rest.partition(':')[0]}.png"
    else:
        p = cfg.root / rest
    return p if p and p.is_file() else None


def draft(ids, seed, out, redo, mp=True, model="ideogram46", pack_name=None):
    cfg = config.get()
    fr, fm, comfy = image_client()
    entry = model_entry(fm, model)
    pack = None
    if pack_name:
        from storyboard import packs as pk
        pack = pk.load(cfg.sb_config(), pack_name)
        if pack is None:
            sys.exit(f"no character pack {pack_name} (STORYBOARD_PACKS, default <root>/input/characters)")
    b = boardio.read()
    shots = {s["id"]: s for s in b["shots"]}
    w, h = fr.frame_size({"width": b.get("width", 1280), "height": b.get("height", 720)}, "photo")
    out.mkdir(parents=True, exist_ok=True)
    up = {}
    for sid in ids:
        s = shots.get(sid)
        if s is None:
            print(sid, "is not on the board", flush=True)
            continue
        dst = out / f"{sid}.png"
        if dst.exists() and not redo:
            print(sid, "exists", flush=True)
            continue
        if not s.get("start_frame_prompt"):
            print(sid, "has no frame prompt (made in the edit)", flush=True)
            continue
        refs, missing = [], []
        for spec in s.get("frame_refs", []):
            p = ref_path(spec, out, pack)
            (refs if p else missing).append(p or spec)
        names = []
        for p in refs:
            if p not in up:
                up[p] = comfy.upload(p.read_bytes(), f"fk_{p.stem[:40]}_{len(up)}.png")
            names.append(up[p])
        prompt = fr.frame_prompt(b, s, "photo")
        prefix = config.get().comfy_prefix("drafts", f"{sid}_s{seed}")
        t0 = time.time()
        if names:
            g = fr.ref_graph(fm.graph_template(entry, "edit_graph"), prompt, seed, names, w, h, prefix,
                             magic_prompt=mp, snapback=False, match_source_size=False)
        else:
            g = fr.template_graph(fm.graph_template(entry), prompt, seed, w, h, prefix, magic_prompt=mp)
        data, _ = comfy.run_image(g)
        dst.write_bytes(data)
        dst.with_suffix(".json").write_text(json.dumps(
            {"shot": sid, "seed": seed, "model": model, "magic_prompt": mp, "prompt": prompt,
             "refs": [str(p) for p in refs], "refs_missing": missing}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{sid}: {round(time.time() - t0, 1)}s" + (f"  (no reference for {missing})" if missing else ""),
              flush=True)


def sheet(dst, folder, cols):
    ids = [s["id"] for s in boardio.shots() if (folder / f"{s['id']}.png").is_file()]
    if not ids:
        sys.exit(f"no drafts of board shots in {folder}")
    tw, th = 480, 270
    rows = (len(ids) + cols - 1) // cols
    im = Image.new("RGB", (cols * tw, rows * (th + 18)), (16, 16, 18))
    d = ImageDraw.Draw(im)
    for i, sid in enumerate(ids):
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        im.paste(Image.open(folder / f"{sid}.png").convert("RGB").resize((tw, th), Image.LANCZOS), (x, y + 18))
        d.text((x + 4, y + 3), sid, fill=(255, 220, 90))
    im.save(dst, quality=90)
    print(dst, im.size, len(ids), "frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["draft", "sheet"])
    ap.add_argument("a", help="draft: shot IDs (comma separated); sheet: the sheet file")
    ap.add_argument("b", nargs="?", help="sheet: the drafts folder")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-mp", action="store_true")
    ap.add_argument("--model", default=None, help="an image model of the storyboard app (default ideogram46)")
    ap.add_argument("--pack", help="the character pack pack:... refs come from (default film.json frames.pack)")
    ap.add_argument("--cols", type=int, default=7)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    opts = config.film("frames")
    drafts = Path(a.out) if a.out else cfg.out / "drafts"
    if a.cmd == "draft":
        draft(boardio.ids(a.a), a.seed, drafts, a.redo, mp=not a.no_mp,
              model=a.model or opts.get("model", "ideogram46"), pack_name=a.pack or opts.get("pack"))
    else:
        sheet(Path(a.a), Path(a.b) if a.b else drafts, a.cols)


if __name__ == "__main__":
    main()
