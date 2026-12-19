"""One in-place edit of an existing, approved picture on the local image model (Ideogram 4.6 by default), at the
source's own size.

  python -m filmkit.frames.relight <source picture> <out.png> "<what changes>" [--seed 1] [--ref <picture> ...]
                                   [--model ideogram46]

For relighting (or re-dressing) a picture of a character that is already right, instead of drawing them again: a
fresh drawing is where a distinctive character goes off-model and glossy. The prompt should say what STAYS as
plainly as what changes ("the same woman, the same pose and framing; only the light changes: ..."). Look at the
result before making another. Writes <out>.png and <out>.txt (the prompt). Needs ComfyUI.
"""
import argparse
import time
from pathlib import Path

from PIL import Image

from filmkit import config
from filmkit.frames.common import image_client, model_entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("prompt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ref", action="append", default=[], help="another picture, @Image2 and on")
    ap.add_argument("--model", default="ideogram46")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fr, fm, comfy = image_client()
    entry = model_entry(fm, a.model)
    src, out = Path(a.src), Path(a.out)
    w, h = Image.open(src).size
    names = [comfy.upload(p.read_bytes(), f"relight_{p.stem[:40]}_{k}.png")
             for k, p in enumerate([src] + [Path(r) for r in a.ref])]
    t0 = time.time()
    g = fr.edit_graph(fm.graph_template(entry, "edit_graph"), a.prompt, a.seed, names,
                      cfg.comfy_prefix("relight", f"{out.stem}_s{a.seed}"), width=w, height=h, magic_prompt=False,
                      snapback=False, match_source_size=True)
    data, _ = comfy.run_image(g)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    out.with_suffix(".txt").write_text(a.prompt, encoding="utf-8")
    print(out.name, Image.open(out).size, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
