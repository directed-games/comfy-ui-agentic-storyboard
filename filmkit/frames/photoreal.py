"""A frame made photoreal by repainting it whole on a local photographic image model, keeping its layout.

GPT image draws an over-sharp, HDR, painted look. A photographic local model (MOSS-Image by default) is text-to-image
only, so the frame is encoded and the model starts part-way (img2img through the storyboard app's inpaint graph with
no mask): at a low denoise every person, prop and edge stays where it is (a frame painted over a previz blocking needs
that), and the surface - skin, cloth, metal, light - is redrawn as a photograph.

  python -m filmkit.frames.photoreal <frame.png> <out dir> "<the picture, described as a photograph>"
                                     [--denoise 0.35,0.45,0.55] [--seeds 1,2] [--model moss|moss-dmd|...]
-> <out dir>/<frame stem>_<model>_d<denoise>_s<seed>.png, and a sheet <out dir>/<frame stem>_<model>_sheet.jpg.
Waits for an idle ComfyUI before each picture (one heavy job at a time). Pick by eye from the sheet; a higher denoise
is more photographic and moves more.
"""
import argparse
import time
from pathlib import Path

from filmkit import comfy, config
from filmkit.frames import common


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame")
    ap.add_argument("out")
    ap.add_argument("prompt", help="the picture, described as a photograph")
    ap.add_argument("--denoise", default="0.35,0.45,0.55", help="comma list: where the sampler starts")
    ap.add_argument("--seeds", default="1,2", help="comma list")
    ap.add_argument("--model", default="moss", help="an image model of the storyboard app (local, with a graph)")
    config.add_args(ap, only={"root", "comfy_url"})
    a = ap.parse_args()
    config.from_args(a)
    import io
    from PIL import Image, ImageDraw

    src = Image.open(a.frame).convert("RGB")
    w, h = src.size
    if w % 16 or h % 16 or w > 1920:
        s = min(1.0, 1920 / w)
        w, h = int(w * s) // 16 * 16, int(h * s) // 16 * 16
        src = src.resize((w, h), Image.LANCZOS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.frame).stem
    fr, fm, client = common.image_client()
    tpl = fm.graph_template(common.model_entry(fm, a.model))
    if tpl is None:
        raise SystemExit(f"image model {a.model!r} has no text-to-image graph")
    name = client.upload(common.png(src), f"photoreal_{stem}.png")
    seeds = [int(v) for v in a.seeds.split(",")]
    tiles = []
    for d in (float(v) for v in a.denoise.split(",")):
        for seed in seeds:
            comfy.wait_idle(minutes=600)
            t0 = time.time()
            graph = fr.inpaint_graph(tpl, a.prompt, seed, name, None, d, f"filmkit/photoreal/{stem}")
            data, _ = client.run_image(graph)
            im = Image.open(io.BytesIO(data)).convert("RGB")
            p = out / f"{stem}_{a.model}_d{d:.2f}_s{seed}.png"
            im.save(p)
            print(p, f"{time.time() - t0:.0f}s", flush=True)
            t = im.resize((640, round(640 * im.height / im.width)))
            ImageDraw.Draw(t).text((6, 6), f"d{d:.2f} s{seed}", fill=(255, 255, 0))
            tiles.append(t)
    cols = len(seeds)
    rows = (len(tiles) + cols - 1) // cols
    gap = 8
    sheet = Image.new("RGB", (640 * cols + gap * (cols - 1), tiles[0].height * rows + gap * (rows - 1)))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (640 + gap), (k // cols) * (tiles[0].height + gap)))
    sp = out / f"{stem}_{a.model}_sheet.jpg"
    sheet.save(sp, quality=88)
    print("sheet", sp)


if __name__ == "__main__":
    main()
