"""Start-frame candidates drawn from a Blender blocking (a previz clay render), to choose from by eye.

  python -m filmkit.frames.blockcands <out dir> --layout <clay.png> --prompt "<the picture>"
                                      [--refs a.png,b.png] [--look look.png] [--ideogram 3] [--moss 0.8,0.88]
                                      [--seeds 1,2] [--size 1344x768]

Two local routes, side by side on one labelled sheet (<out dir>/sheet.jpg; each picture <out dir>/<route>_..._s<seed>.png):
- Ideogram 4.6, its reference graph: image 1 = the layout ("keep every person and object where and how big they are in
  it, and the camera angle"), then the references (how the people look), then a look frame (light, colour, finish).
  One picture per seed; --ideogram N pictures in all. It keeps the blocking and the people's clothes well; its surface
  is less photographic.
- MOSS (photographic, text-to-image only): an img2img of the clay at each denoise in --moss, per seed. Around 0.8-0.88
  the clay's grey figures become people and the room a real room, still where the blocking put them. It draws the
  room and the light well and the cast's faces loosely: a frame chosen from here goes to GPT image with the cast's
  reference sheets as the next step (frames/codex_image.py), or to frames/facecrop.py for the heads only.

Write every prop the way it looks, not what it is called: "torches" came back as burning wooden torches; "electric
flashlights" came back right. Waits for an idle ComfyUI before each picture.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from filmkit import comfy, config
from filmkit.frames import common

LAYOUT_TAG = ("@Image1 is the layout: keep every person and every object exactly where and how big they are in it, "
              "and the camera angle.")


def label_sheet(made, path):
    tiles = []
    for p, label in made:
        im = cv2.resize(cv2.imread(str(p)), (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(im, f"{chr(65 + len(tiles))}  {label}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 225, 255), 1,
                    cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="a folder for the candidates and the sheet")
    ap.add_argument("--layout", required=True, help="the blocking's clay render (or any frame whose layout to keep)")
    ap.add_argument("--prompt", required=True, help="the picture, described as a photograph")
    ap.add_argument("--refs", default="", help="comma list of pictures of how the people look")
    ap.add_argument("--look", help="a frame whose light, colour and finish to match")
    ap.add_argument("--ideogram", type=int, default=3, help="number of Ideogram pictures (0: none)")
    ap.add_argument("--moss", default="0.8,0.88", help="comma list of MOSS denoise values (empty: none)")
    ap.add_argument("--seeds", default="1,2", help="comma list")
    ap.add_argument("--size", default="1344x768", help="WxH of the candidates")
    config.add_args(ap, only={"root", "comfy_url", "board", "boards"})
    a = ap.parse_args()
    config.from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, H = (int(v) for v in a.size.lower().split("x"))
    seeds = [int(s) for s in a.seeds.split(",")]
    fr, fm, client = common.image_client()

    def up(p):
        p = common.resolve_ref(p)
        return client.upload(Path(p).read_bytes(), Path(p).name)

    made = []
    if a.ideogram:
        tpl = fm.graph_template(common.model_entry(fm, "ideogram46"), "edit_graph")
        imgs = [a.layout] + [r for r in a.refs.split(",") if r] + ([a.look] if a.look else [])
        names = [up(p) for p in imgs]
        tags = [LAYOUT_TAG]
        for i, p in enumerate(imgs[1:], start=2):
            tags.append(f"@Image{i} " + ("shows the light, colour and finish to match." if a.look and p == a.look
                                         else "shows how one of the people looks."))
        prompt = a.prompt + " " + " ".join(tags)
        for k in range(a.ideogram):
            sd = seeds[k % len(seeds)] + 100 * (k // len(seeds))
            comfy.wait_idle(minutes=600)
            g = fr.ref_graph(tpl, prompt, sd, names, W, H, f"filmkit/blockcands/ideogram_s{sd}", magic_prompt=False)
            data, el = client.run_image(g)
            p = out / f"ideogram_s{sd}.png"
            p.write_bytes(data)
            made.append((p, f"Ideogram, seed {sd}"))
            print(p.name, f"{el:.0f} s", flush=True)
    if a.moss:
        tpl = fm.graph_template(common.model_entry(fm, "moss"))
        lay = cv2.imread(str(common.resolve_ref(a.layout)))
        if lay is None:
            raise SystemExit(f"cannot read {a.layout}")
        tmp = out / "_layout.png"
        cv2.imwrite(str(tmp), cv2.resize(lay, (W, H), interpolation=cv2.INTER_CUBIC))
        name = up(tmp)
        for d in (float(v) for v in a.moss.split(",")):
            for sd in seeds:
                comfy.wait_idle(minutes=600)
                g = fr.inpaint_graph(tpl, a.prompt, sd, name, None, d, f"filmkit/blockcands/moss_d{round(d * 100)}_s{sd}")
                data, el = client.run_image(g)
                p = out / f"moss_d{round(d * 100)}_s{sd}.png"
                p.write_bytes(data)
                made.append((p, f"MOSS from the blocking, {d}, seed {sd}"))
                print(p.name, f"{el:.0f} s", flush=True)
    if made:
        label_sheet(made, out / "sheet.jpg")
        print("sheet:", out / "sheet.jpg")


if __name__ == "__main__":
    main()
