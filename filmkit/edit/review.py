"""A review page for the director: labelled before / now pairs and the built shots, in one local page.

  python -m filmkit.edit.review <name> <spec.json>

spec: {"title": "...", "intro": "...", "sections": [{"head": "...", "note": "...", "items": [item, ...]}]}
item: {"label": "...", "note": "...", "before": SRC, "now": SRC}  or  {"label": ..., "video": PATH}  or
      {"label": ..., "pics": [[caption, SRC], ...]}
SRC: a picture path, or "first:<video>" for a take's first frame (the picture it was rendered from), or
     "shot:<ID>:first" = the first frame of the shot's oldest take. Paths are relative to the root (STORYBOARD_ROOT).
Writes <out>/review/<name>/index.html with its pictures (960 px JPEGs) and videos beside it. Videos keep their sound:
lipsync is judged by ear. Label every candidate in plain words (what it is, what changed), not by take number.
"""
import argparse
import html
import json
import shutil
from pathlib import Path

import cv2

from filmkit import boardio, config


def pic(src, dst):
    cfg = config.get()
    if src.startswith("shot:"):
        sid = src.split(":")[1]
        src = "first:" + boardio.shot(sid)["takes"][0]["path"]
    if src.startswith("first:"):
        cap = cv2.VideoCapture(str(cfg.at_root(src[6:])))
        ok, im = cap.read()
        cap.release()
    else:
        im = cv2.imread(str(cfg.at_root(src)))
    if im is None:
        raise SystemExit(f"cannot read {src}")
    h, w = im.shape[:2]
    im = cv2.resize(im, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return dst.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("spec")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    out = cfg.out / "review" / a.name
    out.mkdir(parents=True, exist_ok=True)
    e = html.escape
    body, k = [], 0
    for sec in spec["sections"]:
        body.append(f"<h2>{e(sec['head'])}</h2>")
        if sec.get("note"):
            body.append(f"<p class=note>{e(sec['note'])}</p>")
        for it in sec["items"]:
            k += 1
            body.append(f"<div class=item><h3>{e(it['label'])}</h3>")
            if it.get("note"):
                body.append(f"<p>{e(it['note'])}</p>")
            if "video" in it:
                v = Path(it["video"])
                dst = out / f"{k:02d}_{v.name}"
                shutil.copyfile(cfg.at_root(v), dst)
                body.append(f"<video src='{e(dst.name)}' controls loop playsinline preload=metadata></video>")
            pairs = []
            if "before" in it:
                pairs = [["Before", it["before"]], ["Now", it["now"]]]
            pairs += it.get("pics", [])
            if pairs:
                body.append("<div class=row>")
                for j, (cap, src) in enumerate(pairs):
                    f = pic(src, out / f"{k:02d}_{j}.jpg")
                    body.append(f"<figure><a href='{f}'><img src='{f}'></a><figcaption>{e(cap)}</figcaption></figure>")
                body.append("</div>")
            body.append("</div>")
    page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>{e(spec['title'])}</title><style>
body{{background:#0d0f11;color:#d6dade;font:15px/1.5 system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:24px}}
h1{{font-weight:600;margin:0 0 6px}} h2{{margin:40px 0 6px;color:#8fd3e0;font-weight:600}}
h3{{margin:0 0 4px;font-weight:600}} .note,.intro{{color:#9aa3ab;max-width:900px}}
.item{{margin:18px 0 28px;padding:14px;background:#15181b;border-radius:8px}}
.item p{{margin:0 0 10px;color:#b9c0c6;max-width:900px}}
.row{{display:flex;gap:10px;flex-wrap:wrap}} figure{{margin:0;flex:1 1 440px}}
img,video{{width:100%;border-radius:4px;display:block}} video{{max-width:960px}}
figcaption{{color:#e0b060;font-weight:600;margin-top:4px}}
</style></head><body><h1>{e(spec['title'])}</h1><p class=intro>{e(spec.get('intro', ''))}</p>
{''.join(body)}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
