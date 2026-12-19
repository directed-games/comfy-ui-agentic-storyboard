"""Cast candidates: one knees-up studio picture per person, on the local image model (Ideogram 4.6 Dev by default).

  python -m filmkit.frames.cast <ID>[,<ID>...] [--seeds 1,2]       -> <out>/cast/<ID>/s<seed>.png (+ prompt.txt)
  python -m filmkit.frames.cast --pick LEAD=1,MAN=MAN_B/2          the takes the cast is held to -> refs/<ID>.png and
                                                                   refs/<ID>_head.png (a closer crop of the head)

The people come from film.json, section "cast" (see filmkit/README.md):
  people     {ID: {"who": "a woman of about 30 with ...", "clothes": "a long grey wool coat over ...",
                   "clothes_ref"?: picture, "pose"?: name, "face"?: ID, "face_file"?: picture, "face_from"?: ID,
                   "face_note"?: words, "looks"?: [pictures], "worn"?: true}}
  poses      {name: words}; "pose" default: standing relaxed, arms at the sides, looking into the lens
  size       [w, h] of a candidate (default 1120 x 1408); studio, tail: the backdrop and the closing words
  head_box   {ID: [x0, y0, x1, y1]}: where the head is in a candidate, as fractions, when it is not knees-up
Relative pictures are looked for in the board's refs/, the board folder, then the root.

What the casting rounds taught:
- Clothes from a reference photo: give the photo cut from the neck down (`clothes_ref`), and say only the clothes are
  taken from it. With the whole photo the model copies the person and the place too.
- A face that already exists (a picked candidate: `face`, a look photo: `face_file`, take n of another candidate:
  `face_from`): only a CLOSE CROP OF THE HEAD goes in. With the whole picture as a reference the model repaints that
  picture in place and smears the new clothes over the old ones.
- A look photo is identity, not setting: take the face and hair from it, never its light, colour cast or place.
- A garment from a flat product photo (`looks`) has to be drawn WORN (`worn`): a turned body with bent arms (a pose
  like "TURN") forces the model to redraw the garment instead of pasting the flat picture over the body.
- Write ordinary real people ("real skin texture with visible pores, natural asymmetry, not a fashion model").
"""
import argparse
import sys
import time

from filmkit import config
from filmkit.frames.common import image_client, model_entry, png, resolve_ref

SIZE = (1120, 1408)
STUDIO = "against a plain flat medium-grey studio backdrop, soft even studio light"
TAIL = (" Photographic, an ordinary real person, real skin texture with visible pores, natural asymmetry, not a "
        "fashion model, not a 3D render. No words, no letters, no labels, no numbers.")
POSE = "standing relaxed with the arms at the sides, looking into the lens with a calm, self-possessed expression"
WORN = (" The product photos are flat: here the clothes are WORN. A shirt is real soft fabric on a body: it hangs "
        "loose, creases at the elbows and the waist and wraps round the chest, shoulders and arms, so any print bends "
        "and foreshortens with the folds and is partly hidden by the arms. A cap or hat is a normal adult size and "
        "sits properly on the head, its brim shading the forehead.")


def head_crop(src, cid, boxes):
    """A closer crop of the head of a candidate, enlarged: the reference that holds a face without the rest of it."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    x0, y0, x1, y1 = boxes.get(cid, (0.22, 0.0, 0.78, 0.40))
    head = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    s = 1024 / max(head.size)
    return im, head.resize((round(head.width * s), round(head.height * s)), Image.LANCZOS)


def pick(picks, sec):
    """LEAD=1,MAN=MAN_B/2: the candidate each cast member is held to -> refs/<ID>.png, plus a crop of the head.
    A value with a slash takes the picture from another candidate folder."""
    cfg = config.get()
    cfg.refs.mkdir(parents=True, exist_ok=True)
    boxes = sec.get("head_box") or {}
    for kv in picks.split(","):
        cid, val = kv.split("=")
        folder, seed = val.split("/") if "/" in val else (cid, val)
        im, head = head_crop(cfg.out / "cast" / folder / f"s{seed}.png", folder, boxes)
        im.save(cfg.refs / f"{cid}.png")
        head.save(cfg.refs / f"{cid}_head.png")
        print(f"{cid}: {folder} take {seed} -> {cfg.refs / (cid + '.png')}")


def render(ids, seeds, sec, model):
    cfg = config.get()
    fr, fm, comfy = image_client()
    entry = model_entry(fm, model)
    t2i, edit = fm.graph_template(entry, "graph"), fm.graph_template(entry, "edit_graph")
    people, poses = sec.get("people") or {}, sec.get("poses") or {}
    size = tuple(sec.get("size") or SIZE)
    studio, tail = sec.get("studio", STUDIO), sec.get("tail", TAIL)
    boxes = sec.get("head_box") or {}
    for cid in ids:
        p = people.get(cid)
        if p is None:
            sys.exit(f"{cid}: not in the film config's cast.people")
        pose = poses.get(p.get("pose"), sec.get("pose", POSE))
        d = cfg.out / "cast" / cid
        d.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            ups, note, who = [], "", p["who"]
            face = None
            if p.get("face"):                   # a picked person: the head crop made by --pick
                face = (cfg.refs / f"{p['face']}_head.png").read_bytes()
            elif p.get("face_file"):            # a look photo
                face = resolve_ref(p["face_file"]).read_bytes()
            elif p.get("face_from"):            # take n of another candidate
                face = png(head_crop(cfg.out / "cast" / p["face_from"] / f"s{seed}.png", p["face_from"], boxes)[1])
            if face:
                ups = [comfy.upload(face, f"cast_face_{cid}_{seed}.png")]
                who = (f"the person whose face is shown in @Image1, with exactly the same face, head shape, hair and "
                       f"age ({p['who']})")
                note = " @Image1 shows only the face: this is a new photo of the same person, in new clothes."
                if p.get("face_file"):
                    note += p.get("face_note", " @Image1 is a snapshot: take only the face and hair from it. The new "
                                               "photo is sharp, in neutral studio light, with natural skin colour.")
            for k, look in enumerate(p.get("looks", [])):        # product pictures of one garment each
                ups.append(comfy.upload(resolve_ref(look).read_bytes(), f"cast_look_{cid}_{k}.png"))
                note += (f" @Image{len(ups)} is a product photo of one piece of clothing on a plain background: the "
                         f"person wears exactly that piece, with the same print and colours.")
            if p.get("worn"):
                note += WORN
            if p.get("clothes_ref"):
                ups.append(comfy.upload(resolve_ref(p["clothes_ref"]).read_bytes(), f"cast_ref_{cid}.png"))
                note += (f" @Image{len(ups)} is a photo of clothes worn by somebody else, seen from the neck down: "
                         f"take only the clothes from it, not the person and not the place.")
            prompt = (f"Studio photo from the knees up, front view, of {who}, {pose}, wearing {p['clothes']}, "
                      f"{studio}.{note}{tail}")
            t0 = time.time()
            prefix = cfg.comfy_prefix("cast", f"{cid}_s{seed}")
            if ups:
                g = fr.ref_graph(edit, prompt, seed, ups, size[0], size[1], prefix, magic_prompt=True,
                                 snapback=False, match_source_size=False)
            else:
                g = fr.template_graph(t2i, prompt, seed, size[0], size[1], prefix, magic_prompt=True)
            data, _ = comfy.run_image(g)
            (d / f"s{seed}.png").write_bytes(data)
            (d / "prompt.txt").write_text(prompt, encoding="utf-8")
            print(f"{cid} s{seed}: {round(time.time() - t0, 1)}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--pick", help="LEAD=1,MAN=1,OTHER=OTHER_B/2")
    ap.add_argument("--model", default="ideogram46")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    sec = config.film("cast")
    if a.pick:
        pick(a.pick, sec)
    if a.ids:
        render([x for x in a.ids.split(",") if x], [int(x) for x in a.seeds.split(",")], sec, a.model)


if __name__ == "__main__":
    main()
