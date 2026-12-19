"""Every lipsync candidate of every sung shot, measured and laid out to be looked at, so one take can be chosen per
shot. Make the decision for each shot from the numbers AND the sheet: the lipsync has to work in every one.

  python -m filmkit.measure.lipmeasure [ID,ID,...] [--since "YYYY-MM-DD HH:MM"] [--graphs a,b]
  (COMFY_PYTHON: torch, scipy, insightface. CPU only: the card is left to ComfyUI.)

Candidates: the shot's takes made by the lipsync workflows (--graphs; default: config.graph_name("ltx_lipsync") and
config.graph_name("lipsync"), i.e. LTX 2.5 takes - voice alone, or voice + words when the take's params say
"words": true - and H3 takes driven by the voice alone), made at or after --since (the `created` stamp on the take: use
it to leave out takes made under an older recipe, e.g. before the words left the prompts). Per take, over the sung part
(from its lead-in, the shot's length):
  sync      SyncNet offset (frames at 25 fps, + = mouth behind the voice) and confidence (measure/syncnet.py)
  eyes      share of the line the eyes are shut (eye height / width from the 106 face points, against the take's first
            frame, the picture it started from)
  light     mean brightness against the first frame (1.0 = held)
  face      lowest likeness to the first frame through the line (ArcFace cosine; identity drift)
  mouth     how much the mouth opening changes (std of lip height / face height): a mouth that barely moves is dead
Writes <out>/cut/lipmeasure.json, a sheet per shot in <out>/review/lipsync/sheets/<ID>.jpg (a row per candidate, eight
moments of the line, numbers in the caption) and <out>/cut/lippicks_auto.json (the best score per shot: a first pass,
not the decision). Measurements already in lipmeasure.json are kept; only new takes are run through SyncNet.
"""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config

EYE_L, EYE_R, LIPS = list(range(33, 43)), list(range(87, 97)), list(range(52, 72))


def candidates(s, workflows, since=""):
    """[(label, take)] of a shot's lipsync takes."""
    ltx = config.graph_name("ltx_lipsync")
    out = []
    for t in s.get("takes") or []:
        if boardio.is_edit(t):
            continue
        wf, made, p = t.get("workflow", ""), t.get("created", ""), t.get("params") or {}
        if wf not in workflows or (since and made < since):
            continue
        if wf == ltx:
            out.append((("LTX words" if p.get("words") else "LTX voice") + (" +eyes" if p.get("eyes_line") else ""), t))
        else:
            out.append((f"{'H3' if 'h3' in wf else wf} voice", t))
    return out


def ratio(pts):
    w = pts[:, 0].max() - pts[:, 0].min()
    return float((pts[:, 1].max() - pts[:, 1].min()) / max(w, 1e-6))


def measure(app, path, lead, dur):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    cap.release()
    a, z = int(round(lead * fps)), min(len(F), int(round((lead + dur) * fps)))
    f0 = app.get(F[0]) if F else None
    if not f0:
        return None, F, (a, z), []

    def big(fs):
        return max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
    r0 = big(f0)
    eye0 = (ratio(r0.landmark_2d_106[EYE_L]) + ratio(r0.landmark_2d_106[EYE_R])) / 2
    g0 = float(cv2.cvtColor(F[0], cv2.COLOR_BGR2GRAY).mean())
    shut, sim, lip, lum, boxes = [], [], [], [], {}
    for i in range(a, z, 2):
        fs = app.get(F[i])
        if not fs:
            continue
        r = big(fs)
        lm = r.landmark_2d_106
        e = (ratio(lm[EYE_L]) + ratio(lm[EYE_R])) / 2
        shut.append(e < 0.6 * eye0)
        sim.append(float(np.dot(r.normed_embedding, r0.normed_embedding)))
        fh = r.bbox[3] - r.bbox[1]
        lip.append(float((lm[LIPS][:, 1].max() - lm[LIPS][:, 1].min()) / max(fh, 1e-6)))
        lum.append(float(cv2.cvtColor(F[i], cv2.COLOR_BGR2GRAY).mean()) / max(g0, 1e-6))
        boxes[i] = r.bbox
    if not shut:
        return None, F, (a, z), []
    m = {"eyes_shut": round(float(np.mean(shut)), 2), "face_min": round(min(sim), 2),
         "light": round(float(np.median(lum)), 2), "light_max": round(max(lum), 2),
         "mouth_std": round(float(np.std(lip)), 4), "frames": z - a}
    return m, F, (a, z), boxes


def crop(f, box, size=150):
    x0, y0, x1, y1 = box
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2 + 0.05 * (y1 - y0), 0.62 * max(x1 - x0, y1 - y0)
    xa, ya = int(max(0, cx - s)), int(max(0, cy - s))
    xb, yb = int(min(f.shape[1], cx + s)), int(min(f.shape[0], cy + s))
    return cv2.resize(f[ya:yb, xa:xb], (size, size), interpolation=cv2.INTER_AREA)


def score(m):
    """Higher is better. Sync leads; shut eyes, a relit picture, a drifting face and a dead mouth cost."""
    if not m or "conf" not in m:
        return -9.0
    s = m["conf"] - 0.6 * max(0, abs(m["offset"]) - 2)
    s -= 4.0 * max(0.0, m["eyes_shut"] - 0.2)
    s -= 6.0 * max(0.0, abs(m["light"] - 1) - 0.12)
    s -= 8.0 * max(0.0, 0.55 - m["face_min"])
    s -= 1.5 if m["mouth_std"] < 0.006 else 0.0
    return round(float(s), 2)


def syncnet_rows(paths, model=None):
    """{file name: {offset, conf}} for the takes, measured with SyncNet in this process."""
    if not paths:
        return {}
    from filmkit import faces
    from filmkit.measure import syncnet as sn
    net = sn.load_net(model)
    det = faces.load(["detection"])
    out = {}
    for p in paths:
        with tempfile.TemporaryDirectory() as tmp:
            crops, audio = sn.faces_25(det, p, tmp)
            r = sn.evaluate(net, crops, audio) if crops is not None else None
        if r:
            out[Path(p).name] = {"offset": r[0], "conf": r[1]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="")
    ap.add_argument("--since", default="", help="only takes created at or after this (\"YYYY-MM-DD HH:MM\")")
    ap.add_argument("--graphs", default="", help="which workflows' takes are candidates (comma separated names)")
    ap.add_argument("--model", help="the SyncNet weights (default <models>/lipsync_eval/syncnet_v2.model)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from filmkit.measure import syncnet as sn
    sn._cpu_only()
    from filmkit import faces
    app = faces.load(["detection", "landmark_2d_106", "recognition"])
    workflows = set(boardio.ids(a.graphs)) or {config.graph_name("ltx_lipsync"), config.graph_name("lipsync")}
    want = set(boardio.ids(a.ids))
    out_json = cfg.cut / "lipmeasure.json"
    res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    sheets = cfg.out / "review" / "lipsync" / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    todo = [s for s in boardio.shots() if boardio.is_sung(s) and (not want or s["id"] in want)]
    need = [str(cfg.at_root(t["path"])) for s in todo for _, t in candidates(s, workflows, a.since)
            if "conf" not in res.get(s["id"], {}).get(Path(t["path"]).name, {})]
    sync = syncnet_rows(need, a.model)
    picks = {}
    for s in todo:
        dur = float(s["song_out"]) - float(s["song_in"])
        rows, best = [], None
        for label, t in candidates(s, workflows, a.since):
            p = cfg.at_root(t["path"])
            lead = float((t.get("params") or {}).get("lead_in", 0) or 0)
            m, F, (lo, hi), boxes = measure(app, p, lead, dur)
            m = m or {}
            old = res.get(s["id"], {}).get(p.name, {})
            sy = sync.get(p.name) or {}
            off = sy.get("offset", old.get("offset"))
            conf = sy.get("conf", old.get("conf"))
            if conf is not None:
                m.update(offset=int(off), conf=round(float(conf), 2))
            m.update(label=label, score=score(m))
            res.setdefault(s["id"], {})[p.name] = m
            if best is None or m["score"] > best[0]:
                best = (m["score"], t["path"], label)
            if not F:
                continue
            cells = []                                     # a row of the sheet: eight moments of the line
            for i in np.linspace(lo, max(lo, hi - 1), 8).astype(int):
                k = min(boxes, key=lambda q: abs(q - i)) if boxes else None
                fr = F[min(i, len(F) - 1)]
                cells.append(crop(fr, boxes[k]) if k is not None else cv2.resize(fr, (150, 150)))
            row = np.hstack(cells)
            cap_ = (f"{label} | sync {m.get('conf', '?')} off {m.get('offset', '?')} | eyes shut "
                    f"{m.get('eyes_shut', '?')} | light {m.get('light', '?')} | face {m.get('face_min', '?')} | "
                    f"mouth {m.get('mouth_std', '?')} | score {m['score']} | {p.name[-19:-4]}")
            bar = np.zeros((22, row.shape[1], 3), np.uint8)
            cv2.putText(bar, cap_, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 255), 1, cv2.LINE_AA)
            rows += [bar, row]
        if rows:
            head = np.zeros((24, rows[0].shape[1], 3), np.uint8)
            cv2.putText(head, f"{s['id']}  {dur:.2f}s", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imwrite(str(sheets / f"{s['id']}.jpg"), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if best:
            picks[s["id"]] = {"path": best[1], "label": best[2], "score": best[0]}
        print(s["id"], "|", " ; ".join(f"{v['label']}: {v['score']}" for v in res.get(s["id"], {}).values()),
              flush=True)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    auto = cfg.cut / "lippicks_auto.json"
    allp = json.loads(auto.read_text(encoding="utf-8")) if auto.is_file() else {}
    allp.update(picks)
    auto.write_text(json.dumps(allp, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
