"""The calls to a running ComfyUI that the tools share: queue state, upload, run a graph and collect what it saved,
free the card, and load a workflow graph from the workflows repo.

The rules every tool keeps (each one cost a night's batch once):
- Nothing is queued on a ComfyUI that is working on something else, unless the caller asks to wait (`behind`):
  two jobs on a 24 GB card at once spill into shared memory and can take the machine down.
- Models are freed (`/free`) only when the queue is empty, never in the middle of a queue.
- ComfyUI answers slowly, or not at all for a while, when it samples or decodes: a read that times out is asked again.
- A finished file is copied out of ComfyUI's output folder; the leftover is only tidied when Windows lets go of it.

  python -m filmkit.comfy idle [--minutes 40]     wait until the queue is empty (exit 1 if it never is)
  python -m filmkit.comfy giveway                 let a running render chain queue its next take first
  python -m filmkit.comfy queue                   print what is running and waiting
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from filmkit import config


def url():
    return config.get().comfy_url


def api(path, data=None, timeout=300, tries=30):
    """GET (data None) or POST JSON to ComfyUI; the reply as JSON. Timeouts are retried, HTTP errors are not."""
    for k in range(tries):
        req = urllib.request.Request(url() + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            return json.loads(body.decode()) if body else {}
        except (TimeoutError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError) or k == tries - 1 or data is not None:
                raise
            time.sleep(5)


def view(item, timeout=180):
    """The bytes of one saved output ({filename, subfolder, type})."""
    q = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item.get("subfolder", ""),
                                "type": item.get("type", "output")})
    with urllib.request.urlopen(f"{url()}/view?{q}", timeout=timeout) as r:
        return r.read()


def busy():
    """Number of running + waiting prompts."""
    q = api("/queue", timeout=60)
    return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))


def start(wait=False):
    """Refuse to start while ComfyUI works on something else, unless wait (then wait for the queue to empty)."""
    while busy():
        if not wait:
            sys.exit("ComfyUI is working on something else: not starting (--wait / --queue to queue behind it)")
        time.sleep(5)


def wait_idle(minutes=40, poll=10):
    """True once the queue is empty, False if it never was within `minutes`."""
    for _ in range(int(minutes * 60 / poll)):
        if not busy():
            return True
        time.sleep(poll)
    return False


def giveway(settle=30):
    """Let a running render chain have its turn. A chain take waits for an EMPTY queue (and gives up after a while),
    so side jobs queued one after another can starve it. Call this before each side job: it waits for the queue to
    empty, gives the chain `settle` seconds to queue its next take, and returns (the side job then queues behind)."""
    wait_idle(minutes=60)
    time.sleep(settle)


def free_when_idle(tries=60):
    """Unload ComfyUI's models, only when its queue is empty (never mid-queue): between two model families (a lipsync
    model and a movement model), so the two never sit on the card together."""
    for _ in range(tries):
        if not busy():
            api("/free", {"unload_models": True, "free_memory": True}, timeout=60)
            time.sleep(8)
            return True
        time.sleep(10)
    return False


def upload(data, name, subfolder="filmkit"):
    """Put media bytes (or a file path) into ComfyUI's input folder; returns the name a loader node takes."""
    if isinstance(data, (str, Path)):
        data = Path(data).read_bytes()
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n{subfolder}\r\n'.encode(),
             f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
             (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
              "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()]
    req = urllib.request.Request(url() + "/upload/image", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return f"{d['subfolder']}/{d['name']}" if d.get("subfolder") else d["name"]


def queue(graph):
    """Queue an API graph; its prompt id. A refused graph ends the tool with ComfyUI's reason."""
    try:
        return api("/prompt", {"prompt": graph}, timeout=60)["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit("ComfyUI rejected the graph: " + e.read().decode(errors="replace")[:3000])


def wait(pid, poll=10, timeout=None):
    """Wait for a queued prompt; its history entry. ComfyUI answers slowly while it samples: errors are waited out."""
    t0 = time.time()
    while True:
        time.sleep(poll)
        try:
            h = api(f"/history/{pid}", timeout=120)
        except Exception as e:
            print("  (waiting:", str(e)[:40], ")", flush=True)
            continue
        if pid in h:
            return h[pid]
        if timeout and time.time() - t0 > timeout:
            sys.exit(f"still running after {timeout} s; prompt {pid}")


def failed(entry):
    """None when the run succeeded, else ComfyUI's error messages."""
    st = entry.get("status", {})
    if st.get("status_str") == "success":
        return None
    return [m for m in st.get("messages", []) if m and m[0] in ("execution_error", "execution_interrupted")] or st


def outputs(entry, kinds=("videos", "gifs", "images", "audio"), suffix=None):
    """The saved outputs of a finished run, in node then name order; optionally only files ending in `suffix`."""
    found = [f for o in entry.get("outputs", {}).values() for k, v in o.items() if (k in kinds or not kinds)
             and isinstance(v, list) for f in v if isinstance(f, dict) and f.get("filename")
             and f.get("type", "output") == "output"]
    if suffix:
        found = [f for f in found if str(f["filename"]).endswith(suffix)]
    return found


def run_images(graph, timeout=1800):
    """Queue a graph, wait, return the images it saved as [(filename, bytes)] in name order."""
    pid = queue(graph)
    entry = wait(pid, poll=1, timeout=timeout)
    bad = failed(entry)
    if bad:
        sys.exit("ComfyUI error: " + json.dumps(bad)[:3000])
    items = sorted(outputs(entry, ("images",)), key=lambda i: i["filename"])
    return [(i["filename"], view(i)) for i in items]


def wait_turn(behind=False, patience=1200):
    """Before a take: wait for a short job (a cut-out between two takes) to finish, never stack on it. behind=True
    queues straight behind whatever runs (one test behind a take; never for a batch: two batches must not
    interleave)."""
    if behind:
        return
    waited = 0
    n = busy()
    while n and waited < patience:
        if not waited:
            print(f"  ComfyUI has {n} job(s): waiting for the queue to empty", flush=True)
        time.sleep(15)
        waited += 15
        n = busy()
    if n:
        sys.exit(f"ComfyUI has {n} job(s) queued or running: not adding a take on top of them.")


def run_video(graph, name, meta, out_dir, behind=False):
    """Run a video graph and copy its .mp4 to <out_dir>/<name>.mp4, with a .json beside it of what made it (meta,
    plus the prompt id and the seconds it took). Returns the path, or None when the run failed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wait_turn(behind)
    t0 = time.time()
    pid = queue(graph)
    print(name, "queued", pid, flush=True)
    entry = wait(pid)
    bad = failed(entry)
    if bad:
        print("FAILED", json.dumps(bad)[:1500], flush=True)
        return None
    files = outputs(entry, suffix=".mp4")
    if not files:
        print("FAILED: the graph saved no .mp4", flush=True)
        return None
    src = config.get().comfy_output / files[0].get("subfolder", "") / files[0]["filename"]
    dst = out_dir / f"{name}.mp4"
    shutil.copyfile(src, dst)
    if src.parent.resolve() == dst.parent.resolve() and src.name != dst.name:
        for _ in range(5):                      # Windows may hold the new file for a moment: the copy is what counts,
            try:                                # the leftover is only tidied if it lets go
                src.unlink()
                break
            except OSError:
                time.sleep(2)
    try:
        made = str(src.relative_to(config.get().comfy_output))
    except ValueError:
        made = str(src)
    meta = dict(meta, job=pid, seconds_to_make=round(time.time() - t0, 1), comfy_file=made)
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(name, "done in", meta["seconds_to_make"], "s ->", dst, flush=True)
    return dst


def load_graph(name):
    """An API graph from the workflows repo: workflows/api/<name>.json, read from FILMKIT_WORKFLOWS_REF (a branch of
    that checkout) when it is set, else from the file on disk. A fresh copy every call: callers change it."""
    cfg = config.get()
    rel = f"workflows/api/{name}.json"
    if cfg.workflows_ref:
        raw = subprocess.run(["git", "-C", str(cfg.workflows), "show", f"{cfg.workflows_ref}:{rel}"],
                             capture_output=True, check=True).stdout
        return json.loads(raw.decode("utf-8"))
    return json.loads((cfg.workflows / rel).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["idle", "giveway", "queue"])
    ap.add_argument("--minutes", type=float, default=40)
    config.add_args(ap, only={"comfy_url"})
    a = ap.parse_args()
    config.from_args(a)
    if a.cmd == "idle":
        sys.exit(0 if wait_idle(a.minutes) else 1)
    if a.cmd == "giveway":
        giveway()
        return
    q = api("/queue", timeout=60)
    print(f"running {len(q.get('queue_running', []))}, waiting {len(q.get('queue_pending', []))}")


if __name__ == "__main__":
    main()
