"""One picture from GPT image through the Codex CLI: the fallback for a frame the local image workflows cannot hold.

  python -m filmkit.frames.codex_image out.png "what the picture is" reference_1.png [reference_2.png ...]
                                       [--format "wide 16:9 landscape"] [--style "..."] [--dry-run]
  python -m filmkit.frames.codex_image --jobs jobs.json [--par 3] [--only ID,ID]

The local workflows come first (frames/frames.py: Ideogram 4.6 with references). This is for the frames they keep
getting wrong after a few seeds: a hand on a prop, a wide shot where the face must still be the character's, a costume
from one reference on the face from another. Say which reference is which in the prompt ("the woman's face and hair
from reference image 1, the coat from reference image 2"). The references are attached in the order given.

It is an OUTSIDE, PAID service: the picture is made on the Codex account that is logged in on this machine, and the
prompt and the reference pictures leave it. People are described by how they look, never by name; nothing in a
prompt names the film, the song, the project or the director. Do not use it without the say-so of whoever pays.

Codex runs in an empty scratch folder (FILMKIT_SCRATCH) with a read-only sandbox and is asked only to call its image
tool. The picture it makes lands in <CODEX_HOME, default ~/.codex>/generated_images/<session id>/ and is copied to
out.png; out.json keeps the prompt, the references and the session. The picture is found by the run's OWN session id,
so several can run at once (--par): finding it by "whatever is new in the folder" handed one job's picture to another
when two ran together. Only a run that prints no session id falls back to "new since this run started", and only when
it runs alone.

A jobs file is a list of {"id"?, "out", "what", "refs", "format"?, "style"?}; relative paths are taken from the jobs
file's folder. A job whose picture exists is skipped (delete it to redo), so a later job can use an earlier job's
picture as a reference, and a stopped list can be run again. A job that comes back without a picture is tried once
more (the tool sometimes answers without making one).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filmkit import config

STYLE = ("Photorealistic live-action film still, natural skin and fabric texture, cinematic lighting. No text, no "
         "captions, no logos, no watermark, no borders.")
FORMAT = "wide 16:9 landscape"


def generated_dir():
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "generated_images"


def prompt_for(what, n_refs, fmt=FORMAT, style=STYLE):
    return ("Use your image generation tool to make exactly ONE picture and then stop. Do not run shell commands, do "
            "not read or write files, do not ask questions. "
            + (f"The attached pictures are references, numbered in the order attached (reference image 1 to "
               f"{n_refs}). " if n_refs else "")
            + f"The picture: {fmt} format. {what} {style} When the picture is made, answer with the single word DONE.")


def make(out, what, refs, fmt=FORMAT, style=STYLE, dry=False, alone=True, timeout=1200):
    """Make one picture; True when out.png was written."""
    cfg = config.get()
    out = Path(out)
    refs = [Path(r) for r in refs]
    missing = [str(r) for r in refs if not r.is_file()]
    if missing:
        print(f"{out.name}: SKIPPED, missing reference {missing}", flush=True)
        return False
    prompt = prompt_for(what, len(refs), fmt, style)
    scratch = cfg.scratch / "codex" / f"job_{int(time.time() * 1000)}_{os.getpid()}_{id(out) % 10000}"
    cmd_head = [cfg.codex, "exec", "--skip-git-repo-check", "-s", "read-only", "-C", str(scratch),
                "-o", str(scratch / "last.txt")]
    if dry:
        print(" ".join(cmd_head + [f"-i ref{k + 1}" for k in range(len(refs))] + ["-"]))
        print(prompt)
        return True
    scratch.mkdir(parents=True, exist_ok=True)
    attach = []
    for k, r in enumerate(refs):
        p = scratch / f"ref{k + 1}{r.suffix.lower()}"
        shutil.copyfile(r, p)
        attach += ["-i", str(p)]
    gen = generated_dir()
    before = set(gen.rglob("*.png")) if alone and gen.is_dir() else set()
    t0 = time.time()
    r = subprocess.run(cmd_head + attach + ["-"], input=prompt, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, shell=(os.name == "nt"))
    said = (r.stdout or "") + (r.stderr or "")
    (scratch / "codex_out.txt").write_text((r.stdout or "") + "\n---stderr---\n" + (r.stderr or ""), encoding="utf-8")
    m = re.search(r"session id:\s*([0-9a-f-]{20,})", said, re.I)
    session = m.group(1) if m else None
    pics = []
    if session and (gen / session).is_dir():
        pics = sorted((gen / session).glob("*.png"), key=lambda p: p.stat().st_mtime)
    elif alone and gen.is_dir():
        pics = sorted(set(gen.rglob("*.png")) - before, key=lambda p: p.stat().st_mtime)
    if not pics:
        print(f"{out.name}: NO PICTURE (exit {r.returncode}, session {session}) {(r.stderr or '')[-600:]}"
              f"  (codex output kept in {scratch})", flush=True)
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pics[-1], out)
    out.with_suffix(".json").write_text(json.dumps(
        {"what": what, "prompt": prompt, "model": "gpt-image via codex", "refs": [str(x) for x in refs],
         "session": session, "source": str(pics[-1]), "seconds": round(time.time() - t0)}, indent=1,
        ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"{out.name}: made in {time.time() - t0:.0f}s", flush=True)
    return True


def run_jobs(jobs_file, fmt, style, par=1, only=None, dry=False):
    base = Path(jobs_file).resolve().parent
    todo = []
    for job in json.loads(Path(jobs_file).read_text(encoding="utf-8")):
        if only and job.get("id") not in only:
            continue
        out = base / job["out"]
        if out.is_file():
            print(f"{out.name}: there already", flush=True)
            continue
        todo.append((job, out))

    def one(item):
        job, out = item
        refs = [base / r for r in job.get("refs", [])]
        for _ in (1, 2):                                     # one retry: the tool sometimes answers without a picture
            if make(out, job["what"], refs, job.get("format", fmt), job.get("style", style), dry, alone=par <= 1):
                return True
        return False

    if par <= 1:
        done = [one(i) for i in todo]
    else:
        with ThreadPoolExecutor(par) as ex:
            done = list(ex.map(one, todo))
    print(f"done {sum(done)} of {len(todo)}")
    return all(done)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?")
    ap.add_argument("what", nargs="?")
    ap.add_argument("refs", nargs="*")
    ap.add_argument("--jobs", help="a JSON list of jobs")
    ap.add_argument("--par", type=int, default=1, help="jobs at a time (safe: each run is found by its session id)")
    ap.add_argument("--only", help="with --jobs: only these job ids (comma separated)")
    ap.add_argument("--format", default=FORMAT)
    ap.add_argument("--style", default=STYLE)
    ap.add_argument("--dry-run", action="store_true", help="print the command and the prompt, send nothing")
    config.add_args(ap, only={"codex", "scratch"})
    a = ap.parse_args()
    config.from_args(a)
    if a.jobs:
        only = set(a.only.split(",")) if a.only else None
        sys.exit(0 if run_jobs(a.jobs, a.format, a.style, a.par, only, a.dry_run) else 1)
    if not (a.out and a.what):
        ap.error("out and what are needed (or --jobs)")
    sys.exit(0 if make(a.out, a.what, a.refs, a.format, a.style, a.dry_run) else 1)


if __name__ == "__main__":
    main()
