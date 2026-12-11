"""Background jobs started from the board: generate frames, revise, render video, TTS, and assemble cuts, one at a time.

  frames    `storyboard frames <board> --shots <ids> [--style sketch|photo] [--missing] [--count N]`
  revise    `storyboard revise <board> <shot> --request revisions/<file>.json`: the page's annotations; the request is
            checked here and written to a file, so its free text never reaches a command line
  render    custom STORYBOARD_RENDER_CMD (or --render-cmd) when configured, else built-in `storyboard render` when
            `comfy-ui-ai-video-3d-workflows` is available
  tts       built-in `storyboard tts <board>` (ElevenLabs v4 via ComfyUI)
  assemble  built-in `storyboard assemble <board>` (ffmpeg cut reel)

Jobs run in one worker thread, in order, so two GPU jobs never overlap. Each job keeps its last output lines for the
page. The command comes only from the server's configuration and validated names (board, shot ids, seeds, style,
workflow id), never from free text sent by the page. A finished job changes the board on disk; the page reloads it.
"""
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

from . import board as bd
from . import frames as fr
from . import models as fm
from . import revise as rv
from . import workflows as wf

SEEDS_RE = re.compile(r"^\d{1,9}(,\d{1,9}){0,7}$")
PROGRESS_RE = re.compile(r"^PROGRESS\s+(\d+)/(\d+)\s+(\S+)(?:\s+(.*))?$")
MAX_JOBS_KEPT = 50


class Jobs:
    def __init__(self, cfg, render_cmd=None):
        self.cfg = cfg
        self.models = fm.Checker(cfg.comfy_url)
        self.workflows = wf.WorkflowChecker(cfg.comfy_url, cfg.workflows_dir) if cfg.workflows_dir else None
        self.builtin_render = bool(cfg.workflows_dir and wf.is_valid_workflows_dir(cfg.workflows_dir))
        self.render_cmd = render_cmd if render_cmd is not None else os.environ.get("STORYBOARD_RENDER_CMD", "")
        self.q = queue.Queue()
        self.jobs = {}
        self.order = deque()
        self.lock = threading.Lock()
        self._proc = None
        self._active_jid = None
        self._cancelled = set()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- building commands (only validated parts go in)
    def _base(self):
        cmd = [sys.executable, "-m", "storyboard", "--root", str(self.cfg.root), "--boards", str(self.cfg.boards),
               "--comfy", self.cfg.comfy_url]
        if self.cfg.workflows_dir:
            cmd += ["--workflows", str(self.cfg.workflows_dir)]
        return cmd

    def _frames_cmd(self, board, shots, style, missing, count=1, slot="start"):
        cmd = self._base() + ["frames", board]
        if slot == "end":
            cmd += ["--slot", "end"]
        if shots:
            cmd += ["--shots", ",".join(shots)]
        if style:
            cmd += ["--style", style]
        if missing:
            cmd += ["--missing"]
        if count > 1:
            cmd += ["--count", str(count)]
        return cmd

    def _render_cmd(self, board, shots, seeds):
        parts = shlex.split(self.render_cmd, posix=os.name != "nt")
        parts = [p.strip('"') for p in parts]
        return [p.format(board=board, shots=",".join(shots), seeds=seeds) for p in parts]

    def submit(self, action, board, shots=(), style=None, missing=False, seeds="1", count=1, revision=None,
               slot="start", workflow=None, seed=1, fit_duration=False, picked_only=False):
        if not bd.valid_name(board) or not self.cfg.board_file(board).exists():
            raise ValueError(f"no board {board!r}")
        shots = [s for s in shots]
        if any(not bd.SHOT_ID_RE.match(s) for s in shots):
            raise ValueError("bad shot id")
        if action == "frames":
            if style not in (None, "sketch", "photo"):
                raise ValueError("style must be sketch or photo")
            count = int(count)
            if not 1 <= count <= 10:
                raise ValueError("count must be 1-10")
            if slot not in ("start", "end"):
                raise ValueError("slot must be start or end")
            b, _ = bd.load(self.cfg, board)
            key = "end_frame" if slot == "end" else "start_frame"
            todo = [x for x in b["shots"] if (not shots or x["id"] in shots) and not (missing and x.get(key))]
            if slot == "end":
                todo = [x for x in todo if x.get("start_frame")]
                if not todo:
                    raise ValueError("end frames are made from the start frame: make or pick a start frame first")
            pick = fm.end_model if slot == "end" else fm.shot_model
            self.models.require(sorted({pick(b, x) for x in todo}))  # refuse before queueing
            cmd = self._frames_cmd(board, shots, style, missing, count, slot)
        elif action == "revise":
            if len(shots) != 1:
                raise ValueError("revise needs one shot")
            req = rv.check_request(revision)
            b, _ = bd.load(self.cfg, board)
            shot = next((x for x in b["shots"] if x["id"] == shots[0]), None)
            if shot is None:
                raise ValueError(f"no shot {shots[0]}")
            req["model"] = req["model"] or fm.shot_model(b, shot)
            self.models.require([req["model"]])
            d = self.cfg.board_dir(board) / "revisions"
            for k in ("source", "annotated", "mask"):
                if k in req:
                    rv._inside(self.cfg, board, req[k])
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{shots[0]}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}.json"
            f.write_text(json.dumps(req, indent=1, ensure_ascii=False), encoding="utf-8")
            cmd = self._base() + ["revise", board, shots[0], "--request", str(f)]
        elif action == "render":
            if not shots:
                raise ValueError("render needs shot ids")
            if not SEEDS_RE.match(seeds or ""):
                raise ValueError("seeds: up to 8 numbers, comma separated")
            if self.render_cmd:
                cmd = self._render_cmd(board, shots, seeds)
            elif self.builtin_render and self.workflows:
                if workflow is not None and workflow != "" and not (isinstance(workflow, str) and bd.WORKFLOW_RE.match(workflow)):
                    raise ValueError("bad workflow name")
                b, _ = bd.load(self.cfg, board)
                by_id = {x["id"]: x for x in b["shots"]}
                wf_ids = set()
                for sid in shots:
                    sh = by_id.get(sid)
                    if sh is None:
                        raise ValueError(f"no shot {sid}")
                    wid = workflow or sh.get("workflow")
                    if not wid:
                        raise ValueError(f"shot {sid} has no workflow set")
                    wf_ids.add(wid)
                self.workflows.require(sorted(wf_ids))
                cmd = self._base() + ["render", board, "--shots", ",".join(shots), "--seeds", seeds]
                if workflow:
                    cmd += ["--workflow", workflow]
            else:
                raise ValueError("rendering is not configured on this server (STORYBOARD_RENDER_CMD or --workflows)")
        elif action == "tts":
            if not (self.builtin_render and self.workflows):
                raise ValueError("TTS is not configured on this server (--workflows / STORYBOARD_WORKFLOWS)")
            seed_int = int(seed)
            if not 0 <= seed_int <= 4294967295:
                raise ValueError("seed must be 0-4294967295")
            self.workflows.require(["tts-elevenlabs-v4"])
            cmd = self._base() + ["tts", board, "--seed", str(seed_int)]
            if shots:
                cmd += ["--shots", ",".join(shots)]
            if fit_duration:
                cmd += ["--fit-duration"]
        elif action == "assemble":
            if not shutil.which("ffmpeg"):
                raise ValueError("ffmpeg is not available on PATH")
            cmd = self._base() + ["assemble", board]
            if picked_only:
                cmd += ["--picked-only"]
        else:
            raise ValueError("action must be frames, revise, render, tts or assemble")
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "action": action, "board": board, "shots": shots, "status": "queued",
               "created": time.strftime("%H:%M:%S"), "log": deque(maxlen=40), "progress": None, "returncode": None}
        with self.lock:
            self.jobs[jid] = job
            self.order.append(jid)
            while len(self.order) > MAX_JOBS_KEPT:
                self.jobs.pop(self.order.popleft(), None)
        self.q.put((jid, cmd))
        return self.view(job)

    def cancel(self, job_id):
        """Cancel a queued job or terminate the active job and ask ComfyUI to interrupt GPU execution."""
        proc = None
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ValueError(f"no job {job_id!r}")
            if job["status"] in ("done", "failed", "cancelled"):
                return self.view(job)
            self._cancelled.add(job_id)
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["finished"] = time.strftime("%H:%M:%S")
                job["log"].append("cancelled")
                return self.view(job)
            if self._active_jid == job_id and self._proc is not None:
                proc = self._proc
                job["log"].append("cancelling...")
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                fr.Comfy(self.cfg.comfy_url).interrupt()
            except Exception:
                pass
        with self.lock:
            return self.view(self.jobs[job_id])

    def _worker(self):
        while True:
            jid, cmd = self.q.get()
            with self.lock:
                job = self.jobs.get(jid)
                if not job or jid in self._cancelled:
                    continue
                job["status"] = "running"
                job["started"] = time.strftime("%H:%M:%S")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "STORYBOARD_ROOT": str(self.cfg.root),
                   "STORYBOARD_BOARDS": str(self.cfg.boards)}
            if self.cfg.workflows_dir:
                env["STORYBOARD_WORKFLOWS"] = str(self.cfg.workflows_dir)
            try:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", env=env)
                with self.lock:
                    self._proc = p
                    self._active_jid = jid
                    if jid in self._cancelled:
                        try:
                            p.terminate()
                        except OSError:
                            pass
                for line in p.stdout:
                    line = line.rstrip()
                    if not line:
                        continue
                    m = PROGRESS_RE.match(line)
                    if m:
                        cur, tot, sid, detail = int(m.group(1)), int(m.group(2)), m.group(3), (m.group(4) or "").strip()
                        job["progress"] = {"current": cur, "total": tot, "shot": sid, "detail": detail}
                        job["log"].append(f"[{cur}/{tot}] {sid}" + (f" {detail}" if detail else ""))
                    else:
                        job["log"].append(line[:300])
                rc = p.wait()
                with self.lock:
                    job["returncode"] = rc
                    if jid in self._cancelled:
                        job["status"] = "cancelled"
                    else:
                        job["status"] = "done" if rc == 0 else "failed"
            except OSError as e:
                job["log"].append(f"could not start: {e}")
                job["status"] = "failed"
            finally:
                with self.lock:
                    if self._active_jid == jid:
                        self._proc = None
                        self._active_jid = None
                    job["finished"] = time.strftime("%H:%M:%S")

    @staticmethod
    def view(job):
        return {k: (list(v) if isinstance(v, deque) else v) for k, v in job.items()}

    def list(self, board=None):
        with self.lock:
            return [self.view(self.jobs[j]) for j in self.order if board is None or self.jobs[j]["board"] == board]
