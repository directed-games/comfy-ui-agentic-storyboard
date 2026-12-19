"""Where the toolkit finds things: one place for every path and address the tools use.

Every value comes from an environment variable, and every tool's command line can override it with the flag listed
next to it (`config.add_args` adds the flags, `config.from_args` reads them). Nothing here reads a file or touches
the network when it is imported: a value is only worked out when a tool asks for it, so `--help` always works.

The folder layout the tools assume (all of it can be moved with the variables below):

    <root>/                              STORYBOARD_ROOT: the ComfyUI folder that holds input/, output/ and models/
      <boards>/<board>/storyboard.json   the board (STORYBOARD_BOARDS, FILMKIT_BOARD)
      <boards>/<board>/takes/            takes on the board; takes/extra/ for layers, plates and candidates
      <boards>/<board>/frames/ refs/ audio/   frames, reference pictures, the song and per-shot voice files
      input/audio/stems/<board>/         vocals.wav, no_vocals.wav, beats.json, words.json (FILMKIT_STEMS)
      output/storyboards/<board>/        everything the tools make (FILMKIT_OUT)
        cut/  cut/post/  cut/shots/  cut/layers/   the edit, shots made in the edit, trims, layer clips
        shoot/                           frames made outside the board (GPT image, plates, dry frames)
        tests/                           one-off takes that do not go on the board
        work/                            the film's own config (film.json) and plans (FILMKIT_WORK)
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

# (attribute, environment variable, command-line flag, what it is). The README's table is written from this list.
VARS = [
    ("root", "STORYBOARD_ROOT", "--root",
     "the ComfyUI folder that holds input/, output/ and models/ (the storyboard app uses the same variable)"),
    ("boards", "STORYBOARD_BOARDS", "--boards", "the folder of boards (default <root>/storyboards, as in the app)"),
    ("board", "FILMKIT_BOARD", "--board", "the board (a folder name under the boards folder) the tools work on"),
    ("out", "FILMKIT_OUT", "--out-dir", "where the tools write (default <root>/output/storyboards/<board>)"),
    ("work", "FILMKIT_WORK", "--work",
     "the film's config and plans: film.json, take_extra.json ... (default <out>/work)"),
    ("film_file", "FILMKIT_FILM", "--film-config", "the film's per-shot config (default <work>/film.json)"),
    ("stems", "FILMKIT_STEMS", "--stems",
     "the song's stems: vocals.wav, no_vocals.wav, beats.json, words.json (default <root>/input/audio/stems/<board>)"),
    ("song", "FILMKIT_SONG", "--song",
     "the master mix the film is cut to (default <board dir>/audio/<board>_master.wav)"),
    ("words_file", "FILMKIT_WORDS", "--words", "the song's word timings from listen.py (default <stems>/words.json)"),
    ("comfy_url", "COMFY_URL", "--comfy-url", "the ComfyUI server (default http://127.0.0.1:8188)"),
    ("comfy_output", "COMFY_OUTPUT", "--comfy-output", "ComfyUI's output folder (default <root>/output)"),
    ("comfy_input", "COMFY_INPUT", "--comfy-input", "ComfyUI's input folder (default <root>/input)"),
    ("models", "COMFY_MODELS", "--models-dir", "ComfyUI's models folder (default <root>/models)"),
    ("comfy_python", "COMFY_PYTHON", "--comfy-python",
     "the Python of ComfyUI's own environment, which has torch, insightface and onnxruntime (default: this Python)"),
    ("comfy_install", "COMFY_INSTALL", "--comfy-install",
     "the ComfyUI install folder (custom_nodes/, for example workflows shipped with a node pack)"),
    ("insightface_home", "INSIGHTFACE_HOME", "--insightface",
     "the folder holding models/buffalo_l/ for InsightFace (default ~/.insightface)"),
    ("workflows", "STORYBOARD_WORKFLOWS", "--workflows",
     "the comfy-ui-ai-video-3d-workflows checkout whose workflows/api/*.json graphs the tools run"),
    ("workflows_ref", "FILMKIT_WORKFLOWS_REF", "--workflows-ref",
     "optional git ref (a branch) of that checkout to read the graphs from, instead of the files on disk"),
    ("blender", "BLENDER_EXE", "--blender", "the Blender executable for previz (default: blender on PATH)"),
    ("codex", "CODEX_EXE", "--codex", "the Codex CLI for GPT image frames (default: codex on PATH)"),
    ("scratch", "FILMKIT_SCRATCH", "--scratch",
     "an empty folder for Codex jobs and temp files (default: the system temp)"),
    ("font", "FILMKIT_FONT", "--font", "a .ttf for labels and titles (default: the first common font found)"),
    ("fps", "FILMKIT_FPS", "--fps", "the film's frame rate (default 24)"),
]
_FLAGS = {attr: flag for attr, _, flag, _ in VARS}
_ENVS = {attr: env for attr, env, _, _ in VARS}

# The ComfyUI workflow graphs the tools run, by role: names of workflows/api/<name>.json in the workflows repo.
# Override one with FILMKIT_GRAPH_<ROLE> (e.g. FILMKIT_GRAPH_MOVEMENT) or a "graphs" section in film.json.
GRAPHS = {
    "movement": ("movement-pikah3",
                 "MiniMax H3 + Pika Flex image-to-video: movement takes, background plates, per-person layers, "
                 "the light re-render of a stack (takes/h3.py, takes/take.py, layers/unify.py)"),
    "lipsync": ("dialogue-h3",
                "H3 lipsync from a start frame and a voice, run through the storyboard app's renderer (takes/lip.py)"),
    "ltx_lipsync": ("dialogue-ltx25distilled",
                    "LTX 2.5 distilled lipsync: voice, optionally the words (takes/ltxlip.py, takes/redub.py)"),
}


def graph_name(role):
    """The workflow name for a role (see GRAPHS)."""
    v = os.environ.get(f"FILMKIT_GRAPH_{role.upper()}")
    if v:
        return v
    try:
        v = film("graphs").get(role)
    except Exception:
        v = None
    return v or GRAPHS[role][0]


class Config:
    """Paths and addresses, from overrides (command line), then the environment, then the defaults."""

    def __init__(self, **over):
        self._over = {k: v for k, v in over.items() if v not in (None, "")}

    def raw(self, attr):
        if attr in self._over:
            return str(self._over[attr])
        return os.environ.get(_ENVS[attr]) or None

    def _path(self, attr, default):
        """The override or variable as a Path, else the default (a callable, so a default that needs the board is
        only worked out when no override is given)."""
        v = self.raw(attr)
        if v:
            return Path(v).expanduser()
        return default() if callable(default) else default

    # ------------------------------------------------------------------------------------------------- the board
    @property
    def root(self):
        return self._path("root", lambda: Path.cwd())

    @property
    def boards(self):
        return self._path("boards", lambda: self.root / "storyboards")

    @property
    def board(self):
        v = self.raw("board")
        if not v:
            sys.exit("No board: set FILMKIT_BOARD or pass --board <name> (a folder under the boards folder).")
        return v

    @property
    def board_dir(self):
        return self.boards / self.board

    @property
    def board_file(self):
        return self.board_dir / "storyboard.json"

    @property
    def takes(self):
        return self.board_dir / "takes"

    @property
    def extra_takes(self):
        """Takes that are not a board shot's own: layers, plates, candidates (takes/extras.py renders them)."""
        return self.takes / "extra"

    @property
    def frames(self):
        return self.board_dir / "frames"

    @property
    def refs(self):
        return self.board_dir / "refs"

    @property
    def audio(self):
        return self.board_dir / "audio"

    @property
    def vocal_dir(self):
        """Per-shot voice files (audio/vocal/<ID>_vocal.wav), the lipsync takes' driving audio."""
        return self.audio / "vocal"

    @property
    def film_clips(self):
        """What the board's playback plays for each shot (edit/filmclips.py writes it)."""
        return self.board_dir / "film_clips.json"

    # ------------------------------------------------------------------------------------------------ the output
    @property
    def out(self):
        return self._path("out", lambda: self.root / "output" / "storyboards" / self.board)

    @property
    def work(self):
        return self._path("work", lambda: self.out / "work")

    @property
    def film_file(self):
        return self._path("film_file", lambda: self.work / "film.json")

    @property
    def keep(self):
        """Copies of clips as they were before a tool changed them in place."""
        return self.work / "_keep"

    @property
    def cut(self):
        return self.out / "cut"

    @property
    def post(self):
        """Shots made in the edit (composites, titles, layered lipsync): cut/post/<ID>.mp4; the edit plays these
        first."""
        return self.cut / "post"

    @property
    def shoot(self):
        return self.out / "shoot"

    @property
    def tests(self):
        return self.out / "tests"

    # -------------------------------------------------------------------------------------------------- the song
    @property
    def stems(self):
        return self._path("stems", lambda: self.root / "input" / "audio" / "stems" / self.board)

    @property
    def vocals(self):
        return self.stems / "vocals.wav"

    @property
    def beats_file(self):
        return self.stems / "beats.json"

    @property
    def words_file(self):
        return self._path("words_file", lambda: self.stems / "words.json")

    @property
    def song(self):
        return self._path("song", lambda: self.audio / f"{self.board}_master.wav")

    # ---------------------------------------------------------------------------------------------- the machines
    @property
    def comfy_url(self):
        return (self.raw("comfy_url") or "http://127.0.0.1:8188").rstrip("/")

    @property
    def comfy_output(self):
        return self._path("comfy_output", lambda: self.root / "output")

    @property
    def comfy_input(self):
        return self._path("comfy_input", lambda: self.root / "input")

    @property
    def models(self):
        return self._path("models", lambda: self.root / "models")

    @property
    def comfy_python(self):
        return self.raw("comfy_python") or sys.executable

    @property
    def comfy_install(self):
        return self._path("comfy_install", None)

    @property
    def insightface_home(self):
        return str(self._path("insightface_home", lambda: Path("~/.insightface").expanduser()))

    @property
    def workflows(self):
        v = self.raw("workflows")
        if v:
            return Path(v).expanduser()
        try:                                    # the storyboard app's own search: a sibling checkout, or under root
            from storyboard.board import discover_workflows_dir
            found = discover_workflows_dir(self.root)
        except Exception:
            found = None
        if not found:
            sys.exit("No workflows repo: set STORYBOARD_WORKFLOWS or pass --workflows "
                     "<comfy-ui-ai-video-3d-workflows checkout>.")
        return Path(found)

    @property
    def workflows_ref(self):
        return self.raw("workflows_ref")

    @property
    def blender(self):
        return self.raw("blender") or "blender"

    @property
    def codex(self):
        return self.raw("codex") or "codex"

    @property
    def scratch(self):
        return self._path("scratch", lambda: Path(tempfile.gettempdir()) / "filmkit")

    @property
    def font(self):
        v = self.raw("font")
        if v:
            return v
        for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc"):
            for d in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path("/usr/share/fonts/truetype/dejavu"),
                      Path("/Library/Fonts"), Path("/System/Library/Fonts")):
                if (d / name).is_file():
                    return str(d / name)
        return "arial.ttf"                      # PIL then searches its own paths

    @property
    def fps(self):
        return int(self.raw("fps") or 24)

    # ------------------------------------------------------------------------------------------------- helpers
    def rel(self, p):
        """A path as the board stores it: relative to the root, with forward slashes."""
        return Path(p).resolve().relative_to(self.root.resolve()).as_posix()

    def at_root(self, rel_path):
        """A board path (relative to the root) as an absolute path."""
        return self.root / rel_path

    def comfy_prefix(self, *parts):
        """A filename_prefix for a SaveImage/SaveVideo node, so ComfyUI writes under this board's output folder."""
        if not (self.raw("out") or self.raw("board")):
            base = "filmkit/film"                # no board set: a neutral folder in ComfyUI's output
        else:
            try:
                base = self.out.resolve().relative_to(self.comfy_output.resolve()).as_posix()
            except ValueError:
                base = f"filmkit/{self.raw('board') or 'film'}"
        return "/".join([base, *parts])

    def sb_config(self):
        """The storyboard app's own Config for the same root and boards: its load/save keep a history and check the
        board, so every write to storyboard.json goes through it."""
        from storyboard import board as bd
        return bd.Config.from_env(root=str(self.root), boards=str(self.boards), comfy_url=self.comfy_url,
                                  workflows_dir=self.raw("workflows") or None)

    def describe(self):
        rows = []
        for attr, env, flag, _ in VARS:
            try:
                v = getattr(self, attr)
            except SystemExit:
                v = "(not set)"
            rows.append(f"{env:24} {flag:16} {v}")
        return "\n".join(rows)


_active = None


def get():
    """The active Config: the one `from_args` made, else one from the environment."""
    global _active
    if _active is None:
        _active = Config()
    return _active


def use(cfg):
    global _active
    _active = cfg
    return cfg


def add_args(ap, only=None):
    """Add the override flags to an argparse parser (all of them, or the attributes named in `only`)."""
    g = ap.add_argument_group("where things are (each overrides its environment variable; see filmkit/README.md)")
    for attr, env, flag, what in VARS:
        if only and attr not in only:
            continue
        g.add_argument(flag, dest=f"cfg_{attr}", default=None, metavar=env, help=what)
    return ap


def from_args(args):
    """Make the active Config from parsed args (flags added by add_args) and the environment; returns it."""
    over = {k[4:]: v for k, v in vars(args).items() if k.startswith("cfg_")}
    return use(Config(**over))


def film(section=None, default=None):
    """The film's own config (film.json in the work folder): per-shot tables that used to live in the scripts.
    With `section`, that part of it (or `default`). A missing file is an empty config."""
    import json
    f = get().film_file
    data = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if section is None:
        return data
    return data.get(section, {} if default is None else default)


def run_tool(module, args, python=None, **kw):
    """Run another filmkit tool as `python -m filmkit.<module> ...` with this repo on the path (for tools that must run
    in ComfyUI's Python: pass python=get().comfy_python). The active Config's overrides are passed on as variables."""
    import subprocess
    env = dict(os.environ, **kw.pop("env", {}))
    repo = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for attr, v in get()._over.items():
        env[_ENVS[attr]] = str(v)
    mod = module if module.startswith("filmkit.") else f"filmkit.{module}"
    return subprocess.run([python or sys.executable, "-m", mod, *[str(a) for a in args]], env=env, **kw)


def main():
    ap = argparse.ArgumentParser(description="Print where the toolkit looks for things, from the environment and "
                                             "flags.")
    add_args(ap)
    print(from_args(ap.parse_args()).describe())


if __name__ == "__main__":
    main()
