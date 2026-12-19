# filmkit: video-generation tools for a board

`filmkit` is the set of tools that turned a board into a finished music video: movement and lipsync takes on local
video models (MiniMax H3, LTX 2.5) through ComfyUI, start frames from reference pictures, one layer per person cut
out and stacked, rain and moving backgrounds as layers of their own, action re-timed to real speed, lipsync measured
and corrected, the edit cut against the song, and the board kept in step with the film so the director can follow it
and approve there.

Each tool's docstring (`--help`) says what it does and **why it exists**: the failure of the video model it answers,
what was measured, what worked. That is most of the value; read it before using a tool.

## Where it came from

- Most tools come from the scripts of one finished production (a 4-minute music video of about 120 shots, cut from
  several hundred generated takes). They were written for one board, with paths, shot ids and per-shot tables inside;
  here every path comes from the configuration below, every per-shot table lives in the film's own `film.json`, and
  one-off shot scripts that held a reusable technique became parameterised tools.
- The file-in/file-out tools `clips.py`, `faces.py`, `audio/listen.py`, `audio/lead_in_audio.py`,
  `frames/codex_image.py` (merged), `layers/matte.py` (merged), `layers/comp.py`, `layers/plate.py`,
  `layers/face_lock.py`, `measure/background_motion.py`, `measure/likeness.py`, `measure/sync_lag.py`,
  `timing/trim.py`, `timing/join.py`, `timing/walk_cadence.py`, `edit/assemble.py` and `edit/sheets.py clips` come from
  `tools/film/` of the workflows repository (`comfy-ui-ai-video-3d-workflows`, branch `film-toolkit`), an earlier
  public port from an earlier production. They are included here so the toolkit stands alone; only their imports and
  usage lines changed (`clips.py` also retries ComfyUI reads that time out while it samples, `matte.py` gained the
  `--start`/`--seconds`/`--queue` of the later production's copy, and `codex_image.py` its per-session lookup and
  parallel job runner).

## Running a tool

From the root of this repository:

```
python -m filmkit.<stage>.<tool> --help
python -m filmkit.takes.take SHOT01,SHOT02 --seed 7 --board my_board
```

From anywhere else, put this repository on the path: `PYTHONPATH=<repo> python -m filmkit...`. Tools that look at
faces or run SyncNet need ComfyUI's own Python (torch, insightface, onnxruntime): run them with `COMFY_PYTHON`
(`<comfy python> -m filmkit.measure.syncnet ...` with `PYTHONPATH=<repo>`). Every tool's docstring says which Python it
needs and whether ComfyUI must be running. `python -m filmkit.config` prints where the tools will look.

Needs: Python 3.10+, `ffmpeg` and `ffprobe` on PATH, numpy, Pillow, opencv-python. Per tool, as its docstring says:
insightface + onnxruntime (faces), torch + scipy (SyncNet, retime), openai-whisper + librosa (`audio/listen.py`),
soundfile (`audio/dryvox.py`), Blender (`previz/`), the Codex CLI (`frames/codex_image.py`). On the ComfyUI side: the
MiniMax H3 nodes, VideoHelperSuite, ComfyUI's background-removal nodes with `birefnet.safetensors`, SAM 3,
comfyui-frame-interpolation (RIFE), ComfyUI-LTXVideo, and the models each workflow names.

The tools import the storyboard app's own package (`storyboard.board`, `storyboard.frames`, `storyboard.render`) from
this repository, so the board is read and written exactly as the app does it.

**Safety rules the tools keep:** nothing is queued on a ComfyUI that is busy unless the tool is told to wait; models are
freed only on an empty queue; a shot marked `picked` is never re-rendered or rebuilt; every board write goes through the
app's check with a history copy; prompts sent to an outside service never name people, the film or the director.

## Configuration

Every path and address comes from an environment variable; every tool also takes the matching flag, which wins.

| Variable | Flag | What it is |
|---|---|---|
| `STORYBOARD_ROOT` | `--root` | the ComfyUI folder that holds input/, output/ and models/ (the storyboard app uses the same variable) |
| `STORYBOARD_BOARDS` | `--boards` | the folder of boards (default <root>/storyboards, as in the app) |
| `FILMKIT_BOARD` | `--board` | the board (a folder name under the boards folder) the tools work on |
| `FILMKIT_OUT` | `--out-dir` | where the tools write (default <root>/output/storyboards/<board>) |
| `FILMKIT_WORK` | `--work` | the film's config and plans: film.json, take_extra.json ... (default <out>/work) |
| `FILMKIT_FILM` | `--film-config` | the film's per-shot config (default <work>/film.json) |
| `FILMKIT_STEMS` | `--stems` | the song's stems: vocals.wav, no_vocals.wav, beats.json, words.json (default <root>/input/audio/stems/<board>) |
| `FILMKIT_SONG` | `--song` | the master mix the film is cut to (default <board dir>/audio/<board>_master.wav) |
| `FILMKIT_WORDS` | `--words` | the song's word timings from listen.py (default <stems>/words.json) |
| `COMFY_URL` | `--comfy-url` | the ComfyUI server (default http://127.0.0.1:8188) |
| `COMFY_OUTPUT` | `--comfy-output` | ComfyUI's output folder (default <root>/output) |
| `COMFY_INPUT` | `--comfy-input` | ComfyUI's input folder (default <root>/input) |
| `COMFY_MODELS` | `--models-dir` | ComfyUI's models folder (default <root>/models) |
| `COMFY_PYTHON` | `--comfy-python` | the Python of ComfyUI's own environment, which has torch, insightface and onnxruntime (default: this Python) |
| `COMFY_INSTALL` | `--comfy-install` | the ComfyUI install folder (custom_nodes/, for example workflows shipped with a node pack) |
| `INSIGHTFACE_HOME` | `--insightface` | the folder holding models/buffalo_l/ for InsightFace (default ~/.insightface) |
| `STORYBOARD_WORKFLOWS` | `--workflows` | the comfy-ui-ai-video-3d-workflows checkout whose workflows/api/*.json graphs the tools run |
| `FILMKIT_WORKFLOWS_REF` | `--workflows-ref` | optional git ref (a branch) of that checkout to read the graphs from, instead of the files on disk |
| `BLENDER_EXE` | `--blender` | the Blender executable for previz (default: blender on PATH) |
| `CODEX_EXE` | `--codex` | the Codex CLI for GPT image frames (default: codex on PATH) |
| `FILMKIT_SCRATCH` | `--scratch` | an empty folder for Codex jobs and temp files (default: the system temp) |
| `FILMKIT_FONT` | `--font` | a .ttf for labels and titles (default: the first common font found) |
| `FILMKIT_FPS` | `--fps` | the film's frame rate (default 24) |

Environment variables some tools read directly: `CODEX_HOME` (Codex's own home, default `~/.codex`: where
`frames/codex_image.py` finds the pictures Codex made), `STORYBOARD_PACKS` (the app's character-pack folder, used by
`frames/frames.py` through `storyboard.packs`), `CUDA_VISIBLE_DEVICES` (set to empty by the SyncNet tools so they stay
off the card). `takes/gpuwatch.ps1` reads `COMFY_URL` itself.

### Workflow graphs

The tools run the API graphs of the workflows repository (`STORYBOARD_WORKFLOWS`, `workflows/api/<name>.json`) by role.
Change one with its variable or a `"graphs"` section in `film.json`. Graphs that are small and specific to one tool
(BiRefNet cut-out, SAM 3 tracking, RIFE, InfiniteTalk, the H3 control model) are built in the tool's code.

| Role | Variable | Default | Used for |
|---|---|---|---|
| `movement` | `FILMKIT_GRAPH_MOVEMENT` | `movement-pikah3` | MiniMax H3 + Pika Flex image-to-video: movement takes, background plates, per-person layers, the light re-render of a stack (takes/h3.py, takes/take.py, layers/unify.py) |
| `lipsync` | `FILMKIT_GRAPH_LIPSYNC` | `dialogue-h3` | H3 lipsync from a start frame and a voice, run through the storyboard app's renderer (takes/lip.py) |
| `ltx_lipsync` | `FILMKIT_GRAPH_LTX_LIPSYNC` | `dialogue-ltx25distilled` | LTX 2.5 distilled lipsync: voice, optionally the words (takes/ltxlip.py, takes/redub.py) |

The movement graph on the workflows repository's `main` branch squeezes a 16:9 start frame; the fix is on its
`film-toolkit` branch. Until that is merged, set `FILMKIT_WORKFLOWS_REF=film-toolkit` so the tools read the graph from
that branch (`git show`), whatever is checked out. The `dialogue-h3` lipsync graph is not on a published branch of the
workflows repository yet; until it is, point `FILMKIT_GRAPH_LIPSYNC` at a lipsync graph you have. LTX 2.3 is retired:
no tool here uses it.

### Folder layout

```
<root>/                                  STORYBOARD_ROOT (ComfyUI's input/, output/, models/)
  <boards>/<board>/storyboard.json       the board; takes/, takes/extra/, frames/, refs/, audio/, audio/vocal/
  input/audio/stems/<board>/             vocals.wav, no_vocals.wav, beats.json, words.json (audio/listen.py)
  output/storyboards/<board>/            FILMKIT_OUT: everything the tools make
    cut/                                 the edit: edit.json, shots/, layers/, post/ (shots made in the edit), the film
    shoot/                               frames made outside the board: GPT image, plates, dry frames, per-person frames
    tests/                               one-off takes that do not go on the board
    work/                                FILMKIT_WORK: film.json and the plans below; _keep/ (clips as they were)
```

## The film's own config: `film.json`

Everything that used to be a table inside a script (each shot's timed beats, which shots are layered and how, where the
edit starts each take, the effect plan, the title text) lives in one JSON file in the work folder. Every section is
optional; a tool with no section for a shot falls back to the board's own fields. A generic example with every section:
[`examples/film.json`](examples/film.json). Keys that start with `_` are notes.

| Section | Read by | What it holds |
|---|---|---|
| `graphs` | every render tool (`config.graph_name`) | `{"movement", "lipsync", "ltx_lipsync"}` workflow names |
| `style` | `takes/take.py` | the look sentence every movement prompt starts with |
| `sound` | `takes/take.py` | H3's soundscape line for board-shot takes (it only shapes the take's own audio; default "The room.") |
| `motion_lora` | `takes/take.py` | the motion LoRA file a number in `loras` means (default `better_motion_h3_lora_v1_500.safetensors`) |
| `takes` | `takes/take.py` | per shot: `{"secs", "speed", "loras", "beats"}`. `secs` = render length (raised to at least shot x speed + 1.5 s lead + 1.2 s tail); `speed` = the playback factor the edit uses (stored on the take as `retime`); `loras` = numbers (the motion LoRA at that weight) or `"file=weight"`; `beats` = what happens, with times in seconds from the first frame. A shot not listed renders its board `motion_prompt` at shot + 2 s. |
| `look_shots` | `takes/take.py` | shots where a person looks into the lens and does one small thing: 3.4 s, no motion LoRA, the board's own wording |
| `frames` | `frames/frames.py` | `{"model", "pack"}`: the default local image model and the character pack `pack:` references read from |
| `shoot` | `frames/shoot.py` | `look`, `accents`, `format`, `people` (`{ID: {words, refs, outfits}}`; `{k}`/`{n}` = the person's first/last reference number in that shot, `{outfit}` the outfit's words), `groups`, `shots` (`{ID: {prompt with {cast[0]}..., refs, cast: ["ID" or "ID:outfit"], accent}}`). References are numbered: the shot's own refs first, then each cast member's. |
| `cast` | `frames/cast.py` | `people` (`{ID: {who, clothes, clothes_ref, pose, face, face_file, face_from, face_note, looks, worn}}`), `poses`, `pose`, `size`, `studio`, `tail`, `head_box` |
| `layers` | `layers/layers.py` | per layered shot: `others` (other people stay in the background layer), `hold_level`, `own_light`, `bg_at`, `relight` (`{temp, sat, gain, wrap}`) |
| `persons` | `layers/persons.py`, `takes/personlip.py` | per multi-person shot: `{secs, sigmas, faces_under, layers: [...]}`, back to front, the first layer the base. A layer: `name`, `keep` / `gone` / `behind` (the image edit that leaves only them, described by how people look), `beats`, `sound`, `seed`, `lip` (`"h3"`: a speaking layer), `at`, `speed`, `freeze`, `mirror`, `move`, `hold`, `key` (`green` / `diff`), `zone`, `also`, `whole_from`, `blur`, `relight`, `shade`, `tall` |
| `persons_lora` | `layers/persons.py` | LoRAs for the per-person takes |
| `plates` | `layers/plates.py` | `{"subject": who to paint out, "shots": {ID: {"behind", "keep"}}}` |
| `dry` | `frames/dry.py` | per shot: the light to keep, in one sentence (an edit asked to remove rain also removes beams and haze) |
| `hingedrop` | `layers/hingedrop.py` | per shot: `head` (the thing's outline), `front` / `front_disc` (what stays in front of it), `fill` |
| `passby` | `layers/passby.py` | per shot: the passer-by's edge on a few hand-traced take frames (`right`, `left`, `bias`, `soft`) |
| `cut` | `edit/cut.py` | `size`, `grain`, `shots`: `{ID: {start, speed, window, peak_at, hold}}` (where in the take the shot begins, chosen by eye; leave calm movement at speed 1.0) |
| `fx` | `edit/fx.py` | the effect plan by effect: `pump`, `punch`, `tear_in`, `dissolve_in`, `burn_in`, `glitch`, `collapse_out`, `fade_up`, `lid_out`, `to_black`, `black`, `super`, `surveillance`, `bars`, `size`, `beat` (fields in `fx.py --help`) |
| `post`, `post_beat` | `edit/post.py` | shots made in the edit: `{ID: {kind: title | card | black | spread, ...}}` (fields in `post.py --help`); every word of a title or credit is here, empty by default |
| `filmclips` | `edit/filmclips.py` | `{"from_film": [IDs]}`: shots whose board clip is cut from the finished film (an effect drawn on the film) |

### Other files in the work folder

- `take_extra.json` - the extra jobs (`takes/take.py`, `takes/extras.py`; `layers/persons.py jobs` appends to it):
  `[{"name", "start" (a picture, relative to the root), "secs", "beats", "loras"?, "sound"?, "seed"? (default 7),
  "size"? [w, h], "guides"? [[picture, seconds], ...]}]`. Takes go to `<board>/takes/extra/<name>_s<seed>_<time>.mp4`.
  Example: [`examples/take_extra.json`](examples/take_extra.json).
- `rain_shots.json` - which shots get the rain layer, one angle and weight per scene (`layers/rain.py`,
  `layers/layers.py`, `layers/persons.py`, `edit/cut.py`, `timing/seq.py`): `{ID: {angle, heavy, gain, soft, fast, seed,
  where (a mask, relative to the work folder: rain only under an opening), front (cut the person out so the far
  sheets fall behind them), blur, dim, by_hand}}`. Example: [`examples/rain_shots.json`](examples/rain_shots.json).
- `persons_more.json` - more `persons` shots, same schema as the film.json section (wins on a clash).
- `lipshift.json` - written by `measure/lipshift.py plan`: `{ID: frames the picture is delayed, "_by_eye": {ID: why}}`.
- `take_hold.txt`, `take.stop`, `take_pre_lip.txt`, `sidejobs.ids` - control files of `takes/take.py` and
  `takes/sidejobs.py` (see their `--help`).
- `_keep/<ID>/` - every clip a tool replaced, as it was, so a pick can be put straight back.
- A config for `layers/screenwall.py` (any name): [`examples/wall.json`](examples/wall.json).

### Board fields the tools read

Besides the app's own fields: shot `song_in` / `song_out` (where the shot sits in the song, in seconds: the edit's cut
points), `kind` (`"LS"` for a sung shot, `"POST"` for a shot made in the edit), `source_take` (the take the edit builds
from; `board/choose.py`, `board/addtake.py`), `frame_refs` (references for `frames/frames.py`), and on takes
`kind: "edit"` (the shot as it is in the film, put there by `board/boardsync.py`: never a source), `params.lead_in`
(the handle before a lipsync take's first frame), `params.retime` (the speed the edit plays an action take at).

## The order of work

1. **Listen first** (`audio/listen.py`): stems, word times, beats. Picture events go on sounds; cuts go where the voice
   falls to silence, never inside a sung word.
2. **Cast and wardrobe as reference pictures** (`frames/cast.py`) before any shot frame. No reference = drift.
3. **Frames from references** (`frames/frames.py` on the local model first, `frames/shoot.py` / `frames/codex_image.py`
   when it cannot hold one), put on the board with `board/attach.py`. Check likeness, head size, hands, props, light;
   dry frames for rain shots.
4. **Decide each shot's build before rendering**: a single take, layered (a moving plate and the singer), one layer per
   person, an action cut in parts, or Blender blocking.
5. **Takes**: lipsync from the isolated vocal (`takes/lip.py`, `takes/liptry.py`); movement on H3 with room at both
   ends (`takes/take.py`); layers and plates (`takes/extras.py`); several seeds for action.
6. **Build the shots**: layers, rain, re-timing, effects in the frame.
7. **The edit** (`edit/cut.py`, `edit/fx.py`): cut on phrase ends and hits, hold the light, one effect per idea. Measure
   the lipsync of the film as cut and correct it (`measure/syncfilm_sn.py`, `measure/lipshift.py`).
8. **Keep the board in step** (`board/boardsync.py`, `edit/filmclips.py`, `board/boardedit.py stale`) and show
   candidates side by side, labelled in plain words (`edit/sidebyside.py`).

## The tools, by stage

Core modules (libraries, not tools): `config.py` (where things are), `comfy.py` (the ComfyUI calls every tool shares;
also `python -m filmkit.comfy idle | giveway | queue`), `boardio.py` (board reads, the one safe board write, which take a
shot is built from), `clips.py` (clips in and out of numpy through ffmpeg), `faces.py` (InsightFace on the CPU),
`takes/h3.py` (the H3 graph helpers, and one test take: `python -m filmkit.takes.h3 motion|lipsync ...`).

Marks: **[C]** needs ComfyUI running; **[CP]** run with ComfyUI's Python (`COMFY_PYTHON`: insightface, torch);
**[B]** runs Blender; **[X]** calls the Codex CLI (paid outside service). Everything else is plain Python with ffmpeg.
Tools with `--shot ID` read the board, refuse a `picked` shot and write `cut/post/<ID>.mp4` (the edit plays it in
place of the take) with a small `.json` marker of how it was made; `--out FILE` writes anywhere and touches nothing.

### Audio (`filmkit/audio/`)

- `audio/listen.py` - listen to a song before boarding it: `words` (Whisper word timings from the vocal stem),
  `beats` (tempo, beats, bars, loudness per half second for mix, voice, band and low end), `align` (known lyrics against
  the heard words, line by line). Paths left out default to the stems folder. Needs openai-whisper / librosa.
- `audio/lead_in_audio.py` - the voice file a lipsync take is rendered from: the vocal stem for one shot with a handle
  before and after, peak-normalised, optionally silenced outside a window.
- `audio/dryvox.py` - a dry vocal for the lipsync models: late reverb removed and the gaps between words pushed down,
  so the mouth rests when the voice does (a stem with its room in it keeps the mouth moving between words). [CP]
- `audio/voxrun.py` - a sung shot's voice file that runs on past the cut, so the mouth is still singing at the last
  frame (the lipsync workflow adds silence after the file, and the mouth shuts early); `--state` lists them.

### Frames (`filmkit/frames/`)

- `frames/frames.py` - draft start frames on the local image model (Ideogram 4.6 Dev by default, any model of the
  storyboard app with `--model`) from the app's own frame prompt and the shot's `frame_refs`
  (`pack:master|wardrobe:<n>|expr:<n>`, `cast:<ID>`, `shot:<ID>`, `file:<path>`); the board is untouched; `sheet` makes
  a contact sheet in board order. Free: try it before GPT image. [C]
- `frames/codex_image.py` - one picture from GPT image through the Codex CLI, references attached in order. Each
  run's picture is found by its own Codex session id, so `--jobs jobs.json --par 3` runs safely in parallel;
  `--only`, `--dry-run`, one retry. [X]
- `frames/shoot.py` - first frames for a list of shots through codex_image, every person made from their own reference
  pictures (no reference = drift); prompts, people, outfits, accents and groups from film.json `shoot`.
  `run <IDs|all|group> [--jobs 3]`, `show <ID>`, `--dry`. Writes `shoot/<ID>.png` and a `.json` of its references. [X]
- `frames/cast.py` - cast candidates: one knees-up studio picture per person on the local model, clothes from a
  neck-down reference photo, a face only from a close head crop; `--pick ID=seed` saves the chosen one to
  `refs/<ID>.png` and `refs/<ID>_head.png`. People from film.json `cast`. [C]
- `frames/relight.py` - one in-place edit of an approved picture (relight, re-dress) at its own size on the local
  model, instead of drawing a distinctive character again (which is where they go off-model and glossy). [C]
- `frames/photoreal.py` - a GPT image frame made photographic: repainted whole on a local photographic model (MOSS by
  default) at a low denoise, so layout, people and edges stay and the surface is redrawn as a photograph; a sheet of
  denoise x seed to pick from. [C]
- `frames/blockcands.py` - start-frame candidates from a Blender blocking: Ideogram from the clay with the people's
  references (keeps the blocking and the clothes), MOSS img2img of the clay (photographic room and light, loose faces),
  on one labelled sheet. A frame picked from the MOSS row goes to GPT image with the cast's reference sheets next. [C]
- `frames/facecrop.py` - tighter likeness on small figures: `cut` a crop round them and enlarge it, redraw its faces
  (`ideo` on the local edit model, or GPT image), `put` only the heads back, lined up, colour-matched and with the
  frame's grain restored. [C for ideo]
- `frames/dry.py` - start frames made dry of falling rain (GPT image edit), three at a time; `--attach` puts them on the
  board. Rain painted into a frame does not survive a video model; it goes on as its own layer. [X]
- `frames/patchdiff.py` - paste only what an image edit changed back onto the original frame (thresholded difference,
  grown and feathered, optionally inside a `--box`): an edit asked for one change remakes the whole picture.
- `frames/patient.py`, `frames/common.py` - libraries: keep an image batch alive when ComfyUI stops answering for
  minutes (wait for the saved file instead of failing); reference lookup and the patched image client.

### Takes (`filmkit/takes/`, `timing/inbetween.py`)

Every render tool waits for, or refuses, a busy queue: one render job on the card at a time. Look at each take before
queueing the next.

- `takes/take.py` - movement takes on MiniMax H3 from each shot's start frame, the action written as timed beats in
  H3's own prompt layout, rendered longer than the shot (a lead and a tail) so the edit can choose the window, added to
  the board. Beats, render length, playback speed and motion LoRA per shot from film.json `takes`. Also renders the
  extra jobs in `take_extra.json` first. Control files in the work folder: `take_hold.txt` (skip these shots),
  `take.stop` (stop before the next shot), `take_pre_lip.txt` (sung shots to render first). [C]
- `takes/extras.py` - `run` / `add` / `list` the extra jobs in `take_extra.json`: plates, per-person layers, cut-out
  figures, candidates, and keyframed takes (`guides`: a picture pinned at a moment, so the action happens when the
  film says, not when the model gets round to it). The board is not touched. [C]
- `takes/sidejobs.py` - extra takes rendered one at a time beside a running batch, reading the batch's log so H3 never
  goes on the card while the batch has LTX there, and one side job in the queue at a time (two side jobs that each
  queue "behind" keep the queue full and starve the batch). [C]
- `takes/lip.py` - lipsync takes through the storyboard app's own render (the shot's workflow, normally the H3 lipsync
  graph). A render there replaces the shot's pick: never on an approved shot. Also the shared lipsync helpers. [C]
- `takes/lipprep.py` - fits each sung shot's start frame to a size the card holds for the take's length and sets the
  lead-in and tail on the shot. Run before `lip.py`.
- `takes/liptry.py` - a lipsync take of any sung shot, approved ones too, on a side board, so the director's board and
  pick stay: another frame, other acting words, another workflow, an end frame to land on. [C]
- `takes/ltxlip.py` - one LTX 2.5 lipsync take of a picture and a stretch of the vocal stem, board untouched: the
  side-by-side against an H3 take (H3 draws better teeth, LTX 2.5 better expression). [C]
- `takes/ltxtest.py` - LTX 2.5 lipsync takes of board shots through the app's renderer, from the voice alone or the
  voice plus the words (`--with-words`). [C]
- `takes/redub.py` - two stages: keep a take's body and camera, redraw only mouth and jaw on LTX 2.5 from the voice and
  the words, laid back through a soft matte. `prep` (CPU) then `run`. Tried: not clearly better than a new take; for a
  take whose performance is right and only the mouth is off. [CP] [C]
- `takes/personlip.py` - the speaking layers of a layered shot (`layers/persons.py`): each person's take driven by the
  shot's voice from a frame that holds only them. No words in the prompt: the voice drives the mouth. [C]
- `takes/italk.py` - a lipsync take from InfiniteTalk (Wan 2.1 with the audio patch) as a second opinion on a shot whose
  mouth does not follow the voice. [C]
- `takes/refine.py` - LTX 2.5 IC-LoRA Refine-Details over a finished take (teeth, skin), through ComfyUI-LTXVideo's
  tiled-fusion example graph (`COMFY_INSTALL` or `--example`). [C]
- `takes/orbit.py` - a frozen-time 360-degree orbit of one picture with the H3 orbit LoRA: every angle of a character's
  head at its true size, as references. [C]
- `takes/gpuwatch.ps1` - Windows watchdog: interrupts the running job when ComfyUI spills video memory into shared
  memory (that crawl once ended in a crash). Run it beside any batch: `-LimitGB 7`. [C]
- `timing/inbetween.py` - RIFE in-between frames through ComfyUI, for a take that will be sped up more than about 2x,
  so the speed-up blurs instead of strobing. [C]

### Layers and compositing (`filmkit/layers/`)

One take does one thing. Everything else in the picture is its own take, cut out and stacked.

- `layers/layers.py` - a layered lipsync shot: the singer's take cut to the line, cut out, laid over an empty plate of
  the place set in motion on its own (`BG_<ID>` extra take), relit and focused to match, lipsync correction applied,
  rain on top. `state`, `comp <IDs|ready> [--reopened] [--take clip --lead 0.6]`. Use for every sung shot whose take
  froze the place behind the singer. [C for the cut-outs]
- `layers/persons.py` - a shot with several people: one frame per person (the others painted out), one take per
  person, cut out and stacked back to front, relit to the shot's frame with a shadow behind overlaps, redrawn lightly as
  one photograph (`unify`), small faces laid back (`keepfaces`), rain on top. `frames`, `jobs`, `comp`, `rain`,
  `pending`, `state`. Per shot from film.json `persons`. [C] [X]
- `layers/plates.py` - empty background plates for layered shots (the shot's frame with the singer painted out), three
  at a time; `--subject`, `--par`. [X]
- `layers/plate.py` - a plate by hand when the image edit leaves the person in: `wipe` (fill the hole roughly from
  around it), then `finish` (keep the frame's own pixels outside the repainted hole).
- `layers/matte.py` - cut-out of a clip or a still (BiRefNet through ComfyUI); `--start`/`--seconds` cut a piece first
  so the matte matches the trim frame for frame; `--wait`/`--queue` queue behind other work. [C]
- `layers/samtrack.py` - cut-out of named things followed through a clip (SAM 3 through ComfyUI): for when BiRefNet
  takes every person at once, or a person is as dark as the room behind them. Draw its outline on a few frames and look
  before using it. [C]
- `layers/comp.py` - a cut-out take over a moving background clip (`--bg-start`, `--push`, `--freeze-at`,
  `--bg-zoom`).
- `layers/unify.py` - one photograph out of a stack: a light H3 re-render (the sampler starts from the composite, not
  from noise), so shadows, edges and grain are drawn once for the whole picture. Stacked layers keep their own light and
  read as cut out. [C]
- `layers/keepfaces.py` - after `unify`: faces smaller than `--under` pixels come back from the stack (a small face is
  redrawn from too few pixels and changes). [CP]
- `layers/facelock.py` - one face at one place and size across a run of clips, rewritten in place (the edit runs it on
  face-to-face cuts). `layers/face_lock.py` - the planned version: measure, plan and write locked copies, with a
  push-in and headroom. [CP]
- `layers/facebg.py` - a face shot cut from a plain movement take, given a moving background: `prep`, then
  `comp ID <BG take>` (refuses a background that does not move; `--install` keeps the old clip).
- `layers/rain.py` - rain as its own layer over a finished clip: three sheets at three depths, every drop on its own
  path, lit by what is behind it, behind the people in front (`--front`), only under an opening (`--where`), toward the
  lens for an upward view (`--toward`). Which shots, and how, from `rain_shots.json`.
- `layers/farhead.py` - a face for someone far away: a head rendered large first, laid over the small figure, riding on
  its chest. Diffusion loses faces that small; nothing in the take can be repaired at that size.
- `layers/farstrip.py` - the whole far figure redrawn large: `crop` cuts an upright strip round them out of the shot's
  frame and enlarges it; the strip is redrawn from the references and given its own movement take; `put` lays that
  take back at the size it was cut at, over the old figure (painted out from a plate, or inpainted), tracked and
  matched to the shot's light. For when a head laid on a small body still reads as pasted. [C for the cut-outs]
- `layers/vanish.py` - a person in a finished shot comes apart like a bad signal (bands slip sideways, go cold and
  lined, flicker) and is gone while everything else carries on; the place behind them from a still plate or a moving
  plate take; options for a drawn silhouette, a light that dies with them, a held object that hangs, then falls. Use
  when one take asked for two effects did one.
- `layers/hingedrop.py` - a rigid thing (a camera housing, a sign, a lamp) swings down on its hinge on a pendulum's
  timing, hits its stop, bounces once and hangs, cut from the take's own frame, with motion blur across the shutter. A
  video model only lets a heavy thing sink a few degrees. Outline from film.json `hingedrop` or `--shape`.
- `layers/passby.py` - a passer-by who crosses the lens late in a take, lifted off their own frames and laid over an
  earlier stretch of it (the take's walk was too long for the shot). Edge traced by hand: film.json `passby` or
  `--roto`.
- `layers/layin.py` - one part of the frame laid in from its own take at its own speed, across a soft seam where
  nothing crosses: two actions a video model will not do together at real pace each get their own take.
- `layers/seamjoin.py` - two takes of one locked-off shot joined along a drawn line, one side from each: the good
  movement of one part of the frame from one take, of another part from another; a person reaching over the line can
  be let through from their cut-out.
- `layers/regionswap.py` - from frame F on, a band of columns comes from a take rendered from that frame with the
  front people painted out, under a keep matte of those people: one figure in a finished stack does something the
  stack's take never did (breaks apart, leaves) while the approved people in front stay as they were.
- `layers/frontback.py` - a dark figure walking in front of a bright moving background (a wall of screens, a lit
  window), both alive, from two takes of one frame; `--matte-out` writes the figure's cut-out alone.
- `layers/rotor.py` - a spinning fan or rotor between the lens and the scene, laid over a finished shot: turned by
  arithmetic, smeared over the shutter, out of focus, one blade per beat, never across the singing mouth.
- `layers/wake.py` - small lights that come on in a dark place when the song says: a lit, locked-off take let through
  by time in ragged blocks, side by side (`--split`), down an aisle (`--aisle`) or outward (`--radial`); `--tone` keeps
  each light's colour. A model asked for "the lights come on one after another" fades the whole picture up.
- `layers/windows.py` - windows that come on across a dark city when the song says: `twin` makes the dark twin of a
  lit still, `build` turns each window on at its own time over a moving plate of the dark twin.
- `layers/lightsalive.py` - a far crowd of small lights that reads as a photograph: each light flickers and winks on its
  own, the hands holding them rise on the beat. A take asked for a camera move and a moving crowd gives the move.
- `layers/outlight.py` - a lit window that has to go dark in a locked-off take, patched from a dark neighbour.
- `layers/torchfind.py` - a torch finds a face on a given frame (an exposure step with a film shoulder, so skin never
  burns to white), from a take where the face is already lit and holds detail.
- `layers/signtext.py` - lettering on a lit sign: a video model cannot spell, so the take gets a blank lit sign;
  `track` follows its corners, `art` draws the words flat (made-up marks only), `render` lays them on only where the
  take is still sign-white, so whatever passes in front stays in front.
- `layers/displaytext.py` - a big lit display that dies in blocks: dead panels filled at the start, plain type that
  lives and dies with the display's own light, and optionally the cause (windows coming on, registered to the take).
- `layers/passlight.py` - light passing in a moving vehicle at night: bars across a face at the eye line, soft city
  lights drifting past the window. Asking the model for moving light on a face relights the whole shot.
- `layers/blinkers.py` - small coloured lights (an infrared ring, a warning lamp) made to blink irregularly when the
  take held them steady.
- `layers/screenwall.py` - a wall of screens, every screen playing footage, from a JSON config
  ([`examples/wall.json`](examples/wall.json)): screens that come on with the song, one clip across a block of screens
  (fitted to a face), changes that ripple across the wall, a person in front kept in front. Screens with stills on them
  read as dead. [CP for face fitting]
- `layers/cornea.py` - a screen reflected in an eye, reshaped into light on a wet curved surface when the model drew a
  flat, sharp little picture.
- `layers/common.py`, `layers/cvio.py` - libraries: frame read/write, contact sheets, the `--shot`/`--out` target,
  beat times, the GPT image call.

### Timing (`filmkit/timing/`)

Video models wait before they move, move at half speed and hold between poses. The edit, not the model, sets the
timing.

- `timing/retime.py` - re-times an action take frame by frame from its own movement: faster through waits and holds,
  near real speed where things move, new frames by optical flow with a 180-degree shutter blur.
- `timing/actioncut.py` - an action shot cut from one take at real-life speed, in parts, each part at the speed its
  own event has in life (`from-to:frames[:gamma]`; a reversed span plays backwards). Pair it with a start frame that is
  already mid-action, cut from frame 0.
- `timing/seq.py` - one shot cut from several takes in a row: a blow that lands three times is three takes, each
  opening on the hit, cut on the beat; optional camera jolt; rain laid on after.
- `timing/slip.py` - delays a finished clip's picture by up to 4 frames without changing its length (more than that
  shows at a cut: read the take from earlier instead).
- `timing/punches.py` - the frames where a crowd's fists reach the top, from vertical optical flow: where to cut
  actioncut's parts so each punch lands on a shouted syllable.
- `timing/trim.py` - cut a shot out of a raw take: start, length, playback speed, a window; or put the take's biggest
  movement at a set moment (`--peak-at`).
- `timing/join.py` - one shot from two takes: a lipsync take up to a frame, then a movement take rendered from that
  frame, colour-matched at the join.
- `timing/walk_cadence.py` - steps per second of a walking take from the head's bob (people walk at 1.7-2.0, generated
  walks at 0.7-1.4) and the speed that brings it back.

### Measures (`filmkit/measure/`)

The face measures run on the CPU, so they can run while ComfyUI renders.

- `measure/syncnet.py` - lip sync of takes measured with SyncNet (confidence and audio-video offset, as papers report
  it), against each take's own audio. Weights at `<models>/lipsync_eval/syncnet_v2.model`. [CP]
- `measure/syncfilm_sn.py` - the same measure on the film as cut, each sung shot against the isolated voice at its
  place in the song: catches clips built from the wrong second of their take. Run it on every assembled film. [CP]
- `measure/syncfilm.py` - the film as cut, mouth opening against voice loudness (no SyncNet): the whole match curve,
  face size, how much of the shot is quiet, i.e. why a shot cannot be measured. [CP]
- `measure/syncheck.py` - a take's mouth opening against its own audio's loudness: best offset and match; shared
  helpers. [CP]
- `measure/lipshift.py` - the film-wide lipsync timing correction. The lipsync models draw the mouth a little ahead of
  the voice (1-5 frames, median 3, in every sung shot of the last film, whichever model made the take); delaying the
  picture by that lead brought shots to -1..0 and raised their scores. `plan` (from syncfilm_sn's measurement),
  `apply` (slips made clips, keeps the old ones), `state`. The edit and `layers/layers.py` read the plan.
- `measure/mouthrow.py` - a sung shot's voice and mouth as two rows of digits, one per frame: sync read as text, the
  cheapest check. [CP]
- `measure/mouthspec.py` - the voice's spectrogram, the mouth-opening curve and the mouth on one time line: the check a
  measured lag must pass, and how a lag SyncNet cannot see (a soft held line) is set by eye. [CP]
- `measure/lipends.py` - the first and last half second of every sung shot: lips moving before the voice, a mouth that
  shuts while the note is still held at the cut. [CP]
- `measure/lipmeasure.py` - every lipsync candidate of every sung shot measured (SyncNet, eyes shut, light drift,
  identity drift, a dead mouth) and laid out to choose from; writes a first-pass pick, not the decision. [CP]
- `measure/eyescan.py` - where a singer's eyes stay shut longer than a blink, and on which word. [CP]
- `measure/stillscan.py` - which shots hold a frozen part of the picture (a plate never set in motion, a composite that
  ends on its plate); `--take` checks a background take moves enough before it is composited. A contact sheet cannot
  show this.
- `measure/background_motion.py` - does a take's background move (change at the sides against the middle)? Run it on
  lipsync takes before picking: voice-driven models move the singer and freeze everything else.
- `measure/headcheck.py` - is the head the right size against the reference headshot (`--ref`): models draw heads too
  big. [CP]
- `measure/likeness.py` - is it still the same person: likeness to the reference, face size, iris colour, on a
  sheet. [CP]
- `measure/sync_lag.py` - a raw lipsync take against the audio it was fed: lag, dead-mouth stretches, mouth range. [CP]

### The edit (`filmkit/edit/`)

- `edit/cut.py` - the cut, built from the board: each shot's source take trimmed from inside the take (lipsync takes
  from their lead-in less the lipshift plan; movement takes at the window with the best motion, or as film.json `cut`
  says), lipsync shots held at their start frame's exposure (H3 lifts dark frames as it goes), face-lock runs locked,
  rain on listed shots, a made shot in `cut/post/` played as it is; then assembled with the song. `--stills` builds it
  from start frames, an edit test before the takes exist. Writes `cut/edit.json`, `cut/shots/`,
  `cut/<board>_cut.mp4`.
- `edit/assemble.py` - the edit as a file: an edit.json of shots ending at song times, encoded once against the song,
  with grain and an optional end card. Frame counts come from the cut times, so the picture cannot drift off the music.
- `edit/fx.py` - the effects pass over the assembled cut, placed by film.json `fx`: warm lights that bloom on the song's
  own low hits, a fringe punch, a signal tear between shots, glitch, burn-through, dissolve, a tube collapse, fades, a
  typed super, an outside camera's view (face boxes, searching for a person from a reference), letterbox bars that open
  on a drop. One effect per idea; none on top of a take that already does it. [CP for the camera view]
- `edit/post.py` - shots made in the edit, from film.json `post`: a title over a pushed-in picture, black, an end card
  with the title and credit typed on, an aerial where windows light on cue and threads of light spread from house to
  house. All text comes from the config.
- `edit/zoomout.py` - a pull-out from a close-up lipsync take to a wide frame: a far face cannot be lipsynced at its
  size, so it is rendered close and laid back into the wide picture, and the view pulls out, optionally landing on the
  next shot's own frames.
- `edit/coldlight.py` - turns warm light (`--hues`) to a cold white of the same brightness and leaves red alone, for a
  film that keeps a warm colour for one story element.
- `edit/coolgrade.py` - lifts the cold, dark parts of a clip by a B,G,R gain and leaves skin and warm light alone: to
  match a second angle of a surface the model made darker.
- `edit/filmclips.py` - after a full cut, tells the board which clip the film plays for each shot, so the board page
  plays the film's frames in step with the song.
- `edit/sidebyside.py` - candidates for one shot (or a run of shots) side by side, labelled in plain words, looped with
  the shot's piece of the song, put on the shot as a compare take (pick and status untouched).
- `edit/compare.py`, `edit/lipgrid.py` - lipsync takes of a shot side by side, each cut as the film cuts it, over the
  song; lipgrid does it for every sung shot (newest H3 beside newest LTX 2.5).
- `edit/review.py` - a local review page of labelled before/now pairs, videos and picture rows.
- `edit/sheets.py` - contact sheets: `clips` (n frames across each clip), `takes` (the newest take of each shot with
  its change and brightness), `film` (the built film shot by shot, both sides of every cut: read every sheet after a
  full rebuild), `frames` (chosen frames of one clip, big), `versions` (a shot's picture from several folders), `picks`
  (labelled candidates). Leave a gap between tiles: with none, figures at two tile edges read as one person.

### The board (`filmkit/board/`)

Every write goes through `filmkit.boardio.edit`; a `picked` shot is never changed (`--reopened` only where the
director's own note reopened it).

- `board/boardcheck.py` - load the board with the app's check; exit 0 when it is good. Run after any hand edit: one bad
  entry makes every render tool fail on its first line.
- `board/boardedit.py` - one command per board edit: `show`, `set ID field=value` (JSON values; `field=` deletes),
  `retime ID=end ...`, `take ID file [--pick]`, `insert AFTER_ID shot.json`, `stale` (shots whose board clip is older
  than the clip the film plays: run after every rebuild).
- `board/boardsync.py` - put the film's current version of each made shot on the board as an `edit` take with the song
  under it, so the board shows progress; `--timing` for approved shots only moved in time.
- `board/attach.py` - a frame from `shoot/` onto the board as the shot's newest start-frame version (the old one stays
  a version); never on an approved, rendered or picked shot unless `--reshoot`.
- `board/reframe.py` - a new start frame for a shot whose take was made from the old one; status back to `frames`.
- `board/choose.py` - `ID=<part of a take's file name>`: sets the take the edit builds from (`source_take`).
- `board/addtake.py` - a take rendered outside the board's own render (an extra, a plate, a second angle) onto a shot
  as its `source_take`, optionally with a new start frame and wording.
- `board/reopen.py` - a shot the director's own note reopened: status back to `rendered`, optionally a new take listed
  and made its `source_take`; pick, trims and audio stay.
- `board/watch.py` - one line per request sent or typed on a card, per approval and per changed pick, as the board page
  saves them: run it beside a session so a silent approval is seen before a shot is touched.

### Previz (`filmkit/previz/`)

For movement where size and time matter (bodies crossing space, a walk, a fall): block the shot in Blender with simple
jointed figures at real size and real speed, render a depth video, and let H3's control model follow it. Pace is then
one number instead of words a model ignores.

- `previz/pv.py` - the library (figures 1.8 m tall with a 23 cm head, walk and sprint cycles, boxes, a real lens;
  renders `depth/` for the control video and `clay/` to paint a start frame over) and its runner:
  `python -m filmkit.previz.pv <scene.py> <out dir> [--clay 1,30] [--frames 124]`. [B]
- `previz/example_scene.py` - a scene to copy, two blockings: `doorway` (two people walk in through a doorway and stop,
  feet planted, while a cabinet topples under gravity) and `rush` (a line of people out of vans sprinting past the
  lens). [B]
- `previz/pvdepth.py` - the depth frames as a control video, lifted so near figures read firmly.
- `previz/pvtake.py` - an H3 movement take that follows the blocking, from a start frame painted over clay frame 1. [C]

## Rules the tools keep, and why

Video models fail in the same few ways every time: they wait before moving, move at half speed, give their attention
to one thing in the frame, freeze everything else, and repaint light and faces. The toolkit is built on one answer:
**one take does one thing. Everything else in the picture is its own take, cut out and stacked, and the edit (not the
model) sets the timing.**

### What you see, and the tool that fixes it

| What you see | Cause | Fix |
|---|---|---|
| Several people, only one moves; or they share one mouth movement | one take for a group | one take per person from a frame holding only them, cut out, stacked back to front (`layers/persons.py`, voices `takes/personlip.py`) |
| The background is a still photograph | a voice-driven lipsync model animates only the singer | an empty plate (`layers/plates.py`) set in motion on its own, the singer cut out on top (`layers/layers.py`); `measure/background_motion.py` and `measure/stillscan.py` find the frozen ones |
| Rain stops, crawls over a face, or turns into a column of water | rain painted into the start frame | dry frames (`frames/dry.py`), rain as its own layer on top (`layers/rain.py`) |
| A stack of people looks cut out and pasted | each person lit as if alone | relight to the group frame, shadow behind overlaps, redraw the stack as one photograph (`layers/unify.py`), small faces back (`layers/keepfaces.py`) |
| Slow, delayed action | the take starts from rest | a start frame already mid-action, cut from frame 0, re-time in parts (`timing/actioncut.py`, `timing/retime.py`); bodies crossing space: block it in Blender (`previz/`) |
| A pause at the head of a take | no room to trim | render longer than the shot (`takes/take.py` adds a lead and a tail), trim both ends in the edit |
| The mouth is out of sync | the lyric quoted in the prompt; the full mix as audio | the isolated vocal stem only (`audio/dryvox.py`, `audio/voxrun.py`); never a lyric in an H3 prompt |
| The whole film's mouths run early | the lipsync models draw the mouth a little ahead of the voice | measure the film as cut (`measure/syncfilm_sn.py`), delay each sung shot's picture (`measure/lipshift.py`, `timing/slip.py`) |
| Eyes shut through the key word | the stock wording asks for blinks | `measure/eyescan.py` finds it; a new seed, eyes held on the lens |
| A face far away in a wide is a blob | diffusion loses faces that small | render the head large first, lay it on (`layers/farhead.py`); if it still reads as pasted, the whole figure (`layers/farstrip.py`) |
| A head grows from shot to shot | models enlarge heads | check every wide against the reference headshot (`measure/headcheck.py`, `measure/likeness.py`) |
| A sign with words on it is mush | video models cannot spell | a blank lit sign in the take, the words laid on in the edit (`layers/signtext.py`) |
| A cut lands inside a sung word | cut points by beat arithmetic | measure the stem; cut where the voice falls to silence (`audio/listen.py`) |
| The board shows a clip the film no longer plays | the board kept an older clip after a rebuild | `board/boardsync.py`, `edit/filmclips.py`, `board/boardedit.py stale` after every rebuild |

### ComfyUI and the graphics card (written for a 24 GB card)

- Never send `/free` while a job runs or waits, and never run two render batches at once: the worker thread can die
  and only a restart brings it back. Single jobs queued behind a running one are fine (`behind=True`, `--queue`,
  `--wait`). `comfy.free_when_idle()` waits for an empty queue, then frees.
- A render chain waits for an EMPTY queue before each take. Side jobs must give way (`python -m filmkit.comfy giveway`,
  `takes/sidejobs.py`) or they starve it.
- Do not mix H3 and LTX jobs in one batch; free between model families, only when nothing is queued.
- A take is refused above `takes/h3.py` BUDGET (width x height x frames): a lipsync take over it once filled the card
  and took the machine down. Run the memory guard (`takes/gpuwatch.ps1`) beside every batch on Windows.
- Never kill a render client while it talks to ComfyUI. To drop a queued job, let it render and ignore the take.
- A file ComfyUI has just written cannot be moved for a moment on Windows: copy, then delete with retries.
- Check a new graph without queueing it: put one deliberately bad value in it and POST it; ComfyUI answers 400 for
  every node it cannot wire and queues nothing.
- Everything written under ComfyUI's output folder is visible to whoever watches it. Experiments go in a scratch folder.

### The board

- `picked` is the director's word for done: the tools never re-render, re-frame or re-grade a picked shot. The
  director also approves on the board page, silently: tools read a shot's status from the file right before they
  change it.
- Every write to `storyboard.json` goes through `filmkit.boardio.edit` (the app's own check, a history copy, an atomic
  write). To clear a field, delete the key: a `null` breaks loading. Every take's `workflow` must be a real workflow name.
- The board shows the film's cut of a shot (with the song under it), not the raw take: sync it after every rebuild.
- A version shown for judging stays in until it is answered: a later candidate goes beside it, never in its place.

### Outside services

- GPT image through the Codex CLI (`frames/codex_image.py`) is a paid outside service: use it as a fallback when the
  local image models cannot hold a frame. Prompts that go out never name a person, the film, the song or the director:
  people are described by how they look.
