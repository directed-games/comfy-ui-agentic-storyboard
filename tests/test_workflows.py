import http.client
import http.server
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from storyboard import board as bd
from storyboard import frames as fr
from storyboard import render as rd
from storyboard import workflows as wf
from storyboard.jobs import Jobs
from storyboard.server import make_handler

REAL_WORKFLOWS = Path(r"C:\Users\Public\Documents\Github\comfy-ui-ai-video-3d-workflows")


def _make_wav_bytes(seconds=1.5, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _make_mini_workflows_repo(base):
    """Create a self-contained synthetic workflows repo for deterministic unit testing."""
    api_dir = base / "workflows" / "api"
    api_dir.mkdir(parents=True, exist_ok=True)
    dialogue_g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx25.safetensors"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "start.png"}, "_meta": {"title": "in_start_image"}},
        "3": {"class_type": "LoadImage", "inputs": {"image": "end.png"}, "_meta": {"title": "in_end_image"}},
        "4": {"class_type": "LoadAudio", "inputs": {"audio": "audio.wav"}, "_meta": {"title": "in_audio"}},
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}, "_meta": {"title": "in_prompt"}},
        "6": {"class_type": "PrimitiveInt", "inputs": {"value": 1280}, "_meta": {"title": "in_width"}},
        "7": {"class_type": "PrimitiveInt", "inputs": {"value": 720}, "_meta": {"title": "in_height"}},
        "8": {"class_type": "PrimitiveFloat", "inputs": {"value": 5.0}, "_meta": {"title": "in_speech_seconds"}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}, "_meta": {"title": "in_seed"}},
        "10": {"class_type": "LTXVDualCFGGuider", "inputs": {"video_cfg": 1.0, "audio_cfg": 1.0}, "_meta": {"title": "in_cfg"}},
        "11": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/stageA"}, "_meta": {"title": "out_video_stage_a"}},
        "12": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/final"}, "_meta": {"title": "out_video"}},
    }
    motion_g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan22.safetensors"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "start.png"}, "_meta": {"title": "in_start_image"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["99", 0]}, "_meta": {"title": "in_prompt"}},
        "4": {"class_type": "PrimitiveFloat", "inputs": {"value": 5.0}, "_meta": {"title": "in_seconds"}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 1}, "_meta": {"title": "in_seed"}},
        "6": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/motion"}, "_meta": {"title": "out_video"}},
    }
    tts_g = {
        "1": {"class_type": "ElevenLabsV4TTS",
              "inputs": {"text": "Hello", "voice_id": "YOUR_VOICE_ID", "model_id": 1, "stability": "fixed",
                         "similarity_boost": 0.5, "style": 0.75, "speed": 1.0, "tail_ms": ""},
              "_meta": {"title": "in_tts"}},
        "2": {"class_type": "PreviewAudio", "inputs": {"audio": ["1", 0]}, "_meta": {"title": "out_audio"}},
    }
    (api_dir / "dialogue-test.json").write_text(json.dumps(dialogue_g), encoding="utf-8")
    (api_dir / "motion-test.json").write_text(json.dumps(motion_g), encoding="utf-8")
    (api_dir / "tts-elevenlabs-v4.json").write_text(json.dumps(tts_g), encoding="utf-8")
    manifest = {
        "video": {
            "version": 1,
            "setup": "https://example.invalid/SETUP.md",
            "workflows": {
                "dialogue-test": {
                    "label": "Dialogue Test",
                    "category": "dialogue",
                    "lanes": ["A"],
                    "kind": "video",
                    "api_graph": "workflows/api/dialogue-test.json",
                    "inputs": ["start_frame", "end_frame?", "audio", "prompt"],
                    "outputs": {"primary": "out_video", "stage_a": "out_video_stage_a"},
                    "limits": {"max_seconds": 20, "default_fps": 24, "size_multiple": 32},
                    "vram_family": "ltx25",
                    "est_minutes": 2,
                    "params": {
                        "cfg": {"title": "in_cfg", "input": "cfg", "type": "float", "default": 1.0, "min": 1.0, "max": 8.0},
                    },
                },
                "motion-test": {
                    "label": "Motion Test",
                    "category": "motion",
                    "lanes": ["B", "C"],
                    "kind": "video",
                    "api_graph": "workflows/api/motion-test.json",
                    "inputs": ["start_frame", "prompt"],
                    "outputs": {"primary": "out_video"},
                    "limits": {"max_seconds": 10, "default_fps": 24, "size_multiple": 16},
                    "vram_family": "wan",
                    "est_minutes": 3,
                    "params": {},
                },
                "tts-elevenlabs-v4": {
                    "label": "Voice TTS — ElevenLabs v4",
                    "category": "audio",
                    "lanes": ["A"],
                    "kind": "audio",
                    "api_graph": "workflows/api/tts-elevenlabs-v4.json",
                    "env": "ELEVENLABS_API_KEY",
                    "inputs": ["dialogue", "voice_id"],
                    "outputs": {"primary": "out_audio"},
                    "limits": {},
                    "vram_family": "cpu",
                    "est_minutes": 0.1,
                    "params": {
                        "stability": {"title": "in_tts", "input": "stability", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
                        "similarity_boost": {"title": "in_tts", "input": "similarity_boost", "type": "float", "default": 0.75, "min": 0.0, "max": 1.0},
                        "speed": {"title": "in_tts", "input": "speed", "type": "float", "default": 1.0, "min": 0.7, "max": 1.2},
                    },
                },
            },
        }
    }
    (base / "pipeline.json").write_text(json.dumps(manifest), encoding="utf-8")
    return base


class FakeWorkflowChecker(wf.WorkflowChecker):
    def __init__(self, workflows_dir, info):
        super().__init__("http://127.0.0.1:1", workflows_dir, ttl=0)
        self._info = info

    def _fetch_all_info(self, info):
        info.update(self._info)
        info["__all__"] = True


class ComfyClientTests(unittest.TestCase):
    def setUp(self):
        self.received = []
        received = self.received
        wav_bytes = _make_wav_bytes(0.5)

        class FakeComfyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, obj):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                received.append(("GET", self.path))
                if self.path == "/queue":
                    return self._json({"queue_running": [["a"]], "queue_pending": [["b"], ["c"]]})
                if self.path == "/object_info":
                    return self._json({"SaveImage": {"input": {"required": {}}}})
                if self.path.startswith("/history/"):
                    pid = self.path.split("/")[-1]
                    return self._json({pid: {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "2": {"audio": [{"filename": "tts.wav", "subfolder": "", "type": "temp"}]},
                            "9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]},
                            "10": {"videos": [{"filename": "out.mp4", "subfolder": "video", "type": "output"}]},
                        },
                    }})
                if self.path.startswith("/view?"):
                    body = wav_bytes if "tts.wav" in self.path else b"BYTES:" + self.path.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                received.append(("POST", self.path, raw))
                if self.path == "/upload/image":
                    m = re.search(rb'filename="([^"]+)"', raw)
                    fname = m.group(1).decode() if m else "x.bin"
                    return self._json({"name": fname, "subfolder": "storyboard", "type": "input"})
                if self.path == "/prompt":
                    return self._json({"prompt_id": "p123"})
                if self.path in ("/free", "/interrupt"):
                    return self._json({"ok": True})
                self.send_response(404)
                self.end_headers()

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeComfyHandler)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_upload_mime_and_control_endpoints(self):
        c = fr.Comfy(self.url)
        self.assertEqual(c.upload(b"png", "frame.png"), "storyboard/frame.png")
        self.assertEqual(c.upload(b"wav", "voice.wav"), "storyboard/voice.wav")
        self.assertEqual(c.upload(b"mp4", "clip.mp4"), "storyboard/clip.mp4")
        uploads = [raw for item in self.received if item[0] == "POST" and item[1] == "/upload/image" for raw in [item[2]]]
        self.assertIn(b"Content-Type: image/png", uploads[0])
        self.assertTrue(b"Content-Type: audio/" in uploads[1])
        self.assertIn(b"Content-Type: video/mp4", uploads[2])

        self.assertEqual(c.queue_length(), 3)
        self.assertTrue(c.free_memory())
        self.assertTrue(c.interrupt())
        self.assertIn("SaveImage", c.object_info())
        free_bodies = [json.loads(item[2]) for item in self.received if item[0] == "POST" and item[1] == "/free"]
        self.assertEqual(free_bodies, [{"unload_models": True, "free_memory": True}])

    def test_run_collects_video_and_temp_audio_and_run_image_compat(self):
        c = fr.Comfy(self.url)
        outs, _ = c.run({"1": {}}, output_nodes={"2", "10"}, poll=0.01)
        by_nid = {o["node_id"]: o for o in outs}
        self.assertIn("2", by_nid)
        self.assertEqual(by_nid["2"]["kind"], "audio")
        self.assertEqual(by_nid["2"]["type"], "temp")
        self.assertIn("10", by_nid)
        self.assertEqual(by_nid["10"]["kind"], "videos")

        img_bytes, _ = c.run_image({"1": {}})
        self.assertIn(b"out.png", img_bytes)


class WorkflowManifestAndBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.wf_dir = _make_mini_workflows_repo(self.root / "comfy-ui-ai-video-3d-workflows")

    def tearDown(self):
        self.tmp.cleanup()

    def test_config_autodiscovery_and_disable(self):
        cfg = bd.Config.from_env(root=self.root, boards=self.root / "storyboards", comfy_url="http://127.0.0.1:1")
        self.assertEqual(cfg.workflows_dir, self.wf_dir.resolve())
        cfg_off = bd.Config.from_env(root=self.root, boards=self.root / "storyboards",
                                     comfy_url="http://127.0.0.1:1", workflows_dir="")
        self.assertIsNone(cfg_off.workflows_dir)
        # Sibling discovery when root is next to comfy-ui-ai-video-3d-workflows
        sub_root = self.root / "my_project"
        sub_root.mkdir()
        cfg_sib = bd.Config.from_env(root=sub_root, boards=sub_root / "storyboards", comfy_url="http://127.0.0.1:1")
        self.assertEqual(cfg_sib.workflows_dir, self.wf_dir.resolve())

    def test_manifest_enforces_path_containment(self):
        bad_dir = self.root / "bad_wf"
        bad_dir.mkdir()
        (self.root / "outside.json").write_text("{}", encoding="utf-8")
        (bad_dir / "pipeline.json").write_text(json.dumps({
            "video": {"version": 1, "workflows": {"evil": {"api_graph": "../outside.json"}}}
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "escapes"):
            wf.load_manifest(bad_dir)

    def test_checker_env_nodes_and_v3_models(self):
        info = {
            "UNETLoader": {"input": {"required": {"unet_name": ["COMBO", {"options": ["ltx25.safetensors"]}]}}},
            "LoadImage": {"input": {"required": {"image": [["a.png"]]}}},
            "LoadAudio": {"input": {"required": {"audio": [["a.wav"]]}}},
            "PrimitiveStringMultiline": {"input": {"required": {"value": ["STRING", {}]}}},
            "PrimitiveInt": {"input": {"required": {"value": ["INT", {}]}}},
            "PrimitiveFloat": {"input": {"required": {"value": ["FLOAT", {}]}}},
            "RandomNoise": {"input": {"required": {"noise_seed": ["INT", {}]}}},
            "LTXVDualCFGGuider": {"input": {"required": {"video_cfg": ["FLOAT", {}]}}},
            "SaveVideo": {"input": {"required": {"filename_prefix": ["STRING", {}]}}},
            "ElevenLabsV4TTS": {"input": {"required": {"text": ["STRING", {}]}}},
            "PreviewAudio": {"input": {"required": {}}},
        }
        chk = FakeWorkflowChecker(self.wf_dir, info)
        with mock.patch.dict(os.environ, {"ELEVENLABS_API_KEY": ""}):
            by_id = {w["id"]: w for w in chk.all(force=True)}
        self.assertTrue(by_id["dialogue-test"]["available"])
        self.assertFalse(by_id["motion-test"]["available"])
        self.assertIn("wan22.safetensors", by_id["motion-test"]["missing_models"])
        self.assertIn("KSampler", by_id["motion-test"]["missing_nodes"])
        self.assertFalse(by_id["tts-elevenlabs-v4"]["available"])
        self.assertIn("ELEVENLABS_API_KEY", by_id["tts-elevenlabs-v4"]["reason"])

        with mock.patch.dict(os.environ, {"ELEVENLABS_API_KEY": "el-secret-never-leak"}):
            all_wfs = chk.all(force=True)
            by_id = {w["id"]: w for w in all_wfs}
            self.assertTrue(by_id["tts-elevenlabs-v4"]["available"])
            self.assertNotIn("el-secret-never-leak", json.dumps(all_wfs))

    def test_bind_graph_dialogue_motion_and_tts(self):
        m = wf.load_manifest(self.wf_dir)["workflows"]
        board = {"width": 1280, "height": 720, "fps": 24}
        shot = {"id": "SH01", "duration": 4.5, "motion_prompt": "She smiles softly.",
                "dialogue": "Time to move.", "workflow_params": {"cfg": 2.5}}
        g_d, out_d = wf.bind_graph(
            m["dialogue-test"], wf.load_graph(self.wf_dir, m["dialogue-test"]), shot, board,
            {"start_image": "storyboard/s.png", "audio": "storyboard/a.wav", "audio_seconds": 3.2},
            seed=7, prefix="storyboards/demo/SH01_dialogue",
        )
        self.assertEqual(g_d["2"]["inputs"]["image"], "storyboard/s.png")
        self.assertEqual(g_d["3"]["inputs"]["image"], "storyboard/s.png")  # end falls back to start
        self.assertEqual(g_d["4"]["inputs"]["audio"], "storyboard/a.wav")
        self.assertEqual(g_d["5"]["inputs"]["value"], "She smiles softly.")
        self.assertEqual((g_d["6"]["inputs"]["value"], g_d["7"]["inputs"]["value"]), (1280, 704))  # aligned to 32
        self.assertEqual(g_d["8"]["inputs"]["value"], 3.2)
        self.assertEqual(g_d["9"]["inputs"]["noise_seed"], 7)
        self.assertEqual(g_d["10"]["inputs"]["video_cfg"], 2.5)  # cfg -> video_cfg fallback!
        self.assertEqual(out_d, {"primary": "12", "stage_a": "11"})
        self.assertEqual(g_d["12"]["inputs"]["filename_prefix"], "storyboards/demo/SH01_dialogue")
        self.assertTrue(g_d["11"]["inputs"]["filename_prefix"].endswith("_stage_a"))

        # Motion graph: linked in_prompt replaced cleanly
        g_m, out_m = wf.bind_graph(
            m["motion-test"], wf.load_graph(self.wf_dir, m["motion-test"]), shot, board,
            {"start_image": "storyboard/s.png"}, seed=9, prefix="pre",
        )
        self.assertEqual(g_m["3"]["inputs"]["text"], "She smiles softly.")
        self.assertEqual(g_m["5"]["inputs"]["seed"], 9)
        self.assertEqual(out_m, {"primary": "6"})

        # TTS graph: cleans shifted widget keys to match ElevenLabsV4TTS schema
        g_t, out_t = wf.bind_graph(
            m["tts-elevenlabs-v4"], wf.load_graph(self.wf_dir, m["tts-elevenlabs-v4"]), shot, board,
            {"voice_id": "VoiceABC123"}, seed=3, params_override={"speed": 1.1},
        )
        self.assertEqual(g_t["1"]["inputs"], {
            "text": "Time to move.", "voice_id": "VoiceABC123", "seed": 3,
            "stability": 0.5, "similarity_boost": 0.75, "speed": 1.1, "shot_id": "",
        })
        self.assertEqual(out_t, {"primary": "2"})

    def test_real_workflows_manifest_binds_every_workflow(self):
        if not wf.is_valid_workflows_dir(REAL_WORKFLOWS):
            self.skipTest("comfy-ui-ai-video-3d-workflows not present")
        m = wf.load_manifest(REAL_WORKFLOWS)["workflows"]
        self.assertGreaterEqual(len(m), 18)
        board = {"width": 1280, "height": 720, "fps": 24}
        shot = {"id": "SH01", "duration": 4.0, "motion_prompt": "Slow push-in across the corridor.",
                "dialogue": "Hold the door.", "workflow_params": {}}
        assets = {"start_image": "storyboard/s.png", "end_image": "storyboard/e.png",
                  "audio": "storyboard/a.wav", "audio_seconds": 3.5, "audio_start": 0.0,
                  "reference_video": "storyboard/ref.mp4", "voice_id": "VoiceID123"}
        for wf_id, entry in m.items():
            g, out_map = wf.bind_graph(entry, wf.load_graph(REAL_WORKFLOWS, entry), shot, board, assets, seed=5,
                                       prefix=f"storyboards/demo/{wf_id}")
            self.assertIn("primary", out_map, wf_id)
            self.assertIn(out_map["primary"], g, wf_id)

    def test_audio_duration_reads_wav_stdlib(self):
        p = self.root / "tone.wav"
        p.write_bytes(_make_wav_bytes(1.5))
        dur = wf.audio_duration(p)
        self.assertIsNotNone(dur)
        self.assertAlmostEqual(dur, 1.5, places=2)


class RenderTtsAssembleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.wf_dir = _make_mini_workflows_repo(self.root / "comfy-ui-ai-video-3d-workflows")
        self.cfg = bd.Config.from_env(root=self.root, boards=self.root / "storyboards",
                                      comfy_url="http://127.0.0.1:1", workflows_dir=self.wf_dir)
        bd.create(self.cfg, "demo", width=640, height=360)
        d = self.cfg.board_dir("demo")
        (d / "frames" / "SH01.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        (d / "audio" / "SH01.wav").write_bytes(_make_wav_bytes(1.2))
        b, _ = bd.load(self.cfg, "demo")
        b["characters"] = [{"id": "KADE", "desc": "a man", "voice_id": "VoiceKade1"}]
        b["shots"] = [
            {"id": "SH01", "duration": 2.0, "status": "approved", "workflow": "dialogue-test",
             "start_frame": "storyboards/demo/frames/SH01.png", "audio": "storyboards/demo/audio/SH01.wav",
             "speaker": "KADE", "dialogue": "Open the hatch.", "motion_prompt": "He looks up.",
             "workflow_params": {"cfg": 2.0}},
            {"id": "SH02", "duration": 2.0, "status": "approved", "workflow": "motion-test",
             "start_frame": "storyboards/demo/frames/SH01.png", "motion_prompt": "Corridor lights flicker."},
        ]
        bd.save(self.cfg, "demo", b)

    def tearDown(self):
        self.tmp.cleanup()

    def test_render_shots_vram_switch_sidecar_and_takes(self):
        freed = []
        progress_lines = []

        class FakeComfy:
            def upload(self, data, name, **kw):
                return f"storyboard/{name}"

            def free_memory(self):
                freed.append(True)
                return True

            def run(self, graph, output_nodes=None, **kw):
                outs = []
                for nid in sorted(output_nodes or []):
                    outs.append({"node_id": nid, "kind": "videos", "filename": f"n{nid}.mp4",
                                 "subfolder": "", "type": "output", "data": f"MP4:{nid}".encode()})
                return outs, 12.3

        class AllowAllChecker:
            def require(self, ids):
                pass

        made = rd.render_shots(self.cfg, "demo", ["SH01", "SH02"], [1],
                               log=progress_lines.append, comfy=FakeComfy(), checker=AllowAllChecker())
        self.assertEqual(len(made), 2)
        self.assertEqual(len(freed), 1)  # switched ltx25 -> wan!
        self.assertTrue(any(l.startswith("PROGRESS 1/2 SH01") for l in progress_lines))
        self.assertTrue(any(l.startswith("PROGRESS 2/2 SH02") for l in progress_lines))

        b, _ = bd.load(self.cfg, "demo", check=True)
        sh1 = b["shots"][0]
        self.assertEqual(sh1["status"], "rendered")
        self.assertEqual(len(sh1["takes"]), 1)
        t1 = sh1["takes"][0]
        self.assertEqual(t1["workflow"], "dialogue-test")
        self.assertEqual(t1["seed"], 1)
        self.assertEqual(t1["seconds"], 12.3)
        self.assertEqual(t1["params"], {"cfg": 2.0})
        # Primary, secondary _stageA, and .json sidecar all exist on disk
        p1 = self.cfg.resolve(t1["path"])
        self.assertTrue(p1.is_file())
        sc = json.loads(p1.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertIn("stage_a", sc["outputs"])
        self.assertTrue(self.cfg.resolve(sc["outputs"]["stage_a"]).is_file())

    def test_generate_tts_writes_wav_and_fits_duration(self):
        wav = _make_wav_bytes(1.8)

        class FakeComfy:
            def run(self, graph, output_nodes=None, **kw):
                return [{"node_id": "2", "kind": "audio", "filename": "tts.wav",
                         "subfolder": "", "type": "temp", "data": wav}], 1.4

        class AllowAllChecker:
            def require(self, ids):
                pass

        made = rd.generate_tts(self.cfg, "demo", shot_ids=["SH01"], seed=2, fit_duration=True,
                               log=lambda _: None, comfy=FakeComfy(), checker=AllowAllChecker())
        self.assertEqual(len(made), 1)
        b, _ = bd.load(self.cfg, "demo", check=True)
        sh1 = b["shots"][0]
        self.assertEqual(sh1["audio"], made[0])
        self.assertAlmostEqual(sh1["duration"], 2.0, places=1)  # 1.8 + 0.2
        self.assertTrue(self.cfg.resolve(made[0]).is_file())

    def test_assemble_cut_with_ffmpeg_and_sets_reel(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        # Create a real tiny valid PNG via ffmpeg so assemble can encode a held frame cleanly
        import subprocess
        img = self.cfg.board_dir("demo") / "frames" / "SH01.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x180:d=0.1",
                        "-frames:v", "1", str(img)], check=True)
        rel_reel = rd.assemble(self.cfg, "demo", log=lambda _: None)
        self.assertTrue(rel_reel.startswith("storyboards/demo/renders/demo_cut_"))
        self.assertTrue(self.cfg.resolve(rel_reel).is_file())
        b, _ = bd.load(self.cfg, "demo", check=True)
        self.assertEqual(b["reel"], rel_reel)


class JobsAndServerWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.wf_dir = _make_mini_workflows_repo(self.root / "comfy-ui-ai-video-3d-workflows")
        self.cfg = bd.Config.from_env(root=self.root, boards=self.root / "storyboards",
                                      comfy_url="http://127.0.0.1:1", workflows_dir=self.wf_dir)
        bd.create(self.cfg, "demo")
        self.jobs = Jobs(self.cfg)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.cfg, self.jobs))
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        c.request(method, path, data, headers or {})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, out

    def test_server_and_workflows_endpoints(self):
        st, out = self.req("GET", "/api/server")
        self.assertEqual(st, 200)
        srv = json.loads(out)
        self.assertFalse(srv["render"])
        self.assertTrue(srv["builtin_render"])
        self.assertTrue(srv["workflows_dir_ok"])
        self.assertIn("ffmpeg", srv)

        st, out = self.req("GET", "/api/workflows")
        self.assertEqual(st, 200)
        wfs = json.loads(out)
        self.assertTrue(wfs["workflows_dir_ok"])
        ids = [w["id"] for w in wfs["workflows"]]
        self.assertEqual(ids, ["dialogue-test", "motion-test", "tts-elevenlabs-v4"])

    def test_cancel_queued_and_running_job_and_progress_parsing(self):
        h = {"X-Storyboard": "1", "Content-Type": "application/json"}
        # Missing X-Storyboard header -> 403
        self.assertEqual(self.req("POST", "/api/jobs/cancel", {"id": "nope"})[0], 403)
        # Unknown job -> 400
        self.assertEqual(self.req("POST", "/api/jobs/cancel", {"id": "nope"}, h)[0], 400)

        # Run a quick script emitting a PROGRESS line via render_cmd
        script = self.root / "prog.py"
        script.write_text("import time; print('PROGRESS 1/2 SH01 motion-test seed=1', flush=True); time.sleep(0.1)\n",
                          encoding="utf-8")
        jobs2 = Jobs(self.cfg, f'"{sys.executable}" "{script}"')
        j = jobs2.submit("render", "demo", ["SH01"], seeds="1")
        for _ in range(100):
            if jobs2.jobs[j["id"]]["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        view = jobs2.view(jobs2.jobs[j["id"]])
        self.assertEqual(view["status"], "done")
        self.assertEqual(view["progress"], {"current": 1, "total": 2, "shot": "SH01", "detail": "motion-test seed=1"})

        # Cancel a running long job
        sleeper = self.root / "sleep.py"
        sleeper.write_text("import time; print('started', flush=True); time.sleep(10)\n", encoding="utf-8")
        jobs3 = Jobs(self.cfg, f'"{sys.executable}" "{sleeper}"')
        j3 = jobs3.submit("render", "demo", ["SH01"], seeds="1")
        for _ in range(60):
            if jobs3.jobs[j3["id"]]["status"] == "running":
                break
            time.sleep(0.05)
        jobs3.cancel(j3["id"])
        for _ in range(60):
            if jobs3.jobs[j3["id"]]["status"] == "cancelled":
                break
            time.sleep(0.05)
        self.assertEqual(jobs3.jobs[j3["id"]]["status"], "cancelled")

    def test_board_html_has_no_browser_dialogs(self):
        page = (Path(__file__).resolve().parent.parent / "storyboard" / "web" / "board.html").read_text(encoding="utf-8")
        script = page[page.index("<script>") + 8:page.rindex("</script>")]
        self.assertIsNone(re.search(r"(?<![\w$.])(?:window\.)?(?:alert|confirm|prompt)\(", script))

    def test_board_validation_for_workflow_params_reel_and_takes(self):
        b, _ = bd.load(self.cfg, "demo")
        b["reel"] = "storyboards/demo/renders/demo_cut.mp4"
        b["shots"] = [{
            "id": "SH01", "duration": 2,
            "workflow": "dialogue-test",
            "workflow_params": {"cfg": 1.5, "use_turbo_lora": True, "negative_prompt": "blur"},
            "takes": [{"path": "storyboards/demo/takes/SH01.mp4", "label": "s1", "workflow": "dialogue-test",
                       "seed": 1, "seconds": 12.4, "stage": "final", "created": "2026-12-11 10:00",
                       "params": {"cfg": 1.5}}],
        }]
        bd.save(self.cfg, "demo", b)
        for bad in (
            {**b, "reel": 123},
            {**b, "shots": [{"id": "SH01", "duration": 2, "workflow_params": {"bad key!": 1}}]},
            {**b, "shots": [{"id": "SH01", "duration": 2, "workflow_params": {"x": [1, 2]}}]},
            {**b, "shots": [{"id": "SH01", "duration": 2, "takes": [{"path": "a.mp4", "seed": True}]}]},
            {**b, "shots": [{"id": "SH01", "duration": 2, "takes": [{"path": "a.mp4", "workflow": "../evil"}]}]},
        ):
            with self.assertRaises(ValueError, msg=bad):
                bd.save(self.cfg, "demo", bad)


if __name__ == "__main__":
    unittest.main()
