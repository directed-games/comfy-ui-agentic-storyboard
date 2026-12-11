import http.client
import http.server
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from storyboard import board as bd
from storyboard import cli
from storyboard import frames as fr
from storyboard import models as fm
from storyboard import revise as rv
from storyboard.server import make_handler


def _make_png(w=640, h=360):
    # Minimal header with valid PNG signature and IHDR width/height for png_size()
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", w, h) + b"\x00" * 16


class IdeogramGraphTests(unittest.TestCase):
    def test_builtin_and_ladder_metadata(self):
        entry = fm.BUILTIN["ideogram46"]
        self.assertEqual(entry["kind"], "local")
        self.assertEqual(entry["revise"], "edit")
        self.assertEqual(entry["max_refs"], 5)
        self.assertEqual(entry["ref_tag"], "@Image{i}")
        self.assertTrue(entry["supports_magic_prompt"])
        self.assertTrue(entry["supports_snapback"])
        self.assertEqual(fm.LADDER, ["moss-dmd", "moss", "qwen21", "ideogram46", "gpt-flare", "gpt-sunburst"])

    def test_t2i_graph_contract_and_native_placeholders(self):
        tpl = fm.graph_template(fm.BUILTIN["ideogram46"])
        classes = {n["class_type"] for n in tpl.values()}
        for req_cls in ("UNETLoader", "CLIPLoader", "VAELoader", "LoraLoader", "Ideogram46MagicPrompt",
                        "Ideogram4Scheduler", "EmptyFlux2LatentImage", "SamplerCustomAdvanced", "VAEDecode",
                        "ComfySwitchNode", "SaveImage"):
            self.assertIn(req_cls, classes)
        clip = next(n for n in tpl.values() if n["class_type"] == "CLIPLoader")
        self.assertEqual(clip["inputs"]["type"], "ideogram4")
        lora = next(n for n in tpl.values() if n["class_type"] == "LoraLoader")
        self.assertEqual((lora["inputs"]["strength_model"], lora["inputs"]["strength_clip"]), (0, 1))

        g = fr.template_graph(tpl, "a red barn", 42, 1344, 768, "storyboards/demo/SH01", magic_prompt=False)
        self.assertNotIn("{{", json.dumps(g))
        mp_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_magic_prompt")
        self.assertIs(mp_node["inputs"]["value"], False)
        w_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_width")
        h_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_height")
        self.assertEqual((w_node["inputs"]["value"], h_node["inputs"]["value"]), (1344, 768))
        seed_node = next(n for n in g.values() if n["class_type"] == "RandomNoise")
        self.assertEqual(seed_node["inputs"]["noise_seed"], 42)
        mp_exec = next(n for n in g.values() if n["class_type"] == "Ideogram46MagicPrompt")
        self.assertEqual(mp_exec["inputs"]["seed"], 42)

    def test_edit_graph_contract_and_five_distinct_refs(self):
        tpl = fm.graph_template(fm.BUILTIN["ideogram46"], "edit_graph")
        loads = {nid: n for nid, n in tpl.items() if n["class_type"] == "LoadImage"}
        self.assertEqual(len(loads), 5)
        self.assertEqual({n["inputs"]["image"] for n in loads.values()},
                         {"{{image_1}}", "{{image_2}}", "{{image_3}}", "{{image_4}}", "{{image_5}}"})
        rml = next(n for n in tpl.values() if n["class_type"] == "ReferenceMultiLatent")
        self.assertIn("vae", rml["inputs"])
        self.assertIn("Ideogram46Snapback", {n["class_type"] for n in tpl.values()})

        # All 5 images populated: no node pruned, no dangling links, no leftover placeholders
        g5 = fr.edit_graph(tpl, "combine them", 7, [f"storyboard/r{i}.png" for i in range(1, 6)], "pre")
        self.assertNotIn("{{", json.dumps(g5))
        self.assertEqual(len([n for n in g5.values() if n["class_type"] == "LoadImage"]), 5)
        self.assertEqual(len([n for n in g5.values() if n["class_type"] == "ResizeImageMaskNode"]), 5)
        # Never passes 0 to width/height
        w_node = next(n for n in g5.values() if (n.get("_meta") or {}).get("title") == "in_width")
        h_node = next(n for n in g5.values() if (n.get("_meta") or {}).get("title") == "in_height")
        self.assertGreater(w_node["inputs"]["value"], 0)
        self.assertGreater(h_node["inputs"]["value"], 0)
        # Every link points to an existing node
        for n in g5.values():
            for v in n["inputs"].values():
                if isinstance(v, list) and v:
                    self.assertIn(v[0], g5)

    def test_edit_graph_recursively_prunes_unused_refs_and_resizers(self):
        tpl = fm.graph_template(fm.BUILTIN["ideogram46"], "edit_graph")
        g2 = fr.edit_graph(tpl, "change hat", 9, ["storyboard/a.png", "storyboard/b.png"], "pre",
                           width=1280, height=720, magic_prompt=False, snapback=True)
        self.assertNotIn("{{", json.dumps(g2))
        loads = [n for n in g2.values() if n["class_type"] == "LoadImage"]
        resizers = [n for n in g2.values() if n["class_type"] == "ResizeImageMaskNode"]
        self.assertEqual(len(loads), 2)
        self.assertEqual(len(resizers), 2)
        mp = next(n for n in g2.values() if n["class_type"] == "Ideogram46MagicPrompt")
        self.assertIn("images.image1", mp["inputs"])
        self.assertIn("images.image2", mp["inputs"])
        self.assertNotIn("images.image3", mp["inputs"])
        self.assertNotIn("images.image5", mp["inputs"])
        rml = next(n for n in g2.values() if n["class_type"] == "ReferenceMultiLatent")
        self.assertIn("images.image0", rml["inputs"])
        self.assertIn("images.image1", rml["inputs"])
        self.assertNotIn("images.image2", rml["inputs"])
        self.assertNotIn("images.image4", rml["inputs"])
        # Default edit flags
        mp_sw = next(n for n in g2.values() if (n.get("_meta") or {}).get("title") == "in_use_magic_prompt")
        sb_sw = next(n for n in g2.values() if (n.get("_meta") or {}).get("title") == "in_use_snapback")
        ms_sw = next(n for n in g2.values() if (n.get("_meta") or {}).get("title") == "in_match_source_size")
        self.assertIs(mp_sw["inputs"]["value"], False)
        self.assertIs(sb_sw["inputs"]["value"], True)
        self.assertIs(ms_sw["inputs"]["value"], True)
        # Zero dangling links
        for n in g2.values():
            for v in n["inputs"].values():
                if isinstance(v, list) and v:
                    self.assertIn(v[0], g2)

    def test_edit_graph_prunes_dead_vae_encode(self):
        tpl = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "{{image_1}}"}},
            "2": {"class_type": "LoadImage", "inputs": {"image": "{{image_2}}"}},
            "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["9", 0]}},
            "4": {"class_type": "Combine", "inputs": {"a": ["1", 0], "b": ["3", 0]}},
            "9": {"class_type": "VAELoader", "inputs": {"vae_name": "x.safetensors"}},
        }
        g = fr.edit_graph(tpl, "p", 1, ["a.png"], "pre")
        self.assertNotIn("2", g)
        self.assertNotIn("3", g)
        self.assertNotIn("b", g["4"]["inputs"])
        self.assertIn("a", g["4"]["inputs"])

    def test_ref_graph_disables_snapback_and_match_source_size(self):
        tpl = fm.graph_template(fm.BUILTIN["ideogram46"], "edit_graph")
        g = fr.ref_graph(tpl, "character walks down street", 11, ["storyboard/head.png"], 1344, 768, "pre")
        sb_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_snapback")
        ms_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_match_source_size")
        mp_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_magic_prompt")
        w_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_width")
        h_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_height")
        self.assertIs(sb_sw["inputs"]["value"], False)
        self.assertIs(ms_sw["inputs"]["value"], False)
        self.assertIs(mp_sw["inputs"]["value"], True)
        self.assertEqual((w_node["inputs"]["value"], h_node["inputs"]["value"]), (1344, 768))

        # Qwen 2.1 ref_graph remains unchanged
        qtpl = fm.graph_template(fm.BUILTIN["qwen21"], "edit_graph")
        qg = fr.ref_graph(qtpl, "test", 11, ["storyboard/head.png"], 1344, 768, "pre")
        sw = next(n for n in qg.values() if n["class_type"] == "ComfySwitchNode")
        self.assertIs(sw["inputs"]["switch"], True)
        emp = next(n for n in qg.values() if n["class_type"] == "EmptyLatentImage")
        self.assertEqual((emp["inputs"]["width"], emp["inputs"]["height"]), (1344, 768))


class InspectGraphTests(unittest.TestCase):
    def test_inspect_graph_checks_missing_nodes_and_v1_v3_combos(self):
        graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ideogram_4.6_int8_convrot.safetensors"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors"}},
            "3": {"class_type": "CustomV3Loader", "inputs": {"weight_file": "sub/v3_model.onnx"}},
            "4": {"class_type": "Ideogram46MagicPrompt", "inputs": {"prompt": "hello"}},
            "5": {"class_type": "LoadImage", "inputs": {"image": "user_photo.safetensors"}},
            "6": {"class_type": "PrimitiveString", "inputs": {"value": "ignored.pt"}, "_meta": {"title": "in_custom"}},
        }
        info = {
            "UNETLoader": {"input": {"required": {"unet_name": [["ideogram_4.6_int8_convrot.safetensors"]]}}},
            "CLIPLoader": {"input": {"required": {"clip_name": ["COMBO", {"options": ["other.safetensors"]}]}}},
            "CustomV3Loader": {"input": {"required": {"weight_file": ["COMBO", {"options": ["sub\\v3_model.onnx"]}]}}},
            "LoadImage": {"input": {"required": {"image": [["a.png"]]}}},
            "PrimitiveString": {"input": {"required": {"value": ["STRING", {}]}}},
        }
        res = fm.inspect_graph(graph, info)
        self.assertEqual(res["missing_nodes"], ["Ideogram46MagicPrompt"])
        # v1 UNET matched, v3 CustomV3Loader matched via slash normalization, LoadImage & in_* skipped, CLIPLoader missing!
        self.assertEqual(res["missing_models"], ["qwen3vl_8b_int8_convrot.safetensors"])


class IdeogramReviseAndCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = bd.Config.from_env(root=self.root, boards=self.root / "storyboards",
                                      comfy_url="http://127.0.0.1:1", workflows_dir="")
        bd.create(self.cfg, "demo", width=1280, height=720)

    def tearDown(self):
        self.tmp.cleanup()

    def test_board_magic_prompt_validation(self):
        b, _ = bd.load(self.cfg, "demo")
        b["magic_prompt"] = False
        b["shots"] = [{"id": "SH01", "duration": 2, "magic_prompt": True}]
        bd.save(self.cfg, "demo", b)
        with self.assertRaises(ValueError):
            bd.save(self.cfg, "demo", {**b, "magic_prompt": "yes"})
        with self.assertRaises(ValueError):
            bd.save(self.cfg, "demo", {**b, "shots": [{"id": "SH01", "duration": 2, "magic_prompt": 1}]})

    def test_revise_passes_magic_prompt_and_snapback_for_ideogram46(self):
        b, _ = bd.load(self.cfg, "demo")
        frames = self.cfg.board_dir("demo") / "frames"
        frames.mkdir(exist_ok=True)
        (frames / "SH01.png").write_bytes(_make_png(1280, 720))
        b["shots"] = [{"id": "SH01", "duration": 2, "start_frame": "storyboards/demo/frames/SH01.png",
                       "frame_model": "ideogram46"}]
        bd.save(self.cfg, "demo", b)

        captured = []

        class FakeComfy:
            def upload(self, data, name, **kw):
                return f"storyboard/{name}"

            def run_image(self, graph):
                captured.append(graph)
                return _make_png(1280, 720), 4.2

        req = rv.check_request({"source": "storyboards/demo/frames/SH01.png", "model": "ideogram46",
                                "note": "warmer sunset light", "marks": []})
        self.assertFalse(req["magic_prompt"])
        self.assertIsNone(req["snapback"])

        with mock.patch.object(fm.Checker, "require", return_value=None):
            made = rv.run(self.cfg, "demo", "SH01", req, FakeComfy(), log=lambda _: None)

        self.assertEqual(len(made), 1)
        self.assertEqual(len(captured), 1)
        g = captured[0]
        mp_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_magic_prompt")
        sb_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_snapback")
        w_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_width")
        self.assertIs(mp_sw["inputs"]["value"], False)
        self.assertIs(sb_sw["inputs"]["value"], True)
        self.assertEqual(w_node["inputs"]["value"], 1280)
        sidecar = json.loads(self.cfg.resolve(made[0]).with_suffix(".json").read_text(encoding="utf-8"))
        self.assertIs(sidecar["magic_prompt"], False)
        self.assertIs(sidecar["snapback"], True)

    def test_cli_frames_ideogram46_five_refs_and_flags(self):
        # 3 characters with 2 refs each = 6 refs available; Ideogram 4.6 caps at 5 and tags @Image{i}
        chars = []
        for idx in range(1, 4):
            d = self.root / "input" / "characters" / f"c{idx}"
            d.mkdir(parents=True)
            (d / "head.png").write_bytes(_make_png(512, 512))
            (d / "suit.png").write_bytes(_make_png(512, 512))
            (d / "pack.json").write_text(json.dumps({
                "master_headshot": "head.png", "wardrobe": {"main": "suit.png"},
            }), encoding="utf-8")
            chars.append({"id": f"C{idx}", "desc": f"hero {idx}, jacket", "pack": f"c{idx}"})
        b, _ = bd.load(self.cfg, "demo")
        b["frame_style"] = "photo"
        b["frame_model"] = "ideogram46"
        b["characters"] = chars
        b["shots"] = [{"id": "SH01", "duration": 2, "action": "C1, C2 and C3 stand on the deck.",
                       "characters": ["C1", "C2", "C3"]}]
        bd.save(self.cfg, "demo", b)

        captured = []

        class FakeComfy:
            def __init__(self, url):
                self.n = 0

            def upload(self, data, name, **kw):
                self.n += 1
                return f"storyboard/{self.n}_{name}"

            def run_image(self, graph):
                captured.append(graph)
                return _make_png(1344, 768), 3.0

        with mock.patch.object(fm.Checker, "require", return_value=None), \
             mock.patch.object(fr, "Comfy", FakeComfy):
            cli.main(["--root", str(self.root), "--boards", str(self.root / "storyboards"),
                      "--workflows", "", "frames", "demo", "--no-magic-prompt", "--snapback"])

        self.assertEqual(len(captured), 1)
        g = captured[0]
        loads = [n for n in g.values() if n["class_type"] == "LoadImage"]
        self.assertEqual(len(loads), 5)  # 3 headshots + 2 outfits = 5 refs cap
        p_node = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_prompt")
        self.assertIn("@Image4", p_node["inputs"]["value"])
        self.assertIn("@Image5", p_node["inputs"]["value"])
        mp_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_magic_prompt")
        sb_sw = next(n for n in g.values() if (n.get("_meta") or {}).get("title") == "in_use_snapback")
        self.assertIs(mp_sw["inputs"]["value"], False)
        self.assertIs(sb_sw["inputs"]["value"], True)
        sidecars = list((self.cfg.board_dir("demo") / "frames").glob("SH01_*.json"))
        self.assertEqual(len(sidecars), 1)
        sc = json.loads(sidecars[0].read_text(encoding="utf-8"))
        self.assertIs(sc["magic_prompt"], False)
        self.assertIs(sc["snapback"], True)

    def test_api_models_exposes_capabilities_and_defaults(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.cfg))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/api/models")
            r = c.getresponse()
            data = json.loads(r.read())
            c.close()
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(data["default_model"], fm.DEFAULT)
        self.assertEqual(data["pack_model"], fm.PACK_MODEL)
        self.assertIn("zimage", data["retired"])
        by_id = {m["id"]: m for m in data["models"]}
        self.assertIn("ideogram46", by_id)
        self.assertEqual(by_id["ideogram46"]["max_refs"], 5)
        self.assertTrue(by_id["ideogram46"]["supports_magic_prompt"])
        self.assertTrue(by_id["ideogram46"]["supports_snapback"])


if __name__ == "__main__":
    unittest.main()
