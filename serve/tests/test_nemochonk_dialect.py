"""Unit tests for the NemoChonk dialect: Pixtral vision config, Tekken v15 image grid math, and multimodal prompts."""
import unittest

from serve.models import dialect_for
from serve.models.nemochonk import (
    IMG,
    IMG_BREAK,
    IMG_BREAK_TOKEN_ID,
    IMG_END,
    IMG_END_TOKEN_ID,
    IMG_TOKEN_ID,
    NemoChonk,
    plan_image_grid,
    tekken_image_text,
    tekken_image_tokens,
)


class NemoChonkVisionDialectTest(unittest.TestCase):
    def test_dialect_vision_hooks(self):
        d = dialect_for("nemochonk")
        self.assertIsInstance(d, NemoChonk)
        self.assertTrue(d.in_engine_vision)
        self.assertEqual(d.vision_section, "vision/pixtral")
        self.assertEqual(d.vision_unsupported, "")
        self.assertEqual(d.image_pad, IMG)
        self.assertEqual(d.image_start, "")

    def test_other_dialects_keep_default_vision_section(self):
        for arch in ("qwen4exp", "gemma4", "deepseek41", "hy4flash", "inkling2"):
            self.assertEqual(dialect_for(arch).vision_section, "vision/mmproj", arch)

    def test_plan_image_grid_matches_cpp(self):
        self.assertEqual(plan_image_grid(280, 140), (10, 5))
        self.assertEqual(plan_image_grid(100, 60), (4, 3))
        self.assertEqual(plan_image_grid(1, 1), (1, 1))
        self.assertEqual(plan_image_grid(3080, 1540), (55, 28))
        self.assertEqual(plan_image_grid(4000, 4000), (55, 55))
        self.assertEqual(plan_image_grid(1000, 3000), (19, 55))
        with self.assertRaises(ValueError):
            plan_image_grid(0, 100)
        with self.assertRaises(ValueError):
            plan_image_grid(100, -1)

    def test_tekken_image_tokens_and_text(self):
        self.assertEqual(
            tekken_image_tokens(3, 2),
            [
                IMG_TOKEN_ID, IMG_TOKEN_ID, IMG_TOKEN_ID, IMG_BREAK_TOKEN_ID,
                IMG_TOKEN_ID, IMG_TOKEN_ID, IMG_TOKEN_ID, IMG_END_TOKEN_ID,
            ],
        )
        self.assertEqual(
            tekken_image_text(3, 2),
            f"{IMG}{IMG}{IMG}{IMG_BREAK}{IMG}{IMG}{IMG}{IMG_END}",
        )
        self.assertEqual(tekken_image_tokens(1, 1), [IMG_TOKEN_ID, IMG_END_TOKEN_ID])
        self.assertEqual(tekken_image_text(1, 1), f"{IMG}{IMG_END}")

    def test_template_renders_multimodal_list_content(self):
        d = NemoChonk()
        tpl = d.template()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": "data:image/png;base64,AAAA"},
                    {"type": "text", "text": "What number is shown?"},
                ],
            }
        ]
        rendered = tpl.render(messages)
        self.assertEqual(rendered.count(IMG), 1)
        self.assertIn(f"[INST]{IMG}What number is shown?[/INST]", rendered)

        multi = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": "a"},
                    {"type": "text", "text": " vs "},
                    {"type": "image", "source": "b"},
                ],
            }
        ]
        rendered_multi = tpl.render(multi)
        self.assertEqual(rendered_multi.count(IMG), 2)
        self.assertIn(f"[INST]{IMG} vs {IMG}[/INST]", rendered_multi)

    def test_tokenizer_of_ignores_trailing_newline_in_merges(self):
        import json
        from serve.server import tokenizer_of
        try:
            import regex  # noqa: F401
        except ImportError:
            self.skipTest("regex package not installed in this python interpreter")
        vocab = {"a": 0, "b": 1, "ab": 2, "[IMG]": 3}
        files = {
            "vocab.json": json.dumps(vocab).encode("utf-8"),
            "merges.txt": b"a b\n",
            "token_type.json": b"[1, 1, 1, 3]",
            "tokenizer.json": json.dumps({"pre": "tekken_v15"}).encode("utf-8"),
        }
        tok = tokenizer_of(files)
        self.assertEqual(tok.pre, "tekken_v15")
        self.assertTrue(tok.ignore_merges)
        self.assertEqual(tok.encode("[IMG]", parse_special=True), [3])
        self.assertEqual(tok.encode("a[IMG][IMG][IMG]b", parse_special=True), [0, 3, 3, 3, 1])

    def test_tekken_v15_pre_source_and_extract_metadata(self):
        import tempfile
        from pathlib import Path
        try:
            from tools import tokenizer as ST
        except ImportError:
            self.skipTest("regex package not installed in this python interpreter")
        self.assertIn("tekken_v15", ST.PRE_SOURCES)
        self.assertEqual(ST.PRE_SOURCES["tekken_v15"], "TEKKEN_V15")
        md = {
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "tekken_v15",
            "tokenizer.ggml.tokens": ["a", "b", "ab", "[IMG]"],
            "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.token_type": [1, 1, 1, 3],
        }
        with tempfile.TemporaryDirectory() as td:
            cfg = ST.extract_metadata(md, Path(td))
            self.assertEqual(cfg["pre"], "tekken_v15")
            self.assertIn("TEKKEN_V15", cfg["pre_pattern_source"])
            self.assertEqual(cfg["pre_patterns"], ST.PRE_PATTERNS["tekken_v15"])


if __name__ == "__main__":
    unittest.main()
