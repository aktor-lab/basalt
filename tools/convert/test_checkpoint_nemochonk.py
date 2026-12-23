"""CPU unit tests for NemoChonk converter, Tekken v15 tokenizer, and Mistral dialect/parser."""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "convert")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from serve.models import dialect_for
    from serve.models.nemochonk import NemoChonk
except ImportError:
    dialect_for = None  # type: ignore[assignment]
    NemoChonk = None  # type: ignore[assignment]

_CONVERTER_IMPORT_ERROR: str | None = None
try:
    import numpy as np
    import checkpoint_nemochonk as N
    from gguf_reader import GGUFFile
    from model_file import ModelFile
except ImportError as exc:
    _CONVERTER_IMPORT_ERROR = str(exc)
    np = None  # type: ignore[assignment]
    N = None  # type: ignore[assignment]
    GGUFFile = None  # type: ignore[assignment]
    ModelFile = None  # type: ignore[assignment]


def _env_path(name: str) -> pathlib.Path | None:
    val = os.environ.get(name, "").strip()
    return pathlib.Path(val) if val else None


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, "np.ndarray"]]) -> None:
    """Write a safetensors shard from {name: (safetensors_dtype, raw_ndarray)} using numpy only."""
    header = {}
    body = bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(body)
        body.extend(raw)
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)


def _require_numpy(tc: unittest.TestCase) -> None:
    if np is None or N is None:
        tc.skipTest(f"converter dependency unavailable: {_CONVERTER_IMPORT_ERROR}")


def _load_ref_mxfp4(tc: unittest.TestCase):
    ref_vllm = _env_path("BASALT_NEMOCHONK_REF_VLLM")
    if ref_vllm is None:
        tc.skipTest("BASALT_NEMOCHONK_REF_VLLM is not set")
    ref_script = ref_vllm / "tests" / "quantization" / "reference_mxfp4.py"
    if not ref_script.is_file():
        tc.skipTest(f"ref-vllm reference_mxfp4.py not found at {ref_script}")
    try:
        import torch  # noqa: F401
    except ImportError:
        tc.skipTest("torch is not installed in this python interpreter")
    spec = importlib.util.spec_from_file_location("ref_mxfp4", str(ref_script))
    if spec is None or spec.loader is None:
        tc.skipTest(f"cannot load {ref_script}")
    ref_mxfp4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mxfp4)
    return ref_mxfp4


class TestCheckpointNemoChonk(unittest.TestCase):
    def test_hybrid_pattern_72_to_40_blocks(self):
        _require_numpy(self)
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        self.assertEqual(len(pattern), 72)
        blocks = N.parse_hybrid_pattern(pattern)
        self.assertEqual(len(blocks), 40)
        self.assertEqual(sum(b.mixer_type == "gdp" for b in blocks), 32)
        self.assertEqual(sum(b.mixer_type == "dsa" for b in blocks), 8)
        self.assertEqual(sum(b.ffn_type == "dense" for b in blocks), 4)
        self.assertEqual(sum(b.ffn_type == "moe" for b in blocks), 28)
        self.assertEqual(sum(b.ffn_type == "none" for b in blocks), 8)

        # Verify exact 44 safetensors layers.<id> IDs
        slot_ids = sorted(
            {b.mixer_slot for b in blocks} | {b.dense_ffn_slot for b in blocks if b.dense_ffn_slot is not None}
        )
        self.assertEqual(len(slot_ids), 44)
        self.assertEqual([b.block_idx for b in blocks if b.ffn_type == "dense"], [0, 1, 38, 39])
        self.assertEqual(
            [b.mixer_slot for b in blocks if b.mixer_type == "dsa"],
            [5, 12, 21, 30, 39, 48, 57, 64],
        )
        self.assertEqual(
            [b.block_idx for b in blocks if b.ffn_type == "none"],
            [2, 6, 11, 16, 21, 26, 31, 35],
        )

    def test_mxfp4_repack_roundtrip(self):
        _require_numpy(self)
        rng = np.random.default_rng(42)
        rows, cols = 64, 768
        codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        scales = rng.integers(110, 130, size=(rows, cols // 32), dtype=np.uint8)

        packed = N.mxfp4_repack_ocp_to_ggml(codes, scales)
        self.assertEqual(packed.size, rows * (cols // 32) * 17)
        deq_ggml = N.mxfp4_dequant_ggml(packed, cols)

        # Direct OCP E2M1 dequantization reference
        vals = np.empty((rows, cols), dtype=np.float32)
        vals[:, 0::2] = N.MXFP4_VALUES[codes & 0x0F]
        vals[:, 1::2] = N.MXFP4_VALUES[(codes >> 4) & 0x0F]
        sc = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
        deq_ocp = (vals.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)
        np.testing.assert_array_equal(deq_ggml, deq_ocp)

        # Also verify exact blob byte size for NemoChonk routed experts (768 <-> 4096)
        self.assertEqual(N.mxfp4_expert_blob_bytes(768, 4096), 3_342_336)

    def test_mxfp4_repack_bit_exact_against_ref_vllm(self):
        _require_numpy(self)
        ref_mxfp4 = _load_ref_mxfp4(self)
        import torch

        rng = np.random.default_rng(42)
        rows, cols = 64, 768
        codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        scales = rng.integers(110, 130, size=(rows, cols // 32), dtype=np.uint8)

        packed = N.mxfp4_repack_ocp_to_ggml(codes, scales)
        self.assertEqual(packed.size, rows * (cols // 32) * 17)
        deq_ggml = N.mxfp4_dequant_ggml(packed, cols)
        deq_ref = ref_mxfp4.dq_mxfp4_torch(
            torch.from_numpy(codes), torch.from_numpy(scales), torch.bfloat16
        ).float().numpy()
        np.testing.assert_array_equal(deq_ggml, deq_ref)

    def test_real_checkpoint_mxfp4_and_mxfp8_packing(self):
        _require_numpy(self)
        real_ckpt = _env_path("BASALT_NEMOCHONK_CHECKPOINT")
        if real_ckpt is None or not real_ckpt.is_dir():
            self.skipTest("BASALT_NEMOCHONK_CHECKPOINT is not set or does not exist")
        ref_mxfp4 = _load_ref_mxfp4(self)
        import torch
        from tools.nemochonk_golden_capture import dequantize_mxfp8, quantize_weight_to_mxfp8

        ck = N.NemoChonkCheckpoint(real_ckpt)
        self.assertTrue(N.is_nemochonk_checkpoint(real_ckpt))
        self.assertEqual(len(ck.blocks), 40)

        # Real MXFP4 expert bit-exactness
        w1_c = ck.read_array("layers.5.experts.0.w1.weight")
        w1_s = ck.read_array("layers.5.experts.0.w1.weight_scale")
        packed = N.mxfp4_repack_ocp_to_ggml(w1_c, w1_s)
        deq_basalt = N.mxfp4_dequant_ggml(packed, 768)
        deq_ref = ref_mxfp4.dq_mxfp4_torch(
            torch.from_numpy(w1_c.copy()), torch.from_numpy(w1_s.copy()), torch.bfloat16
        ).float().numpy()
        np.testing.assert_array_equal(deq_basalt, deq_ref)

        # Real MXFP8 weight packing bit-exactness (first 128 rows of layers.5.attention.wq)
        wq_u16 = ck.read_array("layers.5.attention.wq.weight")[:128]
        qs_f32 = ck.read_array("layers.5.attention.wq.qscale_weight")[:128]
        packed_mx8 = N.pack_bf16_qscale_to_mxfp8(wq_u16, qs_f32)
        deq_np = N.mxfp8_dequant_ggml(packed_mx8, 3072)

        wq_t = torch.from_numpy(wq_u16.copy()).view(torch.bfloat16)
        qs_t = torch.from_numpy(qs_f32.copy())
        qw_t, ew_t = quantize_weight_to_mxfp8(wq_t, qs_t)
        deq_t = dequantize_mxfp8(qw_t, ew_t).numpy()
        np.testing.assert_allclose(deq_np, deq_t, rtol=0, atol=1e-6)

    def test_synthetic_pack_roundtrip_and_vision_separability(self):
        _require_numpy(self)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = pathlib.Path(tmp_dir)
            ck_dir = tmp_path / "mini_ckpt"
            ck_dir.mkdir()
            # Mini 2-block NemoChonk: "M-*E" -> block 0 = GDP+Dense (slots 0,1), block 1 = DSA+MoE (slot 2)
            D, H_ff, L_dim, E_ff, V = 128, 128, 64, 128, 64
            n_exp = 2
            params = {
                "dim": D,
                "n_layers": 4,
                "head_dim": 64,
                "hidden_dim": H_ff,
                "n_heads": 2,
                "n_kv_heads": 1,
                "norm_eps": 1e-5,
                "vocab_size": V,
                "max_position_embeddings": 4096,
                "hybrid_layer_pattern": "M-*E",
                "squared_relu_tanh_clamp_scale": 16.0,
                "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
                "gdp": {
                    "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64,
                    "v_head_dim": 32, "conv_kernel_size": 4, "num_householder": 3,
                },
                "dsa": {
                    "topk": 16, "n_heads": 2, "head_dim": 64, "norm_eps": 1e-6,
                    "fp8_indexer": True, "fp8_kv_cache": True,
                },
                "moe": {
                    "num_experts": n_exp, "num_experts_per_tok": 2, "routed_scale": 3.16,
                    "expert_hidden_dim": E_ff, "num_shared_experts": 1, "expert_latent_dim": L_dim,
                    "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
                    "router_bias_space": "score",
                },
                "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True},
                "vision_encoder": {"hidden_size": 64, "num_hidden_layers": 1, "patch_size": 14},
            }
            (ck_dir / "params.json").write_text(json.dumps(params))
            (ck_dir / "tekken.json").write_text(
                json.dumps({"config": {"version": "v15"}, "vocab": [], "special_tokens": []})
            )

            rng = np.random.default_rng(7)

            def t_bf16(*shape):
                f = (rng.standard_normal(shape).astype(np.float32) * 0.1)
                return ("BF16", (f.view(np.uint32) >> 16).astype("<u2"))

            def t_qscale(r, c):
                return ("F32", np.full((r, c // 32), 2.0 ** -10, dtype="<f4"))

            tensors: dict[str, tuple[str, np.ndarray]] = {
                "tok_embeddings.weight": t_bf16(V, D),
                "output.weight": t_bf16(V, D),
                "norm.weight": t_bf16(D),
                "wide_residual_readout.read_logit": t_bf16(3),
                # Slot 0: GDP
                "layers.0.attention_norm.weight": t_bf16(D),
                "layers.0.attention_connection.reader.read_logit": t_bf16(3),
                "layers.0.attention_connection.writer.write_logit": t_bf16(3),
                "layers.0.attention_connection.writer.discount.retention_logit": t_bf16(3),
                "layers.0.attention.wq.weight": t_bf16(128, D),
                "layers.0.attention.wk.weight": t_bf16(384, D),
                "layers.0.attention.wv.weight": t_bf16(192, D),
                "layers.0.attention.wo_gate.weight": t_bf16(64, D),
                "layers.0.attention.w_decay.weight": t_bf16(2, D),
                "layers.0.attention.w_beta.weight": t_bf16(6, D),
                "layers.0.attention.wo.weight": t_bf16(D, 64),
                "layers.0.attention.q_conv1d.weight": t_bf16(128, 4),
                "layers.0.attention.k_conv1d.weight": t_bf16(384, 4),
                "layers.0.attention.v_conv1d.weight": t_bf16(192, 4),
                "layers.0.attention.decay.A_log": t_bf16(2),
                "layers.0.attention.decay.dt_bias": t_bf16(2),
                "layers.0.attention.o_norm.weight": t_bf16(64),
                # Slot 1: Dense FFN
                "layers.1.ffn_norm.weight": t_bf16(D),
                "layers.1.ffn_connection.reader.read_logit": t_bf16(3),
                "layers.1.ffn_connection.writer.write_logit": t_bf16(3),
                "layers.1.ffn_connection.writer.discount.retention_logit": t_bf16(3),
                "layers.1.ffn.ffn.w1.weight": t_bf16(H_ff, D),
                "layers.1.ffn.ffn.w1.qscale_weight": t_qscale(H_ff, D),
                "layers.1.ffn.ffn.w2.weight": t_bf16(D, H_ff),
                "layers.1.ffn.ffn.w2.qscale_weight": t_qscale(D, H_ff),
                # Slot 2: DSA + Shortcut MoE
                "layers.2.attention_norm.weight": t_bf16(D),
                "layers.2.attention_connection.reader.read_logit": t_bf16(3),
                "layers.2.attention_connection.writer.write_logit": t_bf16(3),
                "layers.2.attention_connection.writer.discount.retention_logit": t_bf16(3),
                "layers.2.attention.wq.weight": t_bf16(128, D),
                "layers.2.attention.wq.qscale_weight": t_qscale(128, D),
                "layers.2.attention.wk.weight": t_bf16(64, D),
                "layers.2.attention.wk.qscale_weight": t_qscale(64, D),
                "layers.2.attention.wv.weight": t_bf16(64, D),
                "layers.2.attention.wv.qscale_weight": t_qscale(64, D),
                "layers.2.attention.wo.weight": t_bf16(D, 128),
                "layers.2.attention.wo.qscale_weight": t_qscale(D, 128),
                "layers.2.attention.indexer.q_input_norm.weight": t_bf16(D),
                "layers.2.attention.indexer.q_input_norm.bias": t_bf16(D),
                "layers.2.attention.indexer.wq_b.weight": t_bf16(128, D),
                "layers.2.attention.indexer.wq_b.qscale_weight": t_qscale(128, D),
                "layers.2.attention.indexer.wk.weight": t_bf16(64, D),
                "layers.2.attention.indexer.k_norm.weight": t_bf16(64),
                "layers.2.attention.indexer.k_norm.bias": t_bf16(64),
                "layers.2.attention.indexer.weights_proj.weight": t_bf16(2, D),
                "layers.2.ffn_norm.weight": t_bf16(D),
                "layers.2.ffn_connection.reader.read_logit": t_bf16(3),
                "layers.2.ffn_connection.writer.write_logit": t_bf16(3),
                "layers.2.ffn_connection.writer.discount.retention_logit": t_bf16(3),
                "layers.2.shortcut_moe_reader.read_logit": t_bf16(3),
                "layers.2.shortcut_moe_pre_norm.weight": t_bf16(D),
                "layers.2.gate.weight": t_bf16(n_exp, D),
                "layers.2.router_biases": ("F32", np.zeros(n_exp, dtype="<f4")),
                "layers.2.routed_expert_down_proj.weight": t_bf16(L_dim, D),
                "layers.2.routed_expert_norm.weight": t_bf16(L_dim),
                "layers.2.routed_expert_up_proj.weight": t_bf16(D, L_dim),
                "layers.2.shared_experts.w1.weight": t_bf16(E_ff, D),
                "layers.2.shared_experts.w1.qscale_weight": t_qscale(E_ff, D),
                "layers.2.shared_experts.w2.weight": t_bf16(D, E_ff),
                "layers.2.shared_experts.w2.qscale_weight": t_qscale(D, E_ff),
                # Vision (separable)
                "vision_encoder.ln_pre.weight": t_bf16(64),
                "vision_language_adapter.w_in.weight": t_bf16(D, 64),
            }
            for e in range(n_exp):
                tensors[f"layers.2.experts.{e}.w1.weight"] = (
                    "U8",
                    rng.integers(0, 256, size=(E_ff, L_dim // 2), dtype=np.uint8),
                )
                tensors[f"layers.2.experts.{e}.w1.weight_scale"] = (
                    "U8",
                    np.full((E_ff, L_dim // 32), 118, dtype=np.uint8),
                )
                tensors[f"layers.2.experts.{e}.w2.weight"] = (
                    "U8",
                    rng.integers(0, 256, size=(L_dim, E_ff // 2), dtype=np.uint8),
                )
                tensors[f"layers.2.experts.{e}.w2.weight_scale"] = (
                    "U8",
                    np.full((L_dim, E_ff // 32), 118, dtype=np.uint8),
                )

            _write_safetensors(ck_dir / "consolidated-00001-of-00001.safetensors", tensors)

            pack_with_vis = tmp_path / "mini_vis.basalt"
            meta_v = N.build_pack(ck_dir, pack_with_vis, pack_mxfp8=True, include_vision=True, workers=1, force=True)
            self.assertEqual(meta_v["arch"], "nemochonk")
            self.assertTrue(meta_v["has_vision"])
            self.assertEqual(meta_v["vision_tensors"], 2)

            mf = ModelFile(str(pack_with_vis))
            names = set(mf.names())
            self.assertTrue(
                {"gguf", "experts", "experts.layout", "vision/pixtral", "vision/pixtral.index", "tokenizer/tekken.json", "meta"} <= names
            )
            layout_txt = mf.read("experts.layout").decode()
            self.assertIn("# experts v8:", layout_txt)
            self.assertIn("non_gated 1", layout_txt)
            self.assertIn(f"1 39 39 0 {N.mxfp4_expert_blob_bytes(L_dim, E_ff)} -1", layout_txt)

            # Verify GGUF section parses cleanly
            gguf_bytes = mf.read("gguf")
            gguf_tmp = tmp_path / "extracted.gguf"
            gguf_tmp.write_bytes(gguf_bytes)
            gf = GGUFFile(gguf_tmp)
            self.assertEqual(gf.metadata["general.architecture"], "nemochonk")
            self.assertEqual(gf.metadata["nemochonk.block_count"], 2)
            tmap = {t.name: t for t in gf.tensors}
            self.assertEqual(tmap["blk.0.ffn_w1.weight"].type_id, N.MXFP8)
            self.assertEqual(tmap["blk.1.attn_q.weight"].type_id, N.MXFP8)
            self.assertEqual(tmap["blk.0.gdp_q.weight"].type_id, N.BF16)

            # Separable vision (--no-vision)
            pack_no_vis = tmp_path / "mini_novis.basalt"
            meta_nv = N.build_pack(ck_dir, pack_no_vis, pack_mxfp8=True, include_vision=False, workers=1, force=True)
            self.assertFalse(meta_nv["has_vision"])
            mf2 = ModelFile(str(pack_no_vis))
            self.assertNotIn("vision/pixtral", set(mf2.names()))

    def test_tekken_v15_tokenizer_roundtrip(self):
        real_ckpt = _env_path("BASALT_NEMOCHONK_CHECKPOINT")
        if real_ckpt is None or not (real_ckpt / "tekken.json").is_file():
            self.skipTest("BASALT_NEMOCHONK_CHECKPOINT/tekken.json is not set or does not exist")
        try:
            from tools.tokenizer import TekkenV15Tokenizer
        except ImportError:
            self.skipTest("regex package is not installed in this python interpreter")

        tk = TekkenV15Tokenizer.from_file(real_ckpt / "tekken.json")
        self.assertEqual(tk.version, "v15")
        self.assertEqual(tk.vocab_size, 262144)
        self.assertEqual(tk.num_special, 1000)
        self.assertEqual(tk.bos_id, 1)
        self.assertEqual(tk.eos_id, 2)
        self.assertEqual(tk.special_to_id["[INST]"], 3)
        self.assertEqual(tk.special_to_id["[/INST]"], 4)
        self.assertEqual(tk.special_to_id["[TOOL_CALLS]"], 9)
        self.assertEqual(tk.special_to_id["[ARGS]"], 32)
        self.assertEqual(tk.special_to_id["[THINK]"], 34)
        self.assertEqual(tk.special_to_id["[/THINK]"], 35)
        self.assertEqual(tk.special_to_id["[MODEL_SETTINGS]"], 36)

        samples = [
            "Hello, world!",
            "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Hi![/INST][THINK]Plan[/THINK]Hello!</s>',
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Copenhagen", "units": "metric"}',
            "Unicode: cafe, \u65e5\u672c\u8a9e, \U0001f680\U0001f525, e\u0301 combining, 1234567890",
        ]
        for s in samples:
            ids = tk.encode(s, parse_special=True)
            self.assertEqual(tk.decode(ids), s)

    def test_nemochonk_dialect_template_and_streaming_parser(self):
        if dialect_for is None or NemoChonk is None:
            self.skipTest("serve dependencies (e.g. jinja2) are not installed in this python interpreter")
        d = dialect_for("nemochonk")
        self.assertIsInstance(d, NemoChonk)
        self.assertEqual(d.default_sampling, {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(d.effort_level("low"), "low")
        self.assertEqual(d.effort_level("high"), "high")
        self.assertEqual(d.effort_level("max"), "max")

        tpl = d.template()
        for eff in ("low", "high", "max"):
            rendered = tpl.render(
                [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
                reasoning_effort=eff,
            )
            self.assertIn(f'[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS]', rendered)
            self.assertIn("[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]", rendered)
            self.assertIn("[INST]2+2?[/INST]", rendered)

        reply = (
            "[THINK]Let me check weather and time.[/THINK]"
            "Sure! "
            '[TOOL_CALLS]weather[ARGS]{"city": "Paris", "meta": {"a": "x}y"}}'
            '[TOOL_CALLS]clock[CALL_ID]cid_99[ARGS]{"tz": "UTC"}'
            " Done."
        )

        # Test arbitrary chunk sizes (including 1-char streaming!)
        for step in (1, 2, 3, 7, len(reply)):
            p = d.parser(thinking=True, tools=[], stream_tools=True)
            events = []
            for i in range(0, len(reply), step):
                events.extend(p.feed(reply[i : i + step]))
            events.extend(p.finish())

            reasoning = "".join(e.text for e in events if e.kind == "reasoning")
            content = "".join(e.text for e in events if e.kind == "content")
            calls = [e.call for e in events if e.kind == "tool_call"]
            streamed_args: dict[str, str] = {}
            for e in events:
                if e.kind == "tool_args":
                    streamed_args[e.call.name] = streamed_args.get(e.call.name, "") + e.text

            self.assertEqual(reasoning, "Let me check weather and time.")
            self.assertEqual(content, "Sure!  Done.")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0].name, "weather")
            self.assertEqual(calls[0].arguments, {"city": "Paris", "meta": {"a": "x}y"}})
            self.assertEqual(calls[1].name, "clock")
            self.assertEqual(calls[1].id, "cid_99")
            self.assertEqual(calls[1].arguments, {"tz": "UTC"})
            self.assertEqual(json.loads(streamed_args["weather"]), calls[0].arguments)
            self.assertEqual(json.loads(streamed_args["clock"]), calls[1].arguments)


if __name__ == "__main__":
    unittest.main()
