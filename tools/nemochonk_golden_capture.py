#!/usr/bin/env python3
"""Golden reference capture for mistralai/NemoChonk-Nano-95B-A7B-Preview (CPU-only).

Generates:
  - Tier A: Pure-PyTorch FP64/FP32 synthetic unit-op oracles for every novel NemoChonk
    primitive (wide_residual, gdp_rank3, dsa_indexer_and_mqa, latent_shortcut_moe,
    mxfp8_linear), saved as binary tensors + manifest.json.
  - Tier B: Real-checkpoint CPU golden trace across all 40 logical blocks (0..39) plus
    final FP32 logits (top-64) and sequential MoE MTP (mtp_layers.0, depth=1..3).

Imports exact reference helpers directly from ref-vllm when available (no CUDA/vLLM
runtime required). Strictly CPU-only.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import regex
import torch
import torch.nn.functional as F
from safetensors import safe_open

def _env_path(name: str) -> pathlib.Path | None:
    val = os.environ.get(name, "").strip()
    return pathlib.Path(val) if val else None


E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_ref_helpers(ref_vllm: pathlib.Path):
    """Import pure-PyTorch reference helpers directly from ref-vllm."""
    ref_mxfp4 = _load_module(
        "ref_vllm_reference_mxfp4",
        ref_vllm / "tests" / "quantization" / "reference_mxfp4.py",
    )
    # layer_pattern.py imports `from transformers import PreTrainedConfig` at top-level;
    # provide a lightweight stub if transformers is not installed in the CPU venv.
    if "transformers" not in sys.modules:
        import types
        stub = types.ModuleType("transformers")
        stub.PreTrainedConfig = object
        sys.modules["transformers"] = stub
    layer_pattern = _load_module(
        "ref_vllm_layer_pattern",
        ref_vllm / "vllm" / "models" / "mistral" / "common" / "layer_pattern.py",
    )
    return ref_mxfp4, layer_pattern


# ---------------------------------------------------------------------------
# Exact Reference Primitives (mirroring ref-vllm/vllm/models/mistral/mistral_large5/nvidia/*)
# ---------------------------------------------------------------------------

def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    orig_dtype = weight.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps) * weight.to(torch.float32)
    return out.to(orig_dtype)


def layer_norm_ref(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return F.layer_norm(
        x.to(torch.float32),
        (x.shape[-1],),
        weight.to(torch.float32),
        bias.to(torch.float32),
        eps=eps,
    ).to(weight.dtype)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Exact match to model.py:mxfp8_scale_exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    assert torch.all((bits & 0x807FFFFF) == 0).item(), "MXFP8 weight scales must be positive powers of 2"
    exp = (bits >> 23) & 0xFF
    assert torch.all((exp >= 1) & (exp <= 254)).item(), "MXFP8 scale exponent out of E8M0 range"
    return exp.to(torch.uint8)


def quantize_weight_to_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to model.py:quantize_weight_to_mxfp8."""
    m, n = scale.shape
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale.float()
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.float().view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    qweight = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return qweight, e8m0


def dequantize_mxfp8(qweight: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 E4M3 + UE8M0 [out, in/32] -> FP32 [out, in]."""
    m, n = e8m0.shape
    scale_f32 = (e8m0.to(torch.int32) << 23).view(torch.float32)
    bm, bn = qweight.shape[0] // m, qweight.shape[1] // n
    return (qweight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)).reshape_as(qweight)


def quantize_act_mxfp8_1x32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to wide_residual.py:85-99 dynamic 1x32 UE8M0 FP8 activation quantization."""
    orig_shape = x.shape
    xf = x.to(torch.float32).reshape(-1, orig_shape[-1] // 32, 32)
    amax = xf.abs().amax(dim=-1)
    scaled_amax = amax * (1.0 / 448.0)
    bits = scaled_amax.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv_bits = torch.where(e8m0 == 0, torch.zeros_like(e8m0), (254 - e8m0) << 23)
    inv_scale = inv_bits.view(torch.float32)
    q = torch.clamp(xf * inv_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(orig_shape), e8m0.to(torch.uint8).reshape(*orig_shape[:-1], orig_shape[-1] // 32)


def mxfp8_linear_ref(
    x: torch.Tensor, weight_bf16: torch.Tensor, qscale_weight: torch.Tensor
) -> torch.Tensor:
    """Reference MXFP8 linear: quantize W via qscale_weight, dynamically quantize X (1x32 UE8M0), matmul."""
    qw, ew = quantize_weight_to_mxfp8(weight_bf16, qscale_weight)
    qx, ex = quantize_act_mxfp8_1x32(x)
    w_dq = dequantize_mxfp8(qw, ew)
    x_dq = dequantize_mxfp8(qx, ex)
    return F.linear(x_dq, w_dq).to(torch.bfloat16)


def wide_residual_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Exact match to wide_residual.py:178-183 / 473-484."""
    num_streams = write_logit.shape[0]
    residuals = streams.unflatten(-1, (num_streams, -1))
    write = (2.0 * torch.sigmoid(write_logit.float())).view(1, num_streams, 1)
    retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, num_streams, 1)
    out = residuals.float() * retention + update.float().unsqueeze(-2) * write
    return out.to(streams.dtype).flatten(-2)


def wide_residual_read_norm_ref(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact match to wide_residual.py:192-203 & 441-447 (BF16 sigmoid factor rounding)."""
    num_streams = read_logit.shape[0]
    residuals = streams.unflatten(-1, (num_streams, -1))
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).to(torch.float32)
    mix = (residuals.to(torch.float32) * factors.view(1, num_streams, 1)).sum(dim=-2)
    mix_cast = mix.to(norm_weight.dtype)
    return rms_norm_ref(mix_cast, norm_weight, eps=eps)


def clamped_relu2_ref(x: torch.Tensor, clamp_scale: float = 16.0, round_bf16: bool = True) -> torch.Tensor:
    """Exact match to moe.py:195-199 (round_bf16=True) and mlp.py:33-35 (round_bf16=False)."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_bf16:
        clamped = clamped.to(x.dtype)
        return torch.relu(clamped).square()
    r = torch.relu(clamped)
    return (r * r).to(x.dtype)


def gdp_rank3_ref(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    z_gate: torch.Tensor,
    decay_raw: torch.Tensor,
    beta_raw: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_w: torch.Tensor,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    n_heads: int = 24,
    qk_dim: int = 128,
    v_dim: int = 64,
    num_hh: int = 3,
    eps_norm: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Exact reference rank-3 Householder Gated Delta Product (causal conv1d k=4 + SiLU +
    FP32 softplus decay + FP32 sigmoid beta + L2 norm + 3x Householder + Mamba2 norm_before_gate=False).
    Returns (o_normed [T, n_heads*v_dim] bf16, final_conv_state [D_conv, 3], final_ssm_state [H, V, K] fp32,
    per_step_ssm_snapshots).
    """
    T = q_raw.shape[0]
    q_dim = n_heads * qk_dim
    k_dim = n_heads * num_hh * qk_dim
    v_tot = n_heads * num_hh * v_dim
    d_conv = q_dim + k_dim + v_tot

    x_conv = torch.cat([q_raw, k_raw, v_raw], dim=-1).to(torch.float32)  # [T, d_conv]
    if conv_state is None:
        cstate = torch.zeros(d_conv, 3, dtype=torch.float32)
    else:
        cstate = conv_state.to(torch.float32).clone()

    # Causal depthwise conv1d k=4 + SiLU
    # conv_w: [d_conv, 4], index 0 is oldest (t-3), index 3 is current (t)
    w_conv = conv_w.to(torch.float32)
    padded = torch.cat([cstate.transpose(0, 1), x_conv], dim=0)  # [T+3, d_conv]
    conv_out = (
        padded[0:T] * w_conv[:, 0]
        + padded[1 : T + 1] * w_conv[:, 1]
        + padded[2 : T + 2] * w_conv[:, 2]
        + padded[3 : T + 3] * w_conv[:, 3]
    )
    conv_out = F.silu(conv_out).to(torch.bfloat16).to(torch.float32)
    final_cstate = padded[T : T + 3].transpose(0, 1).contiguous().to(torch.bfloat16)

    q = conv_out[:, :q_dim].view(T, n_heads, qk_dim)
    k = conv_out[:, q_dim : q_dim + k_dim].view(T, n_heads, num_hh, qk_dim)
    v = conv_out[:, q_dim + k_dim :].view(T, n_heads, num_hh, v_dim)

    # Gates in FP32 (gdp.py:678, 936)
    g = -torch.exp(a_log.float()) * F.softplus(decay_raw.float() + dt_bias.float())  # [T, H]
    beta = torch.sigmoid(beta_raw.float()).view(T, n_heads, num_hh)  # [T, H, 3]

    if ssm_state is None:
        S = torch.zeros(n_heads, v_dim, qk_dim, dtype=torch.float32)
    else:
        S = ssm_state.to(torch.float32).clone()

    scale = qk_dim ** -0.5
    outs = torch.empty(T, n_heads, v_dim, dtype=torch.float32)
    snapshots: list[torch.Tensor] = []

    for t in range(T):
        # Step 0: decay ONCE per token
        S = S * torch.exp(g[t]).view(n_heads, 1, 1)
        # 3 sequential Householder reflections (zero decay on r=1,2)
        for r in range(num_hh):
            kr = k[t, :, r, :]  # [H, K]
            kr_n = kr * torch.rsqrt((kr * kr).sum(dim=-1, keepdim=True) + 1e-6)
            vr = v[t, :, r, :]  # [H, V]
            br = beta[t, :, r].view(n_heads, 1)  # [H, 1]
            # S @ k_n: [H, V]
            sk = torch.einsum("hvk,hk->hv", S, kr_n)
            delta = br * (vr - sk)  # [H, V]
            S = S + torch.einsum("hv,hk->hvk", delta, kr_n)
        # Readout ONCE after r=2
        qt = q[t]  # [H, K]
        qt_n = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * scale
        outs[t] = torch.einsum("hvk,hk->hv", S, qt_n)
        snapshots.append(S.clone())

    # Mamba-2 Gated RMSNorm with norm_before_gate=False (group_size=v_dim)
    # out = rms_norm_group(o * silu(z)) * weight
    z_f = z_gate.float().view(T, n_heads, v_dim)
    gated = outs * F.silu(z_f)
    var = gated.pow(2).mean(dim=-1, keepdim=True)
    normed = (gated * torch.rsqrt(var + eps_norm)).reshape(T, n_heads * v_dim) * o_norm_w.float()
    return normed.to(torch.bfloat16), final_cstate, S, snapshots


def ue8m0_quant_fp8_128(x: torch.Tensor, amax_floor: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to indexer.py:_ue8m0_scale_from_amax and sparse_mqa_fp8_cache.py:54-61."""
    xf = x.to(torch.float32)
    amax = torch.clamp(xf.abs().amax(dim=-1), min=amax_floor)
    scale = amax / 448.0
    bits = scale.contiguous().view(torch.int32)
    scale_bits = (bits + 0x007FFFFF) & 0x7F800000
    scale_pow2 = scale_bits.view(torch.float32)
    inv_scale = torch.where(scale_pow2 == 0.0, torch.zeros_like(scale_pow2), 1.0 / scale_pow2)
    q = torch.clamp(xf * inv_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale_pow2


def dsa_indexer_and_mqa_ref(
    q_mqa: torch.Tensor,
    k_mqa: torch.Tensor,
    v_mqa: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_idx_norm_w: torch.Tensor,
    k_idx_norm_b: torch.Tensor,
    topk: int = 2048,
    fp8_kv_cache: bool = True,
    idx_norm_eps: float = 1e-6,
    amax_floor: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference DSA FP8 Lightning Indexer (4 heads, d=128) + 528B FP8 KV Cache + d=256 NoPE MQA (16Q/1KV)."""
    T = q_mqa.shape[0]
    n_idx_heads = q_idx.shape[1]
    idx_dim = q_idx.shape[2]
    n_heads = q_mqa.shape[1]
    head_dim = q_mqa.shape[2]

    k_idx_normed = layer_norm_ref(k_idx, k_idx_norm_w, k_idx_norm_b, eps=idx_norm_eps)
    q_idx_fp8, q_idx_scale = ue8m0_quant_fp8_128(q_idx, amax_floor=amax_floor)  # [T, 4, 128], [T, 4]
    k_idx_fp8, k_idx_scale = ue8m0_quant_fp8_128(k_idx_normed, amax_floor=amax_floor)  # [T, 128], [T]

    # Build 132B/token indexer cache bytes: [128B E4M3 | 4B FP32 scale]
    k_cache_132 = np.zeros((T, 132), dtype=np.uint8)
    k_cache_132[:, :128] = k_idx_fp8.view(torch.uint8).numpy()
    k_cache_132[:, 128:132] = k_idx_scale.numpy().view(np.uint8).reshape(T, 4)

    weights_scale = (idx_dim ** -0.5) * (n_idx_heads ** -0.5)
    w_eff = w_idx.float() * q_idx_scale * weights_scale  # [T, 4]

    # Causal indexer score: score(t, j) = s_k[j] * sum_h w_eff[t, h] * ReLU(q_fp8[t, h] . k_fp8[j])
    dots = torch.einsum("thd,jd->tj h", q_idx_fp8.float(), k_idx_fp8.float())  # [T, T, 4]
    scores = (F.relu(dots) * w_eff.unsqueeze(1)).sum(dim=-1) * k_idx_scale.unsqueeze(0)  # [T, T]
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores_masked = scores.masked_fill(causal_mask, float("-inf"))

    # Top-k indices (padded with -1 when t+1 < topk)
    k_actual = min(topk, T)
    topk_indices = torch.full((T, topk), -1, dtype=torch.int32)
    for t in range(T):
        avail = t + 1
        k_t = min(topk, avail)
        vals = scores_masked[t, :avail]
        idx = torch.topk(vals, k=k_t, dim=-1).indices.to(torch.int32)
        topk_indices[t, :k_t] = idx

    # 528B FP8 KV cache (2 groups of 128 for K, 2 groups of 128 for V)
    kv_cache_528 = np.zeros((T, 528), dtype=np.uint8)
    if fp8_kv_cache:
        k_g = k_mqa.view(T, 2, 128)
        v_g = v_mqa.view(T, 2, 128)
        k_fp8, k_sc = ue8m0_quant_fp8_128(k_g, amax_floor=0.0)  # [T, 2, 128], [T, 2]
        v_fp8, v_sc = ue8m0_quant_fp8_128(v_g, amax_floor=0.0)
        kv_cache_528[:, 0:256] = k_fp8.view(torch.uint8).reshape(T, 256).numpy()
        kv_cache_528[:, 256:512] = v_fp8.view(torch.uint8).reshape(T, 256).numpy()
        scales_4 = torch.cat([k_sc, v_sc], dim=-1).contiguous()  # [T, 4]
        kv_cache_528[:, 512:528] = scales_4.numpy().view(np.uint8).reshape(T, 16)
        k_eff = (k_fp8.float() * k_sc.unsqueeze(-1)).reshape(T, head_dim)
        v_eff = (v_fp8.float() * v_sc.unsqueeze(-1)).reshape(T, head_dim)
    else:
        k_eff = k_mqa.float()
        v_eff = v_mqa.float()

    # Sparse NoPE MQA attention (scale = head_dim ** -0.5 = 1/16)
    attn_scale = head_dim ** -0.5
    q_f = q_mqa.float()  # [T, 16, 256]
    out = torch.zeros(T, n_heads, head_dim, dtype=torch.float32)
    for t in range(T):
        sel = topk_indices[t]
        sel = sel[sel >= 0].long()
        kt = k_eff[sel]  # [S, 256]
        vt = v_eff[sel]  # [S, 256]
        logits = torch.einsum("hd,sd->hs", q_f[t], kt) * attn_scale
        probs = F.softmax(logits, dim=-1)
        out[t] = torch.einsum("hs,sd->hd", probs, vt)

    return (
        out.to(torch.bfloat16),
        scores_masked,
        topk_indices,
        torch.from_numpy(k_cache_132),
        torch.from_numpy(kv_cache_528),
    )


def sigmoid_bias_routing_ref(
    logits: torch.Tensor,
    router_biases: torch.Tensor,
    top_k: int = 10,
    routed_scale: float = 3.16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to moe.py:179-192 (NORMALIZED_SIGMOID + score-space router_biases)."""
    lf = logits.float()
    scores = torch.sigmoid(lf)
    keys = scores + router_biases.float()
    topk_ids = torch.topk(keys, k=top_k, dim=-1).indices.to(torch.int32)
    topk_w = scores.gather(1, topk_ids.long())
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * routed_scale
    return topk_w, topk_ids


# ---------------------------------------------------------------------------
# Binary Artifact Serialization Helpers
# ---------------------------------------------------------------------------

def _save_tensor(out_dir: pathlib.Path, name: str, t: torch.Tensor | np.ndarray) -> dict[str, Any]:
    if isinstance(t, torch.Tensor):
        if t.dtype == torch.bfloat16:
            arr = t.contiguous().view(torch.uint16).cpu().numpy()
            dtype_str = "bf16"
        elif t.dtype == torch.float8_e4m3fn:
            arr = t.contiguous().view(torch.uint8).cpu().numpy()
            dtype_str = "f8_e4m3"
        else:
            arr = t.contiguous().cpu().numpy()
            dtype_str = str(arr.dtype)
    else:
        arr = np.ascontiguousarray(t)
        dtype_str = str(arr.dtype)
    raw = arr.tobytes()
    path = out_dir / f"{name}.bin"
    path.write_bytes(raw)
    return {
        "file": path.name,
        "dtype": dtype_str,
        "shape": list(arr.shape),
        "nbytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Tier A: Synthetic Unit-Op Oracles (100% CPU-Only)
# ---------------------------------------------------------------------------

def generate_tier_a(out_root: pathlib.Path, ref_mxfp4) -> dict[str, Any]:
    tier_dir = out_root / "tier_a"
    tier_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"tier": "A", "ops": {}}

    torch.manual_seed(20261217)

    # 1. wide_residual (write + dual read + RMSNorm + MXFP8 act quant)
    wr_dir = tier_dir / "wide_residual"
    wr_dir.mkdir(exist_ok=True)
    T, S, D = 4, 3, 3072
    streams = (torch.randn(T, S * D) * 0.5).to(torch.bfloat16)
    update = (torch.randn(T, D) * 0.3).to(torch.bfloat16)
    write_logit = torch.tensor([-1.5, 0.2, 1.1], dtype=torch.bfloat16)
    ret_logit = torch.tensor([2.5, 3.0, 1.8], dtype=torch.bfloat16)
    read_logit1 = torch.tensor([0.8, -0.4, 0.3], dtype=torch.bfloat16)
    read_logit2 = torch.tensor([-0.2, 1.0, -0.7], dtype=torch.bfloat16)
    norm_w1 = (1.0 + 0.1 * torch.randn(D)).to(torch.bfloat16)
    norm_w2 = (1.0 + 0.1 * torch.randn(D)).to(torch.bfloat16)

    new_streams = wide_residual_write_ref(streams, update, write_logit, ret_logit, max_forget=0.1)
    normed1 = wide_residual_read_norm_ref(new_streams, read_logit1, norm_w1, eps=1e-5)
    normed2 = wide_residual_read_norm_ref(new_streams, read_logit2, norm_w2, eps=1e-5)
    q1, s1 = quantize_act_mxfp8_1x32(normed1)

    # FP64 ultra-precision check for wide_residual write
    res64 = streams.double().unflatten(-1, (S, D))
    w64 = 2.0 * torch.sigmoid(write_logit.double()).view(1, S, 1)
    r64 = 1.0 - 0.1 * torch.sigmoid(-ret_logit.double()).view(1, S, 1)
    new_streams_f64 = (res64 * r64 + update.double().unsqueeze(-2) * w64).flatten(-2)

    manifest["ops"]["wide_residual"] = {
        "dims": {"T": T, "S": S, "D": D, "max_forget": 0.1, "eps": 1e-5},
        "tensors": {
            "streams": _save_tensor(wr_dir, "streams", streams),
            "update": _save_tensor(wr_dir, "update", update),
            "write_logit": _save_tensor(wr_dir, "write_logit", write_logit),
            "retention_logit": _save_tensor(wr_dir, "retention_logit", ret_logit),
            "read_logit1": _save_tensor(wr_dir, "read_logit1", read_logit1),
            "read_logit2": _save_tensor(wr_dir, "read_logit2", read_logit2),
            "norm_w1": _save_tensor(wr_dir, "norm_w1", norm_w1),
            "norm_w2": _save_tensor(wr_dir, "norm_w2", norm_w2),
            "new_streams": _save_tensor(wr_dir, "new_streams", new_streams),
            "new_streams_f64": _save_tensor(wr_dir, "new_streams_f64", new_streams_f64),
            "normed1": _save_tensor(wr_dir, "normed1", normed1),
            "normed2": _save_tensor(wr_dir, "normed2", normed2),
            "normed1_q_mxfp8": _save_tensor(wr_dir, "normed1_q_mxfp8", q1),
            "normed1_scale_ue8m0": _save_tensor(wr_dir, "normed1_scale_ue8m0", s1),
        },
    }

    # 2. gdp_rank3 (prefill L=17, decode W=1 & W=4, plus 4-slot MTP rollback check)
    gdp_dir = tier_dir / "gdp_rank3"
    gdp_dir.mkdir(exist_ok=True)
    H, K, V, R = 24, 128, 64, 3
    q_dim, k_dim, v_dim = H * K, H * R * K, H * R * V
    d_conv = q_dim + k_dim + v_dim
    conv_w = (torch.randn(d_conv, 4) * 0.2).to(torch.bfloat16)
    a_log = (torch.randn(H) * 0.5 - 1.0).to(torch.bfloat16)
    dt_bias = (torch.randn(H) * 0.2).to(torch.bfloat16)
    o_norm_w = (1.0 + 0.1 * torch.randn(H * V)).to(torch.bfloat16)

    L_prefill = 17
    q_p = (torch.randn(L_prefill, q_dim) * 0.3).to(torch.bfloat16)
    k_p = (torch.randn(L_prefill, k_dim) * 0.3).to(torch.bfloat16)
    v_p = (torch.randn(L_prefill, v_dim) * 0.3).to(torch.bfloat16)
    z_p = (torch.randn(L_prefill, H * V) * 0.5).to(torch.bfloat16)
    d_p = (torch.randn(L_prefill, H) * 0.4).to(torch.bfloat16)
    b_p = (torch.randn(L_prefill, H * R) * 0.8).to(torch.bfloat16)

    out_p, cstate_p, sstate_p, _ = gdp_rank3_ref(
        q_p, k_p, v_p, z_p, d_p, b_p, conv_w, a_log, dt_bias, o_norm_w
    )

    # Decode window W=4 + rollback to slot 1 (accept 2 tokens of 4)
    W = 4
    q_w = (torch.randn(W, q_dim) * 0.3).to(torch.bfloat16)
    k_w = (torch.randn(W, k_dim) * 0.3).to(torch.bfloat16)
    v_w = (torch.randn(W, v_dim) * 0.3).to(torch.bfloat16)
    z_w = (torch.randn(W, H * V) * 0.5).to(torch.bfloat16)
    d_w = (torch.randn(W, H) * 0.4).to(torch.bfloat16)
    b_w = (torch.randn(W, H * R) * 0.8).to(torch.bfloat16)

    out_w, cstate_w, sstate_w, snaps_w = gdp_rank3_ref(
        q_w, k_w, v_w, z_w, d_w, b_w, conv_w, a_log, dt_bias, o_norm_w,
        conv_state=cstate_p, ssm_state=sstate_p,
    )
    # Verify single-step equivalence for slot 0 and rollback equivalence for slot 1
    out_w1, cstate_w1, sstate_w1, _ = gdp_rank3_ref(
        q_w[:1], k_w[:1], v_w[:1], z_w[:1], d_w[:1], b_w[:1],
        conv_w, a_log, dt_bias, o_norm_w, conv_state=cstate_p, ssm_state=sstate_p,
    )
    out_w2, _, sstate_w2, _ = gdp_rank3_ref(
        q_w[:2], k_w[:2], v_w[:2], z_w[:2], d_w[:2], b_w[:2],
        conv_w, a_log, dt_bias, o_norm_w, conv_state=cstate_p, ssm_state=sstate_p,
    )
    assert torch.allclose(out_w[0].float(), out_w1[0].float(), atol=1e-6), "GDP W=4 vs W=1 mismatch!"
    assert torch.allclose(snaps_w[1], sstate_w2, atol=1e-6), "GDP 4-slot rollback mismatch!"

    manifest["ops"]["gdp_rank3"] = {
        "dims": {"H": H, "K": K, "V": V, "R": R, "L_prefill": L_prefill, "W_decode": W},
        "tensors": {
            "conv_w": _save_tensor(gdp_dir, "conv_w", conv_w),
            "a_log": _save_tensor(gdp_dir, "a_log", a_log),
            "dt_bias": _save_tensor(gdp_dir, "dt_bias", dt_bias),
            "o_norm_w": _save_tensor(gdp_dir, "o_norm_w", o_norm_w),
            "q_prefill": _save_tensor(gdp_dir, "q_prefill", q_p),
            "k_prefill": _save_tensor(gdp_dir, "k_prefill", k_p),
            "v_prefill": _save_tensor(gdp_dir, "v_prefill", v_p),
            "z_prefill": _save_tensor(gdp_dir, "z_prefill", z_p),
            "decay_prefill": _save_tensor(gdp_dir, "decay_prefill", d_p),
            "beta_prefill": _save_tensor(gdp_dir, "beta_prefill", b_p),
            "out_prefill": _save_tensor(gdp_dir, "out_prefill", out_p),
            "conv_state_after_prefill": _save_tensor(gdp_dir, "conv_state_after_prefill", cstate_p),
            "ssm_state_after_prefill": _save_tensor(gdp_dir, "ssm_state_after_prefill", sstate_p),
            "q_decode4": _save_tensor(gdp_dir, "q_decode4", q_w),
            "k_decode4": _save_tensor(gdp_dir, "k_decode4", k_w),
            "v_decode4": _save_tensor(gdp_dir, "v_decode4", v_w),
            "z_decode4": _save_tensor(gdp_dir, "z_decode4", z_w),
            "decay_decode4": _save_tensor(gdp_dir, "decay_decode4", d_w),
            "beta_decode4": _save_tensor(gdp_dir, "beta_decode4", b_w),
            "out_decode4": _save_tensor(gdp_dir, "out_decode4", out_w),
            "ssm_state_slot0": _save_tensor(gdp_dir, "ssm_state_slot0", snaps_w[0]),
            "ssm_state_slot1": _save_tensor(gdp_dir, "ssm_state_slot1", snaps_w[1]),
            "ssm_state_slot3": _save_tensor(gdp_dir, "ssm_state_slot3", snaps_w[3]),
        },
    }

    # 3. dsa_indexer_and_mqa (T=64, topk=16 for unit + realistic d=256/128, 16Q/1KV, 4 idx heads)
    dsa_dir = tier_dir / "dsa_indexer_and_mqa"
    dsa_dir.mkdir(exist_ok=True)
    T_dsa, topk_unit = 64, 16
    q_mqa = (torch.randn(T_dsa, 16, 256) * 0.4).to(torch.bfloat16)
    k_mqa = (torch.randn(T_dsa, 256) * 0.4).to(torch.bfloat16)
    v_mqa = (torch.randn(T_dsa, 256) * 0.4).to(torch.bfloat16)
    q_idx = (torch.randn(T_dsa, 4, 128) * 0.5).to(torch.bfloat16)
    k_idx = (torch.randn(T_dsa, 128) * 0.5).to(torch.bfloat16)
    w_idx = (torch.randn(T_dsa, 4) * 0.3).to(torch.bfloat16)
    kn_w = (1.0 + 0.1 * torch.randn(128)).to(torch.bfloat16)
    kn_b = (0.05 * torch.randn(128)).to(torch.bfloat16)

    dsa_out, dsa_scores, dsa_topk, k_cache_132, kv_cache_528 = dsa_indexer_and_mqa_ref(
        q_mqa, k_mqa, v_mqa, q_idx, k_idx, w_idx, kn_w, kn_b, topk=topk_unit, fp8_kv_cache=True
    )
    manifest["ops"]["dsa_indexer_and_mqa"] = {
        "dims": {"T": T_dsa, "n_heads": 16, "head_dim": 256, "idx_heads": 4, "idx_dim": 128, "topk": topk_unit},
        "tensors": {
            "q_mqa": _save_tensor(dsa_dir, "q_mqa", q_mqa),
            "k_mqa": _save_tensor(dsa_dir, "k_mqa", k_mqa),
            "v_mqa": _save_tensor(dsa_dir, "v_mqa", v_mqa),
            "q_idx": _save_tensor(dsa_dir, "q_idx", q_idx),
            "k_idx": _save_tensor(dsa_dir, "k_idx", k_idx),
            "w_idx": _save_tensor(dsa_dir, "w_idx", w_idx),
            "k_idx_norm_w": _save_tensor(dsa_dir, "k_idx_norm_w", kn_w),
            "k_idx_norm_b": _save_tensor(dsa_dir, "k_idx_norm_b", kn_b),
            "out": _save_tensor(dsa_dir, "out", dsa_out),
            "scores": _save_tensor(dsa_dir, "scores", dsa_scores),
            "topk_indices": _save_tensor(dsa_dir, "topk_indices", dsa_topk),
            "k_cache_132": _save_tensor(dsa_dir, "k_cache_132", k_cache_132),
            "kv_cache_528": _save_tensor(dsa_dir, "kv_cache_528", kv_cache_528),
        },
    }

    # 4. latent_shortcut_moe (real latent=768, expert_ff=4096, 16 synthetic experts top-4 for compact fast unit check,
    #    plus full 512-expert router check!)
    moe_dir = tier_dir / "latent_shortcut_moe"
    moe_dir.mkdir(exist_ok=True)
    T_moe, D_hid, D_lat, D_ff = 4, 3072, 768, 4096
    router_logits = torch.randn(T_moe, 512, dtype=torch.float32) * 1.5
    router_biases = torch.randn(512, dtype=torch.float32) * 0.2
    topk_w, topk_ids = sigmoid_bias_routing_ref(router_logits, router_biases, top_k=10, routed_scale=3.16)

    # Single-expert OCP MXFP4 + Clamped-ReLU^2 exact oracle at FULL NemoChonk geometry (768 -> 4096 -> 768)
    h_lat = (torch.randn(T_moe, D_lat) * 0.4).to(torch.bfloat16)
    w1_u8 = torch.randint(0, 256, (D_ff, D_lat // 2), dtype=torch.uint8)
    w1_sc = torch.randint(114, 122, (D_ff, D_lat // 32), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (D_lat, D_ff // 2), dtype=torch.uint8)
    w2_sc = torch.randint(114, 122, (D_lat, D_ff // 32), dtype=torch.uint8)

    w1_dq = ref_mxfp4.dq_mxfp4_torch(w1_u8, w1_sc, torch.bfloat16).float()
    w2_dq = ref_mxfp4.dq_mxfp4_torch(w2_u8, w2_sc, torch.bfloat16).float()
    # FP64 exact check
    h1_f64 = h_lat.double() @ w1_dq.double().t()
    act_f64 = torch.relu(16.0 * torch.tanh(h1_f64 / 16.0)).square()
    y_lat_f64 = act_f64 @ w2_dq.double().t()
    # Model BF16/FP32 reference
    h1 = F.linear(h_lat.float(), w1_dq)
    act = clamped_relu2_ref(h1.to(torch.bfloat16), clamp_scale=16.0, round_bf16=True)
    y_lat = F.linear(act.float(), w2_dq).to(torch.bfloat16)

    manifest["ops"]["latent_shortcut_moe"] = {
        "dims": {"T": T_moe, "D_hid": D_hid, "D_lat": D_lat, "D_ff": D_ff, "n_experts_router": 512, "top_k": 10},
        "tensors": {
            "router_logits": _save_tensor(moe_dir, "router_logits", router_logits),
            "router_biases": _save_tensor(moe_dir, "router_biases", router_biases),
            "topk_weights": _save_tensor(moe_dir, "topk_weights", topk_w),
            "topk_ids": _save_tensor(moe_dir, "topk_ids", topk_ids),
            "h_lat": _save_tensor(moe_dir, "h_lat", h_lat),
            "w1_ocp_u8": _save_tensor(moe_dir, "w1_ocp_u8", w1_u8),
            "w1_scale_u8": _save_tensor(moe_dir, "w1_scale_u8", w1_sc),
            "w2_ocp_u8": _save_tensor(moe_dir, "w2_ocp_u8", w2_u8),
            "w2_scale_u8": _save_tensor(moe_dir, "w2_scale_u8", w2_sc),
            "y_lat_bf16": _save_tensor(moe_dir, "y_lat_bf16", y_lat),
            "y_lat_f64": _save_tensor(moe_dir, "y_lat_f64", y_lat_f64),
        },
    }

    # 5. mxfp8_linear (BF16 + F32 qscale_weight -> E4M3 + UE8M0, dynamic MXFP8 act)
    mx8_dir = tier_dir / "mxfp8_linear"
    mx8_dir.mkdir(exist_ok=True)
    M_mx, N_mx, K_mx = 4, 256, 3072
    x_mx = (torch.randn(M_mx, K_mx) * 0.5).to(torch.bfloat16)
    w_mx = (torch.randn(N_mx, K_mx) * 0.05).to(torch.bfloat16)
    exp_mx = torch.randint(114, 122, (N_mx, K_mx // 32), dtype=torch.int32)
    qscale_mx = (exp_mx << 23).view(torch.float32)
    qw_mx, ew_mx = quantize_weight_to_mxfp8(w_mx, qscale_mx)
    qx_mx, ex_mx = quantize_act_mxfp8_1x32(x_mx)
    y_mx = mxfp8_linear_ref(x_mx, w_mx, qscale_mx)
    manifest["ops"]["mxfp8_linear"] = {
        "dims": {"M": M_mx, "N": N_mx, "K": K_mx},
        "tensors": {
            "x": _save_tensor(mx8_dir, "x", x_mx),
            "w_bf16": _save_tensor(mx8_dir, "w_bf16", w_mx),
            "qscale_weight_f32": _save_tensor(mx8_dir, "qscale_weight_f32", qscale_mx),
            "qw_e4m3": _save_tensor(mx8_dir, "qw_e4m3", qw_mx),
            "ew_ue8m0": _save_tensor(mx8_dir, "ew_ue8m0", ew_mx),
            "qx_e4m3": _save_tensor(mx8_dir, "qx_e4m3", qx_mx),
            "ex_ue8m0": _save_tensor(mx8_dir, "ex_ue8m0", ex_mx),
            "y_bf16": _save_tensor(mx8_dir, "y_bf16", y_mx),
        },
    }

    (tier_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Lightweight tekken.json v15 Encoder (for Tier B real prompt tokenization)
# ---------------------------------------------------------------------------

class TekkenV15Minimal:
    """Minimal exact tekken.json v15 BPE encoder/decoder for golden capture."""

    def __init__(self, tekken_path: pathlib.Path):
        data = json.loads(tekken_path.read_text(encoding="utf-8"))
        cfg = data["config"]
        self.num_special = int(cfg["default_num_special_tokens"])
        self.pattern = regex.compile(cfg["pattern"])
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for st in data.get("special_tokens", []):
            r = int(st["rank"])
            s = st["token_str"]
            self.special_to_id[s] = r
            self.id_to_special[r] = s
        self.bytes_to_rank: dict[bytes, int] = {}
        self.rank_to_bytes: dict[int, bytes] = {}
        for v in data["vocab"]:
            r = int(v["rank"])
            b = base64.b64decode(v["token_bytes"])
            self.bytes_to_rank[b] = r
            self.rank_to_bytes[r] = b

    def _bpe(self, piece: bytes) -> list[int]:
        if piece in self.bytes_to_rank:
            return [self.num_special + self.bytes_to_rank[piece]]
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                r = self.bytes_to_rank.get(merged)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [self.num_special + self.bytes_to_rank[p] for p in parts]

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not parse_special:
            out: list[int] = []
            for m in self.pattern.finditer(text):
                out.extend(self._bpe(m.group(0).encode("utf-8")))
            return out
        # Match known non-placeholder special tokens first
        specials = sorted(
            [s for s in self.special_to_id if not s.startswith("<SPECIAL_")],
            key=len,
            reverse=True,
        )
        sp_re = regex.compile("|".join(regex.escape(s) for s in specials))
        out = []
        pos = 0
        for m in sp_re.finditer(text):
            if m.start() > pos:
                for pm in self.pattern.finditer(text[pos : m.start()]):
                    out.extend(self._bpe(pm.group(0).encode("utf-8")))
            out.append(self.special_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            for pm in self.pattern.finditer(text[pos:]):
                out.extend(self._bpe(pm.group(0).encode("utf-8")))
        return out

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        out_parts: list[str] = []
        for tid in ids:
            if tid < self.num_special:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out_parts.append(self.id_to_special.get(tid, f"<SPECIAL_{tid}>"))
            else:
                buf.extend(self.rank_to_bytes[tid - self.num_special])
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


# ---------------------------------------------------------------------------
# Tier B: Real-Checkpoint Full 40-Block + MTP CPU Golden Trace
# ---------------------------------------------------------------------------

class CheckpointReader:
    """Lazy shard reader backed by safetensors.safe_open (zero full-model RAM load)."""

    def __init__(self, ck_dir: pathlib.Path):
        self.ck_dir = ck_dir
        idx = json.loads((ck_dir / "consolidated.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._handles: dict[str, Any] = {}

    def _open(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.ck_dir / shard), framework="pt", device="cpu")
        return self._handles[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        return self._open(self.weight_map[name]).get_tensor(name)

    def linear(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        w = self.get(f"{prefix}.weight")
        qs_name = f"{prefix}.qscale_weight"
        if self.has(qs_name):
            qs = self.get(qs_name)
            return mxfp8_linear_ref(x, w, qs)
        return F.linear(x.float(), w.float()).to(torch.bfloat16)

    def close(self):
        self._handles.clear()


def _run_latent_moe_block(
    reader: CheckpointReader,
    ref_mxfp4,
    layer_prefix: str,
    x_shortcut: torch.Tensor,
    x_ffn: torch.Tensor,
    clamp_scale: float = 16.0,
    top_k: int = 10,
    routed_scale: float = 3.16,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run real-checkpoint Latent Shortcut MoE (only dequantizing active experts!)."""
    T = x_shortcut.shape[0]
    gate_w = reader.get(f"{layer_prefix}.gate.weight")
    router_biases = reader.get(f"{layer_prefix}.router_biases")
    router_logits = F.linear(x_shortcut.float(), gate_w.float())
    topk_w, topk_ids = sigmoid_bias_routing_ref(router_logits, router_biases, top_k=top_k, routed_scale=routed_scale)

    down_w = reader.get(f"{layer_prefix}.routed_expert_down_proj.weight")
    h_lat = F.linear(x_shortcut.float(), down_w.float()).to(torch.bfloat16)  # [T, 768]
    y_lat = torch.zeros(T, h_lat.shape[-1], dtype=torch.float32)

    # Group tokens by active expert ID so each active expert is dequantized ONCE
    active_experts: dict[int, list[tuple[int, float]]] = {}
    ids_list = topk_ids.tolist()
    w_list = topk_w.tolist()
    for t in range(T):
        for k_i in range(top_k):
            eid = ids_list[t][k_i]
            active_experts.setdefault(eid, []).append((t, w_list[t][k_i]))

    for eid, tok_weights in active_experts.items():
        w1_u8 = reader.get(f"{layer_prefix}.experts.{eid}.w1.weight")
        w1_sc = reader.get(f"{layer_prefix}.experts.{eid}.w1.weight_scale")
        w2_u8 = reader.get(f"{layer_prefix}.experts.{eid}.w2.weight")
        w2_sc = reader.get(f"{layer_prefix}.experts.{eid}.w2.weight_scale")
        w1_dq = ref_mxfp4.dq_mxfp4_torch(w1_u8, w1_sc, torch.bfloat16).float()
        w2_dq = ref_mxfp4.dq_mxfp4_torch(w2_u8, w2_sc, torch.bfloat16).float()

        tok_indices = [tw[0] for tw in tok_weights]
        x_e = h_lat[tok_indices].float()  # [B_e, 768]
        # MXFP8 dynamic act quant on expert input & intermediate (matching ref-vllm W4A8)
        qx1, ex1 = quantize_act_mxfp8_1x32(x_e)
        h1 = F.linear(dequantize_mxfp8(qx1, ex1), w1_dq)
        act = clamped_relu2_ref(h1.to(torch.bfloat16), clamp_scale=clamp_scale, round_bf16=True)
        qx2, ex2 = quantize_act_mxfp8_1x32(act)
        out_e = F.linear(dequantize_mxfp8(qx2, ex2), w2_dq)  # [B_e, 768]
        for local_i, (t_idx, weight_val) in enumerate(tok_weights):
            y_lat[t_idx] += weight_val * out_e[local_i]

    lat_norm_w = reader.get(f"{layer_prefix}.routed_expert_norm.weight")
    y_lat_normed = rms_norm_ref(y_lat.to(torch.bfloat16), lat_norm_w, eps=eps)
    up_w = reader.get(f"{layer_prefix}.routed_expert_up_proj.weight")
    u_routed = F.linear(y_lat_normed.float(), up_w.float()).to(torch.bfloat16)

    # Shared expert (MXFP8 w1/w2, non-gated Clamped-ReLU^2)
    sh_h = reader.linear(x_ffn, f"{layer_prefix}.shared_experts.w1")
    sh_act = clamped_relu2_ref(sh_h, clamp_scale=clamp_scale, round_bf16=False)
    u_shared = reader.linear(sh_act, f"{layer_prefix}.shared_experts.w2")

    return u_routed, u_shared, topk_ids, topk_w


def _run_dsa_block(
    reader: CheckpointReader,
    layer_prefix: str,
    x_normed: torch.Tensor,
    topk: int = 2048,
    fp8_kv_cache: bool = True,
    idx_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = x_normed.shape[0]
    q_mqa = reader.linear(x_normed, f"{layer_prefix}.attention.wq").view(T, 16, 256)
    k_mqa = reader.linear(x_normed, f"{layer_prefix}.attention.wk").view(T, 256)
    v_mqa = reader.linear(x_normed, f"{layer_prefix}.attention.wv").view(T, 256)

    qn_w = reader.get(f"{layer_prefix}.attention.indexer.q_input_norm.weight")
    qn_b = reader.get(f"{layer_prefix}.attention.indexer.q_input_norm.bias")
    q_in = layer_norm_ref(x_normed, qn_w, qn_b, eps=idx_norm_eps)
    q_idx = reader.linear(q_in, f"{layer_prefix}.attention.indexer.wq_b").view(T, 4, 128)
    k_idx = reader.linear(x_normed, f"{layer_prefix}.attention.indexer.wk")
    w_idx = reader.linear(x_normed, f"{layer_prefix}.attention.indexer.weights_proj")
    kn_w = reader.get(f"{layer_prefix}.attention.indexer.k_norm.weight")
    kn_b = reader.get(f"{layer_prefix}.attention.indexer.k_norm.bias")

    attn_out, _, topk_idx, _, _ = dsa_indexer_and_mqa_ref(
        q_mqa, k_mqa, v_mqa, q_idx, k_idx, w_idx, kn_w, kn_b,
        topk=topk, fp8_kv_cache=fp8_kv_cache, idx_norm_eps=idx_norm_eps,
    )
    u_attn = reader.linear(attn_out.reshape(T, 4096), f"{layer_prefix}.attention.wo")
    return u_attn, topk_idx


def generate_tier_b(
    ck_dir: pathlib.Path,
    out_root: pathlib.Path,
    ref_mxfp4,
    layer_pattern,
    prompt_text: str,
    max_prompt_tokens: int = 16,
) -> dict[str, Any]:
    t0 = time.time()
    tier_dir = out_root / "tier_b"
    tier_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((ck_dir / "params.json").read_text())
    pattern = params["hybrid_layer_pattern"]
    mixers, ffns = layer_pattern.parse_hybrid_layer_pattern(pattern)
    sub_blocks = layer_pattern.blocks_of_sublayers(pattern)

    # Build map: logical block b -> (mixer_slot, dense_ffn_slot_or_None)
    block_slots: list[tuple[int, int | None]] = []
    for slot_idx, sym in enumerate(pattern):
        if sym in ("M", "*"):
            block_slots.append((slot_idx, None))
        elif sym == "-":
            m_slot, _ = block_slots[-1]
            block_slots[-1] = (m_slot, slot_idx)
        # 'E' lives inside mixer_slot in checkpoint

    assert len(block_slots) == 40 and len(mixers) == 40 and len(ffns) == 40

    tok = TekkenV15Minimal(ck_dir / "tekken.json")
    token_ids = tok.encode(prompt_text, parse_special=True)[:max_prompt_tokens]
    T = len(token_ids)
    print(f"[Tier B] Tokenized {T} tokens: {token_ids}", flush=True)

    reader = CheckpointReader(ck_dir)
    emb_w = reader.get("tok_embeddings.weight")  # [262144, 3072] BF16
    emb = emb_w[token_ids]  # [T, 3072] BF16
    # Tile 3x into 3-stream wide residual: [T, 9216]
    streams = emb.repeat(1, 3).contiguous()

    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    routed_scale = float(params["moe"]["routed_scale"])
    top_k = int(params["moe"]["num_experts_per_tok"])
    dsa_topk = int(params["dsa"]["topk"])
    dsa_norm_eps = float(params["dsa"]["norm_eps"])

    block_traces: list[dict[str, Any]] = []

    for b in range(40):
        tb = time.time()
        mixer_type = mixers[b]
        ffn_type = ffns[b]
        m_slot, f_slot = block_slots[b]
        lp = f"layers.{m_slot}"

        # 1. Pre-mixer read (+ shortcut MoE read if MoE block)
        attn_rl = reader.get(f"{lp}.attention_connection.reader.read_logit")
        attn_nw = reader.get(f"{lp}.attention_norm.weight")
        x_mixer = wide_residual_read_norm_ref(streams, attn_rl, attn_nw, eps=eps)

        x_shortcut = None
        if ffn_type == "moe":
            sc_rl = reader.get(f"{lp}.shortcut_moe_reader.read_logit")
            sc_nw = reader.get(f"{lp}.shortcut_moe_pre_norm.weight")
            x_shortcut = wide_residual_read_norm_ref(streams, sc_rl, sc_nw, eps=eps)

        # 2. Mixer forward
        if mixer_type == "linear_attention":
            q_raw = reader.linear(x_mixer, f"{lp}.attention.wq")
            k_raw = reader.linear(x_mixer, f"{lp}.attention.wk")
            v_raw = reader.linear(x_mixer, f"{lp}.attention.wv")
            z_gate = reader.linear(x_mixer, f"{lp}.attention.wo_gate")
            d_raw = reader.linear(x_mixer, f"{lp}.attention.w_decay")
            b_raw = reader.linear(x_mixer, f"{lp}.attention.w_beta")
            conv_w = torch.cat(
                [
                    reader.get(f"{lp}.attention.q_conv1d.weight"),
                    reader.get(f"{lp}.attention.k_conv1d.weight"),
                    reader.get(f"{lp}.attention.v_conv1d.weight"),
                ],
                dim=0,
            )
            a_log = reader.get(f"{lp}.attention.decay.A_log")
            dt_bias = reader.get(f"{lp}.attention.decay.dt_bias")
            o_norm_w = reader.get(f"{lp}.attention.o_norm.weight")
            gdp_out, _, _, _ = gdp_rank3_ref(
                q_raw, k_raw, v_raw, z_gate, d_raw, b_raw,
                conv_w, a_log, dt_bias, o_norm_w, eps_norm=eps,
            )
            u_attn = reader.linear(gdp_out, f"{lp}.attention.wo")
        else:
            u_attn, _ = _run_dsa_block(
                reader, lp, x_mixer, topk=dsa_topk, fp8_kv_cache=True, idx_norm_eps=dsa_norm_eps
            )

        # Write mixer update into 3-stream residual
        attn_wl = reader.get(f"{lp}.attention_connection.writer.write_logit")
        attn_ret = reader.get(f"{lp}.attention_connection.writer.discount.retention_logit")
        streams = wide_residual_write_ref(streams, u_attn, attn_wl, attn_ret, max_forget=max_forget)

        post_mixer_norm = float(streams[-1].float().norm().item())
        post_mixer_head64 = streams[-1, :64].float().tolist()
        post_mixer_hash = hashlib.sha256(streams.view(torch.uint16).numpy().tobytes()).hexdigest()[:16]

        # 3. FFN forward (if any)
        last_tok_experts: list[int] = []
        if ffn_type == "dense":
            assert f_slot is not None
            fp = f"layers.{f_slot}"
            ffn_rl = reader.get(f"{fp}.ffn_connection.reader.read_logit")
            ffn_nw = reader.get(f"{fp}.ffn_norm.weight")
            x_ffn = wide_residual_read_norm_ref(streams, ffn_rl, ffn_nw, eps=eps)
            h1 = reader.linear(x_ffn, f"{fp}.ffn.ffn.w1")
            act = clamped_relu2_ref(h1, clamp_scale=clamp_scale, round_bf16=False)
            u_ffn = reader.linear(act, f"{fp}.ffn.ffn.w2")
            ffn_wl = reader.get(f"{fp}.ffn_connection.writer.write_logit")
            ffn_ret = reader.get(f"{fp}.ffn_connection.writer.discount.retention_logit")
            streams = wide_residual_write_ref(streams, u_ffn, ffn_wl, ffn_ret, max_forget=max_forget)
        elif ffn_type == "moe":
            assert x_shortcut is not None
            ffn_rl = reader.get(f"{lp}.ffn_connection.reader.read_logit")
            ffn_nw = reader.get(f"{lp}.ffn_norm.weight")
            x_ffn = wide_residual_read_norm_ref(streams, ffn_rl, ffn_nw, eps=eps)
            u_routed, u_shared, topk_ids, _ = _run_latent_moe_block(
                reader, ref_mxfp4, lp, x_shortcut, x_ffn,
                clamp_scale=clamp_scale, top_k=top_k, routed_scale=routed_scale, eps=eps,
            )
            last_tok_experts = topk_ids[-1].tolist()
            u_ffn = (u_routed.float() + u_shared.float()).to(torch.bfloat16)
            ffn_wl = reader.get(f"{lp}.ffn_connection.writer.write_logit")
            ffn_ret = reader.get(f"{lp}.ffn_connection.writer.discount.retention_logit")
            streams = wide_residual_write_ref(streams, u_ffn, ffn_wl, ffn_ret, max_forget=max_forget)

        post_ffn_norm = float(streams[-1].float().norm().item())
        post_ffn_head64 = streams[-1, :64].float().tolist()
        post_ffn_hash = hashlib.sha256(streams.view(torch.uint16).numpy().tobytes()).hexdigest()[:16]

        block_traces.append({
            "block": b,
            "mixer_type": mixer_type,
            "ffn_type": ffn_type,
            "checkpoint_slots": [m_slot] + ([f_slot] if f_slot is not None else []),
            "post_mixer_last_norm": post_mixer_norm,
            "post_mixer_sha16": post_mixer_hash,
            "post_mixer_last_first8": post_mixer_head64[:8],
            "post_ffn_last_norm": post_ffn_norm,
            "post_ffn_sha16": post_ffn_hash,
            "post_ffn_last_first8": post_ffn_head64[:8],
            "last_token_topk_experts": last_tok_experts,
        })
        print(
            f"[Tier B] block {b:02d} ({mixer_type[0].upper()}/{ffn_type[0].upper()}) "
            f"norm={post_ffn_norm:.4f} dt={time.time() - tb:.2f}s",
            flush=True,
        )

    # Final Readout + FP32 LM Head
    ro_logit = reader.get("wide_residual_readout.read_logit")
    final_norm_w = reader.get("norm.weight")
    final_hidden = wide_residual_read_norm_ref(streams, ro_logit, final_norm_w, eps=eps)  # [T, 3072]

    lm_head_w = reader.get("output.weight")  # [262144, 3072] BF16
    last_logits_f32 = F.linear(final_hidden[-1:].float(), lm_head_w.float()).squeeze(0)  # [262144] FP32
    top64_vals, top64_ids = torch.topk(last_logits_f32, k=64)
    argmax_tok = int(top64_ids[0].item())
    print(
        f"[Tier B] Trunk done in {time.time() - t0:.1f}s | top-1 token={argmax_tok} "
        f"({tok.decode([argmax_tok])!r}) logit={top64_vals[0].item():.4f}",
        flush=True,
    )

    # Sequential MoE MTP (mtp_layers.0, depth=1..3, single residual stream, fp8_kv_cache=false)
    # Build target hidden sequence [T, 3072] + next_tok_ids [T] shifted by 1
    mtp_norm_e = reader.get("mtp_norm_e.weight")
    mtp_norm_h = reader.get("mtp_norm_h.weight")
    mtp_final_norm = reader.get("mtp_norm.weight")
    mtp_attn_norm = reader.get("mtp_layers.0.attention_norm.weight")
    mtp_ffn_norm = reader.get("mtp_layers.0.ffn_norm.weight")
    mtp_sc_norm = reader.get("mtp_layers.0.shortcut_moe_pre_norm.weight")

    mtp_drafts: list[dict[str, Any]] = []
    # Step 1 drafts token after `argmax_tok` given prompt hidden states shifted with [token_ids[1:], argmax_tok]
    h_seq = final_hidden.clone()  # [T, 3072]
    next_ids = token_ids[1:] + [argmax_tok]
    for depth_step in range(1, 4):
        e_seq = emb_w[next_ids]  # [L_cur, 3072]
        e_n = rms_norm_ref(e_seq, mtp_norm_e, eps=eps)
        h_n = rms_norm_ref(h_seq, mtp_norm_h, eps=eps)
        eh = torch.cat([e_n, h_n], dim=-1)  # [L_cur, 6144]
        x0 = reader.linear(eh, "mtp_linear")  # [L_cur, 3072]

        # Single-stream MTP decoder layer (mtp.py:167-192)
        residual = x0
        normed_attn = rms_norm_ref(x0, mtp_attn_norm, eps=eps)
        shortcut_in = residual
        attn_out, _ = _run_dsa_block(
            reader, "mtp_layers.0", normed_attn, topk=dsa_topk, fp8_kv_cache=False, idx_norm_eps=dsa_norm_eps
        )
        residual = (residual.float() + attn_out.float()).to(torch.bfloat16)
        normed_ffn = rms_norm_ref(residual, mtp_ffn_norm, eps=eps)
        routed_in = rms_norm_ref(shortcut_in, mtp_sc_norm, eps=eps)
        u_r, u_s, mtp_eids, _ = _run_latent_moe_block(
            reader, ref_mxfp4, "mtp_layers.0", routed_in, normed_ffn,
            clamp_scale=clamp_scale, top_k=top_k, routed_scale=routed_scale, eps=eps,
        )
        h_mtp = (residual.float() + u_r.float() + u_s.float()).to(torch.bfloat16)
        h_mtp_normed = rms_norm_ref(h_mtp, mtp_final_norm, eps=eps)
        draft_logits_f32 = F.linear(h_mtp_normed[-1:].float(), lm_head_w.float()).squeeze(0)
        d_vals, d_ids = torch.topk(draft_logits_f32, k=64)
        draft_tok = int(d_ids[0].item())
        print(
            f"[Tier B] MTP depth={depth_step} | draft_tok={draft_tok} "
            f"({tok.decode([draft_tok])!r}) logit={d_vals[0].item():.4f}",
            flush=True,
        )
        mtp_drafts.append({
            "depth": depth_step,
            "draft_token_id": draft_tok,
            "draft_token_text": tok.decode([draft_tok]),
            "last_token_topk_experts": mtp_eids[-1].tolist(),
            "top64_ids": d_ids.tolist(),
            "top64_logits": d_vals.tolist(),
            "logits_tensor": _save_tensor(tier_dir, f"mtp_depth{depth_step}_top64_logits", d_vals),
        })
        # Feed forward for next sequential MTP depth step
        h_seq = torch.cat([h_seq, h_mtp[-1:]], dim=0)
        next_ids = next_ids + [draft_tok]

    reader.close()

    manifest = {
        "tier": "B",
        "checkpoint": str(ck_dir),
        "prompt_text": prompt_text,
        "token_ids": token_ids,
        "num_tokens": T,
        "elapsed_sec": round(time.time() - t0, 2),
        "block_traces": block_traces,
        "trunk_prediction": {
            "argmax_token_id": argmax_tok,
            "argmax_token_text": tok.decode([argmax_tok]),
            "top64_ids": top64_ids.tolist(),
            "top64_logits": top64_vals.tolist(),
        },
        "mtp_drafts": mtp_drafts,
        "tensors": {
            "final_hidden": _save_tensor(tier_dir, "final_hidden", final_hidden),
            "last_top64_logits": _save_tensor(tier_dir, "last_top64_logits", top64_vals),
            "last_top64_ids": _save_tensor(tier_dir, "last_top64_ids", top64_ids.to(torch.int32)),
        },
    }
    (tier_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture NemoChonk-Nano-95B CPU golden oracles (Tier A & B).")
    ap.add_argument(
        "--ref-vllm",
        type=pathlib.Path,
        default=_env_path("BASALT_NEMOCHONK_REF_VLLM"),
        help="Path to ref-vllm checkout (or set BASALT_NEMOCHONK_REF_VLLM)",
    )
    ap.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=_env_path("BASALT_NEMOCHONK_CHECKPOINT"),
        help="Path to NemoChonk safetensors checkpoint (or set BASALT_NEMOCHONK_CHECKPOINT; required for tier b)",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=_env_path("BASALT_NEMOCHONK_GOLDEN_DIR"),
        help="Output directory for golden fixtures (or set BASALT_NEMOCHONK_GOLDEN_DIR)",
    )
    ap.add_argument("--tier", choices=("a", "b", "both"), default="both")
    ap.add_argument(
        "--prompt",
        default="<s>[INST]Write a Python function to compute Fibonacci numbers.[/INST]",
    )
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args()

    if args.ref_vllm is None:
        ap.error("--ref-vllm is required (or set BASALT_NEMOCHONK_REF_VLLM)")
    if args.out is None:
        ap.error("--out is required (or set BASALT_NEMOCHONK_GOLDEN_DIR)")
    if args.tier in ("b", "both") and args.checkpoint is None:
        ap.error("--checkpoint is required for tier b (or set BASALT_NEMOCHONK_CHECKPOINT)")

    ref_mxfp4, layer_pattern = load_ref_helpers(args.ref_vllm)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.tier in ("a", "both"):
        m_a = generate_tier_a(args.out, ref_mxfp4)
        print(f"Tier A written: {len(m_a['ops'])} ops -> {args.out / 'tier_a'}", flush=True)

    if args.tier in ("b", "both"):
        m_b = generate_tier_b(
            args.checkpoint, args.out, ref_mxfp4, layer_pattern,
            prompt_text=args.prompt, max_prompt_tokens=args.max_tokens,
        )
        print(
            f"Tier B written: {m_b['num_tokens']} tokens, 40 blocks + 3 MTP depths -> {args.out / 'tier_b'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
