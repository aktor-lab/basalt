"""Build a calibrated EXL3 trunk/head overlay (.ncto v1) for NemoChonk-Nano-95B-A7B-Preview.

Quantizes the active trunk and MTP projections (plus optional lm_head at 6.0 or 4.0 bpw) from the
official BF16 safetensors checkpoint using ExLlamaV3 LDLQ + QTIP (mul1 codebook) and real layer-wise
FP32 Hessians H = X^T X captured over a strictly disjoint calibration corpus.

Overlay format (.ncto v1):
  - 64-byte header: magic "NCTO0001", version=1, n_tensors, offsets, total_bytes
  - UTF-8 JSON metadata (calibration provenance, bitrates, proxy error stats)
  - 128-byte tensor entries: name, type (160 + k2), k2, n_in, n_out, trellis_off/bytes, suh_off, svh_off
  - 64-byte aligned payloads: output-major trellis [n_out/16, n_in/16, 16*K] int16, suh fp16[n_in], svh fp16[n_out]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import checkpoint_nemochonk as cn  # noqa: E402
import exl3 as exl3_ref  # noqa: E402

MAGIC = b"NCTO0001"
VERSION = 1
ALIGN = 64
EXL3_TYPE_BASE = 160


def align64(n: int) -> int:
    return (n + (ALIGN - 1)) & ~(ALIGN - 1)


@dataclass(frozen=True)
class MatrixSpec:
    basalt_name: str
    hessian_key: str
    ck_names: tuple[str, ...]  # concatenated along dim 0 (output rows)
    k2: int


def build_matrix_specs(ck: cn.NemoChonkCheckpoint, trunk_k2: int, head_k2: int | None,
                       include_mtp: bool = True, include_idx_wq_b: bool = False) -> list[MatrixSpec]:
    specs: list[MatrixSpec] = []
    for blk in ck.blocks:
        b = f"blk.{blk.block_idx}."
        lp = f"layers.{blk.mixer_slot}."
        if blk.mixer_type == "gdp":
            specs.append(MatrixSpec(
                b + "gdp_qkvz.weight",
                b + "gdp_in.weight",
                (
                    lp + "attention.wq.weight",
                    lp + "attention.wk.weight",
                    lp + "attention.wv.weight",
                    lp + "attention.wo_gate.weight",
                ),
                trunk_k2,
            ))
            specs.append(MatrixSpec(b + "gdp_o.weight", b + "gdp_o.weight", (lp + "attention.wo.weight",), trunk_k2))
        else:
            specs.append(MatrixSpec(
                b + "attn_qkv.weight",
                b + "attn_qkv.weight",
                (
                    lp + "attention.wq.weight",
                    lp + "attention.wk.weight",
                    lp + "attention.wv.weight",
                ),
                trunk_k2,
            ))
            specs.append(MatrixSpec(b + "attn_output.weight", b + "attn_output.weight", (lp + "attention.wo.weight",), trunk_k2))
            if include_idx_wq_b:
                specs.append(MatrixSpec(
                    b + "idx_wq_b.weight",
                    b + "idx_wq_b.weight",
                    (lp + "attention.indexer.wq_b.weight",),
                    trunk_k2,
                ))

        if blk.ffn_type == "dense":
            assert blk.dense_ffn_slot is not None
            fp = f"layers.{blk.dense_ffn_slot}."
            specs.append(MatrixSpec(b + "ffn_w1.weight", b + "ffn_w1.weight", (fp + "ffn.ffn.w1.weight",), trunk_k2))
            specs.append(MatrixSpec(b + "ffn_w2.weight", b + "ffn_w2.weight", (fp + "ffn.ffn.w2.weight",), trunk_k2))
        elif blk.ffn_type == "moe":
            specs.append(MatrixSpec(b + "ffn_w1_shexp.weight", b + "ffn_w1_shexp.weight", (lp + "shared_experts.w1.weight",), trunk_k2))
            specs.append(MatrixSpec(b + "ffn_w2_shexp.weight", b + "ffn_w2_shexp.weight", (lp + "shared_experts.w2.weight",), trunk_k2))
            specs.append(MatrixSpec(b + "ffn_routed_down.weight", b + "ffn_routed_down.weight", (lp + "routed_expert_down_proj.weight",), trunk_k2))
            specs.append(MatrixSpec(b + "ffn_routed_up.weight", b + "ffn_routed_up.weight", (lp + "routed_expert_up_proj.weight",), trunk_k2))

    if include_mtp and "mtp_linear.weight" in ck.t:
        mp = "mtp_layers.0."
        mb = "mtp.0."
        specs.append(MatrixSpec("mtp.linear.weight", "mtp.linear.weight", ("mtp_linear.weight",), trunk_k2))
        specs.append(MatrixSpec(
            mb + "attn_qkv.weight",
            mb + "attn_qkv.weight",
            (mp + "attention.wq.weight", mp + "attention.wk.weight", mp + "attention.wv.weight"),
            trunk_k2,
        ))
        specs.append(MatrixSpec(mb + "attn_output.weight", mb + "attn_output.weight", (mp + "attention.wo.weight",), trunk_k2))
        specs.append(MatrixSpec(mb + "ffn_w1_shexp.weight", mb + "ffn_w1_shexp.weight", (mp + "shared_experts.w1.weight",), trunk_k2))
        specs.append(MatrixSpec(mb + "ffn_w2_shexp.weight", mb + "ffn_w2_shexp.weight", (mp + "shared_experts.w2.weight",), trunk_k2))
        specs.append(MatrixSpec(mb + "ffn_routed_down.weight", mb + "ffn_routed_down.weight", (mp + "routed_expert_down_proj.weight",), trunk_k2))
        specs.append(MatrixSpec(mb + "ffn_routed_up.weight", mb + "ffn_routed_up.weight", (mp + "routed_expert_up_proj.weight",), trunk_k2))

    if head_k2 is not None:
        specs.append(MatrixSpec("output.weight", "output.weight", ("output.weight",), head_k2))

    return specs


def load_weight_f32(ck: cn.NemoChonkCheckpoint, ck_names: tuple[str, ...]) -> np.ndarray:
    parts = []
    for name in ck_names:
        _, _, dt, _, _ = ck.t[name]
        arr = ck.read_array(name)
        if dt == "BF16":
            f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        elif dt == "F32":
            f32 = arr.astype(np.float32, copy=False)
        else:
            raise RuntimeError(f"Unsupported weight dtype {dt} for {name}")
        parts.append(f32)
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def write_ncto_file(
    out_path: pathlib.Path,
    items: list[tuple[str, int, int, int, bytes, bytes, bytes]],
    meta: dict,
) -> None:
    """Write .ncto v1 overlay file from list of (name, k2, n_in, n_out, trellis_bytes, suh_bytes, svh_bytes)."""
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    n_tensors = len(items)
    meta_off = 64
    table_off = align64(meta_off + len(meta_bytes))
    payload_off = align64(table_off + n_tensors * 128)

    entries_bin = bytearray()
    cur = payload_off
    offsets = []
    for name, k2, n_in, n_out, tb, suh_b, svh_b in items:
        expect_tb = (n_out * n_in * k2) // 16
        assert len(tb) == expect_tb, f"{name}: trellis len {len(tb)} != {expect_tb}"
        assert len(suh_b) == n_in * 2, f"{name}: suh len {len(suh_b)} != {n_in * 2}"
        assert len(svh_b) == n_out * 2, f"{name}: svh len {len(svh_b)} != {n_out * 2}"
        t_off = cur
        cur = align64(cur + len(tb))
        suh_off = cur
        cur = align64(cur + len(suh_b))
        svh_off = cur
        cur = align64(cur + len(svh_b))
        offsets.append((t_off, suh_off, svh_off))

        name_b = name.encode("utf-8")
        assert len(name_b) < 64, f"tensor name too long: {name}"
        name_pad = name_b + b"\x00" * (64 - len(name_b))
        entries_bin += struct.pack(
            "<64siiQQQQQQQ",
            name_pad,
            EXL3_TYPE_BASE + k2,
            k2,
            n_in,
            n_out,
            t_off,
            len(tb),
            suh_off,
            svh_off,
            0,
        )

    total_bytes = cur
    hdr = struct.pack(
        "<8sIIIIQQQQQ",
        MAGIC,
        VERSION,
        0,
        n_tensors,
        0,
        meta_off,
        len(meta_bytes),
        table_off,
        payload_off,
        total_bytes,
    )
    assert len(hdr) == 64

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(meta_bytes)
        if f.tell() < table_off:
            f.write(b"\x00" * (table_off - f.tell()))
        f.write(entries_bin)
        if f.tell() < payload_off:
            f.write(b"\x00" * (payload_off - f.tell()))
        for (name, k2, n_in, n_out, tb, suh_b, svh_b), (t_off, suh_off, svh_off) in zip(items, offsets):
            assert f.tell() == t_off
            f.write(tb)
            if f.tell() < suh_off:
                f.write(b"\x00" * (suh_off - f.tell()))
            f.write(suh_b)
            if f.tell() < svh_off:
                f.write(b"\x00" * (svh_off - f.tell()))
            f.write(svh_b)
            end_pad = align64(f.tell())
            if f.tell() < end_pad:
                f.write(b"\x00" * (end_pad - f.tell()))
        assert f.tell() == total_bytes
    os.replace(tmp_path, out_path)


def quantize_all(args: argparse.Namespace) -> None:
    import torch

    if args.exl3_dir not in sys.path:
        sys.path.insert(0, args.exl3_dir)
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3  # type: ignore

    ck = cn.NemoChonkCheckpoint(args.checkpoint)
    hess_dir = pathlib.Path(args.hessians)
    hess_meta = json.loads((hess_dir / "manifest.json").read_text(encoding="utf-8"))
    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    trunk_k2 = int(round(args.trunk_bpw * 2))
    head_k2s = [int(round(b * 2)) for b in args.head_bpws]

    specs = build_matrix_specs(
        ck,
        trunk_k2=trunk_k2,
        head_k2=None,
        include_mtp=not args.no_mtp,
        include_idx_wq_b=args.include_idx_wq_b,
    )
    print(f"Planned {len(specs)} trunk/MTP matrices at {args.trunk_bpw:.1f} bpw + head bitrates {args.head_bpws}")

    def quant_one(spec: MatrixSpec, device_idx: int) -> tuple[str, int, int, int, bytes, bytes, bytes, float]:
        tag = f"{spec.basalt_name}__k2_{spec.k2}"
        cache_file = cache_dir / f"{tag}.npz"
        if cache_file.is_file() and not args.force:
            z = np.load(cache_file)
            return (
                spec.basalt_name,
                spec.k2,
                int(z["n_in"]),
                int(z["n_out"]),
                z["trellis"].tobytes(),
                z["suh"].tobytes(),
                z["svh"].tobytes(),
                float(z["proxy_err"]),
            )

        t0 = time.time()
        w_f32 = load_weight_f32(ck, spec.ck_names)  # [N, K]
        n_out, n_in = w_f32.shape
        assert n_in % 128 == 0 and n_out % 128 == 0, f"{spec.basalt_name} shape {(n_out, n_in)} not % 128"

        h_entry = hess_meta["hessians"][spec.hessian_key]
        h_path = hess_dir / h_entry["file"]
        h_count = int(h_entry["count"])
        h_dim = int(h_entry["dim"])
        assert h_dim == n_in, f"{spec.basalt_name} H dim {h_dim} != n_in {n_in}"
        h_np = np.fromfile(h_path, dtype=np.float32).reshape(n_in, n_in).copy()
        h_t = torch.from_numpy(h_np)

        # ExLlamaV3 expects weight [in_features, out_features] = [K, N]
        w_t = torch.from_numpy(np.ascontiguousarray(w_f32.T))
        H_data = {
            "H": h_t,
            "count": h_count,
            "finalized": False,
            "device": torch.device(f"cuda:{device_idx}"),
            "H_swap_device": torch.device(f"cuda:{device_idx}"),
            "first_key": spec.basalt_name,
        }
        K_val = spec.k2 // 2 if (spec.k2 % 2 == 0) else (spec.k2 * 0.5)
        quant_args = {
            "K": K_val,
            "mul1": True,
            "devices": [device_idx],
            "seed": args.seed,
            "apply_out_scales": None,
            "sigma_reg": args.sigma_reg,
            "key": spec.basalt_name,
        }

        _, proxy_err, qt = quantize_exl3(w_t, H_data, quant_args, return_weight_q=False)
        trellis_kn = qt["trellis"].cpu().numpy()  # [K/16, N/16, 16*K] int16
        suh_np = np.ascontiguousarray(qt["suh"].cpu().numpy(), dtype=np.float16)
        svh_np = np.ascontiguousarray(qt["svh"].cpu().numpy(), dtype=np.float16)

        # Transpose to Basalt output-major [N/16, K/16, 16*K] int16
        trellis_nk = np.ascontiguousarray(trellis_kn.transpose(1, 0, 2))

        if args.verify_first and spec.basalt_name == specs[0].basalt_name:
            w_rec = exl3_ref.weight(trellis_kn, suh_np, svh_np).T  # [N, K] float64
            rel = float(np.linalg.norm(w_rec - w_f32.astype(np.float64)) / (np.linalg.norm(w_f32.astype(np.float64)) + 1e-12))
            print(f"  [verify exl3.py] {spec.basalt_name}: rel_frob={rel:.5f} proxy_err={float(proxy_err):.6f}")

        np.savez(
            cache_file,
            n_in=np.int64(n_in),
            n_out=np.int64(n_out),
            trellis=trellis_nk,
            suh=suh_np,
            svh=svh_np,
            proxy_err=np.float64(float(proxy_err)),
        )
        dt = time.time() - t0
        print(f"  quant {spec.basalt_name:34s} [{n_out:6d}x{n_in:5d}] k2={spec.k2:2d} proxy={float(proxy_err):.6f} ({dt:.2f}s)", flush=True)

        del w_t, h_t, qt, H_data
        gc.collect()
        torch.cuda.empty_cache()
        return (
            spec.basalt_name,
            spec.k2,
            n_in,
            n_out,
            trellis_nk.tobytes(),
            suh_np.tobytes(),
            svh_np.tobytes(),
            float(proxy_err),
        )

    t_start = time.time()
    trunk_items = []
    proxy_errs = {}
    for idx, sp in enumerate(specs, 1):
        name, k2, n_in, n_out, tb, suh_b, svh_b, perr = quant_one(sp, args.device)
        trunk_items.append((name, k2, n_in, n_out, tb, suh_b, svh_b))
        proxy_errs[name] = perr
        if idx % 25 == 0 or idx == len(specs):
            print(f"[progress] {idx}/{len(specs)} trunk/MTP tensors done ({time.time() - t_start:.1f}s)", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean_trunk_proxy = float(np.mean(list(proxy_errs.values())))

    base_meta = {
        "format": "ncto_v1",
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "codebook": "mul1",
        "trunk_bpw": args.trunk_bpw,
        "calibration": hess_meta.get("calibration", {}),
        "mean_trunk_proxy_err": mean_trunk_proxy,
        "max_trunk_proxy_err": float(np.max(list(proxy_errs.values()))),
    }

    # 1. Trunk-only overlay (keeps lossless MXFP8 lm_head)
    trunk_only_path = out_dir / f"nemochonk_trunk_exl3_{args.trunk_bpw:.1f}bpw.ncto"
    write_ncto_file(trunk_only_path, trunk_items, {**base_meta, "lm_head": "mxfp8"})
    print(f"Wrote {trunk_only_path} ({trunk_only_path.stat().st_size / 1e9:.3f} GB)")

    # 2. Trunk + calibrated EXL3 lm_head overlays
    for hk2 in head_k2s:
        h_bpw = hk2 * 0.5
        sp_head = MatrixSpec("output.weight", "output.weight", ("output.weight",), hk2)
        name, k2, n_in, n_out, tb, suh_b, svh_b, h_perr = quant_one(sp_head, args.device)
        all_items = list(trunk_items) + [(name, k2, n_in, n_out, tb, suh_b, svh_b)]
        head_path = out_dir / f"nemochonk_trunk_{args.trunk_bpw:.1f}bpw_head_{h_bpw:.1f}bpw.ncto"
        write_ncto_file(
            head_path,
            all_items,
            {**base_meta, "lm_head": f"exl3_{h_bpw:.1f}bpw", "lm_head_proxy_err": h_perr},
        )
        print(f"Wrote {head_path} ({head_path.stat().st_size / 1e9:.3f} GB, head_proxy={h_perr:.6f})")

    summary = {
        "elapsed_s": time.time() - t_start,
        "trunk_bpw": args.trunk_bpw,
        "head_bpws": args.head_bpws,
        "mean_trunk_proxy_err": mean_trunk_proxy,
        "proxy_errs": proxy_errs,
    }
    (out_dir / "quant_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {time.time() - t_start:.1f}s | mean_trunk_proxy={mean_trunk_proxy:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build calibrated EXL3 .ncto trunk/head overlays for NemoChonk-Nano-95B")
    ap.add_argument(
        "--checkpoint",
        default=os.environ.get("BASALT_NEMOCHONK_CHECKPOINT", "").strip() or None,
        help="Path to NemoChonk safetensors checkpoint (or set BASALT_NEMOCHONK_CHECKPOINT)",
    )
    ap.add_argument("--hessians", required=True, help="Directory with manifest.json and FP32 H binaries")
    ap.add_argument("--out-dir", required=True, help="Output directory for .ncto overlay files")
    ap.add_argument("--cache-dir", required=True, help="Per-tensor quantization cache directory")
    ap.add_argument(
        "--exl3-dir",
        default=os.environ.get("BASALT_EXL3_DIR", "").strip() or None,
        help="Path to ExLlamaV3 checkout (or set BASALT_EXL3_DIR)",
    )
    ap.add_argument("--trunk-bpw", type=float, default=4.0)
    ap.add_argument("--head-bpws", type=float, nargs="*", default=[6.0, 4.0])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--include-idx-wq-b", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--verify-first", action="store_true", default=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not args.checkpoint:
        ap.error("--checkpoint is required (or set BASALT_NEMOCHONK_CHECKPOINT)")
    if not args.exl3_dir:
        ap.error("--exl3-dir is required (or set BASALT_EXL3_DIR)")
    quantize_all(args)


if __name__ == "__main__":
    main()
