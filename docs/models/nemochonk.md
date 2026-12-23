# NemoChonk Nano 95B A7B

Basalt support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`nemochonk` architecture) on NVIDIA Blackwell (`sm_120` / `sm_121`).

## Architecture summary

- 40 logical decoder blocks mapped from the 72-slot hybrid pattern: 32 rank-3 Householder Gated Delta Product (`M`) blocks and 8 DeepSeek-style Sparse MQA (`*`) blocks, paired with 4 dense Clamped-ReLU^2 FFNs (`-`) and 28 latent shortcut MXFP4 MoE layers (`E`, 512 experts, top-10, latent width 768, intermediate 4096, non-gated 2-matrix `w1`/`w2`).
- 3-stream `wide_residual` connections (`width = 9216`, `max_forget = 0.1`) with pre-mixer `shortcut_moe_pos1` reads enabling async CPU-offload overlap.
- Built-in sequential MoE MTP drafter (`mtp_layers.0`, `depth = 3`).
- Separable Pixtral vision encoder (`vision/pixtral`), `tekken.json` v15 (`n4-v6`) tokenizer (`262,144` vocab).

## Build and convert

```bash
cmake -B build -G Ninja -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON
cmake --build build
python3 tools/convert/convert.py --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview --out nemochonk.basalt
```

## Serve example

```bash
./bin/basalt serve nemochonk.basalt \
  --max-context 65536 \
  --vision dynamic \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

Omitting `--max-context` defaults to `8192` tokens; pass `--max-context 65536` or `--max-context 131072` (up to `1048576` depending on memory) for long-context serving.

## Model flags

- `--draft-lm-head q80-screen|bf16`: draft-only `lm_head` screening proxy (verification always runs in exact BF16+FP32).
- `--shortcut-moe-overlap` / `--no-shortcut-moe-overlap`: overlap CPU-missed routed experts with GPU mixer execution.
- `--mtp-depth 0..3`, `--suffix-draft N`, `--mtp-adaptive`: sequential MoE MTP speculative decoding with live cache hit-rate gating.
- `--pack-mxfp8-on-load`: pack BF16+`qscale_weight` projections into native MXFP8 (`1x32` UE8M0) on load.
- `--vision dynamic|off`: enable in-engine Pixtral CUDA vision (`off` by default). On integrated unified-memory GPUs, `--vision dynamic` keeps a single expert copy automatically unless `--resident-budget-gib` is explicitly set; discrete GPUs keep separate host-RAM/VRAM expert lending.
- `--prefix-cache`: enable GDP recurrent and conv1d prefix caching.
- `--no-grammar`: disables grammar on all requests (including `strict: true` tools) and rejects JSON `response_format` (`json_schema`, `json_object`) with HTTP 400.
- `/health`: returns HTTP 503 (`{"status": "loading", "loaded": false}`) until model loading completes, then HTTP 200 (`{"status": "ok", "loaded": true}`).
