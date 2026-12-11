# 2026-12-11: the stored int8 / int4 trees on an RTX PRO 6000 Server Edition

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`,
`bz0ofkfx45`). Card: **NVIDIA RTX PRO 6000 Blackwell Server Edition**; host
256 cores, 755 GB RAM. The run was driven from the coordinating session,
which had the R2 / RunPod access; this record is its report. Binary: PR
#11's head 7f997a5, `--no-default-features --features cuda`. Command:
`scripts/runpod/quantize-ltx25.sh` as committed at 7f997a5. That version's
byte-for-byte `cmp` is what failed (see below); it now checks a PSNR band.
`LTX_STAGE=ltx25:transformer,text_encoder,connectors` staged 112.6 GB onto
the container disk in 62 s (1815 MB/s).

## Quantize

| step | output | time |
|---|---|---|
| `quantize --weights int8` (DiT) | 20.03 GB | 81.6 s |
| `quantize --weights int4-hqq-g64` (DiT) | 11.35 GB | 89.9 s |
| connectors int8 (each `quantize`) | 4.39 GB | ~11.5 s |
| `quantize-encoder` | 13.26 GB | 52.5 s |
| both trees, incl. copies and sha256 | | 293 s |

Trees: `ltx25-int8` 37 GB, `ltx25-int4` 29 GB (the bf16 `ltx25` is 125 GB).
Each holds `transformer/`, `connectors/` (int8), `text_encoder_int8/`, `vae/`,
`audio_vae/`, `vocoder/`, `tokenizer/`, `model_index.json` and `sha256.txt`.
int4 is `int4-hqq-g64`: h3-rs's `int4` default group (64), with HQQ zeros.

## Load and run (832×480×49, distilled 8 steps, seed 7)

| | load | transformer load | denoise |
|---|---|---|---|
| stored int8 tree | 25.1 s | 12.0 s | 2.87 s (0.36 s / step) |
| int8 at load from `ltx25` | 172.5 s | 88.9 s | |
| stored int4 tree | 49.8 s | | 3.01 s (0.38 s / step) |
| int4 at load from `ltx25` | 177.5 s | | |

Decode 0.50 s, audio 0.11 s.

## Stored against at load

The stored and at-load clips are **not** byte-identical, either in the y4m or
the wav. The cause is run-to-run nondeterminism of the CUDA int8 / int4
path, not the stored format. The tiny-model tests show the stored codes are
bit-identical to quantizing at load (`crates/ltx-text/tests/stored_quant.rs`,
CPU).

| pair | PSNR |
|---|---|
| the same stored-int8 command, twice | 32.5 dB |
| the same at-load int8 command, twice | 30.0 dB |
| stored DiT + at-load text encoder vs stored / at-load | 30.6 / 30.5 dB |
| at-load DiT + stored text encoder vs stored / at-load | 30.8 / 30.3 dB |
| stored int4 vs at-load int4 | 37.5 dB |
| vs the bf16 clip: stored int8 / at-load int8 | 30.79 / 31.00 dB |
| vs the bf16 clip: stored int4 / at-load int4 | 20.80 / 20.81 dB |

Frames: bf16, int8 and int4 are all clean and show the same fox in snow. The
script now holds stored against at load to `MIN_DB` (25 dB) instead of `cmp`.

## Published (add-only)

- R2 `fv-weights`: `weights/ltx25-int8/7f997a5-20261211/` (30 files,
  39.53 GB) and `weights/ltx25-int4/7f997a5-20261211/` (27 files,
  30.85 GB). Each has a `sha256.txt` and went up under a `.tmp` prefix, then
  a server-side rename. fastvideo-rs's `r2-weights.py adopt-r2` re-hashed
  every object and wrote the manifests.
- EU volume: `/workspace/weights/ltx25-int8` and `ltx25-int4`, copied under
  a temporary name, checked with `sha256sum -c` and renamed.
- Records: zaitrarrio/fastvideo-rs#282.

The pod was terminated afterwards.

## Running from a tree

    ltx generate --model-dir /w/ltx25-int4 --width 832 --height 480 --frames 121 --prompt "…"

This needs only the tree: `transformer/`, `connectors/`, `text_encoder_int8/`,
`vae/`, `audio_vae/`, `vocoder/`, `tokenizer/`. `--frames` is required
unless a `duration_head/` is reachable (`--extras-dir`). Without the
volume, `LTX_R2="ltx25-int4"` (or `ltx25-int8`) fetches the tree.
