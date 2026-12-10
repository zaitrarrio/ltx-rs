# 2026-12-10: lazy step events and the pinned upload ring on an RTX PRO 6000 Server Edition

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`),
run `opt-val-20261210`, about 55 min of pod time. Card: **NVIDIA RTX PRO 6000
Blackwell Server Edition (sm_120), driver 595.112.07, 600 W, 2430 MHz max SM
clock, 97.9 GB**; host 256 cores, 1.5 TB RAM. One round for four repos: the
binaries were built (`--features cuda`) from the `claude/loving-ramanujan-sltlyu`
branches: fastwan-rs 67d40ce, longlive-rs ddcf6a6, h3-rs 4325a09, ltx-rs 56ec778.

What is checked: the CUDA ports of fastvideo-rs's lazy step events (an event
per step instead of a stream sync; `*_STEP_SYNC=1` restores the sync) and of
the pinned upload ring for small uploads and `write` (`*_CUDA_NO_PIN=1` turns
it off). "new" is the default, "old" is both switches set. Commands:
`cmd1.sh` … `cmd6.sh` here (presigned links shown as `@GET:…@`), helpers in
`common.sh`.

## Checks (`check --backend cuda`)

| repo | result |
|---|---|
| fastwan-rs | 70 / 70 at 3e-2, 33 s |
| longlive-rs | 211 / 211, 39 s |
| h3-rs | 205 / 205, 13 s; 205 / 205 under `H3_STREAM_STRESS=1` |
| ltx-rs | 214 / 214, 14 s |

## Clips, new against old

| model | recipe | new | old | bytes |
|---|---|---|---|---|
| FastWan 2.1 1.3B | 832×480×81, VSA, `--runs 4` | denoise 1.58 s (0.52–0.53 s / step), decode 0.29 s | denoise 1.58 s, decode 0.30 s | identical (and run to run) |
| LongLive 1.0 | 477 frames 832×480, TAEHV | 23.48 / 23.22 s (20.3 / 20.5 fps) | 23.24 / 23.65 s | identical |
| LongLive 2.0 | 509 frames 1280×704, TAEHV | 39.33 / 39.32 s (12.9 fps) | 39.33 / 39.57 s | identical |
| LongLive-H3 (h3) | `--weights mxfp8 --pv8 --fast-vae`, tables | denoise 19.80 / 19.82 s | 19.77 / 19.80 s | identical (video and audio) |
| FastH3 V2 (h3) | stored MXFP8, MXFP8 decoder, `--vsa-qk8 --pv8`, tables, `H3_CUDA_LT_NTH=0` | denoise 35.87 / 35.91 s, decode **6.20 / 6.14 s** | 35.96 / 35.96 s, decode 7.19 / 6.76 s | see below |
| LTX-2.5 | `--weights mxfp8 --attn8 pv8`, 121 frames 832×480, `LTX_CUDA_LT_NTH=0` | denoise **4.24 / 4.25 s**, decode 1.12 / 1.07 s | 4.38 / 4.32 s, 1.13 / 1.12 s | not comparable: two new runs differ at 21 dB |

- **No denoise gain where the step was already GPU-bound.** FastWan,
  LongLive and h3 denoise the same with and without the change. On this host
  (256 cores) the per-step sync and the pageable uploads never left the GPU
  waiting. Hosts with few cores, like the 4-core host where FastWan's noise
  draw took 42 ms, are not measured.
- **V2's 49.8 dB difference** (`cmd6.sh`) comes from `H3_CUDA_NO_PIN=1` alone,
  and is deterministic (two runs with it are byte-identical).
  - With `H3_CUDA_MX_SPLIT_MIN=16384` forcing the MXFP8 split rule, new and
    old are byte-identical (video and audio).
  - `H3_STEP_SYNC=1` alone is byte-identical to new.
  - The pageable uploads change the first-call timing behind the whole / split
    choice of one GEMM shape. The step change itself moves no bit.
- **V2's decode** is 6.1–6.2 s with the ring against 6.8–7.4 s without it, in
  five runs each way: about −0.9 s of a 43 s clip.
- **LTX** gains about 2% of denoise (4.24 against 4.35 s on average).
- bf16 LTX for reference: denoise 5.85 s, decode 1.08 s.

## Profiles (`cmd5.sh`, `*_PROFILE=1`, synced per op), for the next round

- **FastWan** (1.88 s of ops per clip):
  - VSA fine stage 627 ms (33%).
  - TAEHV conv2d 270 ms (14%).
  - GEMMs 705 ms at 369 TFLOP/s.
  - head_split + norms 133 ms.
- **LongLive 2.0** (125 frames, 7.32 s of ops in denoise):
  - attention 3.28 s (45%).
  - GEMMs 3.15 s at 388 TFLOP/s.
  - `copy (dtod)` 537 ms in **51,940 calls**: the K/V cache's per-head
    stores and prefix packing, one copy per head on CUDA.
- **LongLive 1.0** (117 frames, 5.18 s of ops in denoise):
  - attention 2.60 s (50%).
  - `copy (dtod)` 447 ms in **47,280 calls**.
- **FastH3 V2** (35.8 s of ops in denoise):
  - VSA fine 9.34 s (26%).
  - MXFP8 GEMMs 16.1 s.
  - Glue about 6 s (17%): head_split 1.22 s, activation quantisation
    1.04 s, swiglu 0.91 s, rms_norm 0.81 s, VSA pool / quant / means 1.67 s,
    gate_residual 0.48 s.
- **LTX-2.5** (fast recipe, 4.55 s of ops in denoise):
  - MXFP8 GEMMs 1.4 s.
  - Attention 0.76 s.
  - Glue about 1.3 s in ~30k small calls: rms_norm 409 ms in 8,448 calls,
    activation quantisation 292 ms in 10,320 calls, head_split 276 ms,
    bias_act 106 ms, gate_residual 99 ms, head gate 82 ms.
