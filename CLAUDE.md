# CLAUDE.md: ltx-rs

State and invariants only; the reasoning is in `docs/design.md`.

- What this is: LTX-2.5 (`Lightricks/LTX-2.5-Diffusers`, the 22B distilled
  audio-video DiT that strobe's `ltx25` lane runs through diffusers) in Rust,
  in the layout of h3-rs and fastwan-rs. The backend crates (`ltx-core`
  backend / quant / rng / vsa / export / lora / weights loader, `ltx-cpu`,
  `ltx-wgpu`, `ltx-cuda`) are a fork of h3-rs's at dbf374b with `h3` → `ltx`
  and `H3_*` → `LTX_*`; an op fix found here belongs upstream too.
- One op vocabulary (`ltx_core::Backend`), three implementations. A new op
  means: CPU reference, WGSL kernel, CUDA kernel, and a case in
  `ltx-model/src/check.rs`, all in the same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `ltx check --backend <b>` passes on that hardware: 192 / 192 on an RTX PRO
  6000 Server Edition (sm_120, 595.112.07) for CUDA at 3e-2 and WebGPU at
  1e-2 (before the round-4 components); 214 / 214 on lavapipe (WebGPU), the
  CPU and that card's CUDA (`docs/runs/2026-12-04-runpod-pro6000-port-rest`);
  the CUDA kernels NVRTC-compile for sm_80 / 89 / 100 / 120. The deepest tiny models (vocoder + BWE, VAE decode) take 2× the op
  tolerance (`Pair::record_deep`: bf16 rounding over 20+ layers, 3.3–3.8e-2).
- Real weights (`docs/runs/2026-12-03-runpod-pro6000-first-real`): the DiT
  on real step-0 inputs matches diffusers' at cosine 0.99989 (bf16), the
  CPU VAE matches diffusers' f32 decode of real latents at 1.5e-5, and the
  distilled T2AV, the chain, two-stage, I2V and the guided full transformer
  all make clean clips. `channel_affine` reads its scale / shift as
  activations: never hand it `upload_table` buffers (that was the CUDA-only
  grid bug). `LTX_DUMP=<file>` + `scripts/reference/real_check.py` and
  `ltx vae-check | vae-compare` are the tools that localised it.
- Components (`ltx-model` unless noted), each at ≤ 5e-6 of diffusers 0.43.0
  on the CPU: `dit` (+ `dit_rope`), `connectors`, `vae` (encode + decode),
  `audio_vae` (decoder, and the encoder with its host mel front end
  `audio_mel`: Echo's `_encode_audio`, torchaudio resample + Slaney mel,
  `parity_audio_encoder.rs`), `vocoder` (+ BWE to 48 kHz), `ltx-text` (Gemma 4
  + tokenizer: no BOS, left padding never computed — the connectors
  replace pad rows with registers and hand the DiT an all-ones mask over
  1024 rows). `pipeline` is `LTX2ConditionPipeline`, matched end to end
  with guidance off (`tests/parity_pipeline.rs`: index-0 condition, and
  appended keyframes at strengths < 1) and on (`parity_pipeline_guided.rs`:
  CFG against a negative context, STG, modality isolation, rescale, audio
  scales, the full model's shifted ladder). Guidance lives in x0 space
  (deltas `(s−1)(pos−neg)`, `stg·(pos−perturbed)`, `(m−1)(pos−isolated)`,
  then `rescale_noise_cfg`, then the conditioning blend); `Request.guidance`
  `None` or neutral scales keep the one-forward loop bit-identical. STG is
  the all-rows-perturbed case only (value passthrough, `DitInputs::
  stg_blocks`; the per-batch `perturbation_mask` lerp is unused by every
  pipeline, so unported). `latent_upsampler` (the ×2 spatial
  `LTX2LatentUpsamplerModel`) and `Pipeline::generate_two_stage` (the
  card's two-stage recipe as strobe's `two_stage` arm composes
  `LTX2Pipeline` + `LTX2LatentUpsamplePipeline`: half canvas, upsample of
  the denormalised latents, video and carried audio re-noised to the
  STAGE_2 tail's first sigma; unconditioned only) are matched too
  (`tests/parity_upsampler.rs`, `tests/parity_two_stage.rs`); CLI `ltx
  generate --two-stage`. The upsampler's other modes (`UpsampleMode`:
  temporal ×2 = `temporal_latent_upsampler/`, first frame dropped →
  `[c, 2F − 1, H, W]`; spatio-temporal ×2; the rational resampler as a
  grouped strided blur conv; `dims = 2`; `parity_upsampler_modes.rs`) and
  `pipeline_upsample` (`LTX2LatentUpsamplePipeline`'s `adain_factor` and
  `tone_map_compression_ratio`, off by default as in diffusers;
  `parity_upsample_pipeline.rs`; `--adain-factor` / `--tone-map` on
  `--two-stage`) are matched too.
- `diffusion_decoder` (`LTX2VideoDiffusionDecoderModel`: ghost frames,
  NATTEN 3-D neighbourhood attention, the interleaved RoPE folded into
  rotate-half by a load-time permutation, SwiGLU in 16384-token tiles,
  pixel-shuffle stages, AdaLN stage 5, reverse Euler) + `pipeline_decode`
  (`LTX2VideoDiffusionDecodePipeline`): ≤ 4.7e-7
  (`parity_diffusion_decoder.rs`). CLI `generate --diffusion-decode`
  (`--decode-steps`, `--decode-seed`; also with `--two-stage`) and `ltx
  decode --dump` (an `LTX_DUMP` file's latents).
- IC-LoRA / HDR (`pipeline_ic`: `LTX2InContextPipeline`,
  `LTX2HDRPipeline`; `parity_ic.rs`, ≤ 1.8e-5): references appended after
  the keyframes at their own positions (× downscale factor), the grouped
  self-attention mask (`attention_grouped`, from
  `conditioning_attention_strength` or a pixel mask), HDR's padded
  references, scene embeddings, frozen audio and LogC3 linear output.
  LoRAs (LTX original-format or Diffusers PEFT keys) merge into the DiT and
  the connectors at load (`ltx_core::lora::Merged`; an unused LoRA module
  is an error). CLI `ltx ic --reference V[:S] --lora F[:S]`, `ltx hdr` (canvas
  defaults to the reference's size, floored to 32 / 8k + 1: the adapter
  runs at the source resolution), `ltx generate --lora F[:S]`.
- Conditioning inputs (`Request.extras`, `parity_pipeline_cond.rs`):
  `motion_speed` (RoPE time at `fps / motion_speed` for the grid and the
  keyframes; audio length at playback fps), `noise_scale` (default σ₀),
  `audio_latents` (normalised packed; they set the audio length and are
  re-noised `ns·noise + (1 − ns)·z`, so with σ₀ = 1 they vanish, as in
  diffusers, whose LTX-2 pipelines take only latents, never a waveform).
  CLI `--motion-speed`, `--noise-scale`, `--cond-audio x.wav` (CLI-side
  encode, cut to the clip), `--cond-crf N` (default 18, 0 = off): single
  images are re-compressed by the `ffmpeg` binary in `ltx-cli/src/cond.rs`
  with swscale bilinear + x264 slice threads, byte-identical to PyAV's
  `apply_image_conditioning_crf` on the same machine (the slice count, and
  so the bytes, follow the core count in both).
- `duration_head` (`LTX2DurationHead` + `predict_num_frames`'s rounding,
  `parity_duration_head.rs`): `generate` without `--frames` and with
  `duration_head/` predicts the length from the prompt's connector outputs
  (`--min-seconds` / `--max-seconds`). The prompt enhancer's text path
  (`ltx-text` `decoder` = Gemma 4 E2B with KV cache, PLE, KV sharing,
  sliding window, softcap; `enhance` = template, n-gram ban, warpers,
  `clean_response`; `parity_enhancer.rs`: greedy ids exact, logits 2e-6):
  `--enhance-prompt` on `generate` / `chain`, loaded and run before the
  pipeline. With `--cond` the enhancement is I2V (`ltx-text` `image` =
  diffusers' PIL-bicubic 896 prep + `Gemma4ImageProcessor`'s torchvision
  uint8 antialias resize, both byte-exact; `vision` = the clipped-linear
  tower with axial RoPE, 3×3 pooling, `embed_vision`;
  `parity_enhancer_vision.rs`: features 1e-6, image+text greedy ids exact).
- DFR (`ltx_core::dfr` = `dfr_layout.py`, bit-exact in
  `tests/dfr_layout.rs`; `pipeline_dfr` = `LTX2DFRPipeline` +
  `LTX2DFRTemporalRefinePipeline` + the docs' recipe, `dfr_compose`):
  matched stage by stage with replayed draws (`tests/parity_dfr.rs`: slots,
  stage 2's reference, two ancestral refine rounds on a stub, the 16-tile
  epilogue, ≤ 1.2e-6; the RGB keyframe rebuild 4.5e-4 from 8-bit rounding;
  one round on the real tiny temporal upsampler 4.7e-7). `ltx dfr
  --rounds N` loads `temporal_latent_upsampler/` (`--temporal-stub` for
  tests); `--lora F[:S]` is the docs' detailing IC-LoRA
  (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler` at 0.5, a
  separate repo, R2 `ltx25-ic-lora-upscaler`, not on the volume), merged into a second DiT
  (`pipeline_dfr::Detailer`, twice the DiT's memory) that runs stage 2 and
  the epilogue only.
- The release's extra components (`duration_head/`, `prompt_enhancer/`,
  `processor/`, `diffusion_decoder/`, `temporal_latent_upsampler/`) live
  in the sibling tree `ltx25-extras/`: every loader looks under
  `--model-dir`, then `--extras-dir` (default `<model-dir>/../ltx25-extras`
  when it exists; `models::component_dir`).
- Not ported: the perturbation-mask STG lerp (unused), batches. Run on
  real weights on the Server Edition and clean
  (`docs/runs/2026-12-04-runpod-pro6000-port-rest`): the duration head, the
  enhancer (text and I2V), `--motion-speed`, CRF conditioning, two-stage
  with AdaIN / tone map, the diffusion decoder (26.5 s against the VAE's
  1.1 s: the CUDA `neighborhood_attention` is the naive kernel), DFR with 0
  and 1 temporal rounds, DFR with the Pixel-Spatial-Upscaler detailing
  LoRA (`--lora …:0.5`, bf16, peak 87.1 GB with `LTX_TEXT_RESIDENT=0`; R2
  tree `ltx25-ic-lora-upscaler`), `--cond-audio` (with a ladder below σ = 1:
  `--noise-scale 0.5` under σ₀ = 1 washes the video out, as in diffusers),
  the Ingredients IC-LoRA (wants a reference sheet; a scene reference is
  copied; not compared with diffusers at full size), and
  (`docs/runs/2026-12-05-runpod-pro6000-hdr-slowmo`) `ltx hdr` (R2
  `ltx25-ic-lora-hdr`; follows the source frame for frame, linear peak 55;
  not compared with diffusers at full size; the card's seam keyframes are
  `ltx_pipelines`', not diffusers', and are not ported) and the
  Slow-Motion-Control LoRA (`generate --lora F[:S] --motion-speed 0.2`, R2
  `ltx25-lora-slowmo`; holds the subject with sharp slow motion where the
  same speed without it drifts and ghosts). Not yet run on real weights:
  `ltx decode --dump`, the upsampler's other modes.
- New ops beyond h3-rs's: `head_split_rope_heads`, `head_gate` (DiT),
  `channel_norm`, `space_to_depth3d`, `depth_to_space3d` (VAE),
  `pixel_norm`, `stft_magnitude`, `log_clamp` (audio), `add_act`
  (latent upsampler), `attention_grouped` (IC-LoRA mask), `tone_map`
  (latent-upsample pipeline), `neighborhood_attention` (diffusion decoder),
  and attention for head dims 128–512 (`fw_attn_wide`, Gemma); all pass
  `ltx check` on the Server Edition's CUDA. Fresh audio noise is NOT
  scaled by σ₀ (diffusers' `prepare_audio_latents`); video noise is.
- The full / SFT transformer (`transformer_full/`, `--transformer-dir`,
  `--recipe full`, auto from the directory name): `Schedule::full(steps,
  tokens)` = the model card's scheduler (released config +
  `use_dynamic_shifting=True, shift_terminal=0.1`; μ from the packed video
  tokens, keyframes included), bit-exact with diffusers
  (`fixtures_schedule.py`); guidance at the pipeline defaults (CFG 3 / 7,
  STG 1 / 1 at block 28, modality 3 / 3, rescale 0.7 / 0.7, video / audio),
  30 steps, `DEFAULT_NEGATIVE_PROMPT`: up to 4 DiT forwards per step.
- In-place variants (`--recipe distilled-inplace` / `full-inplace`,
  `Extras::in_place`): the latents stay resident on the device for the
  whole denoise loop and each forward's Euler update lands back in the
  same buffers via `axpby` (conditioned-row blend and guidance
  accumulation rearranged into per-mask-run corrections), instead of the
  host loop's per-step upload/download. Same sampler math to f32
  rounding; `tests/inplace_pipeline.rs` holds it against the host loop
  (unguided conditioned + fully guided). The guidance rescale's standard
  deviations still download the two x0 buffers (no device reduction op).
  Two-stage propagates it to both stages.
- CLI: `ltx check | plan | generate | serve | chain | ic | hdr | dfr | decode |
  quantize | quantize-encoder | download`;
  `download` fetches the weights into `--model-dir` (Hugging Face by
  default, `--source r2` for the private `fv-weights` bucket, `--plan`
  for a `weights plan` file); see `docs/download.md`. `--synthetic` runs the tiny
  configs on synthetic weights through the whole path
  (`crates/ltx-cli/tests/synthetic.rs`). `chain` needs clips of at least
  two overlaps when audio is on (the stitcher's sync contract).
- `ltx serve` (`crates/ltx-cli/src/serve.rs`): `generate`'s models loaded
  once, then one clip per request (`run::clip` is the part of `generate`
  after the load, shared by both). `GET /api/info` (`state: loading | ready
  | failed`, listening before the load), `POST /api/generate {out, prompt?,
  seed?, width?, height?, frames?, fps?}` answering when `<out-dir>/<out>
  .y4m` (+ `.wav`) is written; the flags that decide what is loaded are the
  process's, the per-clip ones a request's defaults. One clip at a time, in
  order; a failed clip is a 500 and the server stays up. With
  `--conditions` (the VAE encoder loaded too) a request's `cond {path,
  index?, strength?, crf?}` is `generate --cond` from a file under
  `--out-dir`: the same bytes as `generate --cond` on the synthetic CPU
  stack, and a plain request on that engine the same bytes as without it
  (`serve_takes_a_frame_condition_as_generate_does`). The other modes follow
  the same rule, a flag loads and sets a request's default: `--two-stage`
  (the latent upsampler; `two_stage`, `run::two_stage_clip`),
  `--diffusion-decode` (`diffusion_decode`), and with `--conditions` a
  request's `chain {clips, overlap?, next?}` is `ltx chain`
  (`run::chain_clips`, one video and one soundtrack). A chain or a
  condition is single stage; a chain is VAE-decoded. Each gives the bytes
  of its command on the synthetic CPU stack
  (`serve_runs_two_stage_the_diffusion_decoder_and_chains_as_the_commands_do`).
  Not served: `--cond-audio`, `--enhance-prompt`, `ic` / `hdr` / `dfr`. For a supervisor on the same host (fastvideo-studio's
  pod): loopback by default, `out` confined to `--out-dir`, requests with
  an `Origin` or a non-JSON body refused. On the synthetic CPU stack the
  same request gives the same bytes on a later job
  (`crates/ltx-cli/tests/serve.rs`); not run on a GPU or on real weights.
- The reference is diffusers 0.43.0's `pipelines/ltx2` +
  `models/transformers/transformer_ltx2.py` + `autoencoder_kl_ltx2*.py`, and
  transformers' Gemma 4 for the text encoder. Every model module is held to
  a PyTorch fixture: `scripts/reference/fixtures_<component>.py` writes tiny
  random-weight models and their outputs to
  `crates/ltx-model/tests/fixtures/`, and `cargo test -p ltx-model --test
  parity_<component>` matches them on the CPU backend. Regenerate only when
  a reference library changes, and record the versions.
- The released recipe (strobe `scripts/batch/ltx25_eval.py`, the model
  card): distilled single stage, `DISTILLED_SIGMA_VALUES` (8 sigmas, no
  shift), guidance off (CFG / STG / modality scales 1 / 0 / 1), 121 frames
  (8k + 1) at 24 fps, 832×480. Velocity convention: `x0 = x − σ·v`, Euler
  `x ← x + (σ' − σ)·v` (the opposite sign of h3-rs's `FlowStep`).
- The DiT's timestep is per token: conditioning tokens (strobe's chained
  clips condition on the previous clip's last 9 frames at latent index 0)
  carry σ = 0. AdaLN modulation therefore goes through `ModTable` with a
  per-row index, never one vector per step.
- Weight keys are the Diffusers names. A missing key is an error, never a
  default. Check linear presence with `has_linear`, never
  `contains("….weight")`.
- Speed on the RTX PRO 6000 Server Edition (600 W, 595.112.07;
  `docs/runs/2026-12-03-runpod-pro6000-perf`), 832×480×121 distilled with
  audio: bf16 denoise 5.86 s + decode 1.07 s + audio 0.15 s; `--weights
  mxfp8 --attn8 pv8` denoise 4.24 s (29.9 dB from bf16, clean), 5.47 s per
  5.04 s clip, a 4-clip chain at steady RTF 1.24; `--weights mxfp8-fp4ffn`
  (NVFP4 W4A4 FFNs made at load, `Nvfp4::quantize`) with
  `LTX_MXFP8_ALL_BLOCKS=1` denoise 3.66 s (25.6 dB from bf16, clean on one
  prompt), ≈ 4.9 s per 5.04 s clip. The step is GPU-bound (kernel time = wall).
  CUDA conv3d / conv1d with cin ≥ 64 run as chunked im2col + cuBLAS
  (`LTX_CUDA_CONV=mma` for the old kernel), small uploads go through a
  pinned ring without a stream sync, and the text encoder is resident when
  the device has room (`LTX_TEXT_RESIDENT=0/1`). im2col writes 8 voxels
  per thread with 16-byte stores (it was compute-bound at ~170 GB/s; the
  decode went 1.79 → 0.97 s). Measured and not worth it: 8-bit text
  cross-attention (no gain), QKV fusion (~50 ms per clip of activation
  quantisation, needs a strided RMSNorm).
- `write` goes through the pinned ring like the small uploads (no stream
  sync; the ring is 128 MB for sources ≤ 32 MB and is checked before the
  prefetch bounce buffer). The step itself stays host-synchronous (x0
  guidance on the host, held to diffusers); the DiT forward is GPU-bound.
  `--weights mxfp8 --attn8 pv8` denoise 4.24 / 4.25 s against 4.32 / 4.38 s
  with `LTX_CUDA_NO_PIN=1` (`docs/runs/2026-12-10-runpod-pro6000-lazy-steps`; two runs of that recipe differ
  from each other at 21 dB, so it cannot be compared bytewise); 214 / 214
  checks.
- Stored int8 / int4 weights (h3-rs's `quantize` / `quantize-encoder`):
  `ltx quantize --model-dir M --weights int8|int4[-hqq][-gN][-ffn] --out O`
  writes `O/transformer/` (block linears by `WeightQuant::for_layer_key`)
  and `O/connectors/` (`--connector-weights int8`: the stacks' q / k / v /
  out / FFN; gate logits and the permuted input projections as stored);
  `ltx quantize-encoder --model-dir M` writes `M/text_encoder_int8/`, a
  complete Gemma with the language layers' seven linears int8 (embeddings
  stay bf16). Codes are `<key>.weight.q8` / `.q4` + `.scale` [+ `.zero`]
  under the Diffusers names, every other tensor in its source dtype (bit
  for bit), 4 GB shards + index, written as `.partial` and renamed.
  A stored file decides its own format: `--weights` / `--connector-weights`
  never re-quantize it (a note is printed). `generate`'s
  `--encoder-weights auto` reads `text_encoder_int8/` (or `--encoder-int8`)
  when present, else `text_encoder/`; `int8` without a tree quantizes at
  load (`gemma::text_format`, `linear::load_as`). Every placement gives
  the same bits as quantizing the bf16 at load
  (`crates/ltx-text/tests/stored_quant.rs`: DiT int8 / int4-hqq-g64 /
  int4-g32 / int4-…-ffn, connectors, Gemma resident and streamed).
  Real trees (`docs/runs/2026-12-11-runpod-pro6000-quantize-trees`,
  `scripts/runpod/quantize-ltx25.sh`): R2 / volume `ltx25-int8` (DiT int8,
  37 GB) and `ltx25-int4` (DiT int4-hqq-g64, 29 GB). Both are
  self-contained for a distilled `generate` (connectors int8,
  `text_encoder_int8/`, VAEs, vocoder, tokenizer). The stored int8 tree
  loads in 25 s against 172 s quantizing at load; the clips are clean. The
  CUDA int8 / int4 path is not bit-reproducible run to run (30-32.5 dB
  between identical runs), so on CUDA stored against at-load is checked to
  a PSNR band, not to bytes.
- No speed claim without a measurement on named hardware (card, driver,
  power limit) recorded under `docs/runs/`.
- Weights live in R2 (`fv-weights`) / the EU volume per fastvideo-rs's
  rules (add-only, sha256-verified); large downloads need the owner's
  approval. A RunPod pod without the volume (`scripts/runpod/pod.py GPU - -
  …`: no volume, any data centre) fetches the `LTX_R2="TREE[@REV][:SUB,…]
  …"` trees from `fv-weights/weights/<TREE>/` (the newest revision folder
  unless pinned) onto `/w/<TREE>` with weights-rs's `weights plan -j 64`
  before READY, curl per file if that fails; with `/workspace/weights`
  mounted the boot uses the volume (`scripts/runpod/README.md`).
- Tests: `cargo test --workspace` (WebGPU on lavapipe:
  `mesa-vulkan-drivers`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
  `LTX_ALLOW_SOFTWARE=1`); the CUDA compile test needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`). Parity fixtures
  are regenerated with torch (CPU) + diffusers 0.43.0 + transformers.
