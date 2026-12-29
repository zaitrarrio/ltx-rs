//! `ltx`: LTX-2.5 on CPU, WebGPU, Metal or CUDA.

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use ltx_core::{
    Backend,
    plan::{Condition, ConditionPlan, Geometry},
    schedule::{self, Schedule},
};
use std::path::{Path, PathBuf};

mod cond;
mod decode;
mod dfr;
mod download;
#[allow(dead_code)]
mod enhance;
#[allow(dead_code)]
mod ic;
mod media;
mod models;
mod run;
mod serve;
mod textsvc;

#[derive(Parser)]
#[command(
    name = "ltx",
    about = "LTX-2.5 video + audio generation on CPU, WebGPU, Metal or CUDA"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub(crate) enum BackendKind {
    /// CUDA when built in and a device is present, else Metal, else WebGPU, else the CPU.
    Auto,
    Cpu,
    Wgpu,
    Metal,
    Cuda,
}

#[derive(Subcommand)]
enum Cmd {
    /// Every op (and the tiny models) on a backend against the CPU reference.
    Check {
        #[arg(long, value_enum, default_value = "auto")]
        backend: BackendKind,
        /// Op cases only (fast).
        #[arg(long)]
        ops: bool,
        /// Write the results as JSON.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Run WebGPU on a software adapter (lavapipe) anyway.
        #[arg(long)]
        allow_software: bool,
    },
    /// What a request becomes: latent shapes, token counts, audio length,
    /// the sigma ladder and, for a chain, the continuation's conditioning.
    Plan {
        #[arg(long, default_value_t = 832)]
        width: usize,
        #[arg(long, default_value_t = 480)]
        height: usize,
        /// Pixel frames, 8k + 1.
        #[arg(long, default_value_t = 121)]
        frames: usize,
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Frames a chained continuation is conditioned on (8k + 1; 0 = a
        /// first clip).
        #[arg(long, default_value_t = 0)]
        overlap: usize,
        /// distilled | distilled:N | stage2 | N (the unshifted linspace ladder of N steps)
        /// | full | full:N (the full transformer's shifted ladder, 30 or N
        /// steps, for this canvas's tokens).
        #[arg(long, default_value = "distilled")]
        sigmas: String,
        #[arg(long)]
        json: bool,
    },
    /// Decode a crop of real latents through the video VAE on a backend and
    /// compare each decoder stage with a diffusers reference
    /// (`scripts/reference/real_vae_ref.py`).
    VaeCheck {
        #[arg(long, value_enum, default_value = "auto")]
        backend: BackendKind,
        /// The checkpoint's `vae/` directory.
        #[arg(long)]
        vae: PathBuf,
        #[arg(long = "ref")]
        reference: PathBuf,
    },
    /// Decode the final latents of an `LTX_DUMP` file through the video VAE
    /// on CUDA and on WebGPU and compare every decoder stage (finds kernels
    /// that fail only at full size).
    VaeCompare {
        #[arg(long)]
        vae: PathBuf,
        #[arg(long)]
        dump: PathBuf,
    },
    /// Time the video VAE decode of an `LTX_DUMP` file's latents (loads only
    /// the VAE).
    VaeBench {
        #[arg(long, value_enum, default_value = "auto")]
        backend: BackendKind,
        #[arg(long)]
        vae: PathBuf,
        #[arg(long)]
        dump: PathBuf,
        #[arg(long, default_value_t = 3)]
        repeat: usize,
    },
    /// An IC-LoRA clip (`LTX2InContextPipeline`): reference videos appended
    /// as clean tokens with their own positions, the LoRA merged at load.
    Ic {
        #[command(flatten)]
        run: run::RunArgs,
        #[command(flatten)]
        refs: ic::RefArgs,
        /// `conditioning_attention_strength`: below 1 masks the generated
        /// video's attention to (and from) the references.
        #[arg(long, default_value_t = 1.0)]
        attention_strength: f32,
        /// `conditioning_attention_mask`: a grey video (brightness = mask)
        /// at any size, 8k + 1 frames.
        #[arg(long)]
        attention_mask: Option<PathBuf>,
        /// Condition frames (an image, a .y4m, or a directory of images).
        #[arg(long)]
        cond: Option<PathBuf>,
        #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
        cond_index: isize,
        #[arg(long, default_value_t = 1.0)]
        cond_strength: f32,
    },
    /// SDR → linear HDR (`LTX2HDRPipeline`, LogC3): writes `<out>.npy`
    /// (float32 [F, H, W, 3]) and an sRGB `<out>.y4m` preview.
    Hdr {
        #[command(flatten)]
        args: ic::HdrArgs,
    },
    /// One clip from a prompt (optionally conditioned on frames).
    Generate {
        #[command(flatten)]
        run: run::RunArgs,
        /// Condition frames: an image, a .y4m, or a directory of images.
        #[arg(long)]
        cond: Option<PathBuf>,
        /// Latent index of the condition (0 = the first frames).
        #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
        cond_index: isize,
        #[arg(long, default_value_t = 1.0)]
        cond_strength: f32,
        /// The model card's two-stage recipe: stage 1 at half the width and
        /// height (each half a multiple of 32; default canvas 896×512),
        /// `latent_upsampler/` ×2, then `--stage2-sigmas` at the full canvas.
        #[arg(long)]
        two_stage: bool,
        /// Stage 2's ladder (distilled | distilled:N | stage2 | N).
        #[arg(long, default_value = "stage2")]
        stage2_sigmas: String,
        /// H.264 CRF a single-image condition is re-compressed at before
        /// encode (needs `ffmpeg` with libx264); default LTX-2.5's 18, 0 =
        /// off. Multi-frame conditions are never re-compressed.
        #[arg(long)]
        cond_crf: Option<u32>,
        /// A WAV whose audio-VAE latents start the soundtrack (diffusers'
        /// `audio_latents`), re-noised to the noise scale: with σ0 = 1 (the
        /// distilled ladder) they are replaced by noise entirely, as in the
        /// reference; use a ladder starting below 1 (`--sigmas stage2`) or
        /// `--noise-scale`.
        #[arg(long)]
        cond_audio: Option<PathBuf>,
        /// diffusers' `noise_scale`: the initial noise level (default the
        /// ladder's first sigma). Below 1 it also scales the fresh video noise.
        #[arg(long)]
        noise_scale: Option<f32>,
        /// A LoRA `FILE[:STRENGTH]` merged into the DiT (and the
        /// connectors, when it has that half) at load; repeatable. E.g. the
        /// Slow-Motion-Control LoRA with `--motion-speed 0.2`.
        #[arg(long)]
        lora: Vec<String>,
        #[command(flatten)]
        dec: decode::DecoderArgs,
    },
    /// `generate`'s models loaded once, then one clip per HTTP request (`GET /api/info`, `POST
    /// /api/generate {out, prompt?, seed?, width?, height?, frames?, fps?}`): the flags are
    /// `generate`'s, the per-clip ones being a request's defaults. Text-to-video(+audio) only.
    Serve {
        #[command(flatten)]
        run: run::RunArgs,
        #[command(flatten)]
        serve: serve::ServeArgs,
        /// A LoRA `FILE[:STRENGTH]` merged at load; repeatable.
        #[arg(long)]
        lora: Vec<String>,
        /// `--diffusion-decode` loads the diffusion decoder and makes it a request's
        /// default; `--adain-factor` / `--tone-map` are the two-stage requests'.
        #[command(flatten)]
        dec: decode::DecoderArgs,
    },
    /// Decode an `LTX_DUMP` file's video latents with the diffusion decoder.
    Decode(decode::DecodeArgs),
    /// strobe's chained stream offline: back-to-back clips, each after the
    /// first conditioned on the previous clip's last `--overlap` frames,
    /// stitched into one video with level-matched, crossfaded audio.
    Chain {
        #[command(flatten)]
        run: run::RunArgs,
        #[arg(long, default_value_t = 3)]
        clips: usize,
        /// 8k + 1 frames of overlap.
        #[arg(long, default_value_t = 9)]
        overlap: usize,
        /// Prompts for later clips, applied at the clip boundary (repeat the
        /// flag; the last one holds).
        #[arg(long = "next-prompt")]
        next_prompts: Vec<String>,
    },
    /// Write a quantized copy of the DiT (`<out>/transformer/`, or the
    /// `--transformer-dir`'s name) and of the text connectors
    /// (`<out>/connectors/`): the block linears as int8 / 4-bit codes
    /// (`<key>.weight.q8` / `.q4` + `.scale` [+ `.zero`]), every other tensor
    /// as stored. A stored file decides its own format at load (`--weights`
    /// does not re-quantize it), with the same codes as quantizing at load.
    Quantize {
        #[arg(long)]
        model_dir: PathBuf,
        /// The DiT to quantize instead of `<model-dir>/transformer`.
        #[arg(long)]
        transformer_dir: Option<PathBuf>,
        /// int8 | int4[-hqq][-gN][-ffn] | mxfp8 for the DiT's block linears.
        #[arg(long, default_value = "int8")]
        weights: ltx_core::quant::WeightQuant,
        /// native | int8 for the connectors' block linears (native skips them).
        #[arg(long, default_value = "int8")]
        connector_weights: String,
        /// The output tree (created; existing component directories are refused).
        #[arg(long)]
        out: PathBuf,
        /// Shard size in GB.
        #[arg(long, default_value_t = 4.0)]
        shard_gb: f64,
    },
    /// Write the Gemma text encoder with its language layers as int8 codes
    /// (a complete text encoder, half the bytes): `generate` reads
    /// `<model-dir>/text_encoder_int8` by default (`--encoder-weights`),
    /// bit-identical to quantizing `text_encoder/` at load.
    QuantizeEncoder {
        #[arg(long)]
        model_dir: PathBuf,
        /// Default `<model-dir>/text_encoder_int8`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Shard size in GB.
        #[arg(long, default_value_t = 4.0)]
        shard_gb: f64,
    },
    /// Diffusion Fidelity Rendering (diffusers' DFR recipe): keyframe
    /// slots, two spatial stages, optional temporal refine rounds and a
    /// tiled epilogue.
    Dfr(dfr::DfrArgs),
    /// Fetch the LTX-2.5 weights into `--model-dir`, in the layout
    /// `generate` loads (Hugging Face by default — the repo is gated, so
    /// file downloads need `HF_TOKEN`; `--source r2` for the private
    /// `fv-weights` bucket). `generate --weights int4 | mxfp8` is
    /// load-time quantisation only: it does not shrink this download.
    Download(download::DownloadArgs),
}

/// Run `body` with the selected backend; an explicit choice never falls back.
macro_rules! with_backend {
    ($kind:expr, |$be:ident| $body:expr) => {{
        match resolve($kind) {
            BackendKind::Auto => unreachable!(),
            BackendKind::Cpu => {
                let $be = ltx_cpu::Cpu;
                $body
            }
            BackendKind::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    let $be = ltx_wgpu::Wgpu::new().map_err(|e| anyhow!("{e}"))?;
                    if $be.is_software() && !allow_software() {
                        bail!(
                            "WebGPU found only a software rasterizer ({}): the GPU's Vulkan/DX12/Metal driver did not load. \
                             Fix the driver, or set LTX_ALLOW_SOFTWARE=1 to run on the CPU rasterizer anyway",
                            $be.adapter_info().name
                        );
                    }
                    $body
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    bail!("built without WebGPU: cargo build --release --features wgpu")
                }
            }
            BackendKind::Metal => {
                #[cfg(feature = "metal")]
                {
                    let $be = ltx_metal::Metal::new().map_err(|e| anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(feature = "metal"))]
                {
                    bail!("built without Metal: cargo build --release --features metal")
                }
            }
            BackendKind::Cuda => {
                #[cfg(any(feature = "cuda", feature = "cuda-13"))]
                {
                    let $be = ltx_cuda::Cuda::new(0).map_err(|e| anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
                {
                    bail!("built without CUDA: cargo build --release --features cuda")
                }
            }
        }
    }};
}

static ALLOW_SW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
fn allow_software() -> bool {
    std::env::var("LTX_ALLOW_SOFTWARE").is_ok_and(|v| v == "1")
        || ALLOW_SW.load(std::sync::atomic::Ordering::Relaxed)
}

/// `auto`: the first backend that initialises of CUDA (if built in),
/// Metal (if built in), WebGPU (if built in), the CPU.
fn resolve(kind: BackendKind) -> BackendKind {
    if kind != BackendKind::Auto {
        return kind;
    }
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    if ltx_cuda::Cuda::new(0).is_ok() {
        return BackendKind::Cuda;
    }
    #[cfg(feature = "metal")]
    if ltx_metal::Metal::new().is_ok() {
        return BackendKind::Metal;
    }
    #[cfg(feature = "wgpu")]
    if ltx_wgpu::Wgpu::new().is_ok_and(|w| !w.is_software() || allow_software()) {
        return BackendKind::Wgpu;
    }
    BackendKind::Cpu
}

fn check<B: Backend>(
    be: &B,
    kind: BackendKind,
    ops_only: bool,
    report: Option<&Path>,
) -> Result<()> {
    println!("{}", be.name());
    // bf16 activations on CUDA: ~3 significant digits per op; f16 weight
    // storage on WebGPU / Metal: ~3 digits in the partial sums.
    let tol = match kind {
        BackendKind::Cuda => 3e-2,
        BackendKind::Wgpu => 1e-2,
        BackendKind::Metal => 1e-2,
        _ => 2e-3,
    };
    let res = if ops_only {
        ltx_model::check::run_ops(be, tol)
    } else {
        ltx_model::check::run_all(be, tol)
    };
    let mut bad = 0;
    for r in &res {
        println!(
            "{:<52} rel {:.2e}  {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        bad += (!r.ok) as usize;
    }
    if let Some(p) = report {
        let cases: Vec<_> = res
            .iter()
            .map(|r| serde_json::json!({"name": r.name, "rel_err": r.rel_err, "ok": r.ok}))
            .collect();
        let v = serde_json::json!({
            "backend": be.name(), "tolerance": tol, "passed": res.len() - bad,
            "total": res.len(), "cases": cases,
        });
        std::fs::write(p, serde_json::to_vec_pretty(&v)?)
            .with_context(|| format!("write {}", p.display()))?;
    }
    if bad > 0 {
        bail!("{bad} of {} checks failed (tolerance {tol:e})", res.len());
    }
    println!("all {} checks pass (tolerance {tol:e})", res.len());
    Ok(())
}

fn shard_bytes(gb: f64) -> usize {
    (gb.max(0.01) * 1e9) as usize
}

/// An export never writes into an existing component directory (the trees
/// are add-only).
fn refuse_existing(dir: &Path) -> Result<()> {
    if dir.exists() {
        bail!(
            "{} exists; write a quantized tree to a new directory",
            dir.display()
        );
    }
    Ok(())
}

/// A component directory written as `.<name>.partial` beside `dst` (a
/// leftover from an interrupted run is replaced) and renamed onto `dst`
/// once `write` has finished, so a loader never sees half a tree.
fn write_component<T>(dst: &Path, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    refuse_existing(dst)?;
    let name = dst.file_name().context("output has no name")?;
    let tmp = dst.with_file_name(format!(".{}.partial", name.to_string_lossy()));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp)?;
    }
    let out = write(&tmp)?;
    std::fs::rename(&tmp, dst)?;
    Ok(out)
}

/// The `*.json` files of `from` other than shard indexes (`config.json`).
fn copy_configs(from: &Path, to: &Path) -> Result<()> {
    for e in std::fs::read_dir(from)? {
        let p = e?.path();
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if name.ends_with(".json") && !name.ends_with(".safetensors.index.json") {
            std::fs::copy(&p, to.join(&name))?;
        }
    }
    Ok(())
}

/// `ltx quantize`.
fn quantize(
    model_dir: &Path,
    transformer_dir: Option<&Path>,
    weights: ltx_core::quant::WeightQuant,
    connector_weights: &str,
    out: &Path,
    shard_gb: f64,
) -> Result<()> {
    use ltx_core::{quant::WeightQuant, weights::SafetensorsDir};
    let conn = match connector_weights {
        "native" => WeightQuant::Native,
        "int8" => WeightQuant::Int8,
        o => bail!("--connector-weights {o}: native | int8"),
    };
    if !weights.is_quantized() {
        bail!("--weights native would only copy the DiT");
    }
    let tdir = transformer_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| model_dir.join("transformer"));
    let name = tdir
        .file_name()
        .context("--transformer-dir has no name")?
        .to_owned();
    let dst = out.join(&name);
    refuse_existing(&dst)?;
    if conn.is_quantized() {
        refuse_existing(&out.join("connectors"))?;
    }
    let cfg_json = std::fs::read_to_string(tdir.join("config.json"))
        .with_context(|| format!("read {}/config.json", tdir.display()))?;
    let cfg = ltx_model::dit::LtxDitConfig::from_json(&cfg_json)?;
    let src = SafetensorsDir::open(&tdir).with_context(|| format!("open {}", tdir.display()))?;
    let t0 = std::time::Instant::now();
    let bytes = write_component(&dst, |tmp| {
        let mut w = ltx_core::export::ShardWriter::new(
            tmp,
            "diffusion_pytorch_model",
            shard_bytes(shard_gb),
            ltx_core::export::metadata(weights, &name.to_string_lossy()),
        )?;
        let mut last = 0usize;
        ltx_core::export::quantize_with(
            &src,
            &ltx_model::dit::manifest(&cfg),
            &|k| weights.for_layer_key(k, cfg.layers),
            None,
            &mut |t| {
                let n = t.0.clone();
                w.push(t)?;
                if w.bytes() - last >= 2 << 30 {
                    last = w.bytes();
                    eprintln!(
                        "{:.1} GB at {n} ({:.0}s)",
                        last as f64 / 1e9,
                        t0.elapsed().as_secs_f64()
                    );
                }
                Ok(())
            },
        )?;
        let bytes = w.finish()?;
        copy_configs(&tdir, tmp)?;
        Ok(bytes)
    })?;
    println!(
        "{}: {weights}, {:.3} GB -> {} in {:.1}s",
        tdir.display(),
        bytes as f64 / 1e9,
        dst.display(),
        t0.elapsed().as_secs_f64()
    );
    if conn.is_quantized() {
        let t1 = std::time::Instant::now();
        let cdir = model_dir.join("connectors");
        let csrc =
            SafetensorsDir::open(&cdir).with_context(|| format!("open {}", cdir.display()))?;
        let cdst = out.join("connectors");
        let bytes = write_component(&cdst, |tmp| {
            let b = ltx_model::connectors::write_quantized(
                &csrc,
                &ltx_model::connectors::ConnectorsConfig::ltx25(),
                conn,
                tmp,
                shard_bytes(shard_gb),
            )?;
            copy_configs(&cdir, tmp)?;
            Ok(b)
        })?;
        println!(
            "{}: {conn}, {:.3} GB -> {} in {:.1}s",
            cdir.display(),
            bytes as f64 / 1e9,
            cdst.display(),
            t1.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// `--sigmas`; `tokens` (packed video tokens, keyframes included) sets the
/// full transformer's shift.
pub(crate) fn parse_sigmas(s: &str, tokens: usize) -> Result<Schedule> {
    let bad = || anyhow!("--sigmas: distilled | distilled:N | stage2 | N | full | full:N, got {s}");
    Ok(match s {
        "distilled" => Schedule::distilled(),
        d if d.starts_with("distilled:") => {
            Schedule::distilled_steps(d[10..].parse().map_err(|_| bad())?)?
        }
        "stage2" => Schedule::from_sigmas(&schedule::STAGE_2)?,
        "full" => Schedule::full(schedule::FULL_STEPS, tokens)?,
        f if f.starts_with("full:") => Schedule::full(f[5..].parse().map_err(|_| bad())?, tokens)?,
        n => Schedule::linear(n.parse().map_err(|_| bad())?)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan(
    width: usize,
    height: usize,
    frames: usize,
    fps: f32,
    overlap: usize,
    sigmas: &str,
    json: bool,
) -> Result<()> {
    let g = Geometry::new(width, height, frames, fps)?;
    let conds: Vec<Condition> = if overlap > 0 {
        vec![Condition {
            frames: overlap,
            index: 0,
            strength: 1.0,
        }]
    } else {
        vec![]
    };
    let cp = ConditionPlan::new(&g, &conds)?;
    let sched = parse_sigmas(sigmas, cp.tokens())?;
    let (lf, lh, lw) = g.latent();
    let clean = cp.mask.iter().filter(|&&m| m == 1.0).count();
    let new_frames = frames - cp.conditions.first().map_or(0, |c| c.pixel_frames);
    if json {
        let v = serde_json::json!({
            "geometry": {"width": width, "height": height, "frames": frames, "fps": fps,
                          "duration_s": g.duration_s()},
            "video_latent": [128, lf, lh, lw],
            "video_tokens": cp.tokens(),
            "clean_tokens": clean,
            "audio_latent": [8, g.audio_frames(), 16],
            "audio_tokens": g.audio_frames(),
            "audio_samples_48k": g.audio_frames() as f64 / 25.0 * 48000.0,
            "sigmas": sched.sigmas,
            "new_frames": new_frames,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!(
        "canvas         {width}x{height}, {frames} frames at {fps} fps ({:.3} s)",
        g.duration_s()
    );
    println!(
        "video latent   [128, {lf}, {lh}, {lw}] -> {} tokens",
        g.video_tokens()
    );
    if let Some(c) = cp.conditions.first() {
        println!(
            "condition      {} frames at latent 0 -> {} latent frames, {clean} clean tokens (timestep 0)",
            c.pixel_frames, c.latent_frames
        );
    }
    println!("new frames     {new_frames}");
    println!(
        "audio latent   [8, {}, 16] -> {} tokens of 128",
        g.audio_frames(),
        g.audio_frames()
    );
    println!(
        "sigmas         {:?} ({} steps)",
        sched.sigmas,
        sched.steps()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Check {
            backend,
            ops,
            report,
            allow_software,
        } => {
            ALLOW_SW.store(allow_software, std::sync::atomic::Ordering::Relaxed);
            let kind = resolve(backend);
            with_backend!(kind, |be| check(&be, kind, ops, report.as_deref()))
        }
        Cmd::Plan {
            width,
            height,
            frames,
            fps,
            overlap,
            sigmas,
            json,
        } => plan(width, height, frames, fps, overlap, &sigmas, json),
        Cmd::VaeCompare { vae, dump } => vae_compare(&vae, &dump),
        Cmd::VaeBench {
            backend,
            vae,
            dump,
            repeat,
        } => {
            let kind = resolve(backend);
            with_backend!(kind, |be| vae_bench(&be, &vae, &dump, repeat))
        }
        Cmd::VaeCheck {
            backend,
            vae,
            reference,
        } => {
            let kind = resolve(backend);
            with_backend!(kind, |be| vae_check(&be, &vae, &reference))
        }
        Cmd::Generate {
            run,
            cond,
            cond_index,
            cond_strength,
            two_stage,
            stage2_sigmas,
            cond_crf,
            cond_audio,
            noise_scale,
            lora,
            dec,
        } => {
            let mut run = run;
            run.lora = lora.iter().map(|s| ic::file_strength(s)).collect();
            let kind = resolve(run.backend);
            if two_stage {
                if cond.is_some() || cond_audio.is_some() || noise_scale.is_some() {
                    bail!(
                        "--two-stage takes no --cond / --cond-audio / --noise-scale (not ported for it)"
                    );
                }
                with_backend!(kind, |be| run::generate_two_stage(
                    &be,
                    &run,
                    &stage2_sigmas,
                    &dec
                ))
            } else {
                let opts = run::CondOpts {
                    crf: cond_crf.unwrap_or(cond::LTX25_IMAGE_CRF),
                    audio: cond_audio,
                    noise_scale,
                };
                with_backend!(kind, |be| run::generate(
                    &be,
                    &run,
                    cond.as_deref(),
                    cond_index,
                    cond_strength,
                    &opts,
                    &dec
                ))
            }
        }
        Cmd::Ic {
            run,
            refs,
            attention_strength,
            attention_mask,
            cond,
            cond_index,
            cond_strength,
        } => {
            let kind = resolve(run.backend);
            with_backend!(kind, |be| ic::ic(
                &be,
                &run,
                &refs,
                attention_strength,
                attention_mask.as_deref(),
                run.motion_speed,
                cond.as_deref(),
                cond_index,
                cond_strength
            ))
        }
        Cmd::Hdr { args } => {
            let kind = resolve(args.backend);
            with_backend!(kind, |be| ic::hdr(&be, &args))
        }
        Cmd::Serve {
            run,
            serve,
            lora,
            dec,
        } => {
            let mut run = run;
            run.lora = lora.iter().map(|s| ic::file_strength(s)).collect();
            let kind = resolve(run.backend);
            with_backend!(kind, |be| serve::serve(&be, &run, &serve, &dec))
        }
        Cmd::Decode(a) => {
            let kind = resolve(a.backend);
            with_backend!(kind, |be| decode::decode_dump(&be, &a))
        }
        Cmd::Chain {
            run,
            clips,
            overlap,
            next_prompts,
        } => {
            let kind = resolve(run.backend);
            with_backend!(kind, |be| run::chain(
                &be,
                &run,
                clips,
                overlap,
                &next_prompts
            ))
        }
        Cmd::Quantize {
            model_dir,
            transformer_dir,
            weights,
            connector_weights,
            out,
            shard_gb,
        } => quantize(
            &model_dir,
            transformer_dir.as_deref(),
            weights,
            &connector_weights,
            &out,
            shard_gb,
        ),
        Cmd::QuantizeEncoder {
            model_dir,
            out,
            shard_gb,
        } => {
            let out = out.unwrap_or_else(|| model_dir.join("text_encoder_int8"));
            refuse_existing(&out)?;
            let te = model_dir.join("text_encoder");
            let src = ltx_core::weights::SafetensorsDir::open(&te)
                .with_context(|| format!("open {}", te.display()))?;
            let t0 = std::time::Instant::now();
            let mut last = 0usize;
            let bytes = write_component(&out, |tmp| {
                let b = ltx_text::gemma::write_int8_tree(
                    &src,
                    &ltx_text::gemma::GemmaConfig::ltx25(),
                    tmp,
                    shard_bytes(shard_gb),
                    &mut |name, b| {
                        if b - last >= 1 << 30 {
                            last = b;
                            eprintln!(
                                "{:.1} GB at {name} ({:.0}s)",
                                b as f64 / 1e9,
                                t0.elapsed().as_secs_f64()
                            );
                        }
                    },
                )?;
                copy_configs(&te, tmp)?;
                Ok(b)
            })?;
            println!(
                "text encoder int8: {:.3} GB -> {} in {:.1}s",
                bytes as f64 / 1e9,
                out.display(),
                t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Cmd::Dfr(args) => {
            let kind = resolve(args.run.backend);
            with_backend!(kind, |be| dfr::run(&be, &args))
        }
        Cmd::Download(args) => download::run(&args),
    }
}

fn vae_check<B: Backend>(be: &B, dir: &Path, reference: &Path) -> Result<()> {
    use ltx_core::weights::{SafetensorsDir, WeightSource};
    use ltx_model::vae::{VaeConfig, VideoVae, Vol};
    let rel = |a: &[f32], b: &[f32]| {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    };
    let cfg = VaeConfig::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let vae = VideoVae::load(be, cfg, &SafetensorsDir::open(dir)?, false, true)?;
    let r = SafetensorsDir::open(reference)?;
    let s = r.shape("latents")?;
    let z = Vol {
        buf: be.upload(&r.get("latents", &s)?),
        c: s[0],
        t: s[1],
        h: s[2],
        w: s[3],
    };
    println!("{}", be.name());
    let out = vae.decode_tapped(be, &z, &mut |name, v| {
        let (Ok(sh), true) = (r.shape(name), true) else {
            return;
        };
        let want = r.get(name, &sh).expect("reference stage");
        let got = be.download(&v.buf);
        println!(
            "{name:8} {:?} rel {:.2e}",
            [v.c, v.t, v.h, v.w],
            rel(&got[..want.len()], &want)
        );
    })?;
    let sh = r.shape("out")?;
    let want = r.get("out", &sh)?;
    println!(
        "frames   {sh:?} rel {:.2e}",
        rel(&be.download(&out.buf)[..want.len()], &want)
    );
    Ok(())
}

/// Every decoder stage of the dump's final latents on one backend.
#[allow(dead_code)]
fn vae_taps<B: Backend>(be: &B, dir: &Path, dump: &Path) -> Result<Vec<(String, Vec<f32>)>> {
    use ltx_core::weights::{SafetensorsDir, WeightSource};
    use ltx_model::vae::{VaeConfig, VideoVae, Vol};
    let cfg = VaeConfig::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let vae = VideoVae::load(be, cfg, &SafetensorsDir::open(dir)?, false, true)?;
    let d = SafetensorsDir::open(dump)?;
    let lat: Vec<usize> = d
        .metadata("latent")
        .context("dump without latent dims")?
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let (lf, lh, lw) = (lat[0], lat[1], lat[2]);
    let s = d.shape("final_video")?;
    let lc = s[1];
    let rows = be.upload(&d.get("final_video", &s)?[..lf * lh * lw * lc]);
    let z = be.alloc(lc * lf * lh * lw);
    be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
    vae.denormalize(be, &z, lf * lh * lw);
    let mut taps = Vec::new();
    let t0 = std::time::Instant::now();
    let out = vae.decode_tapped(
        be,
        &Vol {
            buf: z,
            c: lc,
            t: lf,
            h: lh,
            w: lw,
        },
        &mut |name, v| {
            taps.push((
                format!("{name} {:?}", [v.c, v.t, v.h, v.w]),
                be.download(&v.buf),
            ))
        },
    )?;
    taps.push((
        format!("frames {:?}", [out.c, out.t, out.h, out.w]),
        be.download(&out.buf),
    ));
    eprintln!(
        "{}: decode with taps {:.1}s",
        be.name(),
        t0.elapsed().as_secs_f64()
    );
    Ok(taps)
}

fn vae_compare(dir: &Path, dump: &Path) -> Result<()> {
    #[cfg(all(feature = "wgpu", any(feature = "cuda", feature = "cuda-13")))]
    {
        let a = vae_taps(
            &ltx_cuda::Cuda::new(0).map_err(|e| anyhow!("{e}"))?,
            dir,
            dump,
        )?;
        let b = vae_taps(
            &ltx_wgpu::Wgpu::new().map_err(|e| anyhow!("{e}"))?,
            dir,
            dump,
        )?;
        for ((name, x), (_, y)) in a.iter().zip(&b) {
            let n = x.len().min(y.len());
            let scale = y[..n].iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
            let (mut worst, mut at) = (0f32, 0usize);
            for i in 0..n {
                let e = (x[i] - y[i]).abs();
                if e > worst {
                    (worst, at) = (e, i);
                }
            }
            let bad = (0..n)
                .filter(|&i| (x[i] - y[i]).abs() > 0.1 * scale)
                .count();
            println!(
                "{name:32} rel {:.2e}  worst at {at} of {n}, {bad} elems over 10%",
                worst / scale
            );
        }
        Ok(())
    }
    #[cfg(not(all(feature = "wgpu", any(feature = "cuda", feature = "cuda-13"))))]
    {
        let _ = (dir, dump);
        bail!("vae-compare needs a build with both cuda and wgpu")
    }
}

fn vae_bench<B: Backend>(be: &B, dir: &Path, dump: &Path, repeat: usize) -> Result<()> {
    use ltx_core::weights::{SafetensorsDir, WeightSource};
    use ltx_model::vae::{VaeConfig, VideoVae, Vol};
    let cfg = VaeConfig::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let vae = VideoVae::load(be, cfg, &SafetensorsDir::open(dir)?, false, true)?;
    let d = SafetensorsDir::open(dump)?;
    let lat: Vec<usize> = d
        .metadata("latent")
        .context("dump without latent dims")?
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let (lf, lh, lw) = (lat[0], lat[1], lat[2]);
    let s = d.shape("final_video")?;
    let lc = s[1];
    let host = d.get("final_video", &s)?;
    for i in 0..repeat {
        let rows = be.upload(&host[..lf * lh * lw * lc]);
        let z = be.alloc(lc * lf * lh * lw);
        be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
        vae.denormalize(be, &z, lf * lh * lw);
        be.sync();
        let t0 = std::time::Instant::now();
        let out = vae.decode(
            be,
            &Vol {
                buf: z,
                c: lc,
                t: lf,
                h: lh,
                w: lw,
            },
        )?;
        be.sync();
        println!(
            "{}: decode {i} {:.3}s -> {:?}",
            be.name(),
            t0.elapsed().as_secs_f64(),
            [out.c, out.t, out.h, out.w]
        );
    }
    Ok(())
}
