//! `ltx generate` and `ltx chain`.

use crate::decode::DecoderArgs;
use crate::media;
use crate::models::{self, LoadArgs, Loaded};
use crate::{BackendKind, parse_sigmas};
use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    chain::{ChainConfig, ChainStats, Clip, ClipModel, Clock, Frames, run_chain},
    plan::{Condition, ConditionPlan, Geometry, VAE_TEMPORAL},
    quant::WeightQuant,
    schedule::{FULL_STEPS, Schedule},
    stitch::{Audio, ClipAudioStitcher},
};
use ltx_model::{
    connectors::TextContext,
    duration_head::DurationBounds,
    pipeline::{
        DEFAULT_NEGATIVE_PROMPT, Extras, FrameCondition, Guidance, GuidanceScales, Request, Stage2,
        Timings, two_stage_half,
    },
};
use std::path::{Path, PathBuf};

#[derive(clap::Args, Clone)]
pub struct RunArgs {
    #[arg(long)]
    pub prompt: String,
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    /// The `Lightricks/LTX-2.5-Diffusers` download (transformer/, vae/,
    /// audio_vae/, vocoder/, connectors/, text_encoder/, tokenizer/).
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// The release's extra components (`duration_head/`, `prompt_enhancer/`,
    /// `processor/`, `diffusion_decoder/`, `temporal_latent_upsampler/`) when
    /// they are not under `--model-dir`; default `<model-dir>/../ltx25-extras`
    /// when it exists.
    #[arg(long)]
    pub extras_dir: Option<PathBuf>,
    /// The tiny configs on synthetic weights: the whole path, no download,
    /// noise for output.
    #[arg(long)]
    pub synthetic: bool,
    /// native | int8 | int4 | mxfp8 for the DiT's block linears.
    #[arg(long, default_value = "native")]
    pub weights: String,
    /// The text encoder's language layers: auto (int8 when there is an int8
    /// tree: `--encoder-int8` or `<model-dir>/text_encoder_int8`, from `ltx
    /// quantize-encoder`; else bf16), bf16, or int8 (the tree, else
    /// `text_encoder/` quantized at load to the same codes).
    #[arg(long, value_enum, default_value = "auto")]
    pub encoder_weights: crate::models::EncoderWeights,
    /// The int8 text encoder tree (default `<model-dir>/text_encoder_int8`).
    #[arg(long)]
    pub encoder_int8: Option<PathBuf>,
    /// Gemma's states from text-encoder-rs at this URL (e.g.
    /// https://text-encoding.media.gia.sh) instead of a local text encoder:
    /// no `text_encoder*/` or tokenizer is read. The bearer token is
    /// `LTX_TEXT_SERVICE_TOKEN`.
    #[arg(long)]
    pub text_service: Option<String>,
    /// native | int8 for the text connectors' block linears (a
    /// `connectors/` written by `ltx quantize` is read as stored).
    #[arg(long, default_value = "native")]
    pub connector_weights: String,
    /// 8-bit attention on the video self-attention: off | qk8 (INT8 Q·Kᵀ) |
    /// pv8 (and FP8 P·V). Opt-in; changes the sample.
    #[arg(long, default_value = "off")]
    pub attn8: String,
    #[arg(long)]
    pub width: Option<usize>,
    #[arg(long)]
    pub height: Option<usize>,
    /// Pixel frames, 8k + 1. Omitted with a checkpoint that has
    /// `duration_head/` (`generate`): predicted from the prompt, as
    /// diffusers' pipelines do without `num_frames`.
    #[arg(long)]
    pub frames: Option<usize>,
    /// Lower bound of the predicted duration (seconds; no `--frames`).
    #[arg(long, default_value_t = 1.0)]
    pub min_seconds: f64,
    /// Upper bound of the predicted duration (seconds; no `--frames`).
    #[arg(long, default_value_t = 20.0)]
    pub max_seconds: f64,
    #[arg(long, default_value_t = 24.0)]
    pub fps: f32,
    /// The distilled recipe's ladder: distilled | distilled:N | stage2 | N (unshifted
    /// linspace) | full | full:N (the full recipe's shifted ladder).
    /// Default: distilled, or the full recipe's `--steps` ladder.
    #[arg(long)]
    pub sigmas: Option<String>,
    /// distilled (unguided, the 8 distilled sigmas) or full (the full / SFT
    /// transformer: shifted `--steps` ladder and diffusers' guidance
    /// defaults). auto: full when `--transformer-dir` ends in
    /// `transformer_full`, else distilled. The `-inplace` variants
    /// (distilled-inplace, full-inplace) run the same recipes with the
    /// latents resident on the device, updated in place after each forward
    /// instead of round-tripping to the host every step.
    #[arg(long, value_enum, default_value = "auto")]
    pub recipe: Recipe,
    /// The DiT directory to load instead of `<model-dir>/transformer`
    /// (`<model-dir>/transformer_full` for the full model).
    #[arg(long)]
    pub transformer_dir: Option<PathBuf>,
    /// Steps of the full recipe's ladder (diffusers' `num_inference_steps`,
    /// default 30).
    #[arg(long)]
    pub steps: Option<usize>,
    /// The CFG pass's prompt (default: diffusers' `DEFAULT_NEGATIVE_PROMPT`,
    /// as the model card's full recipe passes it).
    #[arg(long)]
    pub negative_prompt: Option<String>,
    /// CFG scale (full default 3; CFG runs when it or the audio one is > 1).
    #[arg(long)]
    pub guidance_scale: Option<f32>,
    /// Audio CFG scale (full default 7).
    #[arg(long)]
    pub audio_guidance_scale: Option<f32>,
    /// STG scale (full default 1; STG runs when it or the audio one is > 0).
    #[arg(long)]
    pub stg_scale: Option<f32>,
    /// Audio STG scale (full default 1).
    #[arg(long)]
    pub audio_stg_scale: Option<f32>,
    /// STG blocks, comma-separated (full default 28).
    #[arg(long, value_delimiter = ',')]
    pub stg_blocks: Option<Vec<usize>>,
    /// Modality-isolation scale (full default 3; runs when it or the audio
    /// one is > 1).
    #[arg(long)]
    pub modality_scale: Option<f32>,
    /// Audio modality-isolation scale (full default 3).
    #[arg(long)]
    pub audio_modality_scale: Option<f32>,
    /// Guidance rescale (full default 0.7).
    #[arg(long)]
    pub guidance_rescale: Option<f32>,
    /// Audio guidance rescale (full default 0.7).
    #[arg(long)]
    pub audio_guidance_rescale: Option<f32>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Video only.
    #[arg(long)]
    pub no_audio: bool,
    /// diffusers' `motion_speed`: RoPE time runs at `fps / motion_speed`
    /// (0.2 = the Slow-Motion-Control LoRA's 5× slow motion); the clip's
    /// length and audio stay at `--fps`.
    #[arg(long, default_value_t = 1.0)]
    pub motion_speed: f32,
    /// LoRAs merged into the DiT and the connectors at load (set by the
    /// subcommands that take `--lora`; `dfr`'s is the detailer's own).
    #[arg(skip)]
    pub lora: Vec<(PathBuf, f32)>,
    /// Writes `<out>.y4m` and `<out>.wav`.
    #[arg(long, default_value = "out")]
    pub out: PathBuf,
    /// Rewrite the prompt(s) with `<model-dir>/prompt_enhancer/` (Gemma 4
    /// E2B, with its vision tower on the first `--cond` frame) and
    /// `processor/` first, as diffusers' `enable_prompt_enhancement=True`
    /// (T2V / I2V system prompt, greedy, no-repeat 5-grams); prints the
    /// enhanced prompt.
    #[arg(long)]
    pub enhance_prompt: bool,
    #[command(flatten)]
    pub enhance: crate::enhance::EnhanceArgs,
}

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Debug)]
pub enum Recipe {
    Auto,
    Distilled,
    Full,
    /// Distilled, latents resident on the device (in-place Euler updates).
    DistilledInplace,
    /// Full, latents resident on the device (in-place Euler updates).
    FullInplace,
}

impl RunArgs {
    /// The full (SFT) transformer's recipe?
    pub(crate) fn full(&self) -> bool {
        match self.recipe {
            Recipe::Full | Recipe::FullInplace => true,
            Recipe::Distilled | Recipe::DistilledInplace => false,
            Recipe::Auto => self
                .transformer_dir
                .as_deref()
                .and_then(|d| d.components().next_back())
                .is_some_and(|c| c.as_os_str() == "transformer_full"),
        }
    }

    /// The ladder for `tokens` packed video tokens (keyframes included).
    pub(crate) fn schedule(&self, tokens: usize) -> Result<Schedule> {
        if let Some(s) = &self.sigmas {
            if self.steps.is_some() {
                bail!("--steps and --sigmas both set the ladder: give one");
            }
            return parse_sigmas(s, tokens);
        }
        if self.full() {
            Ok(Schedule::full(self.steps.unwrap_or(FULL_STEPS), tokens)?)
        } else if let Some(n) = self.steps {
            bail!(
                "--steps {n} is the full recipe's ladder (--recipe full); the distilled one takes --sigmas"
            )
        } else {
            parse_sigmas("distilled", tokens)
        }
    }

    /// The recipe's guidance with the flags applied. The full recipe's STG
    /// block 28 falls back to the last block of a smaller DiT (the tiny
    /// synthetic one).
    pub(crate) fn scales(&self, layers: usize) -> GuidanceScales {
        let mut g = if self.full() {
            GuidanceScales::full()
        } else {
            GuidanceScales::off()
        };
        let set = |v: &mut f32, o: Option<f32>| {
            if let Some(x) = o {
                *v = x
            }
        };
        set(&mut g.cfg, self.guidance_scale);
        set(&mut g.audio_cfg, self.audio_guidance_scale);
        set(&mut g.stg, self.stg_scale);
        set(&mut g.audio_stg, self.audio_stg_scale);
        set(&mut g.modality, self.modality_scale);
        set(&mut g.audio_modality, self.audio_modality_scale);
        set(&mut g.rescale, self.guidance_rescale);
        set(&mut g.audio_rescale, self.audio_guidance_rescale);
        match &self.stg_blocks {
            Some(b) => g.stg_blocks = b.clone(),
            None => {
                if g.stg_blocks.iter().any(|&b| b >= layers) {
                    g.stg_blocks = vec![layers - 1];
                }
            }
        }
        g
    }

    /// Scales, the negative prompt's context (encoded when CFG is on) and a
    /// one-line summary.
    pub(crate) fn guidance<B: Backend>(
        &self,
        be: &B,
        m: &Loaded<B>,
    ) -> Result<(GuidanceScales, Option<TextContext<B>>)> {
        let g = self.scales(m.pipeline.dit.cfg.layers);
        if !g.active() {
            eprintln!("guidance off");
            return Ok((g, None));
        }
        if let Some(b) = g
            .stg_blocks
            .iter()
            .find(|&&b| b >= m.pipeline.dit.cfg.layers)
        {
            bail!("STG block {b} of a {}-block DiT", m.pipeline.dit.cfg.layers);
        }
        eprintln!(
            "guidance: CFG {}/{}, STG {}/{} at {:?}, modality {}/{}, rescale {}/{} (video/audio)",
            g.cfg,
            g.audio_cfg,
            g.stg,
            g.audio_stg,
            g.stg_blocks,
            g.modality,
            g.audio_modality,
            g.rescale,
            g.audio_rescale
        );
        let neg = if g.do_cfg() {
            let p = self
                .negative_prompt
                .as_deref()
                .unwrap_or(DEFAULT_NEGATIVE_PROMPT);
            Some(m.text.encode(be, p).context("negative prompt")?)
        } else {
            None
        };
        Ok((g, neg))
    }

    /// The recipe's 832×480×121, or a canvas the tiny VAE can hold.
    pub(crate) fn geometry(&self) -> Result<Geometry> {
        self.geometry_for(false)
    }

    /// With `two_stage`, the model card's two-stage canvas 896×512 (stage 1
    /// at 448×256), or 128×128 on the tiny stack.
    pub(crate) fn geometry_for(&self, two_stage: bool) -> Result<Geometry> {
        self.geometry_frames(two_stage, None)
    }

    /// [`RunArgs::geometry_for`] with `predicted` frames (the duration
    /// head's) when `--frames` is absent.
    fn geometry_frames(&self, two_stage: bool, predicted: Option<usize>) -> Result<Geometry> {
        let (w, h, f) = match (self.synthetic, two_stage) {
            (true, false) => (64, 64, 17),
            (true, true) => (128, 128, 17),
            (false, false) => (832, 480, 121),
            (false, true) => (896, 512, 121),
        };
        Ok(Geometry::new(
            self.width.unwrap_or(w),
            self.height.unwrap_or(h),
            self.frames.or(predicted).unwrap_or(f),
            self.fps,
        )?)
    }

    /// `--motion-speed` (the request's other extras at their defaults).
    fn extras(&self) -> Extras {
        Extras {
            motion_speed: self.motion_speed,
            in_place: matches!(self.recipe, Recipe::DistilledInplace | Recipe::FullInplace),
            ..Extras::default()
        }
    }

    /// The duration head's frame count when `--frames` is absent and the
    /// checkpoint has one (diffusers' `auto_duration`), from the positive
    /// prompt's connector outputs.
    fn predicted_frames<B: Backend>(
        &self,
        be: &B,
        m: &Loaded<B>,
        ctx: &TextContext<B>,
    ) -> Result<Option<usize>> {
        let bounds = DurationBounds {
            min_seconds: self.min_seconds,
            max_seconds: self.max_seconds,
            ..DurationBounds::new(self.fps as f64, VAE_TEMPORAL)
        };
        bounds.validate()?;
        let (None, Some(head)) = (self.frames, m.duration.as_ref()) else {
            return Ok(None);
        };
        let s = head.predict_frames(be, ctx, &bounds)?;
        if s.off_grid_bounds {
            eprintln!(
                "duration bounds [{:.2}s, {:.2}s] at {:.2} fps admit no frame count on the 8k + 1 grid; using the nearest",
                bounds.min_seconds, bounds.max_seconds, bounds.fps
            );
        }
        eprintln!(
            "duration head: {:.2}s{} -> {} frames ({:.2}s at {} fps)",
            s.seconds,
            if s.clamped { " (clamped)" } else { "" },
            s.frames,
            s.frames as f64 / bounds.fps,
            self.fps
        );
        Ok(Some(s.frames))
    }

    /// With `--enhance-prompt`: these args with the prompt (and `next`, the
    /// chain's later prompts) rewritten by the prompt enhancer, before the
    /// pipeline loads. `image`: a frame condition, whose first frame makes
    /// the first prompt's enhancement I2V (diffusers hands the enhancer the
    /// first condition image).
    fn enhanced<B: Backend>(
        &self,
        be: &B,
        image: Option<&Path>,
        next: &[String],
    ) -> Result<(RunArgs, Vec<String>)> {
        if !self.enhance_prompt {
            return Ok((self.clone(), next.to_vec()));
        }
        let frame = match image {
            Some(p) => {
                let (frames, _) = media::read_frames(p)?;
                let f = frames
                    .into_iter()
                    .next()
                    .context("the condition has no frames")?;
                Some(ltx_text::image::Rgb8 {
                    width: f.width,
                    height: f.height,
                    data: f.rgb,
                })
            }
            None => None,
        };
        let all: Vec<String> = std::iter::once(self.prompt.clone())
            .chain(next.iter().cloned())
            .collect();
        let mut out = crate::enhance::enhance_prompts(
            be,
            self.model_dir.as_deref(),
            self.extras_dir.as_deref(),
            self.synthetic,
            &self.enhance,
            &all,
            frame.as_ref(),
        )?;
        let rest = out.split_off(1);
        let mut a = self.clone();
        a.prompt = out.remove(0);
        Ok((a, rest))
    }

    pub(crate) fn load<B: Backend>(&self, be: &B, encoder: bool) -> Result<Loaded<B>> {
        self.load_with(be, encoder, false)
    }

    /// The [`LoadArgs`] of this run.
    pub(crate) fn load_args(&self, encoder: bool, upsampler: bool) -> Result<LoadArgs> {
        let quant = match self.weights.as_str() {
            "native" => WeightQuant::Native,
            other => other
                .parse()
                .map_err(|e| anyhow::anyhow!("--weights {other}: {e}"))?,
        };
        Ok(LoadArgs {
            model_dir: self.model_dir.clone(),
            extras_dir: self.extras_dir.clone(),
            synthetic: self.synthetic,
            quant,
            audio: !self.no_audio,
            encoder,
            upsampler,
            transformer_dir: self.transformer_dir.clone(),
            lora: self.lora.clone(),
            text: self.text_weights()?,
        })
    }

    /// `--encoder-weights`, `--encoder-int8`, `--connector-weights`.
    pub(crate) fn text_weights(&self) -> Result<crate::models::TextWeights> {
        let connectors = match self.connector_weights.as_str() {
            "native" => WeightQuant::Native,
            "int8" => WeightQuant::Int8,
            o => anyhow::bail!("--connector-weights {o}: native | int8"),
        };
        Ok(crate::models::TextWeights {
            encoder: self.encoder_weights,
            encoder_int8: self.encoder_int8.clone(),
            connectors,
            service: self.text_service.clone(),
        })
    }

    pub(crate) fn attn8(&self) -> Result<ltx_model::dit::Attn8> {
        self.attn8
            .parse()
            .map_err(|e| anyhow::anyhow!("--attn8 {e}"))
    }

    pub(crate) fn load_with<B: Backend>(
        &self,
        be: &B,
        encoder: bool,
        upsampler: bool,
    ) -> Result<Loaded<B>> {
        let attn8 = self.attn8()?;
        let mut m = models::load(be, &self.load_args(encoder, upsampler)?)?;
        m.pipeline.dit.attn8 = attn8;
        Ok(m)
    }
}

pub(crate) fn path_with(out: &Path, ext: &str) -> PathBuf {
    let mut p = out.as_os_str().to_owned();
    p.push(ext);
    PathBuf::from(p)
}

pub(crate) fn write_outputs(
    out: &Path,
    frames: &Frames,
    fps: f32,
    audio: Option<&Audio>,
    rate: usize,
) -> Result<()> {
    let y = path_with(out, ".y4m");
    media::write_y4m(
        &y,
        frames.t,
        frames.w,
        frames.h,
        &frames.data,
        fps.round() as u32,
    )?;
    eprintln!(
        "wrote {} ({} frames {}x{})",
        y.display(),
        frames.t,
        frames.w,
        frames.h
    );
    if let Some(a) = audio {
        let w = path_with(out, ".wav");
        media::write_audio(&w, a, rate as u32)?;
        eprintln!(
            "wrote {} ({:.2} s at {rate} Hz)",
            w.display(),
            a.samples() as f64 / rate as f64
        );
    }
    Ok(())
}

/// Packed video tokens of a request (appended keyframes included): the full
/// ladder's shift depends on them.
fn tokens(g: &Geometry, conditions: &[FrameCondition]) -> Result<usize> {
    let c: Vec<Condition> = conditions
        .iter()
        .map(|c| Condition {
            frames: c.frames.t,
            index: c.index,
            strength: c.strength,
        })
        .collect();
    Ok(ConditionPlan::new(g, &c)?.tokens())
}

pub(crate) fn report(t: &Timings) {
    let denoise: f64 = t.steps_s.iter().sum();
    eprintln!(
        "condition encode {:.2}s, denoise {:.2}s ({} steps, {:.2}s/step), decode {:.2}s, audio {:.2}s",
        t.encode_s,
        denoise,
        t.steps_s.len(),
        denoise / t.steps_s.len().max(1) as f64,
        t.decode_s,
        t.audio_s
    );
    if t.upsample_s > 0.0 {
        eprintln!("latent upsample {:.2}s", t.upsample_s);
    }
}

/// The model card's two-stage recipe: stage 1 at half the canvas with
/// `--sigmas`, the ×2 latent upsampler, stage 2 at the full canvas with
/// `stage2_sigmas` (default the card's STAGE_2 tail).
pub fn generate_two_stage<B: Backend>(
    be: &B,
    a: &RunArgs,
    stage2_sigmas: &str,
    dec: &DecoderArgs,
) -> Result<()> {
    // Fail on a bad canvas before loading anything.
    two_stage_half(&a.geometry_for(true)?)?;
    let (a, _) = a.enhanced(be, None, &[])?;
    let a = &a;
    let m = a.load_with(be, false, true)?;
    let ddec = dec.diffusion_decode.then(|| dec.load(be, a)).transpose()?;
    two_stage_clip(be, a, &m, stage2_sigmas, dec, ddec.as_ref())?;
    Ok(())
}

/// One two-stage clip on loaded models (the upsampler among them): the part of
/// `generate_two_stage` after the load, which `ltx serve` repeats per request.
pub(crate) fn two_stage_clip<B: Backend>(
    be: &B,
    a: &RunArgs,
    m: &Loaded<B>,
    stage2_sigmas: &str,
    dec: &DecoderArgs,
    ddec: Option<&ltx_model::diffusion_decoder::DiffusionDecoder<B>>,
) -> Result<ClipReport> {
    let uopts = dec.upsample_options()?;
    let up = m
        .upsampler
        .as_ref()
        .context("latent upsampler not loaded")?;
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    let prompt_s = t0.elapsed().as_secs_f64();
    eprintln!("prompt encoded in {prompt_s:.2}s");
    let g = a.geometry_frames(true, a.predicted_frames(be, m, &ctx)?)?;
    let half = two_stage_half(&g)?;
    eprintln!(
        "two-stage: stage 1 at {}x{}, stage 2 at {}x{}",
        half.width, half.height, g.width, g.height
    );
    let (scales, neg) = a.guidance(be, m)?;
    let req = Request {
        geometry: g,
        // Stage 1's ladder is sized for its own (half) canvas.
        schedule: a.schedule(half.video_tokens())?,
        seed: a.seed,
        conditions: vec![],
        audio: !a.no_audio,
        noise: None,
        guidance: Some(Guidance {
            scales,
            negative: neg.as_ref(),
        }),
        extras: a.extras(),
    };
    let stage2 = Stage2 {
        schedule: parse_sigmas(stage2_sigmas, g.video_tokens())?,
        noise: None,
    };
    let mut t = Timings::default();
    let on_step = &mut |i, n| eprint!("\rstep {i}/{n}");
    let steps = req.schedule.steps() + stage2.schedule.steps();
    let out = match ddec {
        None => m
            .pipeline
            .generate_two_stage_with(be, &ctx, up, &req, &stage2, &uopts, &mut t, on_step)?,
        Some(dd) => {
            let d = m
                .pipeline
                .denoise_two_stage_with(be, &ctx, up, &req, &stage2, &uopts, &mut t, on_step)?;
            diffusion_finish(be, m, dd, &d, dec, a.seed, &mut t)?
        }
    };
    eprintln!();
    report(&t);
    write_outputs(
        &a.out,
        &out.frames,
        g.fps,
        out.audio.as_ref(),
        out.sample_rate,
    )?;
    Ok(ClipReport {
        geometry: g,
        audio: out.audio.is_some(),
        stage_steps: vec![req.schedule.steps(), stage2.schedule.steps()],
        steps,
        prompt_s,
        timings: t,
    })
}

/// `generate`'s conditioning options beyond the frames.
pub struct CondOpts {
    /// CRF of single-image conditions (0 = off).
    pub crf: u32,
    pub audio: Option<PathBuf>,
    pub noise_scale: Option<f32>,
}

#[allow(clippy::too_many_arguments)]
pub fn generate<B: Backend>(
    be: &B,
    a: &RunArgs,
    cond: Option<&Path>,
    index: isize,
    strength: f32,
    opts: &CondOpts,
    dec: &DecoderArgs,
) -> Result<()> {
    // Fail on a bad canvas before loading anything.
    a.geometry()?;
    let (a, _) = a.enhanced(be, cond, &[])?;
    let a = &a;
    let conditions = match cond {
        Some(p) => {
            let (imgs, _) = media::read_frames(p)?;
            vec![FrameCondition {
                frames: crate::cond::condition_frames(&imgs, opts.crf)?,
                index,
                strength,
            }]
        }
        None => vec![],
    };
    let m = a.load(be, !conditions.is_empty())?;
    let ddec = dec.diffusion_decode.then(|| dec.load(be, a)).transpose()?;
    clip(be, a, &m, conditions, opts, ddec.as_ref().map(|d| (d, dec)))?;
    Ok(())
}

/// What one clip of [`clip`] was: its canvas and where the time went.
pub struct ClipReport {
    pub geometry: Geometry,
    pub audio: bool,
    pub steps: usize,
    pub stage_steps: Vec<usize>,
    pub prompt_s: f64,
    pub timings: Timings,
}

/// One clip on loaded models: the part of `generate` after the load, which `ltx serve` repeats
/// per request. Writes `<a.out>.y4m` (and `.wav`).
pub(crate) fn clip<B: Backend>(
    be: &B,
    a: &RunArgs,
    m: &Loaded<B>,
    conditions: Vec<FrameCondition>,
    opts: &CondOpts,
    ddec: Option<(
        &ltx_model::diffusion_decoder::DiffusionDecoder<B>,
        &DecoderArgs,
    )>,
) -> Result<ClipReport> {
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    let g = a.geometry_frames(false, a.predicted_frames(be, m, &ctx)?)?;
    let tokens = tokens(&g, &conditions)?;
    let schedule = a.schedule(tokens)?;
    let (scales, neg) = a.guidance(be, m)?;
    let prompt_s = t0.elapsed().as_secs_f64();
    let steps = schedule.steps();
    eprintln!("prompt encoded in {prompt_s:.2}s; {steps} steps");
    let mut extras = a.extras();
    extras.noise_scale = opts.noise_scale;
    if let Some(p) = &opts.audio {
        if a.no_audio {
            bail!("--cond-audio with --no-audio");
        }
        let ns = opts.noise_scale.unwrap_or(schedule.sigmas[0]);
        if ns >= 1.0 {
            eprintln!(
                "warning: noise scale {ns}: the audio condition is replaced by noise entirely (diffusers' semantics); pass --noise-scale < 1 or a ladder starting below 1"
            );
        }
        extras.audio_latents = Some(crate::cond::audio_latents(
            be,
            p,
            &g,
            a.model_dir.as_deref(),
            a.synthetic,
        )?);
    }
    let req = Request {
        geometry: g,
        schedule,
        seed: a.seed,
        conditions,
        audio: !a.no_audio,
        noise: None,
        guidance: Some(Guidance {
            scales,
            negative: neg.as_ref(),
        }),
        extras,
    };
    let mut t = Timings::default();
    let on_step = &mut |i, n| eprint!("\rstep {i}/{n}");
    let out = match ddec {
        None => m.pipeline.generate(be, &ctx, &req, &mut t, on_step)?,
        Some((dd, dec)) => {
            let d = m.pipeline.denoise(be, &ctx, &req, &mut t, on_step)?;
            diffusion_finish(be, m, dd, &d, dec, a.seed, &mut t)?
        }
    };
    eprintln!();
    report(&t);
    write_outputs(
        &a.out,
        &out.frames,
        g.fps,
        out.audio.as_ref(),
        out.sample_rate,
    )?;
    Ok(ClipReport {
        geometry: g,
        audio: out.audio.is_some(),
        stage_steps: vec![steps],
        steps,
        prompt_s,
        timings: t,
    })
}

/// The video through the diffusion decoder, the audio as usual.
fn diffusion_finish<B: Backend>(
    be: &B,
    m: &Loaded<B>,
    dd: &ltx_model::diffusion_decoder::DiffusionDecoder<B>,
    d: &ltx_model::pipeline::Denoised,
    dec: &DecoderArgs,
    seed: u64,
    t: &mut Timings,
) -> Result<ltx_model::pipeline::Output> {
    let t0 = std::time::Instant::now();
    let frames = crate::decode::decode_denoised(be, &m.pipeline, dd, d, &dec.options(seed))?;
    t.decode_s = t0.elapsed().as_secs_f64();
    eprintln!("\ndiffusion decode {:.2}s", t.decode_s);
    let t1 = std::time::Instant::now();
    let (audio, sample_rate) = match m.pipeline.decode_audio(be, d) {
        Some((x, r)) => (Some(x), r),
        None => (None, 0),
    };
    t.audio_s = t1.elapsed().as_secs_f64();
    Ok(ltx_model::pipeline::Output {
        frames,
        audio,
        sample_rate,
    })
}

/// A clip model over the loaded pipeline; prompts are encoded once each.
struct PipelineClips<'a, B: Backend> {
    be: &'a B,
    m: &'a Loaded<B>,
    a: &'a RunArgs,
    g: Geometry,
    overlap: usize,
    cache: Vec<(String, TextContext<B>)>,
    sample_rate: usize,
    schedule: Schedule,
    scales: GuidanceScales,
    negative: Option<TextContext<B>>,
}

impl<B: Backend> ClipModel for PipelineClips<'_, B> {
    fn generate(
        &mut self,
        prompt: &str,
        cond: Option<&Frames>,
        clip: usize,
    ) -> ltx_core::Result<Clip> {
        if !self.cache.iter().any(|(p, _)| p == prompt) {
            let ctx = self
                .m
                .text
                .encode(self.be, prompt)
                .map_err(|e| ltx_core::Error::Msg(format!("{e:#}")))?;
            self.cache.push((prompt.to_string(), ctx));
        }
        let ctx = &self
            .cache
            .iter()
            .find(|(p, _)| p == prompt)
            .expect("cached")
            .1;
        let req = Request {
            geometry: self.g,
            schedule: self.schedule.clone(),
            // strobe: LTX25_SEED + clip index.
            seed: self.a.seed + clip as u64,
            conditions: cond
                .map(|f| FrameCondition {
                    frames: f.clone(),
                    index: 0,
                    strength: 1.0,
                })
                .into_iter()
                .collect(),
            audio: !self.a.no_audio,
            noise: None,
            guidance: Some(Guidance {
                scales: self.scales.clone(),
                negative: self.negative.as_ref(),
            }),
            extras: self.a.extras(),
        };
        debug_assert!(cond.is_none_or(|f| f.t == self.overlap));
        let mut t = Timings::default();
        let out = self
            .m
            .pipeline
            .generate(self.be, ctx, &req, &mut t, &mut |_, _| {})?;
        eprint!("clip {clip}: ");
        report(&t);
        self.sample_rate = out.sample_rate;
        Ok(Clip {
            frames: out.frames,
            audio: out.audio,
        })
    }
}

/// Offline: real time for the stats, never a pacing wait.
struct NoWait(std::time::Instant);

impl Clock for NoWait {
    fn now(&mut self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
    fn sleep(&mut self, _: f64) {}
}

pub fn chain<B: Backend>(
    be: &B,
    a: &RunArgs,
    clips: usize,
    overlap: usize,
    next: &[String],
) -> Result<()> {
    let g = a.geometry()?;
    if overlap >= g.frames {
        bail!(
            "--overlap {overlap} must be shorter than the clip ({} frames)",
            g.frames
        );
    }
    if !a.no_audio && g.frames < 2 * overlap {
        bail!(
            "a {}-frame clip is shorter than two {overlap}-frame overlaps: the audio seams cannot stay in sync (use more --frames or --no-audio)",
            g.frames
        );
    }
    // diffusers enhances each call's prompt; the chain's continuation
    // conditions are frames, not images, so every clip is T2V enhancement.
    let (a, next) = a.enhanced(be, None, next)?;
    let (a, next) = (&a, &next[..]);
    let m = a.load(be, true)?;
    chain_clips(be, a, &m, clips, overlap, next)?;
    Ok(())
}

/// A chain on loaded models (the VAE encoder among them): the part of `chain` after the
/// load, which `ltx serve` repeats per request. Returns the frames written.
pub(crate) fn chain_clips<B: Backend>(
    be: &B,
    a: &RunArgs,
    m: &Loaded<B>,
    clips: usize,
    overlap: usize,
    next: &[String],
) -> Result<usize> {
    let g = a.geometry()?;
    if clips == 0 {
        bail!("a chain needs at least one clip");
    }
    if overlap >= g.frames {
        bail!(
            "--overlap {overlap} must be shorter than the clip ({} frames)",
            g.frames
        );
    }
    if !a.no_audio && g.frames < 2 * overlap {
        bail!(
            "a {}-frame clip is shorter than two {overlap}-frame overlaps: the audio seams cannot stay in sync (use more --frames or --no-audio)",
            g.frames
        );
    }
    // Continuations condition at index 0: no appended tokens.
    let schedule = a.schedule(g.video_tokens())?;
    let (scales, negative) = a.guidance(be, m)?;
    let mut model = PipelineClips {
        be,
        m,
        a,
        g,
        overlap,
        cache: vec![],
        sample_rate: 0,
        schedule,
        scales,
        negative,
    };
    let fps = g.fps.round() as usize;
    let sr = if a.synthetic {
        48_000
    } else {
        ltx_core::plan::AUDIO_SAMPLE_RATE
    };
    let mut stitcher = (!a.no_audio)
        .then(|| ClipAudioStitcher::new(sr, fps, overlap))
        .transpose()
        .context("audio stitcher")?;
    let mut chunks = Vec::new();
    let mut stats = ChainStats::default();
    let prompts: Vec<String> = std::iter::once(a.prompt.clone())
        .chain(next.iter().cloned())
        .collect();
    let mut k = 0usize;
    let done = std::cell::Cell::new(0usize);
    let cfg = ChainConfig {
        overlap_frames: overlap,
        frame_rate: g.fps as f64,
        lead_s: f64::INFINITY,
    };
    run_chain(
        &mut model,
        &mut || {
            let p = prompts[k.min(prompts.len() - 1)].clone();
            k += 1;
            p
        },
        &mut |c| {
            done.set(done.get() + 1);
            chunks.push(c)
        },
        &mut || done.get() >= clips,
        &cfg,
        &mut stats,
        &mut NoWait(std::time::Instant::now()),
        stitcher.as_mut(),
    )?;
    // One video, one soundtrack (+ the stitcher's held-back tail).
    let (h, w) = (chunks[0].frames.h, chunks[0].frames.w);
    let mut data = Vec::new();
    for c in &chunks {
        data.extend_from_slice(&c.frames.data);
    }
    let frames = Frames::new(data.len() / (h * w * 3), h, w, data);
    let mut audio: Option<Audio> = None;
    for c in &chunks {
        if let Some(x) = &c.audio {
            audio = Some(match audio {
                Some(acc) => acc.concat(x),
                None => x.clone(),
            });
        }
    }
    if let (Some(acc), Some(st)) = (audio.as_mut(), stitcher.as_mut())
        && let Some(tail) = st.flush()
    {
        *acc = acc.concat(&tail);
    }
    let new = g.frames - overlap;
    eprintln!(
        "{} clips, {} frames ({:.2} s); steady RTF {:?}",
        stats.clips,
        stats.frames_emitted,
        stats.frames_emitted as f64 / g.fps as f64,
        stats.steady_rtf(new, g.fps as f64, false)
    );
    write_outputs(
        &a.out,
        &frames,
        g.fps,
        audio.as_ref(),
        model.sample_rate.max(1),
    )?;
    Ok(frames.t)
}
