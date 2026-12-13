//! One LTX-2.5 clip: `LTX2ConditionPipeline.__call__` on any [`Backend`],
//! with guidance off (the distilled recipe strobe runs) or on
//! ([`Guidance`]: CFG against a negative prompt, STG, modality isolation and
//! the guidance rescale, per modality, the full transformer's recipe).
//!
//! The prompt arrives already encoded ([`TextContext`]: Gemma 4 + the
//! connectors live in `ltx-text`), so a chained stream encodes it once.
//! Frame conditions are VAE-encoded, normalised and either overwrite the
//! first latent frames (index 0, strobe's continuation) or are appended as
//! keyframe tokens; the denoising loop gives conditioned tokens the timestep
//! `t·(1 − mask)` and blends their `x0` back to the clean latents, as the
//! reference does. Noise comes from [`Rng`], so a seed reproduces a clip
//! here but not torch's sample for the same seed.

use crate::audio_vae::AudioVae;
use crate::connectors::TextContext;
use crate::dit::{DitInputs, LtxDit, Positions};
use crate::latent_upsampler::LatentUpsampler;
use crate::vae::{VideoVae, Vol};
use crate::vocoder::Vocoder;
use ltx_core::{
    Backend, Error, Result,
    chain::Frames,
    plan::{Condition, ConditionPlan, Geometry, PlacedCondition},
    rng::Rng,
    schedule::{Schedule, TIMESTEP_SCALE},
    stitch::Audio,
};

/// A frame condition: `frames` (any size; resized to cover the canvas and
/// centre-cropped like `preprocess_conditions`) at latent `index`.
pub struct FrameCondition {
    pub frames: Frames,
    pub index: isize,
    pub strength: f32,
}

/// `DEFAULT_NEGATIVE_PROMPT` (diffusers `pipelines/ltx2/utils.py`, from
/// LTX-2's `ltx_pipelines`), the negative prompt of the model card's full
/// recipe.
pub const DEFAULT_NEGATIVE_PROMPT: &str = "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, \
grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, \
deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, \
wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of \
field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent \
lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny \
valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, \
mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, \
off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward \
pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, \
inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts.";

/// `LTX2ConditionPipeline.__call__`'s guidance arguments. The defaults of
/// [`GuidanceScales::full`] are the pipeline's (the full / SFT transformer's
/// values); [`GuidanceScales::off`] is the distilled recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct GuidanceScales {
    /// `guidance_scale` / `audio_guidance_scale`: CFG against the negative
    /// prompt, on when either is > 1.
    pub cfg: f32,
    pub audio_cfg: f32,
    /// `stg_scale` / `audio_stg_scale`: on when either is > 0.
    pub stg: f32,
    pub audio_stg: f32,
    /// `spatio_temporal_guidance_blocks`.
    pub stg_blocks: Vec<usize>,
    /// `modality_scale` / `audio_modality_scale`: on when either is > 1.
    pub modality: f32,
    pub audio_modality: f32,
    /// `guidance_rescale` / `audio_guidance_rescale` (applied when > 0).
    pub rescale: f32,
    pub audio_rescale: f32,
}

impl GuidanceScales {
    /// The pipeline's defaults: CFG 3 / 7, STG 1 / 1 at block 28, modality
    /// 3 / 3, rescale 0.7 / 0.7.
    pub fn full() -> Self {
        Self {
            cfg: 3.0,
            audio_cfg: 7.0,
            stg: 1.0,
            audio_stg: 1.0,
            stg_blocks: vec![28],
            modality: 3.0,
            audio_modality: 3.0,
            rescale: 0.7,
            audio_rescale: 0.7,
        }
    }

    /// Unguided (CFG 1, STG 0, modality 1, no rescale).
    pub fn off() -> Self {
        Self {
            cfg: 1.0,
            audio_cfg: 1.0,
            stg: 0.0,
            audio_stg: 0.0,
            stg_blocks: vec![],
            modality: 1.0,
            audio_modality: 1.0,
            rescale: 0.0,
            audio_rescale: 0.0,
        }
    }

    pub fn do_cfg(&self) -> bool {
        self.cfg > 1.0 || self.audio_cfg > 1.0
    }
    pub fn do_stg(&self) -> bool {
        self.stg > 0.0 || self.audio_stg > 0.0
    }
    pub fn do_modality(&self) -> bool {
        self.modality > 1.0 || self.audio_modality > 1.0
    }
    /// Any term or rescale that changes the step.
    pub fn active(&self) -> bool {
        self.do_cfg()
            || self.do_stg()
            || self.do_modality()
            || self.rescale > 0.0
            || self.audio_rescale > 0.0
    }
}

/// Guidance for one request: the scales and the negative prompt's context
/// (the unconditional half of diffusers' `[negative, positive]` batch;
/// required when CFG is on).
pub struct Guidance<'a, B: Backend> {
    pub scales: GuidanceScales,
    pub negative: Option<&'a TextContext<B>>,
}

pub struct Request<'a, B: Backend> {
    pub geometry: Geometry,
    pub schedule: Schedule,
    pub seed: u64,
    pub conditions: Vec<FrameCondition>,
    /// Generate and decode the soundtrack.
    pub audio: bool,
    /// Replaces the [`Rng`] draws (parity with a reference run): the packed
    /// video noise `[tokens, in_channels]` (keyframe tokens included) and
    /// the packed audio noise `[audio_frames, audio_in_channels]`.
    pub noise: Option<(Vec<f32>, Vec<f32>)>,
    /// `None` (or scales that change nothing): the unguided loop, one DiT
    /// forward per step.
    pub guidance: Option<Guidance<'a, B>>,
    /// `motion_speed`, `noise_scale` and `audio_latents`; `Default` is the
    /// reference's defaults.
    pub extras: Extras,
}

/// Supplied audio latents (`__call__`'s `audio_latents`): normalised packed
/// rows `[frames, audio_in_channels]` (`AudioEncoder::pack_normalize` of the
/// raw `[C, L, M]` the reference takes). As in the reference they set the
/// clip's audio length and are re-noised to the noise scale
/// (`ns·noise + (1 − ns)·latents`, `_create_noised_state`).
#[derive(Debug, Clone)]
pub struct AudioLatents {
    pub packed: Vec<f32>,
    pub frames: usize,
}

/// `LTX2ConditionPipeline.__call__` arguments beyond the released recipe's.
#[derive(Debug, Clone)]
pub struct Extras {
    /// `motion_speed`: RoPE time runs at [`conditioning_frame_rate`]`(fps,
    /// motion_speed)` (video grid and keyframe coordinates); the audio
    /// length still follows the playback fps. `0.2` is the Slow-Motion-Control
    /// LoRA's 5× slow motion.
    pub motion_speed: f32,
    /// `noise_scale`: the initial noise level of every token (`None` =
    /// `sigmas[0]`, the reference's default when sigmas are passed). Fresh
    /// video noise is scaled by it, supplied audio latents re-noised to it.
    pub noise_scale: Option<f32>,
    pub audio_latents: Option<AudioLatents>,
    /// Keep the video/audio latents resident on the device for the whole
    /// denoise loop, updating them in place after each forward (the
    /// `distilled-inplace` / `full-inplace` recipes). The default loop
    /// uploads the latents and downloads the velocity every step and does
    /// the Euler update on the host. Same sampler math; the conditioned-row
    /// blend and the guidance accumulation are rearranged into `axpby`
    /// updates, so results agree to f32 rounding, not bit for bit. The one
    /// remaining host touch is the guidance rescale's standard deviations,
    /// which download the two x0 buffers when rescale is on.
    pub in_place: bool,
}

impl Default for Extras {
    fn default() -> Self {
        Self {
            motion_speed: 1.0,
            noise_scale: None,
            audio_latents: None,
            in_place: false,
        }
    }
}

/// `conditioning_frame_rate` (diffusers `pipelines/ltx2/utils.py`):
/// `frame_rate / motion_speed` (the division in f64, as Python's, then the
/// f32 torch divides the coordinates by).
pub fn conditioning_frame_rate(frame_rate: f32, motion_speed: f32) -> Result<f32> {
    if !(motion_speed > 0.0) {
        return Err(Error::Config(format!(
            "motion_speed must be positive, got {motion_speed}"
        )));
    }
    Ok((frame_rate as f64 / motion_speed as f64) as f32)
}

pub struct Output {
    pub frames: Frames,
    /// `[2, samples]` at the vocoder's output rate.
    pub audio: Option<Audio>,
    pub sample_rate: usize,
}

/// The denoising loop's result, before any decode.
pub struct Denoised {
    /// Packed video latents `[tokens, in_channels]`, appended keyframe
    /// tokens included (normalised; the decode drops the keyframe rows).
    pub latents: Vec<f32>,
    /// Packed audio latents `[audio_frames, audio_in_channels]` (normalised).
    pub audio: Vec<f32>,
    /// `(frames, height, width)` of the video latent.
    pub latent: (usize, usize, usize),
    pub base_tokens: usize,
    pub audio_frames: usize,
}

/// Per-stage wall time, seconds.
#[derive(Debug, Clone, Default)]
pub struct Timings {
    pub encode_s: f64,
    pub steps_s: Vec<f64>,
    pub decode_s: f64,
    pub audio_s: f64,
    /// The two-stage recipe's latent upsample (0 for one stage).
    pub upsample_s: f64,
}

/// The second stage of the two-stage recipe ([`Pipeline::generate_two_stage`]).
pub struct Stage2 {
    /// The sigma tail run at the full canvas (the model card's
    /// [`ltx_core::schedule::STAGE_2`]); its first sigma is the noise scale
    /// of the re-noised upsampled latents and of the carried audio.
    pub schedule: Schedule,
    /// Replaces the [`Rng`] draws of the re-noising, as [`Request::noise`]:
    /// packed video `[tokens, in_channels]` at the full canvas and packed
    /// audio `[audio_frames, audio_in_channels]`.
    pub noise: Option<(Vec<f32>, Vec<f32>)>,
}

/// A stage's starting point other than noise: normalised packed latents
/// re-noised as `ns·noise + (1 − ns)·latents` (`_create_noised_state`).
struct Init<'a> {
    video: &'a [f32],
    audio: &'a [f32],
    noise_scale: f32,
}

pub struct Pipeline<B: Backend> {
    pub dit: LtxDit<B>,
    pub vae: VideoVae<B>,
    pub audio_vae: Option<AudioVae<B>>,
    pub vocoder: Option<Vocoder<B>>,
}

/// Under `LTX_PROFILE=1` (CUDA): the stage's per-kernel table on stderr,
/// then a reset for the next stage.
fn profile_stage<B: Backend>(be: &B, stage: &str) {
    if let Some(r) = be.profile_report() {
        eprintln!("== profile: {stage}\n{r}");
    }
    be.profile_reset();
}

/// Bilinear resize (`align_corners=False`, no antialias, as
/// `F.interpolate`) to cover `w × h`, then centre crop, into `[3, F, h, w]`
/// in `[-1, 1]` (`pixels / 127.5 − 1`).
pub fn condition_pixels(f: &Frames, w: usize, h: usize, keep: usize) -> Vec<f32> {
    let scale = (h as f64 / f.h as f64).max(w as f64 / f.w as f64);
    let (nh, nw) = (
        (f.h as f64 * scale).ceil() as usize,
        (f.w as f64 * scale).ceil() as usize,
    );
    let (top, left) = ((nh - h) / 2, (nw - w) / 2);
    let src_coord = |o: usize, n: usize, s: usize| {
        // align_corners=False: x_src = (x + 0.5)·(s/n) − 0.5, clamped at 0.
        let x = ((o as f64 + 0.5) * (s as f64 / n as f64) - 0.5).max(0.0);
        let x0 = (x.floor() as usize).min(s - 1);
        let x1 = (x0 + 1).min(s - 1);
        (x0, x1, (x - x0 as f64) as f32)
    };
    let mut out = vec![0f32; 3 * keep * h * w];
    for t in 0..keep {
        let fr = f.frame(t);
        for y in 0..h {
            let (y0, y1, wy) = src_coord(y + top, nh, f.h);
            for x in 0..w {
                let (x0, x1, wx) = src_coord(x + left, nw, f.w);
                for c in 0..3 {
                    let p = |yy: usize, xx: usize| fr[(yy * f.w + xx) * 3 + c] as f32;
                    let top_v = p(y0, x0) * (1.0 - wx) + p(y0, x1) * wx;
                    let bot_v = p(y1, x0) * (1.0 - wx) + p(y1, x1) * wx;
                    let v = top_v * (1.0 - wy) + bot_v * wy;
                    out[((c * keep + t) * h + y) * w + x] = v / 127.5 - 1.0;
                }
            }
        }
    }
    out
}

/// `_prepare_keyframe_coords`: an appended condition's patch boundaries
/// (`[3][rows][2]`), placed at its pixel frame without the causal shift; a
/// single-pixel-frame keyframe spans one pixel timestep.
pub fn keyframe_coords(
    c: &PlacedCondition,
    lh: usize,
    lw: usize,
    scale: [usize; 3],
    fps: f32,
) -> Vec<f32> {
    let n = c.latent_frames * lh * lw;
    let mut out = vec![0f32; 6 * n];
    for f in 0..c.latent_frames {
        for y in 0..lh {
            for x in 0..lw {
                let r = (f * lh + y) * lw + x;
                let starts = [f, y, x];
                for d in 0..3 {
                    let (mut s, mut e) = (
                        (starts[d] * scale[d]) as f32,
                        ((starts[d] + 1) * scale[d]) as f32,
                    );
                    if d == 0 {
                        s += c.pixel_frame_idx as f32;
                        e = if c.pixel_frames == 1 {
                            s + 1.0
                        } else {
                            e + c.pixel_frame_idx as f32
                        };
                        s /= fps;
                        e /= fps;
                    }
                    out[(d * n + r) * 2] = s;
                    out[(d * n + r) * 2 + 1] = e;
                }
            }
        }
    }
    out
}

/// Two `[3][rows][2]` coordinate sets as one (rows of `a`, then `b`).
pub fn concat_coords(a: &[f32], b: &[f32]) -> Vec<f32> {
    let (na, nb) = (a.len() / 6, b.len() / 6);
    let mut out = Vec::with_capacity(a.len() + b.len());
    for d in 0..3 {
        out.extend_from_slice(&a[d * na * 2..(d + 1) * na * 2]);
        out.extend_from_slice(&b[d * nb * 2..(d + 1) * nb * 2]);
    }
    out
}

/// `rescale_noise_cfg`: `g ← r·g·(std(pos) / std(g)) + (1 − r)·g`, the
/// standard deviations (unbiased, as `torch.std`) over the whole tensor.
pub fn rescale_cfg(g: &mut [f32], pos: &[f32], r: f32) {
    let std = |v: &[f32]| {
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt()
    };
    let ratio = (std(pos) / std(g)) as f32;
    for x in g.iter_mut() {
        *x = r * (*x * ratio) + (1.0 - r) * *x;
    }
}

/// The multiplier [`rescale_cfg`] applies: `r·(std(pos) / std(g)) + (1 − r)`.
fn rescale_factor(g: &[f32], pos: &[f32], r: f32) -> f32 {
    let std = |v: &[f32]| {
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt()
    };
    let ratio = (std(pos) / std(g)) as f32;
    r * ratio + (1.0 - r)
}

/// The denoise loop's tail, shared by the host and in-place loops: the
/// `LTX_DUMP` write (when armed) and the [`Denoised`] result.
#[allow(clippy::too_many_arguments)]
fn denoised_out(
    dump_path: Option<&std::path::Path>,
    mut dump: Vec<(String, Vec<usize>, Vec<f32>)>,
    x: Vec<f32>,
    xa: Vec<f32>,
    latent: (usize, usize, usize),
    base_tokens: usize,
    audio_frames: usize,
    g: &Geometry,
    shape: (usize, usize, usize),
    sigmas: &[f32],
) -> Result<Denoised> {
    let (lf, lh, lw) = latent;
    let (n, lc, la) = shape;
    if let Some(p) = dump_path {
        dump.push(("final_video".into(), vec![n, lc], x.clone()));
        dump.push(("final_audio".into(), vec![audio_frames, la], xa.clone()));
        let tensors: Vec<ltx_core::export::Tensor> = dump
            .into_iter()
            .map(|(k, sh, v)| {
                (
                    k,
                    safetensors::Dtype::F32,
                    sh,
                    ltx_core::export::f32_bytes(&v),
                )
            })
            .collect();
        let meta = [
            ("latent".to_string(), format!("{lf},{lh},{lw}")),
            ("fps".to_string(), g.fps.to_string()),
            ("frames".to_string(), g.frames.to_string()),
            ("width".to_string(), g.width.to_string()),
            ("height".to_string(), g.height.to_string()),
            ("audio_frames".to_string(), audio_frames.to_string()),
            ("sigmas".to_string(), format!("{sigmas:?}")),
        ]
        .into_iter()
        .collect();
        ltx_core::export::write(p, &tensors, meta)?;
    }
    Ok(Denoised {
        latents: x,
        audio: xa,
        latent,
        base_tokens,
        audio_frames,
    })
}

/// Decoded `[3, F, H, W]` in `[-1, 1]` → u8 frames (`(x/2 + 0.5)` clamped,
/// `·255 + 0.5` truncated, as strobe's `to_uint8_frames`).
pub fn to_frames(x: &[f32], f: usize, h: usize, w: usize) -> Frames {
    use rayon::prelude::*;
    // Frame-parallel: single-threaded, 145 M values took ~0.25 s of a 832×480×121 decode.
    let px = h * w;
    let mut data = vec![0u8; f * px * 3];
    data.par_chunks_mut(px * 3).enumerate().for_each(|(t, fr)| {
        for c in 0..3 {
            let src = &x[(c * f + t) * px..][..px];
            for (i, v) in src.iter().enumerate() {
                let v = (v * 0.5 + 0.5).clamp(0.0, 1.0);
                fr[i * 3 + c] = (v * 255.0 + 0.5) as u8;
            }
        }
    });
    Frames::new(f, h, w, data)
}

/// The stage-1 canvas of the two-stage recipe: half the width and height,
/// which must stay multiples of 32 (`LTX2LatentUpsamplePipeline.check_inputs`
/// and the VAE's compression), so the final canvas is a multiple of 64.
pub fn two_stage_half(g: &Geometry) -> Result<Geometry> {
    if g.width % 64 != 0 || g.height % 64 != 0 {
        return Err(Error::Geometry(format!(
            "{}x{}: the two-stage recipe runs stage 1 at half the canvas, so width and height must be multiples of 64",
            g.width, g.height
        )));
    }
    Geometry::new(g.width / 2, g.height / 2, g.frames, g.fps)
}

impl<B: Backend> Pipeline<B> {
    /// One clip. `on_step(i, n)` is called after each denoising step.
    pub fn generate(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        req: &Request<'_, B>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Output> {
        be.profile_reset();
        let d = self.denoise(be, ctx, req, timings, on_step)?;
        profile_stage(be, "denoise");
        self.finish(be, &d, req.audio, timings)
    }

    /// Conditions, initial state and the denoising loop (`prepare_latents`
    /// through the scheduler steps of `__call__`).
    pub fn denoise(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        req: &Request<'_, B>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        let mut rng = Rng::new(req.seed);
        self.denoise_from(be, ctx, req, &mut rng, None, timings, on_step)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_from(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        req: &Request<'_, B>,
        rng: &mut Rng,
        init: Option<&Init<'_>>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        let g = &req.geometry;
        if init.is_some() && !req.conditions.is_empty() {
            return Err(Error::Config(
                "frame conditions with supplied latents are not ported".into(),
            ));
        }
        let cfg = &self.dit.cfg;
        let lc = cfg.in_channels;
        if self.vae.cfg.latent_channels != lc {
            return Err(Error::Config(format!(
                "VAE latent {} vs DiT in_channels {lc}",
                self.vae.cfg.latent_channels
            )));
        }
        let (lf, lh, lw) = (
            (g.frames - 1) / self.vae.cfg.temporal_ratio() + 1,
            g.height / self.vae.cfg.spatial_ratio(),
            g.width / self.vae.cfg.spatial_ratio(),
        );
        let per_frame = lh * lw;
        let plan = ConditionPlan::new(
            g,
            &req.conditions
                .iter()
                .map(|c| Condition {
                    frames: c.frames.t,
                    index: c.index,
                    strength: c.strength,
                })
                .collect::<Vec<_>>(),
        )?;
        if plan.base_tokens != lf * per_frame {
            return Err(Error::Geometry(
                "the VAE's compression is not LTX's 8×32×32".into(),
            ));
        }
        let n = plan.tokens();
        let ex = &req.extras;
        let cfps = conditioning_frame_rate(g.fps, ex.motion_speed)?;
        if init.is_some() && (ex.audio_latents.is_some() || ex.noise_scale.is_some()) {
            return Err(Error::Config(
                "audio latents / a noise scale with the two-stage recipe are not ported".into(),
            ));
        }
        // The audio length: the supplied latents' (the reference infers it
        // from their shape), else the clip's.
        let na = ex
            .audio_latents
            .as_ref()
            .map_or(g.audio_frames(), |a| a.frames);

        // 1. Conditions: encode, normalise, pack `[tokens, lc]`.
        let t0 = std::time::Instant::now();
        let mut clean = vec![0f32; n * lc];
        let mut placed = plan.conditions.iter();
        for c in &req.conditions {
            let idx = if c.index < 0 {
                c.index.rem_euclid(lf as isize) as usize
            } else {
                c.index as usize
            };
            if idx >= lf {
                continue;
            }
            let p = placed.next().expect("one placement per kept condition");
            let px = condition_pixels(&c.frames, g.width, g.height, p.pixel_frames);
            let x = Vol {
                buf: be.upload(&px),
                c: 3,
                t: p.pixel_frames,
                h: g.height,
                w: g.width,
            };
            let z = self.vae.encode(be, &x)?;
            let inner = z.t * z.h * z.w;
            self.vae.normalize(be, &z.buf, inner);
            let rows = be.alloc(inner * lc);
            be.patchify(&z.buf, lc, z.t, z.h, z.w, (1, 1, 1), &rows, 0);
            let rows = be.download(&rows);
            clean[p.token_offset * lc..(p.token_offset + p.tokens) * lc]
                .copy_from_slice(&rows[..p.tokens * lc]);
        }
        timings.encode_s = t0.elapsed().as_secs_f64();

        // 2. Initial state: `noise·(1 − m)·σ0 + clean·(1 − (1 − m)·σ0)`.
        let sigma0 = ex.noise_scale.unwrap_or(req.schedule.sigmas[0]);
        let (noise, audio_noise) = match &req.noise {
            Some((v, a)) => {
                if v.len() != n * lc || a.len() != na * cfg.audio_in_channels {
                    return Err(Error::Config("supplied noise has the wrong shape".into()));
                }
                (v.clone(), a.clone())
            }
            None => (rng.normal(n * lc), rng.normal(na * cfg.audio_in_channels)),
        };
        let la = cfg.audio_in_channels;
        let (mut x, mut xa): (Vec<f32>, Vec<f32>) = match init {
            None => (
                (0..n * lc)
                    .map(|i| {
                        let s = (1.0 - plan.mask[i / lc]) * sigma0;
                        noise[i] * s + clean[i] * (1.0 - s)
                    })
                    .collect(),
                // The audio starts from the raw draw, not scaled by σ0:
                // diffusers' `prepare_audio_latents` applies `noise_scale`
                // only to supplied audio latents (`_create_noised_state`),
                // never to fresh noise.
                match &ex.audio_latents {
                    None => audio_noise,
                    Some(al) => {
                        if al.packed.len() != na * la {
                            return Err(Error::Config(
                                "supplied audio latents have the wrong shape".into(),
                            ));
                        }
                        audio_noise
                            .iter()
                            .zip(&al.packed)
                            .map(|(z, l)| sigma0 * z + (1.0 - sigma0) * l)
                            .collect()
                    }
                },
            ),
            Some(it) => {
                if it.video.len() != n * lc || it.audio.len() != na * la {
                    return Err(Error::Config(
                        "supplied latents have the wrong shape".into(),
                    ));
                }
                let ns = it.noise_scale;
                let mix = |z: &[f32], l: &[f32]| -> Vec<f32> {
                    z.iter()
                        .zip(l)
                        .map(|(z, l)| ns * z + (1.0 - ns) * l)
                        .collect()
                };
                (mix(&noise, it.video), mix(&audio_noise, it.audio))
            }
        };

        // 3. Positions: the base grid, then any keyframe tokens.
        // RoPE time at the conditioning frame rate (`fps / motion_speed`).
        let mut coords = cfg.video_coords(lf, lh, lw, cfps);
        for p in plan.conditions.iter().filter(|p| p.latent_index > 0) {
            coords = concat_coords(
                &coords,
                &keyframe_coords(p, lh, lw, cfg.vae_scale_factors, cfps),
            );
        }
        let pos = self.dit.positions(be, &coords, &cfg.audio_coords(na));

        // 4. Denoise. `LTX_DUMP=<file.safetensors>` (diagnostic, leaves the
        // clip alone) writes step 0's DiT inputs and outputs and the final
        // latents, for a reference run on the same weights.
        let dump_path = std::env::var_os("LTX_DUMP").map(std::path::PathBuf::from);
        let mut dump: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        if dump_path.is_some() {
            let (cv, ca) = (be.download(&ctx.video), be.download(&ctx.audio));
            let (dv, da) = (cv.len() / ctx.seq_len, ca.len() / ctx.seq_len);
            dump.push((
                "ctx_video".into(),
                vec![ctx.seq_len, dv],
                cv[..ctx.seq_len * dv].to_vec(),
            ));
            dump.push((
                "ctx_audio".into(),
                vec![ctx.seq_len, da],
                ca[..ctx.seq_len * da].to_vec(),
            ));
        }
        // 4. Denoise.
        let guidance = req.guidance.as_ref().filter(|g| g.scales.active());
        if let Some(g) = guidance {
            if g.scales.do_cfg() && g.negative.is_none() {
                return Err(Error::Config(
                    "CFG needs the negative prompt's context".into(),
                ));
            }
            if g.scales.do_stg() && g.scales.stg_blocks.is_empty() {
                return Err(Error::Config(
                    "STG needs spatio-temporal guidance blocks".into(),
                ));
            }
            if let Some(&b) = g.scales.stg_blocks.iter().find(|&&b| b >= cfg.layers) {
                return Err(Error::Config(format!(
                    "STG block {b} of a {}-block DiT",
                    cfg.layers
                )));
            }
        }
        if ex.in_place {
            let (x, xa) = self.denoise_resident(
                be,
                ctx,
                req,
                &plan,
                &pos,
                &clean,
                x,
                xa,
                guidance,
                dump_path.is_some(),
                &mut dump,
                timings,
                on_step,
            );
            return Ok(denoised_out(
                dump_path.as_deref(),
                dump,
                x,
                xa,
                (lf, lh, lw),
                plan.base_tokens,
                na,
                g,
                (n, lc, la),
                &req.schedule.sigmas,
            )?);
        }
        let steps = req.schedule.steps();
        for i in 0..steps {
            let ts = std::time::Instant::now();
            let (s, s_next) = req.schedule.step(i);
            let t = s * TIMESTEP_SCALE;
            let tv = plan.timesteps(t);
            let (v_buf, a_buf) = (be.upload(&x), be.upload(&xa));
            let forward = |c: &TextContext<B>, isolate: bool, stg: &[usize]| {
                let (vv, va) = self.dit.forward(
                    be,
                    &DitInputs {
                        video: &v_buf,
                        audio: &a_buf,
                        ctx_video: &c.video,
                        ctx_audio: &c.audio,
                        text_rows: c.seq_len,
                        audio_text_rows: c.seq_len,
                        video_timestep: &tv,
                        audio_timestep: &[t],
                        sigma: t,
                        audio_sigma: t,
                        use_cross_timestep: true,
                        isolate_modalities: isolate,
                        keyframes: None,
                        stg_blocks: stg,
                        pos: &pos,
                    },
                );
                (be.download(&vv), be.download(&va))
            };
            let (vv, va) = forward(ctx, false, &[]);
            if dump_path.is_some() && i == 0 {
                dump.push(("x0_video".into(), vec![n, lc], x.clone()));
                dump.push(("x0_audio".into(), vec![na, la], xa.clone()));
                dump.push(("v0_video".into(), vec![n, lc], vv[..n * lc].to_vec()));
                dump.push(("v0_audio".into(), vec![na, la], va[..na * la].to_vec()));
                dump.push(("t0_video".into(), vec![n], tv.clone()));
            }
            if let Some(g) = guidance {
                let gs = &g.scales;
                // Everything in x0 space (`convert_velocity_to_x0`), as the
                // reference: deltas `(scale − 1)·(cond − uncond)` for CFG and
                // modality, `scale·(cond − perturbed)` for STG.
                let x0 = |x: &[f32], v: &[f32]| {
                    x.iter()
                        .zip(v)
                        .map(|(xj, vj)| xj - vj * s)
                        .collect::<Vec<f32>>()
                };
                let mut gv = x0(&x, &vv[..n * lc]);
                let mut ga = x0(&xa, &va[..na * la]);
                let (pv, pa) = (gv.clone(), ga.clone());
                let mut terms: Vec<(Vec<f32>, Vec<f32>, f32, f32)> = Vec::new();
                if gs.do_cfg() {
                    let (uv, ua) = forward(g.negative.expect("checked"), false, &[]);
                    terms.push((
                        x0(&x, &uv[..n * lc]),
                        x0(&xa, &ua[..na * la]),
                        gs.cfg - 1.0,
                        gs.audio_cfg - 1.0,
                    ));
                }
                if gs.do_stg() {
                    let (sv, sa) = forward(ctx, false, &gs.stg_blocks);
                    terms.push((
                        x0(&x, &sv[..n * lc]),
                        x0(&xa, &sa[..na * la]),
                        gs.stg,
                        gs.audio_stg,
                    ));
                }
                if gs.do_modality() {
                    let (mv, ma) = forward(ctx, true, &[]);
                    terms.push((
                        x0(&x, &mv[..n * lc]),
                        x0(&xa, &ma[..na * la]),
                        gs.modality - 1.0,
                        gs.audio_modality - 1.0,
                    ));
                }
                for (uv, ua, kv, ka) in &terms {
                    for ((o, p), u) in gv.iter_mut().zip(&pv).zip(uv) {
                        *o += kv * (p - u);
                    }
                    for ((o, p), u) in ga.iter_mut().zip(&pa).zip(ua) {
                        *o += ka * (p - u);
                    }
                }
                if gs.rescale > 0.0 {
                    rescale_cfg(&mut gv, &pv, gs.rescale);
                }
                if gs.audio_rescale > 0.0 {
                    rescale_cfg(&mut ga, &pa, gs.audio_rescale);
                }
                // The conditioning blend in x0 space, back to velocities,
                // Euler to σ'.
                for r in 0..n {
                    let m = plan.mask[r];
                    for j in r * lc..(r + 1) * lc {
                        let x0 = gv[j] * (1.0 - m) + clean[j] * m;
                        let v = (x[j] - x0) / s;
                        x[j] += (s_next - s) * v;
                    }
                }
                for (xj, x0) in xa.iter_mut().zip(&ga) {
                    let v = (*xj - x0) / s;
                    *xj += (s_next - s) * v;
                }
                timings.steps_s.push(ts.elapsed().as_secs_f64());
                on_step(i + 1, steps);
                continue;
            }
            // x0 = x − σ·v, blended to the clean latents on conditioned rows;
            // back to a velocity, then Euler to σ'.
            for r in 0..n {
                let m = plan.mask[r];
                for j in r * lc..(r + 1) * lc {
                    let x0 = (x[j] - s * vv[j]) * (1.0 - m) + clean[j] * m;
                    let v = (x[j] - x0) / s;
                    x[j] += (s_next - s) * v;
                }
            }
            for (xj, vj) in xa.iter_mut().zip(&va[..na * la]) {
                *xj += (s_next - s) * vj;
            }
            timings.steps_s.push(ts.elapsed().as_secs_f64());
            on_step(i + 1, steps);
        }

        Ok(denoised_out(
            dump_path.as_deref(),
            dump,
            x,
            xa,
            (lf, lh, lw),
            plan.base_tokens,
            na,
            g,
            (n, lc, la),
            &req.schedule.sigmas,
        )?)
    }

    /// The in-place variant of the denoise loop ([`Extras::in_place`]): the
    /// latents are uploaded once, every forward reads the resident buffers
    /// and the Euler update lands back in them via `axpby`; one download at
    /// the end. Returns the final packed video/audio latents.
    #[allow(clippy::too_many_arguments)]
    fn denoise_resident(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        req: &Request<'_, B>,
        plan: &ConditionPlan,
        pos: &Positions<B>,
        clean: &[f32],
        x: Vec<f32>,
        xa: Vec<f32>,
        guidance: Option<&Guidance<'_, B>>,
        dump: bool,
        dump_out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.dit.cfg;
        let (lc, la) = (cfg.in_channels, cfg.audio_in_channels);
        let n = plan.tokens();
        let na = xa.len() / la;
        let (nv, nau) = (n * lc, na * la);
        let v_buf = be.upload(&x);
        let a_buf = be.upload(&xa);
        // Conditioned rows grouped into runs of equal mask: the blend
        // correction is one pair of `axpby`s per run.
        let mut runs: Vec<(usize, usize, f32)> = Vec::new();
        for (r, &m) in plan.mask.iter().enumerate() {
            if m == 0.0 {
                continue;
            }
            match runs.last_mut() {
                Some((_, end, last)) if *end == r && *last == m => *end = r + 1,
                _ => runs.push((r, r + 1, m)),
            }
        }
        let clean_buf = (!runs.is_empty()).then(|| be.upload(clean));
        // Guidance scratch: guided x0, the conditional x0 it is measured
        // against, and one term's x0.
        let scratch = guidance.map(|_| {
            (
                be.alloc(nv),
                be.alloc(nau),
                be.alloc(nv),
                be.alloc(nau),
                be.alloc(nv),
                be.alloc(nau),
            )
        });
        let steps = req.schedule.steps();
        for i in 0..steps {
            let ts = std::time::Instant::now();
            let (s, s_next) = req.schedule.step(i);
            let dt = s_next - s;
            let t = s * TIMESTEP_SCALE;
            let tv = plan.timesteps(t);
            let forward = |c: &TextContext<B>, isolate: bool, stg: &[usize]| {
                self.dit.forward(
                    be,
                    &DitInputs {
                        video: &v_buf,
                        audio: &a_buf,
                        ctx_video: &c.video,
                        ctx_audio: &c.audio,
                        text_rows: c.seq_len,
                        audio_text_rows: c.seq_len,
                        video_timestep: &tv,
                        audio_timestep: &[t],
                        sigma: t,
                        audio_sigma: t,
                        use_cross_timestep: true,
                        isolate_modalities: isolate,
                        keyframes: None,
                        stg_blocks: stg,
                        pos,
                    },
                )
            };
            let (vv, va) = forward(ctx, false, &[]);
            if dump && i == 0 {
                dump_out.push((
                    "x0_video".into(),
                    vec![n, lc],
                    be.download(&v_buf)[..nv].to_vec(),
                ));
                dump_out.push((
                    "x0_audio".into(),
                    vec![na, la],
                    be.download(&a_buf)[..nau].to_vec(),
                ));
                dump_out.push((
                    "v0_video".into(),
                    vec![n, lc],
                    be.download(&vv)[..nv].to_vec(),
                ));
                dump_out.push((
                    "v0_audio".into(),
                    vec![na, la],
                    be.download(&va)[..nau].to_vec(),
                ));
                dump_out.push(("t0_video".into(), vec![n], tv.clone()));
            }
            match (guidance, &scratch) {
                (Some(g), Some((gv, ga, pv, pa, tmp_v, tmp_a))) => {
                    let gs = &g.scales;
                    // Guided x0 on the device, as the host loop: deltas
                    // `(scale − 1)·(cond − uncond)` for CFG and modality,
                    // `scale·(cond − perturbed)` for STG.
                    be.copy(&v_buf, 0, gv, 0, nv);
                    be.axpby(gv, 0, 1.0, &vv, 0, -s, nv);
                    be.copy(&a_buf, 0, ga, 0, nau);
                    be.axpby(ga, 0, 1.0, &va, 0, -s, nau);
                    be.copy(gv, 0, pv, 0, nv);
                    be.copy(ga, 0, pa, 0, nau);
                    let term = |uv: &B::Buf, ua: &B::Buf, kv: f32, ka: f32| {
                        be.copy(&v_buf, 0, tmp_v, 0, nv);
                        be.axpby(tmp_v, 0, 1.0, uv, 0, -s, nv);
                        be.axpby(gv, 0, 1.0, pv, 0, kv, nv);
                        be.axpby(gv, 0, 1.0, tmp_v, 0, -kv, nv);
                        be.copy(&a_buf, 0, tmp_a, 0, nau);
                        be.axpby(tmp_a, 0, 1.0, ua, 0, -s, nau);
                        be.axpby(ga, 0, 1.0, pa, 0, ka, nau);
                        be.axpby(ga, 0, 1.0, tmp_a, 0, -ka, nau);
                    };
                    if gs.do_cfg() {
                        let (uv, ua) = forward(g.negative.expect("checked"), false, &[]);
                        term(&uv, &ua, gs.cfg - 1.0, gs.audio_cfg - 1.0);
                    }
                    if gs.do_stg() {
                        let (sv, sa) = forward(ctx, false, &gs.stg_blocks);
                        term(&sv, &sa, gs.stg, gs.audio_stg);
                    }
                    if gs.do_modality() {
                        let (mv, ma) = forward(ctx, true, &[]);
                        term(&mv, &ma, gs.modality - 1.0, gs.audio_modality - 1.0);
                    }
                    // The rescale's standard deviations are the one host
                    // touch left in this loop (no device reduction op).
                    if gs.rescale > 0.0 {
                        let scale = rescale_factor(
                            &be.download(gv)[..nv],
                            &be.download(pv)[..nv],
                            gs.rescale,
                        );
                        be.axpby(gv, 0, scale, pv, 0, 0.0, nv);
                    }
                    if gs.audio_rescale > 0.0 {
                        let scale = rescale_factor(
                            &be.download(ga)[..nau],
                            &be.download(pa)[..nau],
                            gs.audio_rescale,
                        );
                        be.axpby(ga, 0, scale, pa, 0, 0.0, nau);
                    }
                    // Euler through the guided x0, with the conditioning
                    // blend folded in: unconditioned rows take
                    // `x·(1 + dt/σ) − (dt/σ)·x0`; a row with mask m needs
                    // a further `(dt·m/σ)·(x0 − clean)`.
                    let k = dt / s;
                    be.axpby(&v_buf, 0, 1.0 + k, gv, 0, -k, nv);
                    if let Some(clean_buf) = &clean_buf {
                        for &(r0, r1, m) in &runs {
                            let (off, len) = (r0 * lc, (r1 - r0) * lc);
                            be.axpby(&v_buf, off, 1.0, gv, off, k * m, len);
                            be.axpby(&v_buf, off, 1.0, clean_buf, off, -k * m, len);
                        }
                    }
                    be.axpby(&a_buf, 0, 1.0 + k, ga, 0, -k, nau);
                }
                _ => {
                    // `x += dt·v`, then the conditioned rows' correction:
                    // the host loop's blend is, rearranged,
                    // `x + dt·v + (dt·m/σ)·(x − σ·v − clean)`, and with
                    // the base step already applied `x − σ·v` is
                    // `x_base − σ'·v`.
                    be.axpby(&v_buf, 0, 1.0, &vv, 0, dt, nv);
                    if let Some(clean_buf) = &clean_buf {
                        for &(r0, r1, m) in &runs {
                            let (off, len) = (r0 * lc, (r1 - r0) * lc);
                            let k = dt * m / s;
                            be.axpby(&v_buf, off, 1.0 + k, &vv, off, -k * s_next, len);
                            be.axpby(&v_buf, off, 1.0, clean_buf, off, -k, len);
                        }
                    }
                    be.axpby(&a_buf, 0, 1.0, &va, 0, dt, nau);
                }
            }
            timings.steps_s.push(ts.elapsed().as_secs_f64());
            on_step(i + 1, steps);
        }
        (
            be.download(&v_buf)[..nv].to_vec(),
            be.download(&a_buf)[..nau].to_vec(),
        )
    }

    /// The model card's two-stage recipe as strobe runs it (`ltx25_eval.py`
    /// arm `two_stage`): stage 1 at half the canvas (`req.geometry` is the
    /// final one; both halves stay multiples of 32) with `req.schedule`,
    /// the latents denormalised, upsampled ×2 by `up` (no AdaIN, no tone
    /// map: `LTX2LatentUpsamplePipeline`'s defaults) and normalised again,
    /// then stage 2 at the full canvas from those latents and stage 1's
    /// audio latents, both re-noised to `stage2.schedule`'s first sigma
    /// (`noise_scale = sigmas[0]`) and denoised again. Unconditioned only.
    /// One [`Rng`] (seeded with `req.seed`) serves both stages in the
    /// reference's draw order: stage 1 video, audio; stage 2 video, audio.
    pub fn denoise_two_stage(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        up: &LatentUpsampler<B>,
        req: &Request<'_, B>,
        stage2: &Stage2,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        let opts = crate::pipeline_upsample::UpsampleOptions::default();
        self.denoise_two_stage_with(be, ctx, up, req, stage2, &opts, timings, on_step)
    }

    /// [`Pipeline::denoise_two_stage`] with the latent-upsample pipeline's
    /// AdaIN / tone-map options ([`crate::pipeline_upsample`]) applied to
    /// the upsampled latents.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_two_stage_with(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        up: &LatentUpsampler<B>,
        req: &Request<'_, B>,
        stage2: &Stage2,
        opts: &crate::pipeline_upsample::UpsampleOptions,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Denoised> {
        let g = &req.geometry;
        let half = two_stage_half(g)?;
        if !req.conditions.is_empty() {
            return Err(Error::Config(
                "the two-stage recipe takes no frame conditions here".into(),
            ));
        }
        let lc = self.dit.cfg.in_channels;
        if up.cfg.in_channels != lc {
            return Err(Error::Config(format!(
                "latent upsampler has {} channels, the DiT {lc}",
                up.cfg.in_channels
            )));
        }
        let total = req.schedule.steps() + stage2.schedule.steps();
        let mut rng = Rng::new(req.seed);
        let r1 = Request {
            geometry: half,
            schedule: req.schedule.clone(),
            seed: req.seed,
            conditions: Vec::new(),
            audio: req.audio,
            noise: req.noise.clone(),
            guidance: req.guidance.as_ref().map(|g| Guidance {
                scales: g.scales.clone(),
                negative: g.negative,
            }),
            extras: Extras {
                motion_speed: req.extras.motion_speed,
                in_place: req.extras.in_place,
                ..Extras::default()
            },
        };
        if req.extras.audio_latents.is_some() || req.extras.noise_scale.is_some() {
            return Err(Error::Config(
                "the two-stage recipe takes no audio latents or noise scale here".into(),
            ));
        }
        let d1 = self.denoise_from(be, ctx, &r1, &mut rng, None, timings, &mut |i, _| {
            on_step(i, total)
        })?;

        let tu = std::time::Instant::now();
        let video = self.upsample_latents_with(be, up, &d1, opts)?;
        timings.upsample_s = tu.elapsed().as_secs_f64();

        let s1 = req.schedule.steps();
        let r2 = Request {
            geometry: *g,
            schedule: stage2.schedule.clone(),
            seed: req.seed,
            conditions: Vec::new(),
            audio: req.audio,
            noise: stage2.noise.clone(),
            guidance: req.guidance.as_ref().map(|g| Guidance {
                scales: g.scales.clone(),
                negative: g.negative,
            }),
            extras: Extras {
                motion_speed: req.extras.motion_speed,
                in_place: req.extras.in_place,
                ..Extras::default()
            },
        };
        // Stage 1's audio latents go through `_denormalize_audio_latents`
        // (output_type "latent") and `_normalize_audio_latents` (stage 2's
        // `prepare_audio_latents`) with the same statistics: carried as is.
        let init = Init {
            video: &video,
            audio: &d1.audio,
            noise_scale: stage2.schedule.sigmas[0],
        };
        self.denoise_from(be, ctx, &r2, &mut rng, Some(&init), timings, &mut |i, _| {
            on_step(s1 + i, total)
        })
    }

    /// Stage 1's normalised packed latents → denormalised `[c, F, H, W]` →
    /// the upsampler → normalised packed `[F·2H·2W, c]`.
    pub fn upsample_latents(
        &self,
        be: &B,
        up: &LatentUpsampler<B>,
        d: &Denoised,
    ) -> Result<Vec<f32>> {
        self.upsample_latents_with(
            be,
            up,
            d,
            &crate::pipeline_upsample::UpsampleOptions::default(),
        )
    }

    /// [`Pipeline::upsample_latents`] with AdaIN / tone map after the
    /// upsampler (on the denormalised latents, as diffusers applies them).
    pub fn upsample_latents_with(
        &self,
        be: &B,
        up: &LatentUpsampler<B>,
        d: &Denoised,
        opts: &crate::pipeline_upsample::UpsampleOptions,
    ) -> Result<Vec<f32>> {
        let lc = self.dit.cfg.in_channels;
        let (lf, lh, lw) = d.latent;
        let rows = be.upload(&d.latents[..d.base_tokens * lc]);
        let z = be.alloc(lc * d.base_tokens);
        be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
        self.vae.denormalize(be, &z, d.base_tokens);
        let y = crate::pipeline_upsample::upsample(
            be,
            up,
            &Vol {
                buf: z,
                c: lc,
                t: lf,
                h: lh,
                w: lw,
            },
            opts,
        )?;
        let inner = y.t * y.h * y.w;
        self.vae.normalize(be, &y.buf, inner);
        let packed = be.alloc(inner * lc);
        be.patchify(&y.buf, lc, y.t, y.h, y.w, (1, 1, 1), &packed, 0);
        Ok(be.download(&packed)[..inner * lc].to_vec())
    }

    /// [`Pipeline::denoise_two_stage`], then the decodes at the full canvas.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_two_stage(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        up: &LatentUpsampler<B>,
        req: &Request<'_, B>,
        stage2: &Stage2,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Output> {
        let d = self.denoise_two_stage(be, ctx, up, req, stage2, timings, on_step)?;
        self.finish(be, &d, req.audio, timings)
    }

    /// [`Pipeline::generate_two_stage`] with AdaIN / tone-map options.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_two_stage_with(
        &self,
        be: &B,
        ctx: &TextContext<B>,
        up: &LatentUpsampler<B>,
        req: &Request<'_, B>,
        stage2: &Stage2,
        opts: &crate::pipeline_upsample::UpsampleOptions,
        timings: &mut Timings,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Output> {
        let d = self.denoise_two_stage_with(be, ctx, up, req, stage2, opts, timings, on_step)?;
        self.finish(be, &d, req.audio, timings)
    }

    fn finish(&self, be: &B, d: &Denoised, audio: bool, timings: &mut Timings) -> Result<Output> {
        let td = std::time::Instant::now();
        let px = self.decode_video(be, d)?;
        let frames = to_frames(&be.download(&px.buf), px.t, px.h, px.w);
        timings.decode_s = td.elapsed().as_secs_f64();
        profile_stage(be, "video decode");
        let ta = std::time::Instant::now();
        let (audio, sample_rate) = match audio {
            true => match self.decode_audio(be, d) {
                Some((a, r)) => (Some(a), r),
                None => (None, 0),
            },
            false => (None, 0),
        };
        timings.audio_s = ta.elapsed().as_secs_f64();
        profile_stage(be, "audio decode");
        Ok(Output {
            frames,
            audio,
            sample_rate,
        })
    }

    /// The base tokens, denormalised and decoded: `[3, F, H, W]` in about
    /// `[-1, 1]` (unclamped; [`to_frames`] maps it to u8).
    pub fn decode_video(&self, be: &B, d: &Denoised) -> Result<Vol<B>> {
        let lc = self.dit.cfg.in_channels;
        let (lf, lh, lw) = d.latent;
        let rows = be.upload(&d.latents[..d.base_tokens * lc]);
        let z = be.alloc(lc * d.base_tokens);
        be.unpatchify(&rows, 0, lc, 0, lc, lf, lh, lw, (1, 1, 1), &z);
        self.vae.denormalize(be, &z, d.base_tokens);
        self.vae.decode(
            be,
            &Vol {
                buf: z,
                c: lc,
                t: lf,
                h: lh,
                w: lw,
            },
        )
    }

    /// The soundtrack (`[channels, samples]` and its rate), when the audio
    /// VAE and the vocoder are loaded.
    pub fn decode_audio(&self, be: &B, d: &Denoised) -> Option<(Audio, usize)> {
        let (avae, voc) = (self.audio_vae.as_ref()?, self.vocoder.as_ref()?);
        let (mel, mf) = avae.decode_packed(be, &be.upload(&d.audio), d.audio_frames);
        let (wave, ns) = voc.forward(be, &mel, mf);
        let ch = voc.cfg.vocoder.out_channels;
        let w = be.download(&wave);
        Some((
            Audio::new(ch, w[..ch * ns].to_vec()),
            voc.cfg.output_sampling_rate,
        ))
    }
}
