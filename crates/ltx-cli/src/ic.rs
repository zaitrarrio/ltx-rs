//! `ltx ic` (`LTX2InContextPipeline`: reference videos + an IC-LoRA) and
//! `ltx hdr` (`LTX2HDRPipeline`: an SDR reference to linear HDR through
//! the HDR IC-LoRA and its scene embeddings).

use crate::media;
use crate::models::{self, LoadArgs};
use crate::run::{RunArgs, path_with, report, write_outputs};
use crate::{BackendKind, parse_sigmas};
use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    chain::Frames,
    plan::{Condition, ConditionPlan, Geometry},
    quant::WeightQuant,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_model::pipeline::{FrameCondition, GuidanceScales, Timings};
use ltx_model::pipeline_ic::{
    HdrRequest, IcRequest, PixelMask, Reference, hdr_to_srgb8, scene_context,
};
use std::path::{Path, PathBuf};

/// `FILE[:STRENGTH]` (the last `:` splits when what follows parses).
pub(crate) fn file_strength(s: &str) -> (PathBuf, f32) {
    if let Some((p, v)) = s.rsplit_once(':') {
        if let Ok(v) = v.parse::<f32>() {
            return (PathBuf::from(p), v);
        }
    }
    (PathBuf::from(s), 1.0)
}

#[derive(clap::Args, Clone)]
pub struct RefArgs {
    /// An IC-LoRA: `FILE[:STRENGTH]` (LTX original-format or Diffusers
    /// keys; merged into the DiT and the connectors at load). Repeatable.
    #[arg(long)]
    pub lora: Vec<String>,
    /// A reference video: `VIDEO[:STRENGTH]` (a .y4m, an image or a
    /// directory of images; trimmed to the clip and to 8k + 1 frames).
    /// Repeatable.
    #[arg(long)]
    pub reference: Vec<String>,
    /// `reference_downscale_factor` (default: the first LoRA's
    /// `reference_downscale_factor` metadata, else 1).
    #[arg(long)]
    pub downscale: Option<usize>,
}

impl RefArgs {
    fn loras(&self) -> Vec<(PathBuf, f32)> {
        self.lora.iter().map(|s| file_strength(s)).collect()
    }

    fn downscale(&self) -> Result<usize> {
        if let Some(d) = self.downscale {
            return Ok(d);
        }
        for (p, _) in self.loras() {
            let src = SafetensorsDir::open(&p).with_context(|| format!("LoRA {}", p.display()))?;
            if let Some(v) = src.metadata("reference_downscale_factor") {
                let d: usize = v
                    .trim()
                    .parse()
                    .with_context(|| format!("{}: reference_downscale_factor {v}", p.display()))?;
                eprintln!("reference_downscale_factor {d} (from {})", p.display());
                return Ok(d);
            }
        }
        Ok(1)
    }

    fn references(&self, g: &Geometry) -> Result<Vec<Reference>> {
        self.reference
            .iter()
            .map(|s| {
                let (p, strength) = file_strength(s);
                let f = read_video(&p)?;
                let keep = f.t.min(g.frames);
                let keep = (keep - 1) / 8 * 8 + 1;
                if keep < f.t {
                    eprintln!(
                        "reference {}: {} frames, using the first {keep}",
                        p.display(),
                        f.t
                    );
                }
                Ok(Reference {
                    frames: f.slice(0, keep),
                    strength,
                })
            })
            .collect()
    }
}

fn read_video(p: &Path) -> Result<Frames> {
    let (imgs, _) = media::read_frames(p).with_context(|| format!("read {}", p.display()))?;
    media::to_frames(&imgs)
}

/// One IC-LoRA clip.
#[allow(clippy::too_many_arguments)]
pub fn ic<B: Backend>(
    be: &B,
    a: &RunArgs,
    r: &RefArgs,
    attention_strength: f32,
    attention_mask: Option<&Path>,
    motion_speed: f32,
    cond: Option<&Path>,
    cond_index: isize,
    cond_strength: f32,
) -> Result<()> {
    let g = a.geometry()?;
    let downscale = r.downscale()?;
    let references = r.references(&g)?;
    if references.is_empty() {
        eprintln!("no --reference: the IC pipeline runs as the condition pipeline plus the LoRA");
    }
    let conditions = match cond {
        Some(p) => vec![FrameCondition {
            frames: read_video(p)?,
            index: cond_index,
            strength: cond_strength,
        }],
        None => vec![],
    };
    let mask = attention_mask
        .map(|p| -> Result<PixelMask> {
            let f = read_video(p)?;
            let data = f
                .data
                .chunks(3)
                .map(|c| (c[0] as f32 + c[1] as f32 + c[2] as f32) / (3.0 * 255.0))
                .collect();
            Ok(PixelMask {
                f: f.t,
                h: f.h,
                w: f.w,
                data,
            })
        })
        .transpose()?;
    // The full ladder's shift counts every packed token: base, keyframes,
    // references (the VAE's 8×32×32).
    let c: Vec<Condition> = conditions
        .iter()
        .map(|c| Condition {
            frames: c.frames.t,
            index: c.index,
            strength: c.strength,
        })
        .collect();
    let ref_tokens: usize = references
        .iter()
        .map(|rf| {
            ((rf.frames.t - 1) / 8 + 1) * (g.height / downscale / 32) * (g.width / downscale / 32)
        })
        .sum();
    let schedule = a.schedule(ConditionPlan::new(&g, &c)?.tokens() + ref_tokens)?;
    let m = models::load(
        be,
        &LoadArgs {
            model_dir: a.model_dir.clone(),
            extras_dir: a.extras_dir.clone(),
            synthetic: a.synthetic,
            quant: quant(&a.weights)?,
            audio: !a.no_audio,
            encoder: true,
            upsampler: false,
            transformer_dir: a.transformer_dir.clone(),
            lora: r.loras(),
            text: a.text_weights()?,
        },
    )?;
    let mut m = m;
    m.pipeline.dit.attn8 = a
        .attn8
        .parse()
        .map_err(|e| anyhow::anyhow!("--attn8 {e}"))?;
    clip(
        be, a, &m, g, schedule, conditions, references, downscale,
        attention_strength, mask, motion_speed,
    )?;
    Ok(())
}

/// Single-frame IC references on the models already resident in `ltx serve`.
/// The references occupy extra tokens and never replace the first frame.
pub(crate) fn reference_clip<B: Backend>(
    be: &B,
    a: &RunArgs,
    m: &models::Loaded<B>,
    paths: &[PathBuf],
) -> Result<crate::run::ClipReport> {
    let g = a.geometry()?;
    let references = paths
        .iter()
        .map(|p| -> Result<Reference> {
            let image = media::read_image(p)?;
            Ok(Reference {
                frames: media::to_frames(&[image])?,
                strength: 1.0,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (_, h, w) = g.latent();
    let schedule = a.schedule(g.video_tokens() + references.len() * h * w)?;
    clip(
        be, a, m, g, schedule, vec![], references, 1, 1.0, None, a.motion_speed,
    )
}

/// Shared native in-context inference, decode and A/V output for CLI and server.
#[allow(clippy::too_many_arguments)]
fn clip<B: Backend>(
    be: &B,
    a: &RunArgs,
    m: &models::Loaded<B>,
    g: Geometry,
    schedule: ltx_core::schedule::Schedule,
    conditions: Vec<FrameCondition>,
    references: Vec<Reference>,
    downscale: usize,
    attention_strength: f32,
    mask: Option<PixelMask>,
    motion_speed: f32,
) -> Result<crate::run::ClipReport> {
    let t0 = std::time::Instant::now();
    let ctx = m.text.encode(be, &a.prompt)?;
    let (scales, neg) = a.guidance(be, m)?;
    let prompt_s = t0.elapsed().as_secs_f64();
    let steps = schedule.steps();
    eprintln!(
        "prompt encoded in {:.2}s; {} steps",
        t0.elapsed().as_secs_f64(),
        schedule.steps()
    );
    let req = IcRequest {
        geometry: g,
        schedule,
        seed: a.seed,
        conditions,
        references,
        downscale,
        attention_strength,
        attention_mask: mask,
        motion_speed,
        audio: !a.no_audio,
        use_cross_timestep: true,
        noise: None,
        guidance: Some(scales),
        negative: neg.as_ref(),
    };
    let mut t = Timings::default();
    let d = m.pipeline.denoise_ic(be, &ctx, &req, &mut t, &mut |i, n| {
        eprint!("\rstep {i}/{n}")
    })?;
    eprintln!();
    let td = std::time::Instant::now();
    let px = m.pipeline.decode_video(be, &d)?;
    let frames = ltx_model::pipeline::to_frames(&be.download(&px.buf), px.t, px.h, px.w);
    t.decode_s = td.elapsed().as_secs_f64();
    let ta = std::time::Instant::now();
    let (audio, rate) = match (!a.no_audio)
        .then(|| m.pipeline.decode_audio(be, &d))
        .flatten()
    {
        Some((au, r)) => (Some(au), r),
        None => (None, 0),
    };
    t.audio_s = ta.elapsed().as_secs_f64();
    report(&t);
    write_outputs(&a.out, &frames, g.fps, audio.as_ref(), rate)?;
    Ok(crate::run::ClipReport {
        geometry: g,
        audio: audio.is_some(),
        stage_steps: vec![steps],
        steps,
        prompt_s,
        timings: t,
    })
}

fn quant(w: &str) -> Result<WeightQuant> {
    match w {
        "native" => Ok(WeightQuant::Native),
        other => other
            .parse()
            .map_err(|e| anyhow::anyhow!("--weights {other}: {e}")),
    }
}

#[derive(clap::Args, Clone)]
pub struct HdrArgs {
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// The tiny configs on synthetic weights (random scene embeddings).
    #[arg(long)]
    pub synthetic: bool,
    #[arg(long, default_value = "native")]
    pub weights: String,
    /// The scene-embedding file (`video_context` / `audio_context`, the
    /// connectors' output for the adapter's fixed caption).
    #[arg(long)]
    pub scene_emb: Option<PathBuf>,
    #[arg(long, default_value = "video_context")]
    pub scene_video_key: String,
    #[arg(long, default_value = "audio_context")]
    pub scene_audio_key: String,
    #[command(flatten)]
    pub refs: RefArgs,
    #[arg(long)]
    pub width: Option<usize>,
    #[arg(long)]
    pub height: Option<usize>,
    #[arg(long)]
    pub frames: Option<usize>,
    #[arg(long, default_value_t = 24.0)]
    pub fps: f32,
    /// Default: the 8 distilled sigmas (the pipeline's documented recipe).
    #[arg(long, default_value = "distilled")]
    pub sigmas: String,
    /// Video STG scale (off by default, as the pipeline).
    #[arg(long, default_value_t = 0.0)]
    pub stg_scale: f32,
    #[arg(long, value_delimiter = ',')]
    pub stg_blocks: Vec<usize>,
    #[arg(long, default_value_t = 1.0)]
    pub modality_scale: f32,
    #[arg(long, default_value_t = 0.0)]
    pub guidance_rescale: f32,
    /// `use_cross_timestep` (off by default, as the pipeline).
    #[arg(long)]
    pub cross_timestep: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Writes `<out>.npy` (float32 `[F, H, W, 3]` linear HDR, diffusers'
    /// `output_type="np"`) and `<out>.y4m` (the sRGB preview of
    /// `encode_hdr_tensor_to_mp4`: clip, sRGB OETF, 8 bit).
    #[arg(long, default_value = "out")]
    pub out: PathBuf,
}

/// `.npy` v1.0, little-endian float32, C order.
pub fn write_npy(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    use std::io::Write;
    let dims = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let dims = if shape.len() == 1 {
        format!("{dims},")
    } else {
        dims
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    // Magic (6) + version (2) + length (2) + header + '\n' to a multiple of 64.
    let pad = 64 - (10 + header.len() + 1) % 64;
    header.push_str(&" ".repeat(pad % 64));
    header.push('\n');
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?,
    );
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// `ltx hdr`'s default canvas: the SDR source's own size (the adapter runs
/// at the source resolution), floored to the 32-pixel grid and 8k + 1
/// frames; diffusers' 768×512×121 only when there is no reference to read.
fn hdr_canvas(src: Option<&Frames>) -> (usize, usize, usize) {
    match src {
        Some(f) if f.w >= 32 && f.h >= 32 && f.t >= 1 => {
            (f.w / 32 * 32, f.h / 32 * 32, (f.t - 1) / 8 * 8 + 1)
        }
        _ => (768, 512, 121),
    }
}

pub fn hdr<B: Backend>(be: &B, a: &HdrArgs) -> Result<()> {
    let (w, h, f) = if a.synthetic {
        (64, 64, 17)
    } else if a.width.is_none() || a.height.is_none() || a.frames.is_none() {
        let src = match a.refs.reference.first() {
            Some(s) => Some(read_video(&file_strength(s).0)?),
            None => None,
        };
        let c = hdr_canvas(src.as_ref());
        eprintln!(
            "hdr canvas {}x{}x{} (from the reference unless given)",
            a.width.unwrap_or(c.0),
            a.height.unwrap_or(c.1),
            a.frames.unwrap_or(c.2)
        );
        c
    } else {
        (768, 512, 121)
    };
    let g = Geometry::new(
        a.width.unwrap_or(w),
        a.height.unwrap_or(h),
        a.frames.unwrap_or(f),
        a.fps,
    )?;
    let downscale = a.refs.downscale()?;
    let references = a.refs.references(&g)?;
    if references.is_empty() {
        bail!("ltx hdr needs a --reference (the SDR video to convert)");
    }
    let ref_tokens: usize = references
        .iter()
        .map(|rf| {
            ((rf.frames.t - 1) / 8 + 1) * (g.height / downscale / 32) * (g.width / downscale / 32)
        })
        .sum();
    let schedule = parse_sigmas(&a.sigmas, g.video_tokens() + ref_tokens)?;
    let m = models::load(
        be,
        &LoadArgs {
            model_dir: a.model_dir.clone(),
            extras_dir: None,
            synthetic: a.synthetic,
            quant: quant(&a.weights)?,
            audio: false,
            encoder: true,
            upsampler: false,
            transformer_dir: None,
            lora: a.refs.loras(),
            text: Default::default(),
        },
    )?;
    let cfg = &m.pipeline.dit.cfg;
    let (dv, da) = (cfg.inner(), cfg.audio_inner());
    let scene = match &a.scene_emb {
        Some(p) => {
            let src = SafetensorsDir::open(p)
                .with_context(|| format!("scene embeddings {}", p.display()))?;
            let read = |k: &str, d: usize| -> Result<(Vec<f32>, usize)> {
                let s = src
                    .shape(k)
                    .with_context(|| format!("{}: `{k}`", p.display()))?;
                if s.last() != Some(&d) || s.iter().rev().skip(2).any(|&x| x != 1) {
                    bail!("{}: `{k}` is {s:?}, want [(1,) S, {d}]", p.display());
                }
                Ok((src.get(k, &s)?, s[s.len() - 2]))
            };
            let ((v, sv), (au, sa)) =
                (read(&a.scene_video_key, dv)?, read(&a.scene_audio_key, da)?);
            if sv != sa {
                bail!("scene embeddings: {sv} video rows vs {sa} audio rows");
            }
            scene_context(be, &v, &au, sv)
        }
        None if a.synthetic => {
            let mut rng = ltx_core::rng::Rng::new(a.seed ^ 0x5ce4e);
            scene_context(be, &rng.normal(12 * dv), &rng.normal(12 * da), 12)
        }
        None => bail!("ltx hdr needs --scene-emb (the adapter's precomputed text embeddings)"),
    };
    let guidance = GuidanceScales {
        stg: a.stg_scale,
        stg_blocks: a.stg_blocks.clone(),
        modality: a.modality_scale,
        rescale: a.guidance_rescale,
        ..GuidanceScales::off()
    };
    let req = HdrRequest {
        geometry: g,
        schedule,
        seed: a.seed,
        references,
        downscale,
        use_cross_timestep: a.cross_timestep,
        noise: None,
        guidance: Some(guidance),
    };
    let mut t = Timings::default();
    let d = m
        .pipeline
        .denoise_hdr(be, &scene, &req, &mut t, &mut |i, n| {
            eprint!("\rstep {i}/{n}")
        })?;
    eprintln!();
    let td = std::time::Instant::now();
    let (lin, (ft, fh, fw)) = m.pipeline.decode_hdr(be, &d)?;
    t.decode_s = td.elapsed().as_secs_f64();
    report(&t);
    let npy = path_with(&a.out, ".npy");
    write_npy(&npy, &[ft, fh, fw, 3], &lin)?;
    let peak = lin.iter().fold(0f32, |m, v| m.max(*v));
    eprintln!(
        "wrote {} (linear HDR float32 [{ft}, {fh}, {fw}, 3], peak {peak:.2})",
        npy.display()
    );
    let preview = Frames::new(ft, fh, fw, hdr_to_srgb8(&lin));
    write_outputs(&a.out, &preview, g.fps, None, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_canvas_follows_the_source() {
        let f = |t, h, w| Frames::new(t, h, w, vec![0; t * h * w * 3]);
        assert_eq!(hdr_canvas(Some(&f(48, 480, 832))), (832, 480, 41));
        assert_eq!(hdr_canvas(Some(&f(121, 1080, 1920))), (1920, 1056, 121));
        assert_eq!(hdr_canvas(None), (768, 512, 121));
    }

    #[test]
    fn file_strength_splits_on_a_number() {
        assert_eq!(
            file_strength("a.safetensors:0.7"),
            (PathBuf::from("a.safetensors"), 0.7)
        );
        assert_eq!(file_strength("/x/a.y4m"), (PathBuf::from("/x/a.y4m"), 1.0));
        assert_eq!(file_strength("C:/x"), (PathBuf::from("C:/x"), 1.0));
    }

    #[test]
    fn npy_header_is_aligned() {
        let d = std::env::temp_dir().join(format!("ltx-npy-{}", std::process::id()));
        write_npy(&d, &[2, 3], &[0.0; 6]).unwrap();
        let b = std::fs::read(&d).unwrap();
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + hl) % 64, 0);
        assert_eq!(b.len(), 10 + hl + 24);
        assert!(
            std::str::from_utf8(&b[10..10 + hl])
                .unwrap()
                .contains("'shape': (2, 3)")
        );
        std::fs::remove_file(&d).ok();
    }
}
