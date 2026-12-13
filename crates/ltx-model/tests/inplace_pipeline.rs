//! The in-place denoise loop ([`Extras::in_place`], the `distilled-inplace`
//! / `full-inplace` recipes) against the host loop on the tiny fixtures of
//! `parity_pipeline`: same noise, same conditions, final latents must agree
//! to f32 rounding (the resident loop rearranges the conditioned-row blend
//! and the guidance accumulation into `axpby` updates).

use ltx_core::{
    Backend,
    chain::Frames,
    plan::Geometry,
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    pipeline::{Extras, FrameCondition, Guidance, GuidanceScales, Pipeline, Request, Timings},
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use std::path::PathBuf;

/// The rearranged algebra's rounding budget, relative to the latent scale.
const TOL: f32 = 1e-5;

fn open(name: &str) -> SafetensorsDir {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    SafetensorsDir::open(&p)
        .unwrap_or_else(|e| panic!("{name}: {e} (run scripts/reference/fixtures_*.py)"))
}

fn get(src: &SafetensorsDir, name: &str) -> (Vec<f32>, Vec<usize>) {
    let s = src.shape(name).unwrap();
    (src.get(name, &s).unwrap(), s)
}

fn rel(what: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let e = a.iter().zip(b).fold(0f32, |m, (x, y)| {
        if (x - y).is_nan() {
            f32::INFINITY
        } else {
            m.max((x - y).abs())
        }
    }) / scale;
    eprintln!("  {what}: {e:.2e}");
    e
}

fn pipeline(be: &Cpu) -> Pipeline<Cpu> {
    Pipeline {
        dit: LtxDit::load(
            be,
            LtxDitConfig::tiny(),
            &open("dit_tiny.safetensors"),
            &LoadOptions::default(),
        )
        .unwrap(),
        vae: VideoVae::load(
            be,
            VaeConfig::tiny(),
            &open("vae_tiny.safetensors"),
            true,
            true,
        )
        .unwrap(),
        audio_vae: Some(
            AudioVae::load(
                be,
                AudioVaeConfig::tiny(),
                &open("audio_vae_tiny.safetensors"),
            )
            .unwrap(),
        ),
        vocoder: Some(
            Vocoder::load(be, VocoderConfig::tiny(), &open("vocoder_tiny.safetensors")).unwrap(),
        ),
    }
}

fn context(be: &Cpu, fx: &SafetensorsDir) -> TextContext<Cpu> {
    let conn = Connectors::load(
        be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(fx, "prompt.stacked");
    let (mask, _) = get(fx, "prompt.mask");
    let (t, cl) = (s[0], s[1]);
    let l = ConnectorsConfig::tiny().text_proj_in_factor;
    let c = cl / l;
    let real: Vec<usize> = (0..t).filter(|&i| mask[i] > 0.5).collect();
    let n = real.len();
    let mut lm = vec![0f32; l * n * c];
    for li in 0..l {
        for (r, &ti) in real.iter().enumerate() {
            for ci in 0..c {
                lm[(li * n + r) * c + ci] = stacked[ti * cl + ci * l + li];
            }
        }
    }
    conn.forward_stacked(be, &be.upload(&lm), n, t).unwrap()
}

/// Case `b` of `parity_pipeline`: an index-0 condition plus keyframes at
/// strengths below 1, so conditioned rows with three distinct masks run
/// through the blend correction.
fn request<'a>(
    fx: &SafetensorsDir,
    in_place: bool,
    guidance: Option<Guidance<'a, Cpu>>,
) -> Request<'a, Cpu> {
    let conds = [(0isize, 1.0f32), (1, 0.9), (-1, 0.7)];
    let conditions = conds
        .iter()
        .enumerate()
        .map(|(i, &(index, strength))| {
            let (px, s) = get(fx, &format!("b.cond{i}"));
            FrameCondition {
                frames: Frames::new(s[0], s[1], s[2], px.iter().map(|&v| v as u8).collect()),
                index,
                strength,
            }
        })
        .collect();
    Request {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule: Schedule::from_sigmas(&[0.975, 0.909375, 0.725, 0.421875]).unwrap(),
        seed: 0,
        conditions,
        audio: true,
        noise: Some((get(fx, "b.noise_video").0, get(fx, "b.noise_audio").0)),
        guidance,
        extras: Extras {
            in_place,
            ..Extras::default()
        },
    }
}

#[test]
fn inplace_unguided_matches_host() {
    let be = Cpu;
    let fx = open("pipeline_tiny.safetensors");
    let pipe = pipeline(&be);
    let ctx = context(&be, &fx);
    let host = pipe
        .denoise(
            &be,
            &ctx,
            &request(&fx, false, None),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let resident = pipe
        .denoise(
            &be,
            &ctx,
            &request(&fx, true, None),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let worst = rel("video latents", &resident.latents, &host.latents).max(rel(
        "audio latents",
        &resident.audio,
        &host.audio,
    ));
    assert!(worst <= TOL, "{worst:.3e} > {TOL:e}");
}

#[test]
fn inplace_guided_matches_host() {
    let be = Cpu;
    let fx = open("pipeline_tiny.safetensors");
    let pipe = pipeline(&be);
    let ctx = context(&be, &fx);
    // Every guidance term plus the rescale, at the tiny DiT's scale. The
    // negative context is the prompt's own: the terms still exercise the
    // accumulation, they just cancel where the forwards agree.
    let scales = GuidanceScales {
        cfg: 3.0,
        audio_cfg: 7.0,
        stg: 1.0,
        audio_stg: 1.0,
        stg_blocks: vec![0],
        modality: 3.0,
        audio_modality: 3.0,
        rescale: 0.7,
        audio_rescale: 0.7,
    };
    let guided = |in_place: bool| {
        request(
            &fx,
            in_place,
            Some(Guidance {
                scales: scales.clone(),
                negative: Some(&ctx),
            }),
        )
    };
    let host = pipe
        .denoise(
            &be,
            &ctx,
            &guided(false),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let resident = pipe
        .denoise(
            &be,
            &ctx,
            &guided(true),
            &mut Timings::default(),
            &mut |_, _| {},
        )
        .unwrap();
    let worst = rel("video latents", &resident.latents, &host.latents).max(rel(
        "audio latents",
        &resident.audio,
        &host.audio,
    ));
    assert!(worst <= TOL, "{worst:.3e} > {TOL:e}");
}
