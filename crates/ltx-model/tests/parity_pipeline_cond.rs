//! Parity of [`Pipeline`]'s conditioning inputs beyond the released recipe
//! with diffusers' `LTX2ConditionPipeline` on the fixture written by
//! `scripts/reference/fixtures_pipeline_cond.py` (the tiny stack of
//! `parity_pipeline.rs`): `motion_speed` (RoPE time at `fps /
//! motion_speed`, keyframe coordinates included), an explicit
//! `noise_scale`, supplied `audio_latents` (which set the audio length and
//! are re-noised), and CRF-re-compressed single-image conditions (the
//! fixture holds the re-compressed frames).

use ltx_core::{
    Backend,
    chain::Frames,
    plan::Geometry,
    schedule::Schedule,
    weights::{SafetensorsDir, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    audio_vae::{self, AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    pipeline::{AudioLatents, Extras, FrameCondition, Pipeline, Request, Timings},
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use std::path::PathBuf;

const TOL: f32 = 2e-3;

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

fn case(
    name: &str,
    conds: &[(isize, f32)],
    sigmas: &[f32],
    motion_speed: f32,
    noise_scale: Option<f32>,
) {
    let be = Cpu;
    let fx = open("pipeline_cond_tiny.safetensors");
    let pipe = pipeline(&be);
    let main_fx = open("pipeline_tiny.safetensors");
    let conn = Connectors::load(
        &be,
        &open("text_connectors_tiny.safetensors"),
        ConnectorsConfig::tiny(),
    )
    .unwrap();
    let (stacked, s) = get(&main_fx, "prompt.stacked");
    let (mask, _) = get(&main_fx, "prompt.mask");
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
    let ctx = conn.forward_stacked(&be, &be.upload(&lm), n, t).unwrap();

    let conditions = conds
        .iter()
        .enumerate()
        .map(|(i, &(index, strength))| {
            let (px, s) = get(&fx, &format!("{name}.cond{i}"));
            FrameCondition {
                frames: Frames::new(s[0], s[1], s[2], px.iter().map(|&v| v as u8).collect()),
                index,
                strength,
            }
        })
        .collect();
    let acfg = AudioVaeConfig::tiny();
    let audio_latents = fx.contains(&format!("{name}.audio_latents")).then(|| {
        let (z, s) = get(&fx, &format!("{name}.audio_latents"));
        let stats = open("audio_vae_tiny.safetensors");
        let (mean, _) = get(&stats, "latents_mean");
        let (std, _) = get(&stats, "latents_std");
        AudioLatents {
            packed: audio_vae::pack_normalize(
                &z,
                s[1],
                acfg.latent_channels,
                acfg.latent_mel(),
                &mean,
                &std,
            ),
            frames: s[1],
        }
    });
    let req = Request {
        geometry: Geometry::new(64, 64, 17, 24.0).unwrap(),
        schedule: Schedule::from_sigmas(sigmas).unwrap(),
        seed: 0,
        conditions,
        audio: true,
        noise: Some((
            get(&fx, &format!("{name}.noise_video")).0,
            get(&fx, &format!("{name}.noise_audio")).0,
        )),
        guidance: None,
        extras: Extras {
            motion_speed,
            noise_scale,
            audio_latents,
            in_place: false,
        },
    };
    eprintln!("case {name}:");
    let d = pipe
        .denoise(&be, &ctx, &req, &mut Timings::default(), &mut |_, _| {})
        .unwrap();
    let mut worst = rel(
        "final latents",
        &d.latents,
        &get(&fx, &format!("{name}.latents")).0,
    );
    let (want_z, zs) = get(&fx, &format!("{name}.audio_z"));
    assert_eq!(d.audio_frames, zs[1], "audio frames");
    let z = pipe
        .audio_vae
        .as_ref()
        .unwrap()
        .unpack(&be, &be.upload(&d.audio), d.audio_frames);
    worst = worst.max(rel(
        "final audio latents (raw)",
        &be.download(&z)[..want_z.len()],
        &want_z,
    ));
    let px = pipe.decode_video(&be, &d).unwrap();
    worst = worst.max(rel(
        "decoded video",
        &be.download(&px.buf),
        &get(&fx, &format!("{name}.decoded")).0,
    ));
    let (audio, _) = pipe.decode_audio(&be, &d).unwrap();
    let (wave, ws) = get(&fx, &format!("{name}.audio"));
    assert_eq!(
        (audio.channels, audio.data.len()),
        (ws[0], wave.len()),
        "waveform shape"
    );
    worst = worst.max(rel("waveform", &audio.data, &wave));
    assert!(worst <= TOL, "case {name}: {worst:.3e} > {TOL:e}");
}

/// `motion_speed` 0.5, `noise_scale` 0.7, 20 frames of supplied audio
/// latents, CRF-re-compressed single images at index 0 and 2 (strength 0.8).
#[test]
fn pipeline_motion_speed_audio_latents_images() {
    case(
        "c",
        &[(0, 1.0), (2, 0.8)],
        &[1.0, 0.9875, 0.725, 0.421875],
        0.5,
        Some(0.7),
    );
}

/// `motion_speed` 0.2 alone, a 9-frame condition at index 0, σ0 = 0.975.
#[test]
fn pipeline_motion_speed() {
    case(
        "d",
        &[(0, 1.0)],
        &[0.975, 0.909375, 0.725, 0.421875],
        0.2,
        None,
    );
}
