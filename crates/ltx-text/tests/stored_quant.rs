//! Stored int8 / int4 checkpoints (`ltx quantize`, `ltx quantize-encoder`)
//! against quantizing the same bf16 weights at load: the tiny DiT, the tiny
//! connectors and the tiny Gemma, written as bf16 shards from the synthetic
//! weights, then exported, then both loaded on the CPU. The outputs must be
//! bit-identical, and a stored file must keep its own format whatever the
//! loader is asked for.

use ltx_core::{
    Backend,
    export::{ShardWriter, Tensor, bf16_bytes, quantize_with},
    quant::WeightQuant,
    weights::{Manifest, SafetensorsDir, Synthetic, WeightSource},
};
use ltx_cpu::Cpu;
use ltx_model::{
    connectors::{self, Connectors, ConnectorsConfig},
    dit::{self, DitInputs, LoadOptions, LtxDit, LtxDitConfig},
};
use ltx_text::gemma::{self, Gemma, GemmaConfig};
use std::path::{Path, PathBuf};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ltx-stored-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// The synthetic weights of `m` as bf16 shards (small shards: the index and
/// the multi-file path are exercised too).
fn bf16_tree(m: &Manifest, dir: &Path, prefix: &str) -> SafetensorsDir {
    let src = Synthetic { seed: 7 };
    let mut w = ShardWriter::new(dir, prefix, 48 << 10, Default::default()).unwrap();
    for (name, shape) in m {
        let v = src.get(name, shape).unwrap();
        let t: Tensor = (
            name.clone(),
            safetensors::Dtype::BF16,
            shape.clone(),
            bf16_bytes(&v),
        );
        w.push(t).unwrap();
    }
    w.finish().unwrap();
    let s = SafetensorsDir::open(dir).unwrap();
    assert!(s.files().len() > 1, "{prefix}: expected several shards");
    s
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn dit_out(dit: &LtxDit<Cpu>) -> Vec<f32> {
    let be = Cpu;
    let cfg = &dit.cfg;
    let (f, h, w, na, lt) = (3, 4, 5, 7, 8);
    let nv = f * h * w;
    let mut s = 1u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    };
    let video = rnd(nv * cfg.in_channels);
    let audio = rnd(na * cfg.audio_in_channels);
    let cv = rnd(lt * cfg.cross_attention_dim);
    let ca = rnd(lt * cfg.audio_cross_attention_dim);
    let tv: Vec<f32> = (0..nv)
        .map(|r| if r < h * w { 0.0 } else { 812.5 })
        .collect();
    let ta = [790.0f32];
    let kf: Vec<bool> = (0..nv).map(|r| r < h * w).collect();
    let pos = dit.positions(&be, &cfg.video_coords(f, h, w, 24.0), &cfg.audio_coords(na));
    let [v, a, c1, c2] = [&video, &audio, &cv, &ca].map(|d| be.upload(d));
    let inp = DitInputs {
        video: &v,
        audio: &a,
        ctx_video: &c1,
        ctx_audio: &c2,
        text_rows: lt,
        audio_text_rows: lt,
        video_timestep: &tv,
        audio_timestep: &ta,
        sigma: 812.5,
        audio_sigma: ta[0],
        use_cross_timestep: true,
        isolate_modalities: false,
        keyframes: Some(&kf),
        stg_blocks: &[],
        pos: &pos,
    };
    let (vo, ao) = dit.forward(&be, &inp);
    let mut out = be.download(&vo);
    out.extend(be.download(&ao));
    out
}

#[test]
fn stored_dit_matches_quantize_at_load() {
    let cfg = LtxDitConfig::tiny();
    let root = tmp("dit");
    let base = bf16_tree(
        &dit::manifest(&cfg),
        &root.join("bf16"),
        "diffusion_pytorch_model",
    );
    let load = |src: &dyn WeightSource, quant: WeightQuant| {
        LtxDit::load(&Cpu, cfg.clone(), src, &LoadOptions { quant }).unwrap()
    };
    let native = dit_out(&load(&base, WeightQuant::Native));
    for spec in ["int8", "int4-hqq-g64", "int4-g32", "int4-hqq-g32-ffn"] {
        let quant: WeightQuant = spec.parse().unwrap();
        let dir = root.join(spec);
        let mut w = ShardWriter::new(
            &dir,
            "diffusion_pytorch_model",
            32 << 10,
            ltx_core::export::metadata(quant, "transformer"),
        )
        .unwrap();
        quantize_with(
            &base,
            &dit::manifest(&cfg),
            &|k| quant.for_layer_key(k, cfg.layers),
            None,
            &mut |t| w.push(t),
        )
        .unwrap();
        w.finish().unwrap();
        let stored = SafetensorsDir::open(&dir).unwrap();
        // The block linears are codes only; everything else is the bf16 bytes.
        let ff = "transformer_blocks.0.ff.net.0.proj";
        let code = if spec == "int8" { "q8" } else { "q4" };
        assert!(stored.contains(&format!("{ff}.weight.{code}")), "{spec}");
        assert!(!stored.contains(&format!("{ff}.weight")), "{spec}");
        assert!(stored.has_linear(ff));
        let attn = "transformer_blocks.1.attn1.to_q";
        let attn_code = if spec.ends_with("-ffn") { "q8" } else { code };
        assert!(
            stored.contains(&format!("{attn}.weight.{attn_code}")),
            "{spec}"
        );
        for n in ["proj_in.weight", "transformer_blocks.0.scale_shift_table"] {
            assert_eq!(stored.raw(n).unwrap(), base.raw(n).unwrap(), "{spec}: {n}");
        }
        assert_eq!(stored.metadata("ltx.weights").as_deref(), Some(spec));

        let at_load = dit_out(&load(&base, quant));
        let from_file = dit_out(&load(&stored, WeightQuant::Native));
        assert_eq!(
            bits(&from_file),
            bits(&at_load),
            "{spec}: stored != at load"
        );
        assert_ne!(
            bits(&at_load),
            bits(&native),
            "{spec}: nothing was quantized"
        );
        // A stored file decides its format: asking for another one changes nothing.
        let other = if spec == "int8" { "int4" } else { "int8" };
        let asked = dit_out(&load(&stored, other.parse().unwrap()));
        assert_eq!(
            bits(&asked),
            bits(&at_load),
            "{spec}: --weights {other} re-quantized"
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn stored_connectors_match_quantize_at_load() {
    let cfg = ConnectorsConfig::tiny();
    let root = tmp("conn");
    let base = bf16_tree(
        &connectors::manifest(&cfg),
        &root.join("bf16"),
        "diffusion_pytorch_model",
    );
    let dir = root.join("int8");
    connectors::write_quantized(&base, &cfg, WeightQuant::Int8, &dir, 32 << 10).unwrap();
    let stored = SafetensorsDir::open(&dir).unwrap();
    let k = "video_connector.transformer_blocks.0.ff.net.2";
    assert!(stored.contains(&format!("{k}.weight.q8")) && !stored.contains(&format!("{k}.weight")));
    for n in [
        "video_text_proj_in.weight",
        "video_connector.transformer_blocks.0.attn1.to_gate_logits.weight",
    ] {
        assert_eq!(stored.raw(n).unwrap(), base.raw(n).unwrap(), "{n}");
    }
    let (n, t) = (11, 16);
    let x: Vec<f32> = (0..cfg.text_proj_in_factor * n * cfg.caption_channels)
        .map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 2.0)
        .collect();
    let run = |src: &dyn WeightSource, fmt: WeightQuant| {
        let be = Cpu;
        let c = Connectors::load_as(&be, src, cfg, fmt).unwrap();
        let ctx = c.forward_stacked(&be, &be.upload(&x), n, t).unwrap();
        let mut v = be.download(&ctx.video);
        v.extend(be.download(&ctx.audio));
        v
    };
    let native = run(&base, WeightQuant::Native);
    let at_load = run(&base, WeightQuant::Int8);
    let from_file = run(&stored, WeightQuant::Native);
    assert_eq!(bits(&from_file), bits(&at_load));
    assert_ne!(bits(&at_load), bits(&native));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn stored_text_encoder_matches_quantize_at_load_in_every_placement() {
    let cfg = GemmaConfig::tiny();
    let root = tmp("gemma");
    let base = bf16_tree(&gemma::manifest(&cfg), &root.join("bf16"), "model");
    let dir = root.join("text_encoder_int8");
    let bytes = gemma::write_int8_tree(&base, &cfg, &dir, 32 << 10, &mut |_, _| {}).unwrap();
    assert!(bytes > 0);
    let tree = SafetensorsDir::open(&dir).unwrap();
    let k = "model.language_model.layers.1.mlp.down_proj";
    assert!(tree.contains(&format!("{k}.weight.q8")) && !tree.contains(&format!("{k}.weight")));
    let e = "model.language_model.embed_tokens.weight";
    assert_eq!(tree.raw(e).unwrap(), base.raw(e).unwrap());

    let ids: Vec<u32> = vec![2, 17, 255, 40, 9, 123, 7];
    let states = |src: &SafetensorsDir, quant: WeightQuant, resident: bool| {
        let be = Cpu;
        let g = Gemma::open(&be, src, cfg.clone(), quant, resident).unwrap();
        let mut out = Vec::new();
        let mut sink = |_l: usize, b: &<Cpu as Backend>::Buf| {
            out.extend(be.download(b));
            Ok(())
        };
        if resident {
            g.encode(&be, &ids, 3, &mut sink).unwrap();
        } else {
            g.encode_streamed(&be, src, &ids, 3, &mut sink).unwrap();
        }
        out
    };
    let native = states(&base, WeightQuant::Native, true);
    let at_load = states(&base, WeightQuant::Int8, true);
    assert_ne!(bits(&at_load), bits(&native));
    for resident in [true, false] {
        assert_eq!(
            bits(&states(&base, WeightQuant::Int8, resident)),
            bits(&at_load),
            "at load, resident {resident}"
        );
        for asked in [WeightQuant::Native, WeightQuant::Int8] {
            assert_eq!(
                bits(&states(&tree, asked, resident)),
                bits(&at_load),
                "tree, resident {resident}, asked {asked}"
            );
        }
    }
    // Only native and int8 exist for the text encoder.
    assert!(Gemma::open(&Cpu, &base, cfg.clone(), "int4".parse().unwrap(), true).is_err());
    std::fs::remove_dir_all(&root).ok();
}
