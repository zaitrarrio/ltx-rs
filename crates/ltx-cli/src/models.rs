//! Loading the whole LTX-2.5 stack: from a `Lightricks/LTX-2.5-Diffusers`
//! download, or the tiny configs on synthetic weights (`--synthetic`: the
//! same code path end to end, no download, random output).

use anyhow::{Context, Result, bail};
use ltx_core::{
    Backend,
    quant::WeightQuant,
    weights::{SafetensorsDir, Synthetic},
};
use ltx_model::{
    audio_vae::{AudioVae, AudioVaeConfig},
    connectors::{Connectors, ConnectorsConfig, TextContext},
    dit::{LoadOptions, LtxDit, LtxDitConfig},
    duration_head::{DurationHead, DurationHeadConfig},
    latent_upsampler::{LatentUpsampler, LatentUpsamplerConfig},
    pipeline::Pipeline,
    vae::{VaeConfig, VideoVae},
    vocoder::{Vocoder, VocoderConfig},
};
use ltx_text::{
    gemma::{Gemma, GemmaConfig},
    tokenizer::Tokenizer,
};
use std::path::{Path, PathBuf};

/// `max_sequence_length` of the pipelines.
pub const MAX_TEXT: usize = 1024;

pub struct Text<B: Backend> {
    source: TextSource<B>,
    connectors: Connectors<B>,
    max_len: usize,
}

/// Where Gemma's hidden states come from.
enum TextSource<B: Backend> {
    Local {
        tokenizer: Option<Tokenizer>,
        gemma: Gemma<B>,
        /// The text encoder's shards when its layers are read per prompt.
        layers: Option<SafetensorsDir>,
    },
    /// text-encoder-rs (`--text-service`): no text encoder on this box.
    Service(crate::textsvc::TextService),
}

impl<B: Backend> Text<B> {
    pub fn placement(&self) -> &'static str {
        match &self.source {
            TextSource::Service(_) => "service",
            TextSource::Local {
                tokenizer: None, ..
            } => "synthetic",
            TextSource::Local {
                layers: Some(_), ..
            } => "streamed",
            TextSource::Local { .. } => "resident",
        }
    }

    pub fn encode(&self, be: &B, prompt: &str) -> Result<TextContext<B>> {
        self.encode_with(be, &self.connectors, prompt)
    }

    /// [`Self::encode`] through other connectors (a LoRA-merged copy).
    pub fn encode_with(
        &self,
        be: &B,
        connectors: &Connectors<B>,
        prompt: &str,
    ) -> Result<TextContext<B>> {
        let (tokenizer, gemma, layers) = match &self.source {
            TextSource::Local {
                tokenizer,
                gemma,
                layers,
            } => (tokenizer, gemma, layers),
            TextSource::Service(svc) => {
                return from_states(be, connectors, &svc.encode(prompt)?, self.max_len);
            }
        };
        let ids = match tokenizer {
            Some(t) => t.encode(prompt, self.max_len)?,
            // Synthetic: bytes as ids in the tiny vocabulary.
            None => prompt
                .trim()
                .bytes()
                .take(self.max_len)
                .map(|b| b as u32 % gemma.cfg.vocab as u32)
                .collect(),
        };
        let layers = layers
            .as_ref()
            .map(|d| d as &dyn ltx_core::weights::WeightSource);
        Ok(ltx_text::encode_ids_from(
            be,
            gemma,
            layers,
            connectors,
            &ids,
            self.max_len,
        )?)
    }

    /// The states of `prompt` as the connectors take them, `[n, C]` per
    /// hidden state (the tests compare a service's with the local path).
    #[cfg(test)]
    pub fn local_states(&self, be: &B, prompt: &str) -> Result<crate::textsvc::States> {
        let TextSource::Local { gemma, .. } = &self.source else {
            bail!("not a local text encoder");
        };
        let ids: Vec<u32> = prompt
            .trim()
            .bytes()
            .take(self.max_len)
            .map(|b| b as u32 % gemma.cfg.vocab as u32)
            .collect();
        let (n, c, k) = (ids.len(), gemma.cfg.hidden, gemma.cfg.states());
        let mut data = vec![0f32; n * k * c];
        gemma.encode(be, &ids, self.max_len - n, &mut |l: usize, buf: &B::Buf| {
            let h = be.download(buf);
            for r in 0..n {
                let at = (r * k + l) * c;
                data[at..at + c].copy_from_slice(&h[r * c..(r + 1) * c]);
            }
            Ok(())
        })?;
        Ok(crate::textsvc::States {
            n,
            dim: k * c,
            data,
        })
    }

    #[cfg(test)]
    pub fn with_service(self, svc: crate::textsvc::TextService) -> Self {
        Self {
            source: TextSource::Service(svc),
            ..self
        }
    }
}

/// A service's states through the connectors (`ltx_text::encode_ids_from`
/// with the states given).
fn from_states<B: Backend>(
    be: &B,
    conn: &Connectors<B>,
    s: &crate::textsvc::States,
    max_len: usize,
) -> Result<TextContext<B>> {
    let (c, k) = (conn.cfg.caption_channels, conn.cfg.text_proj_in_factor);
    if s.dim != k * c {
        bail!(
            "text service: {} values a token, the connectors take {k} states of {c}",
            s.dim
        );
    }
    if s.n > max_len {
        bail!("text service: {} tokens, at most {max_len}", s.n);
    }
    let mut inp = conn.begin(be, s.n);
    for l in 0..k {
        let buf = match s.n {
            0 => be.alloc(1),
            _ => be.upload(&s.layer(l, c)),
        };
        conn.add_layer(be, &mut inp, l, &buf, 0)?;
    }
    Ok(conn.finish(be, inp, max_len)?)
}

fn dir(root: &Path, sub: &str) -> Result<SafetensorsDir> {
    let p = root.join(sub);
    SafetensorsDir::open(&p).with_context(|| format!("open {}", p.display()))
}

fn json(root: &Path, sub: &str) -> Result<String> {
    json_in(&root.join(sub))
}

fn json_in(d: &Path) -> Result<String> {
    let p = d.join("config.json");
    std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))
}

/// The tree of the release's extra components (`duration_head/`,
/// `prompt_enhancer/`, `processor/`, `diffusion_decoder/`,
/// `temporal_latent_upsampler/`): `--extras-dir`, else a sibling
/// `ltx25-extras/` of the model directory when there is one.
pub fn extras_root(model_dir: Option<&Path>, extras_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(e) = extras_dir {
        return Some(e.to_path_buf());
    }
    let sib = model_dir?.join("..").join("ltx25-extras");
    sib.is_dir().then_some(sib)
}

/// A component's directory: `<model_dir>/<sub>` when it is there, else
/// `<extras>/<sub>` ([`extras_root`]) when that is; `None` when neither is.
pub fn component_dir(
    model_dir: Option<&Path>,
    extras_dir: Option<&Path>,
    sub: &str,
) -> Option<PathBuf> {
    if let Some(p) = model_dir.map(|m| m.join(sub)).filter(|p| p.is_dir()) {
        return Some(p);
    }
    extras_root(model_dir, extras_dir)
        .map(|e| e.join(sub))
        .filter(|p| p.is_dir())
}

pub struct Loaded<B: Backend> {
    pub pipeline: Pipeline<B>,
    pub text: Text<B>,
    /// `latent_upsampler/` (the two-stage recipe), when asked for.
    pub upsampler: Option<LatentUpsampler<B>>,
    /// `duration_head/` when the checkpoint has one (LTX-2.5): picks the
    /// frame count when none is given.
    pub duration: Option<DurationHead<B>>,
}

pub struct LoadArgs {
    pub model_dir: Option<PathBuf>,
    /// `--extras-dir` ([`extras_root`]).
    pub extras_dir: Option<PathBuf>,
    pub synthetic: bool,
    pub quant: WeightQuant,
    pub audio: bool,
    /// Load the VAE encoder (frame conditions, chains).
    pub encoder: bool,
    /// Load the ×2 latent upsampler (`generate --two-stage`).
    pub upsampler: bool,
    /// The DiT's directory (`config.json` + weights) instead of
    /// `<model_dir>/transformer`, e.g. `<model_dir>/transformer_full`.
    pub transformer_dir: Option<PathBuf>,
    /// LoRAs merged into the DiT and the text connectors at load (LTX
    /// original-format or Diffusers PEFT files) at their strengths.
    pub lora: Vec<(PathBuf, f32)>,
    /// The text encoder's and the connectors' formats.
    pub text: TextWeights,
}

/// The text encoder's language-layer format (`--encoder-weights`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum EncoderWeights {
    /// int8 when there is an int8 tree (`--encoder-int8`, or
    /// `<model-dir>/text_encoder_int8` from `ltx quantize-encoder`), else the
    /// checkpoint's bf16.
    #[default]
    Auto,
    Bf16,
    /// The int8 tree when there is one, else `text_encoder/` quantized at
    /// load (the same codes).
    Int8,
}

/// How the text side is stored and loaded.
#[derive(Clone, Debug, Default)]
pub struct TextWeights {
    pub encoder: EncoderWeights,
    /// `--encoder-int8` (default `<model-dir>/text_encoder_int8`).
    pub encoder_int8: Option<PathBuf>,
    /// The connectors' block linears when `connectors/` stores them plain
    /// (native or int8; a stored file decides its own).
    pub connectors: WeightQuant,
    /// `--text-service URL`: Gemma's states from text-encoder-rs; no
    /// `text_encoder*/` or tokenizer is read.
    pub service: Option<String>,
}

/// The text encoder directory and the format its unstored linears load in.
pub fn text_encoder_dir(root: &Path, t: &TextWeights) -> Result<(PathBuf, WeightQuant)> {
    let tree = match &t.encoder_int8 {
        Some(d) if !d.is_dir() => bail!("--encoder-int8 {}: not a directory", d.display()),
        Some(d) => Some(d.clone()),
        None => Some(root.join("text_encoder_int8")).filter(|d| d.is_dir()),
    };
    let bf16 = root.join("text_encoder");
    Ok(match (t.encoder, tree) {
        (EncoderWeights::Bf16, _) if t.encoder_int8.is_some() => {
            bail!("--encoder-int8 with --encoder-weights bf16")
        }
        (EncoderWeights::Bf16, _) => (bf16, WeightQuant::Native),
        (EncoderWeights::Int8 | EncoderWeights::Auto, Some(d)) => (d, WeightQuant::Int8),
        (EncoderWeights::Int8, None) => (bf16, WeightQuant::Int8),
        (EncoderWeights::Auto, None) => (bf16, WeightQuant::Native),
    })
}

/// The `component` halves of `--lora` files.
fn adapters(lora: &[(PathBuf, f32)], component: &str) -> Result<Vec<ltx_core::lora::Adapter>> {
    let mut out = Vec::new();
    for (p, s) in lora {
        let original = SafetensorsDir::open(p)
            .with_context(|| format!("LoRA {}", p.display()))?
            .names()
            .any(|n| ltx_core::lora::ltx_original_to_diffusers(n).is_some());
        let a = match (original, component) {
            (true, _) => ltx_core::lora::Adapter::open_ltx_file(p, component, *s),
            // A Diffusers / PEFT file (`transformer.…`): the DiT half only.
            (false, "transformer") => ltx_core::lora::Adapter::open_with(p, None, None, *s),
            (false, _) => continue,
        }
        .with_context(|| format!("LoRA {}", p.display()))?;
        if !a.is_empty() {
            out.push(a);
        }
    }
    Ok(out)
}

/// `src` with `adapters` merged in, checking every LoRA module was used.
fn with_lora<T>(
    src: &dyn ltx_core::weights::WeightSource,
    adapters: &[ltx_core::lora::Adapter],
    what: &str,
    load: impl FnOnce(&dyn ltx_core::weights::WeightSource) -> ltx_core::Result<T>,
) -> Result<T> {
    if adapters.is_empty() {
        return Ok(load(src)?);
    }
    let m = ltx_core::lora::Merged::new(src, adapters);
    let out = load(&m)?;
    let unused = m.unused();
    if !unused.is_empty() {
        bail!(
            "{what}: {} LoRA modules match nothing, first `{}`",
            unused.len(),
            unused[0]
        );
    }
    Ok(out)
}

pub fn load<B: Backend>(be: &B, a: &LoadArgs) -> Result<Loaded<B>> {
    if a.synthetic {
        if a.transformer_dir.is_some() {
            bail!("--transformer-dir loads real weights; --synthetic has none");
        }
        let s = Synthetic { seed: 7 };
        let (dl, cl) = (
            adapters(&a.lora, "transformer")?,
            adapters(&a.lora, "connectors")?,
        );
        let dit = with_lora(&s, &dl, "transformer", |w| {
            LtxDit::load(be, LtxDitConfig::tiny(), w, &LoadOptions { quant: a.quant })
        })?;
        let vae = VideoVae::load(be, VaeConfig::tiny(), &s, a.encoder, true)?;
        let (audio_vae, vocoder) = if a.audio {
            (
                Some(AudioVae::load(be, AudioVaeConfig::tiny(), &s)?),
                Some(Vocoder::load(be, VocoderConfig::tiny(), &s)?),
            )
        } else {
            (None, None)
        };
        let te_quant = match a.text.encoder {
            EncoderWeights::Int8 => WeightQuant::Int8,
            _ => WeightQuant::Native,
        };
        let gemma = Gemma::load(be, &s, GemmaConfig::tiny(), te_quant, true)?;
        let connectors = with_lora(&s, &cl, "connectors", |w| {
            Connectors::load_as(be, w, ConnectorsConfig::tiny(), a.text.connectors)
        })?;
        let upsampler = match a.upsampler {
            true => Some(LatentUpsampler::load(
                be,
                LatentUpsamplerConfig::tiny(),
                &s,
            )?),
            false => None,
        };
        return Ok(Loaded {
            upsampler,
            duration: None,
            pipeline: Pipeline {
                dit,
                vae,
                audio_vae,
                vocoder,
            },
            text: Text {
                source: match &a.text.service {
                    Some(url) => TextSource::Service(crate::textsvc::TextService::new(url)?),
                    None => TextSource::Local {
                        tokenizer: None,
                        gemma,
                        layers: None,
                    },
                },
                connectors,
                max_len: 16,
            },
        });
    }
    let Some(root) = a.model_dir.as_deref() else {
        bail!("--model-dir <Lightricks/LTX-2.5-Diffusers download> or --synthetic");
    };
    let t0 = std::time::Instant::now();
    let tdir = a
        .transformer_dir
        .clone()
        .unwrap_or_else(|| root.join("transformer"));
    let (dl, cl) = (
        adapters(&a.lora, "transformer")?,
        adapters(&a.lora, "connectors")?,
    );
    let dit_cfg = LtxDitConfig::from_json(&json_in(&tdir)?)?;
    let tsrc = SafetensorsDir::open(&tdir).with_context(|| format!("open {}", tdir.display()))?;
    eprintln!("transformer: {}", stored_format(&tsrc, a.quant));
    let dit = with_lora(&tsrc, &dl, "transformer", |w| {
        LtxDit::load(be, dit_cfg, w, &LoadOptions { quant: a.quant })
    })?;
    eprintln!(
        "transformer ({}) loaded in {:.1}s",
        tdir.display(),
        t0.elapsed().as_secs_f64()
    );
    let vae = VideoVae::load(
        be,
        VaeConfig::from_json(&json(root, "vae")?)?,
        &dir(root, "vae")?,
        a.encoder,
        true,
    )?;
    let (audio_vae, vocoder) = if a.audio {
        (
            Some(AudioVae::load(
                be,
                AudioVaeConfig::ltx25(),
                &dir(root, "audio_vae")?,
            )?),
            Some(Vocoder::load(
                be,
                VocoderConfig::ltx25(),
                &dir(root, "vocoder")?,
            )?),
        )
    } else {
        (None, None)
    };
    // With --text-service no text encoder is on the box: its states come
    // from text-encoder-rs per prompt.
    let local = match &a.text.service {
        Some(_) => {
            eprintln!(
                "text encoder: none (text-encoder-rs, {})",
                crate::textsvc::ENCODER_ID
            );
            None
        }
        None => {
            let (te_dir, te_quant) = text_encoder_dir(root, &a.text)?;
            let te = SafetensorsDir::open(&te_dir)
                .with_context(|| format!("open {}", te_dir.display()))?;
            // Layers are read per prompt unless LTX_TEXT_RESIDENT=1 (23.9 GB in bf16).
            // Resident when the device has room for the layers plus a reserve for
            // activations and the VAE decode (`auto`, as h3-rs's encoder placement);
            // else read per prompt (35 s per prompt on an RTX PRO 6000 from NVMe).
            // `LTX_TEXT_RESIDENT=1 | 0` forces it.
            let need: u64 = te
                .files()
                .iter()
                .filter_map(|f| std::fs::metadata(f).ok().map(|m| m.len()))
                .sum();
            let reserve = 16u64 << 30;
            let resident = match std::env::var("LTX_TEXT_RESIDENT").as_deref() {
                Ok("1") => true,
                Ok("0") => false,
                _ => be
                    .memory_free()
                    .is_some_and(|free| free as u64 >= need + reserve),
            };
            eprintln!(
                "text encoder: {} {} ({}, {:.1} GB; device free {})",
                te_dir.display(),
                if resident {
                    "resident"
                } else {
                    "streamed per prompt"
                },
                stored_format(&te, te_quant),
                need as f64 / 1e9,
                be.memory_free()
                    .map_or("unknown".into(), |f| format!("{:.1} GB", f as f64 / 1e9))
            );
            let gemma = Gemma::open(be, &te, GemmaConfig::ltx25(), te_quant, resident)?;
            Some((gemma, (!resident).then_some(te)))
        }
    };
    let cdir = dir(root, "connectors")?;
    eprintln!("connectors: {}", stored_format(&cdir, a.text.connectors));
    let connectors = with_lora(&cdir, &cl, "connectors", |w| {
        Connectors::load_as(be, w, ConnectorsConfig::ltx25(), a.text.connectors)
    })?;
    let upsampler = match a.upsampler {
        true => {
            let cfg: serde_json::Value = serde_json::from_str(&json(root, "latent_upsampler")?)
                .context("latent_upsampler/config.json")?;
            Some(LatentUpsampler::load(
                be,
                LatentUpsamplerConfig::from_json(&cfg)?,
                &dir(root, "latent_upsampler")?,
            )?)
        }
        false => None,
    };
    let duration = match component_dir(Some(root), a.extras_dir.as_deref(), "duration_head") {
        Some(d) => {
            let cfg: serde_json::Value =
                serde_json::from_str(&json_in(&d)?).context("duration_head/config.json")?;
            let src = SafetensorsDir::open(&d).with_context(|| format!("open {}", d.display()))?;
            Some(DurationHead::load(
                be,
                &src,
                DurationHeadConfig::from_json(&cfg)?,
            )?)
        }
        None => None,
    };
    let source = match (local, &a.text.service) {
        (Some((gemma, layers)), _) => {
            let tok = root.join("tokenizer").join("tokenizer.json");
            let tokenizer = Tokenizer::from_file(&tok)
                .with_context(|| format!("tokenizer {}", tok.display()))?;
            TextSource::Local {
                tokenizer: Some(tokenizer),
                gemma,
                layers,
            }
        }
        (None, Some(url)) => TextSource::Service(crate::textsvc::TextService::new(url)?),
        (None, None) => unreachable!(),
    };
    eprintln!(
        "all components loaded in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(Loaded {
        upsampler,
        duration,
        pipeline: Pipeline {
            dit,
            vae,
            audio_vae,
            vocoder,
        },
        text: Text {
            source,
            connectors,
            max_len: MAX_TEXT,
        },
    })
}

/// What a component directory's linears load as: the format an `ltx
/// quantize` / `quantize-encoder` file names in its metadata (it is read as
/// stored; `--weights` and the like do not re-quantize it), else `asked`.
pub fn stored_format(src: &SafetensorsDir, asked: WeightQuant) -> String {
    match src.metadata("ltx.weights") {
        Some(w) if src.metadata("ltx.format").as_deref() == Some("quant/1") => {
            if asked.is_quantized() && asked.to_string() != w {
                eprintln!(
                    "note: {} stores {w}; the stored codes are used, not {asked}",
                    src.files()
                        .first()
                        .and_then(|f| f.parent())
                        .map_or("the checkpoint".into(), |p| p.display().to_string())
                );
            }
            format!("stored {w}")
        }
        _ => format!("{asked} at load"),
    }
}

/// A second DiT (and, when the adapters have a connectors half, second
/// connectors) with `lora` merged: the DFR detailing pass's model, beside
/// the plain DiT the other passes run.
pub fn load_detailer<B: Backend>(
    be: &B,
    a: &LoadArgs,
    lora: &[(PathBuf, f32)],
) -> Result<(LtxDit<B>, Option<Connectors<B>>)> {
    let (dl, cl) = (
        adapters(lora, "transformer")?,
        adapters(lora, "connectors")?,
    );
    if dl.is_empty() {
        bail!(
            "--lora: no transformer modules in {:?}",
            lora.iter().map(|(p, _)| p).collect::<Vec<_>>()
        );
    }
    let opts = LoadOptions { quant: a.quant };
    if a.synthetic {
        let s = Synthetic { seed: 7 };
        let dit = with_lora(&s, &dl, "transformer", |w| {
            LtxDit::load(be, LtxDitConfig::tiny(), w, &opts)
        })?;
        let conn = match cl.is_empty() {
            true => None,
            false => Some(with_lora(&s, &cl, "connectors", |w| {
                Connectors::load(be, w, ConnectorsConfig::tiny())
            })?),
        };
        return Ok((dit, conn));
    }
    let root = a.model_dir.as_deref().context("--model-dir")?;
    let tdir = a
        .transformer_dir
        .clone()
        .unwrap_or_else(|| root.join("transformer"));
    let cfg = LtxDitConfig::from_json(&json_in(&tdir)?)?;
    let src = SafetensorsDir::open(&tdir).with_context(|| format!("open {}", tdir.display()))?;
    let dit = with_lora(&src, &dl, "transformer", |w| {
        LtxDit::load(be, cfg, w, &opts)
    })?;
    let conn = match cl.is_empty() {
        true => None,
        false => Some(with_lora(
            &dir(root, "connectors")?,
            &cl,
            "connectors",
            |w| Connectors::load_as(be, w, ConnectorsConfig::ltx25(), a.text.connectors),
        )?),
    };
    Ok((dit, conn))
}

/// The ×2 temporal latent upsampler (`temporal_latent_upsampler/`, under
/// the model directory or the extras tree; the tiny temporal config on
/// synthetic weights).
pub fn load_temporal_upsampler<B: Backend>(be: &B, a: &LoadArgs) -> Result<LatentUpsampler<B>> {
    if a.synthetic {
        let cfg = LatentUpsamplerConfig::tiny_with(
            ltx_model::latent_upsampler::UpsampleMode::Temporal,
            3,
        );
        return Ok(LatentUpsampler::load(be, cfg, &Synthetic { seed: 13 })?);
    }
    let Some(d) = component_dir(
        a.model_dir.as_deref(),
        a.extras_dir.as_deref(),
        "temporal_latent_upsampler",
    ) else {
        bail!(
            "no temporal_latent_upsampler/ under --model-dir or the extras tree (--extras-dir, default <model-dir>/../ltx25-extras)"
        );
    };
    let cfg: serde_json::Value =
        serde_json::from_str(&json_in(&d)?).context("temporal_latent_upsampler/config.json")?;
    let cfg = LatentUpsamplerConfig::from_json(&cfg)?;
    if cfg.mode != ltx_model::latent_upsampler::UpsampleMode::Temporal {
        bail!(
            "{}: not a temporal ×2 upsampler ({:?})",
            d.display(),
            cfg.mode
        );
    }
    let src = SafetensorsDir::open(&d).with_context(|| format!("open {}", d.display()))?;
    eprintln!("temporal latent upsampler: {}", d.display());
    Ok(LatentUpsampler::load(be, cfg, &src)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-request-at-a-time HTTP server answering every POST with `blob`
    /// after `fail` 503s; it records the requests' Authorization headers.
    fn fake_service(
        blob: Vec<u8>,
        fail: usize,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let rec = seen.clone();
        std::thread::spawn(move || {
            let mut left = fail;
            for s in l.incoming().flatten() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let (mut len, mut auth, mut line) = (0usize, String::new(), String::new());
                r.read_line(&mut line).unwrap();
                let path = line.split(' ').nth(1).unwrap_or("").to_string();
                loop {
                    line.clear();
                    r.read_line(&mut line).unwrap();
                    let t = line.trim_end();
                    if t.is_empty() {
                        break;
                    }
                    let (k, v) = t.split_once(':').unwrap();
                    match k.to_ascii_lowercase().as_str() {
                        "content-length" => len = v.trim().parse().unwrap(),
                        "authorization" => auth = v.trim().to_string(),
                        _ => {}
                    }
                }
                let mut body = vec![0; len];
                r.read_exact(&mut body).unwrap();
                rec.lock().unwrap().push(format!("{path} {auth}"));
                let mut s = s;
                if left > 0 {
                    left -= 1;
                    s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                } else {
                    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Cache: miss\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", blob.len()).unwrap();
                    s.write_all(&blob).unwrap();
                }
            }
        });
        (url, seen)
    }

    #[test]
    fn a_text_services_states_give_the_local_encoders_context() {
        let be = ltx_cpu::Cpu;
        let args = || LoadArgs {
            model_dir: None,
            extras_dir: None,
            synthetic: true,
            quant: WeightQuant::Native,
            audio: false,
            encoder: false,
            upsampler: false,
            transformer_dir: None,
            lora: Vec::new(),
            text: TextWeights::default(),
        };
        let prompt = "  a red fox in the snow ";
        let m = load(&be, &args()).unwrap();
        let want = m.text.encode(&be, prompt).unwrap();
        let st = m.text.local_states(&be, prompt).unwrap();
        let (url, seen) = fake_service(crate::textsvc::pack_f32(st.n, st.dim, &st.data), 2);
        // SAFETY: the only test that reads this variable.
        unsafe { std::env::set_var("LTX_TEXT_SERVICE_TOKEN", "t0ken-for-the-test") };
        let svc = crate::textsvc::TextService::new(&url).unwrap();
        let got = m.text.with_service(svc).encode(&be, prompt).unwrap();
        assert_eq!(got.seq_len, want.seq_len);
        assert_eq!(be.download(&got.video), be.download(&want.video));
        assert_eq!(be.download(&got.audio), be.download(&want.audio));
        assert_eq!(got.mask, want.mask);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3, "two 503s waited out, then the states");
        assert!(
            seen.iter()
                .all(|r| r == "/v1/gemma-4-12b/ltx2.5@v1/encode Bearer t0ken-for-the-test")
        );
    }

    #[test]
    fn components_fall_back_to_the_sibling_extras_tree() {
        let d = std::env::temp_dir().join(format!("ltx-extras-{}", std::process::id()));
        let (model, extras) = (d.join("ltx25"), d.join("ltx25-extras"));
        std::fs::create_dir_all(model.join("duration_head")).unwrap();
        std::fs::create_dir_all(extras.join("duration_head")).unwrap();
        std::fs::create_dir_all(extras.join("temporal_latent_upsampler")).unwrap();
        let other = d.join("other");
        std::fs::create_dir_all(other.join("prompt_enhancer")).unwrap();
        // The model directory first, then the sibling tree.
        assert_eq!(
            component_dir(Some(&model), None, "duration_head"),
            Some(model.join("duration_head"))
        );
        assert_eq!(
            component_dir(Some(&model), None, "temporal_latent_upsampler"),
            Some(
                model
                    .join("..")
                    .join("ltx25-extras")
                    .join("temporal_latent_upsampler")
            )
        );
        assert_eq!(component_dir(Some(&model), None, "prompt_enhancer"), None);
        // An explicit --extras-dir replaces the sibling.
        assert_eq!(
            component_dir(Some(&model), Some(&other), "prompt_enhancer"),
            Some(other.join("prompt_enhancer"))
        );
        assert_eq!(
            component_dir(Some(&model), Some(&other), "temporal_latent_upsampler"),
            None
        );
        std::fs::remove_dir_all(&d).ok();
    }
}
