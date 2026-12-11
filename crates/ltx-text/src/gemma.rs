//! Gemma 4 (transformers' `Gemma4UnifiedForConditionalGeneration`, text path
//! only) as LTX-2.5's text encoder: token ids → the 49 hidden states the
//! connectors stack (the scaled embeddings, layers 1..47's outputs, and the
//! final-normed output of layer 48: transformers overwrites the last recorded
//! hidden state with `last_hidden_state`).
//!
//! Per layer: `h += post_attn_norm(attn(input_norm(h)))`, `h +=
//! post_ff_norm(mlp(pre_ff_norm(h)))`, `h *= layer_scalar`. Attention has
//! per-head q/k RMSNorm (weighted) and v RMSNorm (no weight), scaling 1
//! (folded here into `q_norm` as `·√head_dim`, since the backend's attention
//! scales by `1/√head_dim`), causal. Sliding layers: head_dim 256, 8 KV heads,
//! RoPE θ = 1e4 over the whole head, window 1024. Full layers (every 6th):
//! head_dim 512, 1 KV head, `attention_k_eq_v` (V is the k projection before
//! `k_norm`), "proportional" RoPE θ = 1e6 on the first 64 of the 256 rotate-half
//! pairs (pair `i` ↔ `i + 256`; frequencies `θ^(−2i/512)`), the other pairs
//! unrotated. MLP: `down(gelu_tanh(gate(x)) · up(x))`. Embeddings scaled by
//! `√hidden` in the table's dtype (bf16: 62.0 for 3840).
//!
//! Only the real tokens run: with left padding and the pad keys masked, a
//! real token's states do not depend on the padding (RoPE is relative, so the
//! position offset `pos0` only changes rounding; it is kept equal to the
//! pipeline's `seq_len − n` anyway). The connectors replace the pad rows with
//! registers, so pad rows' states are never needed. A sliding window of 1024
//! at ≤ 1024 tokens is plain causal attention (keys `q − k < window`); longer
//! inputs are refused rather than windowed.

use ltx_core::{
    Error, Result,
    backend::{Act, Backend, Gate, HeadNorm, Modulation, Rope},
    quant::WeightQuant,
    weights::{Manifest, SafetensorsDir, WeightSource, bytes_to_f32},
};
use ltx_model::linear::{self, Linear, Shapes};

#[derive(Debug, Clone, PartialEq)]
pub struct GemmaConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    /// Sliding layers.
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Full-attention layers.
    pub global_kv_heads: usize,
    pub global_head_dim: usize,
    pub k_eq_v: bool,
    /// Per layer: `true` = full attention.
    pub full: Vec<bool>,
    pub sliding_window: usize,
    pub local_theta: f64,
    pub global_theta: f64,
    pub global_partial_rotary: f64,
    pub vocab: usize,
    pub eps: f32,
    pub pad_id: u32,
}

impl GemmaConfig {
    /// `text_encoder/config.json` `text_config` of `Lightricks/LTX-2.5-Diffusers`.
    pub fn ltx25() -> Self {
        Self {
            hidden: 3840,
            intermediate: 15360,
            heads: 16,
            kv_heads: 8,
            head_dim: 256,
            global_kv_heads: 1,
            global_head_dim: 512,
            k_eq_v: true,
            full: (0..48).map(|i| i % 6 == 5).collect(),
            sliding_window: 1024,
            local_theta: 1e4,
            global_theta: 1e6,
            global_partial_rotary: 0.25,
            vocab: 262144,
            eps: 1e-6,
            pad_id: 0,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_text.py`): hidden 64,
    /// 3 layers (sliding, full, full) → 4 stacked states.
    pub fn tiny() -> Self {
        Self {
            hidden: 64,
            intermediate: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            global_kv_heads: 1,
            global_head_dim: 32,
            k_eq_v: true,
            full: vec![false, true, true],
            sliding_window: 16,
            local_theta: 1e4,
            global_theta: 1e6,
            global_partial_rotary: 0.25,
            vocab: 300,
            eps: 1e-6,
            pad_id: 0,
        }
    }

    pub fn layers(&self) -> usize {
        self.full.len()
    }

    /// Hidden states handed to the connectors (`layers + 1`).
    pub fn states(&self) -> usize {
        self.layers() + 1
    }

    /// `(head_dim, kv_heads, has v_proj)` of layer `l`.
    pub fn attn_dims(&self, l: usize) -> (usize, usize, bool) {
        if self.full[l] {
            (self.global_head_dim, self.global_kv_heads, !self.k_eq_v)
        } else {
            (self.head_dim, self.kv_heads, true)
        }
    }
}

const LM: &str = "model.language_model";

/// Every key and shape the text path reads (the vision / audio embedders are
/// not read).
pub fn manifest(cfg: &GemmaConfig) -> Manifest {
    let h = cfg.hidden;
    let mut m: Manifest = vec![
        (format!("{LM}.embed_tokens.weight"), vec![cfg.vocab, h]),
        (format!("{LM}.norm.weight"), vec![h]),
    ];
    for l in 0..cfg.layers() {
        let p = format!("{LM}.layers.{l}");
        let (hd, kvh, has_v) = cfg.attn_dims(l);
        m.push((format!("{p}.layer_scalar"), vec![1]));
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            m.push((format!("{p}.{n}.weight"), vec![h]));
        }
        m.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![cfg.heads * hd, h],
        ));
        m.push((format!("{p}.self_attn.k_proj.weight"), vec![kvh * hd, h]));
        if has_v {
            m.push((format!("{p}.self_attn.v_proj.weight"), vec![kvh * hd, h]));
        }
        m.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, cfg.heads * hd],
        ));
        m.push((format!("{p}.self_attn.q_norm.weight"), vec![hd]));
        m.push((format!("{p}.self_attn.k_norm.weight"), vec![hd]));
        m.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![cfg.intermediate, h],
        ));
        m.push((format!("{p}.mlp.up_proj.weight"), vec![cfg.intermediate, h]));
        m.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![h, cfg.intermediate],
        ));
    }
    m
}

/// The language layers' linear format for `quant`: the checkpoint's
/// precision, or int8 weight-only ([`ltx_core::quant::Q8`], the same codes
/// as a [`write_int8_tree`] tree, which is read as it is stored whatever
/// `quant` says).
pub fn text_format(quant: WeightQuant) -> Result<WeightQuant> {
    match quant {
        WeightQuant::Native | WeightQuant::Int8 => Ok(quant),
        q => Err(Error::Config(format!(
            "text encoder weights: native or int8, not {q}"
        ))),
    }
}

/// Whether manifest name `name` (no `.weight`) is a language-layer linear
/// (the ones int8 quantizes).
pub fn is_layer_linear(key: &str) -> bool {
    key.starts_with(&format!("{LM}.layers."))
        && [
            ".self_attn.q_proj",
            ".self_attn.k_proj",
            ".self_attn.v_proj",
            ".self_attn.o_proj",
            ".mlp.gate_proj",
            ".mlp.up_proj",
            ".mlp.down_proj",
        ]
        .iter()
        .any(|s| key.ends_with(s))
}

/// Write the text path of `src` (every [`manifest`] tensor) to `out` with the
/// language layers' linears as int8 codes (`<key>.weight.q8` + `.scale`,
/// [`ltx_core::export`]) and everything else as stored (the bf16 embedding
/// table stays bf16): a complete text encoder `Gemma::open` reads instead of
/// `text_encoder/`, half the bytes, bit-identical to `--encoder-weights int8`
/// at load. `on_tensor(name, bytes so far)` reports progress.
pub fn write_int8_tree(
    src: &dyn WeightSource,
    cfg: &GemmaConfig,
    out: &std::path::Path,
    shard_bytes: usize,
    on_tensor: &mut dyn FnMut(&str, usize),
) -> Result<usize> {
    use ltx_core::export::{ShardWriter, quantize_with};
    let meta = std::collections::HashMap::from([
        ("ltx.format".to_string(), "quant/1".to_string()),
        ("ltx.weights".to_string(), "int8".to_string()),
        ("ltx.variant".to_string(), "text_encoder".to_string()),
    ]);
    let mut w = ShardWriter::new(out, "model", shard_bytes, meta)?;
    let fmt = |k: &str| {
        if is_layer_linear(k) {
            WeightQuant::Int8
        } else {
            WeightQuant::Native
        }
    };
    quantize_with(src, &manifest(cfg), &fmt, None, &mut |t| {
        let name = t.0.clone();
        w.push(t)?;
        on_tensor(&name, w.bytes());
        Ok(())
    })?;
    w.finish()
}

/// The embedding table on the host (only `n` rows per prompt are read).
pub enum EmbedTable {
    F32(Vec<f32>),
    /// bf16 bits, as the checkpoint stores them.
    Bf16(Vec<u16>),
}

pub struct Layer<B: Backend> {
    pub full: bool,
    in_ln: B::Buf,
    post_attn_ln: B::Buf,
    pre_ff_ln: B::Buf,
    post_ff_ln: B::Buf,
    /// `[q | k | v]` stacked along the output axis (`v` absent on k_eq_v layers).
    qkv: Linear<B>,
    o: Linear<B>,
    /// `q_norm · √head_dim`.
    q_norm: B::Buf,
    k_norm: B::Buf,
    gate: Linear<B>,
    up: Linear<B>,
    down: Linear<B>,
    scalar: f32,
}

impl<B: Backend> Layer<B> {
    pub fn load(
        be: &B,
        src: &dyn WeightSource,
        shapes: &Shapes,
        cfg: &GemmaConfig,
        l: usize,
        quant: WeightQuant,
    ) -> Result<Self> {
        let p = format!("{LM}.layers.{l}");
        let (hd, _, has_v) = cfg.attn_dims(l);
        let v = |n: &str| linear::vector(be, src, &format!("{p}.{n}.weight"), cfg.hidden);
        let (q, k, vv) = (
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
        );
        let mut qkv_keys = vec![q.as_str(), k.as_str()];
        if has_v {
            qkv_keys.push(vv.as_str());
        }
        let fmt = text_format(quant)?;
        let lin = |keys: &[&str]| linear::load_as(be, src, shapes, keys, false, fmt);
        let sq = (hd as f32).sqrt();
        let q_norm: Vec<f32> = src
            .get(&format!("{p}.self_attn.q_norm.weight"), &[hd])?
            .iter()
            .map(|w| w * sq)
            .collect();
        Ok(Self {
            full: cfg.full[l],
            in_ln: v("input_layernorm")?,
            post_attn_ln: v("post_attention_layernorm")?,
            pre_ff_ln: v("pre_feedforward_layernorm")?,
            post_ff_ln: v("post_feedforward_layernorm")?,
            qkv: lin(&qkv_keys)?,
            o: lin(&[&format!("{p}.self_attn.o_proj")])?,
            q_norm: be.upload(&q_norm),
            k_norm: linear::vector(be, src, &format!("{p}.self_attn.k_norm.weight"), hd)?,
            gate: lin(&[&format!("{p}.mlp.gate_proj")])?,
            up: lin(&[&format!("{p}.mlp.up_proj")])?,
            down: lin(&[&format!("{p}.mlp.down_proj")])?,
            scalar: src.get(&format!("{p}.layer_scalar"), &[1])?[0],
        })
    }
}

/// Rotary tables `[n, head_dim/2]` (rotate-half over the whole head) for
/// positions `pos0..pos0 + n`.
pub(crate) fn rope_tables(
    n: usize,
    pos0: usize,
    hd: usize,
    theta: f64,
    rotated_pairs: usize,
) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    // transformers: inv_freq = 1 / θ^(2i / head_dim) in f32; freqs = pos · inv_freq in f32.
    let inv: Vec<f32> = (0..half)
        .map(|i| {
            if i < rotated_pairs {
                (1.0 / theta.powf((2 * i) as f64 / hd as f64)) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mut cos = vec![0f32; n * half];
    let mut sin = vec![0f32; n * half];
    for r in 0..n {
        let p = (pos0 + r) as f32;
        for i in 0..half {
            let a = (p * inv[i]) as f64;
            cos[r * half + i] = a.cos() as f32;
            sin[r * half + i] = a.sin() as f32;
        }
    }
    (cos, sin)
}

pub struct Gemma<B: Backend> {
    pub cfg: GemmaConfig,
    embed: EmbedTable,
    embed_scale: f32,
    norm: B::Buf,
    /// Empty when streamed ([`Gemma::encode_streamed`]).
    layers: Vec<Layer<B>>,
    shapes: Shapes,
    quant: WeightQuant,
}

fn bf16_round(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

impl<B: Backend> Gemma<B> {
    fn check(src: &dyn WeightSource, cfg: &GemmaConfig) -> Result<Shapes> {
        let m = manifest(cfg);
        let missing = ltx_core::weights::missing(src, &m);
        if !missing.is_empty() {
            return Err(Error::Weights(format!(
                "Gemma text encoder: missing {} keys, first `{}`",
                missing.len(),
                missing[0]
            )));
        }
        Ok(m.into_iter().collect())
    }

    fn with_embed(
        be: &B,
        src: &dyn WeightSource,
        cfg: GemmaConfig,
        quant: WeightQuant,
        resident: bool,
        embed: EmbedTable,
    ) -> Result<Self> {
        text_format(quant)?;
        let shapes = Self::check(src, &cfg)?;
        let scale = (cfg.hidden as f32).sqrt();
        // transformers casts the scale to the table's dtype.
        let embed_scale = match embed {
            EmbedTable::F32(_) => scale,
            EmbedTable::Bf16(_) => bf16_round(scale),
        };
        let layers = if resident {
            (0..cfg.layers())
                .map(|l| Layer::load(be, src, &shapes, &cfg, l, quant))
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            norm: linear::vector(be, src, &format!("{LM}.norm.weight"), cfg.hidden)?,
            embed,
            embed_scale,
            layers,
            shapes,
            quant,
            cfg,
        })
    }

    /// From any source (the table is read as f32). `resident` false keeps only
    /// the embeddings and the final norm; layers are then read per prompt by
    /// [`Gemma::encode_streamed`].
    pub fn load(
        be: &B,
        src: &dyn WeightSource,
        cfg: GemmaConfig,
        quant: WeightQuant,
        resident: bool,
    ) -> Result<Self> {
        let embed = EmbedTable::F32(src.get(
            &format!("{LM}.embed_tokens.weight"),
            &[cfg.vocab, cfg.hidden],
        )?);
        Self::with_embed(be, src, cfg, quant, resident, embed)
    }

    /// From the checkpoint's `text_encoder/` shards: a bf16 table stays bf16
    /// bits on the host (2 GB instead of 4).
    pub fn open(
        be: &B,
        dir: &SafetensorsDir,
        cfg: GemmaConfig,
        quant: WeightQuant,
        resident: bool,
    ) -> Result<Self> {
        let name = format!("{LM}.embed_tokens.weight");
        let (dt, shape, bytes) = dir.raw(&name)?;
        if shape != [cfg.vocab, cfg.hidden] {
            return Err(Error::Weights(format!(
                "`{name}` is {shape:?}, expected [{}, {}]",
                cfg.vocab, cfg.hidden
            )));
        }
        let embed = if dt == safetensors::Dtype::BF16 {
            EmbedTable::Bf16(
                bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            )
        } else {
            EmbedTable::F32(bytes_to_f32(dt, bytes, &name)?)
        };
        Self::with_embed(be, dir, cfg, quant, resident, embed)
    }

    /// Scaled embedding rows of `ids`, `[n, hidden]`.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut out = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            let id = id as usize;
            if id >= self.cfg.vocab {
                return Err(Error::Msg(format!(
                    "token id {id} ≥ vocab {}",
                    self.cfg.vocab
                )));
            }
            match &self.embed {
                EmbedTable::F32(t) => {
                    out.extend(t[id * h..][..h].iter().map(|v| v * self.embed_scale))
                }
                EmbedTable::Bf16(t) => out.extend(
                    t[id * h..][..h]
                        .iter()
                        .map(|&b| f32::from_bits((b as u32) << 16) * self.embed_scale),
                ),
            }
        }
        Ok(out)
    }

    /// Run the real tokens `ids` (positions `pos0..`) and hand every hidden
    /// state `[n, hidden]` to `sink(l, buf)` in order, `l = 0..=layers` (the
    /// last one final-normed). The buffer is reused afterwards: consume it
    /// inside the call.
    pub fn encode(
        &self,
        be: &B,
        ids: &[u32],
        pos0: usize,
        sink: &mut dyn FnMut(usize, &B::Buf) -> Result<()>,
    ) -> Result<()> {
        if self.layers.is_empty() && self.cfg.layers() > 0 {
            return Err(Error::Msg(
                "Gemma loaded without resident layers: use encode_streamed".into(),
            ));
        }
        self.run(
            be,
            ids,
            pos0,
            &mut |l| Ok(LayerHandle::Borrowed(&self.layers[l])),
            sink,
        )
    }

    /// [`Gemma::encode`] reading each layer from `src` as it is needed.
    pub fn encode_streamed(
        &self,
        be: &B,
        src: &dyn WeightSource,
        ids: &[u32],
        pos0: usize,
        sink: &mut dyn FnMut(usize, &B::Buf) -> Result<()>,
    ) -> Result<()> {
        let (shapes, cfg, quant) = (&self.shapes, &self.cfg, self.quant);
        self.run(
            be,
            ids,
            pos0,
            &mut |l| {
                Ok(LayerHandle::Owned(Layer::load(
                    be, src, shapes, cfg, l, quant,
                )?))
            },
            sink,
        )
    }

    fn run<'a>(
        &'a self,
        be: &B,
        ids: &[u32],
        pos0: usize,
        layer: &mut dyn FnMut(usize) -> Result<LayerHandle<'a, B>>,
        sink: &mut dyn FnMut(usize, &B::Buf) -> Result<()>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (n, hdim) = (ids.len(), cfg.hidden);
        if n == 0 {
            return Err(Error::Msg("empty prompt".into()));
        }
        if n > cfg.sliding_window && cfg.full.iter().any(|f| !f) {
            return Err(Error::Msg(format!(
                "{n} tokens exceed Gemma's sliding window {}: not supported",
                cfg.sliding_window
            )));
        }
        let h = be.upload(&self.embed(ids)?);
        sink(0, &h)?;
        // Rotary tables for both kinds.
        let (lc, ls) = rope_tables(n, pos0, cfg.head_dim, cfg.local_theta, cfg.head_dim / 2);
        let rot = (cfg.global_partial_rotary * cfg.global_head_dim as f64 / 2.0) as usize;
        let (gc, gs) = rope_tables(n, pos0, cfg.global_head_dim, cfg.global_theta, rot);
        let (lc, ls, gc, gs) = (
            be.upload_table(&lc),
            be.upload_table(&ls),
            be.upload_table(&gc),
            be.upload_table(&gs),
        );
        let maxhd = cfg.head_dim.max(cfg.global_head_dim);
        let maxkv = cfg.kv_heads.max(cfg.global_kv_heads);
        let qkv_w = cfg.heads * maxhd + 2 * maxkv * maxhd;
        let normed = be.alloc(n * hdim);
        let a = be.alloc(n * hdim);
        let a2 = be.alloc(n * hdim);
        let qkv = be.alloc(n * qkv_w);
        let (qh, kh, vh) = (
            be.alloc(n * cfg.heads * maxhd),
            be.alloc(n * maxkv * maxhd),
            be.alloc(n * maxkv * maxhd),
        );
        let o = be.alloc(n * cfg.heads * maxhd);
        let (g, u, m) = (
            be.alloc(n * cfg.intermediate),
            be.alloc(n * cfg.intermediate),
            be.alloc(n * cfg.intermediate),
        );
        let eps = cfg.eps;
        for l in 0..cfg.layers() {
            let lay = layer(l)?;
            let lay = lay.get();
            let (hd, kvh, has_v) = cfg.attn_dims(l);
            let (cos, sin) = if lay.full { (&gc, &gs) } else { (&lc, &ls) };
            let width = lay.qkv.rows;
            be.rms_norm(
                &h,
                n,
                hdim,
                Some(&lay.in_ln),
                Modulation::None,
                eps,
                &normed,
            );
            lay.qkv.apply(be, &normed, 0, n, &qkv, 0, None);
            let rope = || Rope { cos, sin, rot: hd };
            be.head_split(
                &qkv,
                n,
                width,
                0,
                cfg.heads,
                hd,
                Some(HeadNorm {
                    w: Some(&lay.q_norm),
                    eps,
                }),
                Some(rope()),
                &qh,
            );
            let kcol = cfg.heads * hd;
            be.head_split(
                &qkv,
                n,
                width,
                kcol,
                kvh,
                hd,
                Some(HeadNorm {
                    w: Some(&lay.k_norm),
                    eps,
                }),
                Some(rope()),
                &kh,
            );
            let vcol = if has_v { kcol + kvh * hd } else { kcol };
            be.head_split(
                &qkv,
                n,
                width,
                vcol,
                kvh,
                hd,
                Some(HeadNorm { w: None, eps }),
                None,
                &vh,
            );
            be.attention(&qh, &kh, &vh, cfg.heads, kvh, n, n, hd, true, &o);
            lay.o.apply(be, &o, 0, n, &a, 0, None);
            be.rms_norm(
                &a,
                n,
                hdim,
                Some(&lay.post_attn_ln),
                Modulation::None,
                eps,
                &a2,
            );
            be.residual_rms_norm(
                &h,
                &a2,
                n,
                hdim,
                Gate::None,
                Some(&lay.pre_ff_ln),
                Modulation::None,
                eps,
                &normed,
            );
            let i = cfg.intermediate;
            be.linear(&normed, 0, n, &lay.gate.w, None, Act::GeluTanh, &g, 0);
            lay.up.apply(be, &normed, 0, n, &u, 0, None);
            // Elementwise product: a per-"channel" scale with one element per channel.
            be.channel_affine(&g, n * i, 1, &u, None, &m);
            lay.down.apply(be, &m, 0, n, &a, 0, None);
            be.rms_norm(
                &a,
                n,
                hdim,
                Some(&lay.post_ff_ln),
                Modulation::None,
                eps,
                &a2,
            );
            // h = (h + ff) · layer_scalar.
            be.axpby(&h, 0, lay.scalar, &a2, 0, lay.scalar, n * hdim);
            if l + 1 < cfg.layers() {
                sink(l + 1, &h)?;
            }
        }
        be.rms_norm(
            &h,
            n,
            hdim,
            Some(&self.norm),
            Modulation::None,
            eps,
            &normed,
        );
        sink(cfg.layers(), &normed)
    }
}

/// A resident layer or one just read for a streamed prompt.
enum LayerHandle<'a, B: Backend> {
    Borrowed(&'a Layer<B>),
    Owned(Layer<B>),
}

impl<B: Backend> LayerHandle<'_, B> {
    fn get(&self) -> &Layer<B> {
        match self {
            LayerHandle::Borrowed(l) => l,
            LayerHandle::Owned(l) => l,
        }
    }
}
