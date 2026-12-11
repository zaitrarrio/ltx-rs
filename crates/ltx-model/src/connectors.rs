//! LTX-2.5's text connectors (diffusers `LTX2TextConnectors`, the
//! `per_modality_projections` path of LTX-2.3 / 2.5): Gemma's 49 stacked
//! hidden states → the video DiT's context `[seq_len, 4096]` and the audio
//! DiT's `[seq_len, 2048]`.
//!
//! Per prompt, with `n` real tokens left-padded to `seq_len`
//! (`max_sequence_length`, 1024 in the pipeline):
//!
//! 1. Every hidden state is RMS-normalised per token over its 3840 channels
//!    (no weight), pad rows zeroed, scaled by `√(hidden / caption_channels)`
//!    per modality and projected by `{video,audio}_text_proj_in` (one linear
//!    over all 49 · 3840 features).
//! 2. Each connector moves the real rows to the front in order and fills rows
//!    `n..seq_len` with its learnable registers (`register[p % R]` at row
//!    `p`). The attention mask is then **all zeros (additive), i.e. nothing
//!    is masked**: the connector blocks attend over all `seq_len` rows, and
//!    the mask returned to the DiT is all ones of length `seq_len`. The
//!    pipeline turns it into a zero bias, so the DiT cross-attends to every
//!    one of the `seq_len` context rows; the context length is
//!    `max_sequence_length`, whatever the prompt length.
//! 3. 8 blocks of `x += attn(rms(x))`, `x += ff(rms(x))` (gated attention:
//!    `2·σ(to_gate_logits(x))` per head on the attention output; q/k RMSNorm
//!    across heads; "split" RoPE with per-head frequencies on positions
//!    `2·p/base − 1`), then a final RMSNorm.
//!
//! Since pad rows are replaced by registers, the text encoder's pad rows never
//! matter: the caller hands in the `n` real rows of each hidden state only
//! ([`Connectors::add_layer`]), and nothing about the padding is materialised.
//!
//! Layout: the checkpoint's projection reads feature `c·L + l` (channel `c` of
//! hidden state `l`); the weight is permuted at load to `l·C + c` so each
//! hidden state lands as a contiguous column block of the stacked input
//! (one [`Backend::box_rows`] scatter per layer, then one GEMM per modality).

use crate::linear::Linear;
use ltx_core::{
    Error, Result,
    backend::{Act, Backend, BoxRows, Gate, Modulation, Rope},
    quant::WeightQuant,
    weights::{Manifest, WeightSource},
};

/// One connector stack (video or audio).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub registers: usize,
    pub gated: bool,
}

impl StackConfig {
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConnectorsConfig {
    /// Gemma's hidden size (3840).
    pub caption_channels: usize,
    /// Stacked hidden states (embeddings + 48 layers = 49).
    pub text_proj_in_factor: usize,
    pub video: StackConfig,
    pub audio: StackConfig,
    pub rope_base_seq_len: usize,
    pub rope_theta: f64,
    pub proj_bias: bool,
    pub eps: f32,
}

impl ConnectorsConfig {
    /// `connectors/config.json` of `Lightricks/LTX-2.5-Diffusers`.
    pub fn ltx25() -> Self {
        Self {
            caption_channels: 3840,
            text_proj_in_factor: 49,
            video: StackConfig {
                heads: 32,
                head_dim: 128,
                layers: 8,
                registers: 128,
                gated: true,
            },
            audio: StackConfig {
                heads: 32,
                head_dim: 64,
                layers: 8,
                registers: 128,
                gated: true,
            },
            rope_base_seq_len: 4096,
            rope_theta: 10000.0,
            proj_bias: true,
            eps: 1e-6,
        }
    }

    /// The parity fixture's (`scripts/reference/fixtures_text.py`) and the
    /// tiny pipeline's: tiny Gemma's 64 × 4 states → video 64, audio 32.
    pub fn tiny() -> Self {
        Self {
            caption_channels: 64,
            text_proj_in_factor: 4,
            video: StackConfig {
                heads: 2,
                head_dim: 32,
                layers: 2,
                registers: 8,
                gated: true,
            },
            audio: StackConfig {
                heads: 2,
                head_dim: 16,
                layers: 2,
                registers: 8,
                gated: true,
            },
            rope_base_seq_len: 16,
            rope_theta: 10000.0,
            proj_bias: true,
            eps: 1e-6,
        }
    }

    /// Width of the stacked input (`C · L`).
    pub fn features(&self) -> usize {
        self.caption_channels * self.text_proj_in_factor
    }
}

fn stack_manifest(m: &mut Manifest, p: &str, s: &StackConfig) {
    let d = s.inner();
    m.push((format!("{p}.learnable_registers"), vec![s.registers, d]));
    for i in 0..s.layers {
        let b = format!("{p}.transformer_blocks.{i}");
        for n in ["to_q", "to_k", "to_v", "to_out.0"] {
            m.push((format!("{b}.attn1.{n}.weight"), vec![d, d]));
            m.push((format!("{b}.attn1.{n}.bias"), vec![d]));
        }
        m.push((format!("{b}.attn1.norm_q.weight"), vec![d]));
        m.push((format!("{b}.attn1.norm_k.weight"), vec![d]));
        if s.gated {
            m.push((format!("{b}.attn1.to_gate_logits.weight"), vec![s.heads, d]));
            m.push((format!("{b}.attn1.to_gate_logits.bias"), vec![s.heads]));
        }
        m.push((format!("{b}.ff.net.0.proj.weight"), vec![4 * d, d]));
        m.push((format!("{b}.ff.net.0.proj.bias"), vec![4 * d]));
        m.push((format!("{b}.ff.net.2.weight"), vec![d, 4 * d]));
        m.push((format!("{b}.ff.net.2.bias"), vec![d]));
    }
}

/// Every Diffusers key and shape the connectors read.
pub fn manifest(cfg: &ConnectorsConfig) -> Manifest {
    let mut m = Manifest::new();
    let f = cfg.features();
    for (name, s) in [("video", &cfg.video), ("audio", &cfg.audio)] {
        m.push((format!("{name}_text_proj_in.weight"), vec![s.inner(), f]));
        if cfg.proj_bias {
            m.push((format!("{name}_text_proj_in.bias"), vec![s.inner()]));
        }
    }
    stack_manifest(&mut m, "video_connector", &cfg.video);
    stack_manifest(&mut m, "audio_connector", &cfg.audio);
    m
}

/// The format `fmt` gives the connectors' linear `key` (no `.weight`): the
/// stacks' attention and FFN linears get `fmt`; the gate logits (halved at
/// load) and the input projections (permuted and scaled at load) stay as
/// stored.
pub fn block_format(key: &str, fmt: WeightQuant) -> WeightQuant {
    let block = (key.starts_with("video_connector.transformer_blocks.")
        || key.starts_with("audio_connector.transformer_blocks."))
        && [
            ".attn1.to_q",
            ".attn1.to_k",
            ".attn1.to_v",
            ".attn1.to_out.0",
            ".ff.net.0.proj",
            ".ff.net.2",
        ]
        .iter()
        .any(|s| key.ends_with(s));
    if block { fmt } else { WeightQuant::Native }
}

/// Write the connectors of `src` to `out` with the blocks' linears in `fmt`
/// ([`block_format`]) and every other tensor as stored: what
/// [`Connectors::load_as`] reads, bit-identical to quantizing at load.
pub fn write_quantized(
    src: &dyn WeightSource,
    cfg: &ConnectorsConfig,
    fmt: WeightQuant,
    out: &std::path::Path,
    shard_bytes: usize,
) -> Result<usize> {
    use ltx_core::export::{ShardWriter, quantize_with};
    let meta = std::collections::HashMap::from([
        ("ltx.format".to_string(), "quant/1".to_string()),
        ("ltx.weights".to_string(), fmt.to_string()),
        ("ltx.variant".to_string(), "connectors".to_string()),
    ]);
    let mut w = ShardWriter::new(out, "diffusion_pytorch_model", shard_bytes, meta)?;
    quantize_with(
        src,
        &manifest(cfg),
        &|k| block_format(k, fmt),
        None,
        &mut |t| w.push(t),
    )?;
    w.finish()
}

struct Block<B: Backend> {
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    out: Linear<B>,
    norm_q: B::Buf,
    norm_k: B::Buf,
    gate: Option<Linear<B>>,
    ff_in: Linear<B>,
    ff_out: Linear<B>,
}

struct Stack<B: Backend> {
    cfg: StackConfig,
    /// `[registers, inner]`.
    registers: B::Buf,
    blocks: Vec<Block<B>>,
    /// The input projection with columns permuted to `l·C + c` and the
    /// modality's `√(inner / C)` folded in.
    proj: Linear<B>,
    /// `[1]` = 1, for the gate's `1 + tanh(z/2)`.
    one: B::Buf,
}

impl<B: Backend> Stack<B> {
    fn load(
        be: &B,
        src: &dyn WeightSource,
        modality: &str,
        cfg: StackConfig,
        all: &ConnectorsConfig,
        fmt: WeightQuant,
    ) -> Result<Self> {
        let d = cfg.inner();
        let p = format!("{modality}_connector");
        let shapes: crate::linear::Shapes = manifest(all).into_iter().collect();
        // A block linear: `fmt` unless the checkpoint stores it quantized.
        let lin =
            |key: String| crate::linear::load_as(be, src, &shapes, &[key.as_str()], true, fmt);
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let b = format!("{p}.transformer_blocks.{i}");
            blocks.push(Block {
                q: lin(format!("{b}.attn1.to_q"))?,
                k: lin(format!("{b}.attn1.to_k"))?,
                v: lin(format!("{b}.attn1.to_v"))?,
                out: lin(format!("{b}.attn1.to_out.0"))?,
                norm_q: crate::linear::vector(be, src, &format!("{b}.attn1.norm_q.weight"), d)?,
                norm_k: crate::linear::vector(be, src, &format!("{b}.attn1.norm_k.weight"), d)?,
                gate: if cfg.gated {
                    // Halved, so the kernel's tanh gives tanh(z/2) and the gate
                    // `2σ(z) = 1 + tanh(z/2)` needs no sigmoid op.
                    let key = format!("{b}.attn1.to_gate_logits");
                    let w: Vec<f32> = src
                        .get(&format!("{key}.weight"), &[cfg.heads, d])?
                        .iter()
                        .map(|v| 0.5 * v)
                        .collect();
                    let bias: Vec<f32> = src
                        .get(&format!("{key}.bias"), &[cfg.heads])?
                        .iter()
                        .map(|v| 0.5 * v)
                        .collect();
                    Some(Linear {
                        w: be.weight(&w, cfg.heads, d),
                        b: Some(be.upload(&bias)),
                        rows: cfg.heads,
                        cols: d,
                        lora: None,
                    })
                } else {
                    None
                },
                ff_in: lin(format!("{b}.ff.net.0.proj"))?,
                ff_out: lin(format!("{b}.ff.net.2"))?,
            });
        }
        let registers =
            be.upload(&src.get(&format!("{p}.learnable_registers"), &[cfg.registers, d])?);
        // Input projection: permute `c·L + l` → `l·C + c` and fold the scale.
        let (c, l) = (all.caption_channels, all.text_proj_in_factor);
        let f = c * l;
        let key = format!("{modality}_text_proj_in");
        let w = src.get(&format!("{key}.weight"), &[d, f])?;
        let scale = (d as f64 / c as f64).sqrt() as f32;
        let mut wp = vec![0f32; d * f];
        for o in 0..d {
            let (src_row, dst_row) = (&w[o * f..][..f], &mut wp[o * f..][..f]);
            for ci in 0..c {
                for li in 0..l {
                    dst_row[li * c + ci] = src_row[ci * l + li] * scale;
                }
            }
        }
        drop(w);
        let proj = Linear {
            w: be.weight(&wp, d, f),
            b: if all.proj_bias {
                Some(be.upload(&src.get(&format!("{key}.bias"), &[d])?))
            } else {
                None
            },
            rows: d,
            cols: f,
            lora: None,
        };
        Ok(Self {
            cfg,
            registers,
            blocks,
            proj,
            one: be.upload(&[1.0]),
        })
    }

    /// RoPE tables in head-major row order (`h·T + t`), `[H·T, hd/2]`:
    /// diffusers' `LTX2RotaryPosEmbed1d` "split" with `num_attention_heads`
    /// heads, frequency `h·hd/2 + i` for channel pair `i` of head `h`.
    fn rope(&self, t: usize, base: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
        let (h, half) = (self.cfg.heads, self.cfg.head_dim / 2);
        let steps = h * half;
        let freqs: Vec<f32> = (0..steps)
            .map(|k| {
                let lin = if steps > 1 {
                    k as f64 / (steps - 1) as f64
                } else {
                    0.0
                };
                (theta.powf(lin) * std::f64::consts::PI / 2.0) as f32
            })
            .collect();
        let mut cos = vec![0f32; h * t * half];
        let mut sin = vec![0f32; h * t * half];
        for p in 0..t {
            let g = p as f32 / base as f32;
            let g = g * 2.0 - 1.0;
            for hh in 0..h {
                for i in 0..half {
                    let a = (g * freqs[hh * half + i]) as f64;
                    let at = (hh * t + p) * half + i;
                    cos[at] = a.cos() as f32;
                    sin[at] = a.sin() as f32;
                }
            }
        }
        (cos, sin)
    }

    /// Fill rows `n..t` of `x` with the registers (`register[p % R]`).
    fn fill_registers(&self, be: &B, x: &B::Buf, n: usize, t: usize) {
        let (d, r) = (self.cfg.inner(), self.cfg.registers);
        let mut p = n;
        while p < t {
            let k = p % r;
            let run = (r - k).min(t - p);
            be.copy(&self.registers, k * d, x, p * d, run * d);
            p += run;
        }
    }

    /// `x` `[t, inner]` (real rows first, registers after) → the stack's output.
    fn forward(&self, be: &B, x: &B::Buf, t: usize, base: usize, theta: f64, eps: f32) -> B::Buf {
        let (h, hd) = (self.cfg.heads, self.cfg.head_dim);
        let d = h * hd;
        let (cos, sin) = self.rope(t, base, theta);
        let (cos, sin) = (be.upload_table(&cos), be.upload_table(&sin));
        let rope = || Rope {
            cos: &cos,
            sin: &sin,
            rot: hd,
        };
        let n = be.alloc(t * d);
        let (q, k, v) = (be.alloc(t * d), be.alloc(t * d), be.alloc(t * d));
        let qn = be.alloc(t * d);
        let (qh, kh, vh) = (be.alloc(t * d), be.alloc(t * d), be.alloc(t * d));
        let o = be.alloc(t * d);
        let og = be.alloc(t * d);
        let a = be.alloc(t * d);
        let gl = be.alloc(t * h);
        let g = be.alloc(t * h);
        let f1 = be.alloc(t * 4 * d);
        let f2 = be.alloc(t * d);
        be.rms_norm(x, t, d, None, Modulation::None, eps, &n);
        for blk in &self.blocks {
            blk.q.apply(be, &n, 0, t, &q, 0, None);
            blk.k.apply(be, &n, 0, t, &k, 0, None);
            blk.v.apply(be, &n, 0, t, &v, 0, None);
            // Q / K: RMSNorm across heads, to [H, T, hd], then the per-head
            // rotation over rows `h·T + t` (one "head" of width hd).
            for (src, w, out) in [(&q, &blk.norm_q, &qh), (&k, &blk.norm_k, &kh)] {
                be.rms_norm(src, t, d, Some(w), Modulation::None, eps, &qn);
                be.head_split(&qn, t, d, 0, h, hd, None, None, &o);
                be.head_split(&o, h * t, hd, 0, 1, hd, None, Some(rope()), out);
            }
            be.head_split(&v, t, d, 0, h, hd, None, None, &vh);
            be.attention(&qh, &kh, &vh, h, h, t, t, hd, false, &o);
            let attn = if let Some(gate) = &blk.gate {
                gate.apply(be, &n, 0, t, &gl, 0, None);
                // tanh(z/2) (the weights are halved), then 1 + tanh(z/2) = 2σ(z).
                be.tanh_clamp(&gl, t * h, 1.0);
                be.channel_affine(&gl, 1, t * h, &self.one, Some(&self.one), &g);
                be.channel_affine(&o, t * h, hd, &g, None, &og);
                &og
            } else {
                &o
            };
            blk.out.apply(be, attn, 0, t, &a, 0, None);
            be.residual_rms_norm(x, &a, t, d, Gate::None, None, Modulation::None, eps, &n);
            be.linear(
                &n,
                0,
                t,
                &blk.ff_in.w,
                blk.ff_in.b.as_ref(),
                Act::GeluTanh,
                &f1,
                0,
            );
            blk.ff_out.apply(be, &f1, 0, t, &f2, 0, None);
            be.residual_rms_norm(x, &f2, t, d, Gate::None, None, Modulation::None, eps, &n);
        }
        // The last residual_rms_norm already wrote the final norm into `n`.
        n
    }
}

/// The connectors' output for one prompt.
pub struct TextContext<B: Backend> {
    /// `[seq_len, video inner]` (4096 wide for LTX-2.5).
    pub video: B::Buf,
    /// `[seq_len, audio inner]` (2048).
    pub audio: B::Buf,
    pub seq_len: usize,
    /// The mask diffusers returns to the DiT: all ones (registers fill every
    /// pad row). Kept for the interface; the DiT may ignore it.
    pub mask: Vec<f32>,
}

/// The stacked, normalised hidden states of one prompt's real tokens,
/// `[n, L·C]` with hidden state `l` in columns `l·C..(l+1)·C`.
pub struct ConnectorInput<B: Backend> {
    stacked: B::Buf,
    scratch: B::Buf,
    normed: B::Buf,
    n: usize,
    seen: Vec<bool>,
}

pub struct Connectors<B: Backend> {
    pub cfg: ConnectorsConfig,
    video: Stack<B>,
    audio: Stack<B>,
}

impl<B: Backend> Connectors<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: ConnectorsConfig) -> Result<Self> {
        Self::load_as(be, src, cfg, WeightQuant::Native)
    }

    /// [`Connectors::load`] with the blocks' linears (attention q / k / v /
    /// out, FFN in / out) in `fmt` (native or int8, [`block_format`]); a
    /// checkpoint that stores them quantized ([`write_quantized`]) is read as
    /// stored whatever `fmt` says.
    pub fn load_as(
        be: &B,
        src: &dyn WeightSource,
        cfg: ConnectorsConfig,
        fmt: WeightQuant,
    ) -> Result<Self> {
        if !matches!(fmt, WeightQuant::Native | WeightQuant::Int8) {
            return Err(Error::Config(format!(
                "connector weights: native or int8, not {fmt}"
            )));
        }
        let missing = ltx_core::weights::missing(src, &manifest(&cfg));
        if !missing.is_empty() {
            return Err(Error::Weights(format!(
                "text connectors: missing {} keys, first `{}`",
                missing.len(),
                missing[0]
            )));
        }
        Ok(Self {
            video: Stack::load(be, src, "video", cfg.video, &cfg, fmt)?,
            audio: Stack::load(be, src, "audio", cfg.audio, &cfg, fmt)?,
            cfg,
        })
    }

    /// Start a prompt of `n` real tokens.
    pub fn begin(&self, be: &B, n: usize) -> ConnectorInput<B> {
        let c = self.cfg.caption_channels;
        ConnectorInput {
            stacked: be.alloc((n * self.cfg.features()).max(1)),
            scratch: be.alloc((n * c).max(1)),
            normed: be.alloc((n * c).max(1)),
            n,
            seen: vec![false; self.cfg.text_proj_in_factor],
        }
    }

    /// Hidden state `l` (0 = the embeddings) of the real tokens, `[n, C]`
    /// starting at row `row` of `hidden`: per-token RMSNorm, then into its
    /// column block of the stacked input.
    pub fn add_layer(
        &self,
        be: &B,
        inp: &mut ConnectorInput<B>,
        l: usize,
        hidden: &B::Buf,
        row: usize,
    ) -> Result<()> {
        let (c, layers, n) = (
            self.cfg.caption_channels,
            self.cfg.text_proj_in_factor,
            inp.n,
        );
        if l >= layers || inp.seen[l] {
            return Err(Error::Msg(format!(
                "text connectors: hidden state {l} given twice or out of range"
            )));
        }
        inp.seen[l] = true;
        if n == 0 {
            return Ok(());
        }
        let src = if row == 0 {
            hidden
        } else {
            be.copy(hidden, row * c, &inp.scratch, 0, n * c);
            &inp.scratch
        };
        be.rms_norm(src, n, c, None, Modulation::None, self.cfg.eps, &inp.normed);
        be.box_rows(
            &inp.stacked,
            &inp.normed,
            &BoxRows {
                grid: (1, 1, n),
                t: (0, 1),
                y: (0, 1),
                x: (0, n),
                count: (1, 1),
                step: (0, 0),
                heads: 1,
                width: c,
                grid_off: l,
                grid_head: 0,
                grid_row: layers,
                packed_off: 0,
                packed_win: 0,
                packed_head: 0,
                packed_row: 1,
            },
            true,
        );
        Ok(())
    }

    /// Run both connectors over `seq_len` rows (`n` real + registers).
    pub fn finish(&self, be: &B, inp: ConnectorInput<B>, seq_len: usize) -> Result<TextContext<B>> {
        let n = inp.n;
        if let Some(l) = inp.seen.iter().position(|s| !s) {
            return Err(Error::Msg(format!(
                "text connectors: hidden state {l} missing"
            )));
        }
        if n > seq_len {
            return Err(Error::Msg(format!(
                "text connectors: {n} tokens exceed seq_len {seq_len}"
            )));
        }
        let run = |s: &Stack<B>| -> Result<B::Buf> {
            if !seq_len.is_multiple_of(s.cfg.registers) {
                return Err(Error::Msg(format!(
                    "text connectors: seq_len {seq_len} is not a multiple of {} registers",
                    s.cfg.registers
                )));
            }
            let x = be.alloc(seq_len * s.cfg.inner());
            if n > 0 {
                s.proj.apply(be, &inp.stacked, 0, n, &x, 0, None);
            }
            s.fill_registers(be, &x, n, seq_len);
            Ok(s.forward(
                be,
                &x,
                seq_len,
                self.cfg.rope_base_seq_len,
                self.cfg.rope_theta,
                self.cfg.eps,
            ))
        };
        Ok(TextContext {
            video: run(&self.video)?,
            audio: run(&self.audio)?,
            seq_len,
            mask: vec![1.0; seq_len],
        })
    }

    /// All hidden states at once, layer-major `[L, n, C]`.
    pub fn forward_stacked(
        &self,
        be: &B,
        layer_major: &B::Buf,
        n: usize,
        seq_len: usize,
    ) -> Result<TextContext<B>> {
        let mut inp = self.begin(be, n);
        for l in 0..self.cfg.text_proj_in_factor {
            self.add_layer(be, &mut inp, l, layer_major, l * n)?;
        }
        self.finish(be, inp, seq_len)
    }
}
