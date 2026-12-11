//! Quantized checkpoints: the DiT with its block linears stored as int8 or
//! 4-bit codes (fastwan-rs's `quant/1` format, one safetensors file), and
//! merged-adapter exports.
//!
//! A quantized linear `X` (`X.weight` in Diffusers) becomes, by
//! [`WeightQuant::for_key`]:
//!
//! | tensor | int8 | 4-bit |
//! |---|---|---|
//! | `X.weight.q8` / `X.weight.q4` | I8 `[out, in]` | U8 `[out, in/2]`, element `2i` low nibble |
//! | `X.weight.scale` | F32 `[out, in/group]` | F16 `[out, in/group]` |
//! | `X.weight.zero` | — | F16 `[out, in/group]` |
//!
//! Every other tensor keeps its name and its source's dtype (BF16 / F16 / F32
//! copied bit for bit; F32 when the source cannot say). Metadata `ltx.format = "quant/1"`,
//! `ltx.weights = "<format>"`. A stored file decides its own format: the loader
//! reads the codes as they are ([`crate::weights::WeightSource::stored`]).

use crate::{
    Error, Result,
    quant::{Mxfp8, Q4, Q8, Stored, WeightQuant},
    weights::{Manifest, WeightSource},
};
use safetensors::Dtype;
use std::collections::HashMap;
use std::path::Path;

/// One tensor to write: name, dtype, shape, little-endian bytes.
pub type Tensor = (String, Dtype, Vec<usize>, Vec<u8>);

/// A hook that can rewrite a weight before it is stored (adapter merging).
pub type Patch<'a> = &'a dyn Fn(&str, &mut [f32], &[usize]) -> Result<()>;

/// The DiT's tensors with the block linears quantized as `quant` says, after
/// `patch` (if any) has edited each f32 weight. `names` is the DiT's
/// manifest and `layers` its depth (MXFP8 keeps the edge blocks native).
pub fn quantize_dit(
    src: &dyn WeightSource,
    names: &Manifest,
    layers: usize,
    quant: WeightQuant,
    patch: Option<Patch<'_>>,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::new();
    quantize_with(
        src,
        names,
        &|k| quant.for_layer_key(k, layers),
        patch,
        &mut |t| {
            out.push(t);
            Ok(())
        },
    )?;
    Ok(out)
}

/// Every tensor of `names` from `src`, handed to `sink` one at a time: the
/// linear `X` (manifest name `X.weight`) in the format `fmt(X)` says, every
/// other tensor as it is. The same rounding as quantizing at load
/// ([`Q8::quantize`] / [`Q4::quantize`] of the f32 weight), so a stored file
/// and an at-load quantization give the same codes. A linear the source
/// already stores quantized is dequantized first (re-quantizing to its own
/// format is the identity for int8 codes; other pairs round twice).
pub fn quantize_with(
    src: &dyn WeightSource,
    names: &Manifest,
    fmt: &dyn Fn(&str) -> WeightQuant,
    patch: Option<Patch<'_>>,
    sink: &mut dyn FnMut(Tensor) -> Result<()>,
) -> Result<()> {
    for (name, shape) in names {
        let key = name.strip_suffix(".weight");
        let f = key.map_or(WeightQuant::Native, fmt);
        let stored = match key {
            Some(k) => src.stored(k)?,
            None => None,
        };
        // A plain tensor copied unpatched keeps its bytes' dtype (lossless).
        let dtype = match (&stored, patch) {
            (None, None) => src.dtype(name),
            _ => None,
        };
        let mut w = match stored {
            Some(s) => s.dequantize(),
            None => src.get(name, shape)?,
        };
        if let Some(p) = patch {
            p(name, &mut w, shape)?;
        }
        for t in quantize_one(name, shape, w, f, dtype)? {
            sink(t)?;
        }
    }
    Ok(())
}

/// One manifest tensor `name` (values `w`) in format `f` (`Native`: kept
/// as `src_dtype` when known).
fn quantize_one(
    name: &str,
    shape: &[usize],
    w: Vec<f32>,
    f: WeightQuant,
    src_dtype: Option<Dtype>,
) -> Result<Vec<Tensor>> {
    if f == WeightQuant::Native {
        return Ok(vec![plain(name, shape, &w, src_dtype)?]);
    }
    let mut out = Vec::new();
    let (rows, cols) = (shape[0], shape[1..].iter().product::<usize>());
    match f {
        WeightQuant::Mxfp8 => {
            if cols % 32 != 0 {
                return Err(Error::Weights(format!(
                    "`{name}`: MXFP8 needs a row length divisible by 32, got {cols}"
                )));
            }
            let q = Mxfp8::quantize(&w, rows, cols);
            out.push((format!("{name}.mx8"), Dtype::U8, vec![rows, cols], q.codes));
            out.push((
                format!("{name}.mxs"),
                Dtype::U8,
                vec![q.scales.len()],
                q.scales,
            ));
        }
        WeightQuant::Int8 => {
            let q = Q8::quantize(&w, rows, cols);
            let ng = cols / q.group;
            out.push((
                format!("{name}.q8"),
                Dtype::I8,
                vec![rows, cols],
                q.q.iter().map(|&v| v as u8).collect(),
            ));
            out.push((
                format!("{name}.scale"),
                Dtype::F32,
                vec![rows, ng],
                f32_bytes(&q.scales),
            ));
        }
        WeightQuant::Int4 { group, hqq, .. } => {
            if cols % 2 != 0 {
                return Err(Error::Weights(format!(
                    "`{name}`: 4-bit needs an even row length, got {cols}"
                )));
            }
            let q = Q4::quantize(&w, rows, cols, group, hqq);
            let ng = cols / q.group;
            out.push((
                format!("{name}.q4"),
                Dtype::U8,
                vec![rows, cols / 2],
                q.packed(),
            ));
            out.push((
                format!("{name}.scale"),
                Dtype::F16,
                vec![rows, ng],
                f16_bytes(&q.scales),
            ));
            out.push((
                format!("{name}.zero"),
                Dtype::F16,
                vec![rows, ng],
                f16_bytes(&q.zeros),
            ));
        }
        WeightQuant::Nvfp4 | WeightQuant::Mxfp8Fp4Ffn => {
            return Err(Error::Weights(
                "NVFP4 is a loaded (or load-time) format, not an export target".into(),
            ));
        }
        WeightQuant::Native => unreachable!(),
    }
    Ok(out)
}

/// A tensor kept as it is: in the source's dtype when known (BF16 / F16 /
/// F32 are lossless), else F32.
fn plain(name: &str, shape: &[usize], w: &[f32], src_dtype: Option<Dtype>) -> Result<Tensor> {
    Ok(match src_dtype {
        Some(Dtype::BF16) => (name.into(), Dtype::BF16, shape.to_vec(), bf16_bytes(w)),
        Some(Dtype::F16) => (name.into(), Dtype::F16, shape.to_vec(), f16_bytes(w)),
        _ => (name.into(), Dtype::F32, shape.to_vec(), f32_bytes(w)),
    })
}

/// Writes tensors as numbered safetensors shards of about `max_bytes` each
/// plus a Diffusers-style `<prefix>.safetensors.index.json`, holding one
/// shard in memory at a time. Shards are written under a temporary name and
/// renamed to `<prefix>-0000i-of-0000N.safetensors` by [`ShardWriter::finish`],
/// so an interrupted export leaves nothing a loader would read.
pub struct ShardWriter {
    dir: std::path::PathBuf,
    prefix: String,
    max_bytes: usize,
    metadata: HashMap<String, String>,
    cur: Vec<Tensor>,
    cur_bytes: usize,
    /// (temporary path, tensor names) per written shard.
    shards: Vec<(std::path::PathBuf, Vec<String>)>,
    total: usize,
}

impl ShardWriter {
    pub fn new(
        dir: &Path,
        prefix: &str,
        max_bytes: usize,
        metadata: HashMap<String, String>,
    ) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            prefix: prefix.to_string(),
            max_bytes,
            metadata,
            cur: Vec::new(),
            cur_bytes: 0,
            shards: Vec::new(),
            total: 0,
        })
    }

    pub fn push(&mut self, t: Tensor) -> Result<()> {
        if !self.cur.is_empty() && self.cur_bytes + t.3.len() > self.max_bytes {
            self.flush()?;
        }
        self.cur_bytes += t.3.len();
        self.total += t.3.len();
        self.cur.push(t);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.cur.is_empty() {
            return Ok(());
        }
        let tmp = self.dir.join(format!(
            ".{}-{:05}.partial",
            self.prefix,
            self.shards.len() + 1
        ));
        write(&tmp, &self.cur, self.metadata.clone())?;
        let names = self.cur.drain(..).map(|t| t.0).collect();
        self.shards.push((tmp, names));
        self.cur_bytes = 0;
        Ok(())
    }

    /// Bytes of tensor data pushed so far.
    pub fn bytes(&self) -> usize {
        self.total
    }

    /// Flush, rename the shards to their final names and write the index.
    /// Returns the tensor bytes written.
    pub fn finish(mut self) -> Result<usize> {
        self.flush()?;
        let n = self.shards.len();
        let mut map = serde_json::Map::new();
        for (i, (tmp, names)) in self.shards.iter().enumerate() {
            let file = format!("{}-{:05}-of-{n:05}.safetensors", self.prefix, i + 1);
            std::fs::rename(tmp, self.dir.join(&file))?;
            for name in names {
                map.insert(name.clone(), serde_json::Value::String(file.clone()));
            }
        }
        let index = serde_json::json!({
            "metadata": {"total_size": self.total},
            "weight_map": map,
        });
        let p = self
            .dir
            .join(format!("{}.safetensors.index.json", self.prefix));
        let tmp = p.with_extension("json.partial");
        std::fs::write(
            &tmp,
            serde_json::to_string_pretty(&index).map_err(|e| Error::Weights(e.to_string()))?,
        )?;
        std::fs::rename(&tmp, &p)?;
        Ok(self.total)
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
        .collect()
}

/// Write `tensors` as one safetensors file with `metadata`.
pub fn write(path: &Path, tensors: &[Tensor], metadata: HashMap<String, String>) -> Result<()> {
    let views = tensors
        .iter()
        .map(|(n, dt, shape, data)| {
            safetensors::tensor::TensorView::new(*dt, shape.clone(), data)
                .map(|v| (n.clone(), v))
                .map_err(|e| Error::Weights(format!("`{n}`: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, Some(metadata), path)
        .map_err(|e| Error::Weights(e.to_string()))
}

/// The metadata a quantized checkpoint carries.
pub fn metadata(quant: WeightQuant, variant: &str) -> HashMap<String, String> {
    HashMap::from([
        ("ltx.format".to_string(), "quant/1".to_string()),
        ("ltx.weights".to_string(), quant.to_string()),
        ("ltx.variant".to_string(), variant.to_string()),
    ])
}

/// Re-read a stored linear to confirm it matches `quant` for `key`.
pub fn stored_matches(stored: &Option<Stored>, fmt: WeightQuant) -> bool {
    matches!(
        (stored, fmt),
        (None, WeightQuant::Native)
            | (Some(Stored::Q8(_)), WeightQuant::Int8)
            | (Some(Stored::Q4(_)), WeightQuant::Int4 { .. })
            | (Some(Stored::Mxfp8(_)), WeightQuant::Mxfp8)
    )
}
