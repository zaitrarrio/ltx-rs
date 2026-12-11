//! Checkpoint access: safetensors (mmap'd, any of F32/F16/BF16, any number
//! of shards across any number of directories) or deterministic synthetic
//! weights of the same names and shapes (benchmarks and conformance tests
//! without a download).
//!
//! Every model asks for every tensor by its exact Diffusers key and shape. A
//! missing key or a shape mismatch is an error, never a default.

use crate::{
    Error, Result,
    quant::{Nvfp4, Q4, Q8, Stored},
    rng::Rng,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub trait WeightSource {
    /// The tensor as f32, checked against `shape` (size-1 dims are ignored,
    /// so a Conv3d `[o, i, 1, 1, 1]` may be asked for as `[o, i]`).
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
    fn contains(&self, name: &str) -> bool;
    /// The stored shape of a tensor whose shape the model does not know in
    /// advance (`adaln_t_table`).
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Err(Error::Weights(format!(
            "`{name}`: this source cannot report shapes"
        )))
    }
    /// The linear `key` (no `.weight`) if the checkpoint stores it quantized
    /// (`<key>.weight.q8` / `.q4` + `.scale` [+ `.zero`], see [`crate::export`],
    /// or the Trim NVFP4 triple `<nvfp4 module>::_nvfp4_weight` / `_scale` /
    /// `_alpha`); `None` for a plain tensor.
    fn stored(&self, _key: &str) -> Result<Option<Stored>> {
        Ok(None)
    }
    /// The stored dtype of a plain tensor, when the source knows it (an
    /// export copies such tensors bit for bit).
    fn dtype(&self, _name: &str) -> Option<safetensors::Dtype> {
        None
    }
    /// Whether the linear `key` (no `.weight`) is present, plain or quantized.
    fn has_linear(&self, key: &str) -> bool {
        self.contains(&format!("{key}.weight"))
            || self.contains(&format!("{key}.weight.q8"))
            || self.contains(&format!("{key}.weight.q4"))
            || self.contains(&format!("{key}.weight.mx8"))
            || self.contains(&format!("{}::_nvfp4_weight", nvfp4_module(key)))
    }
    /// A convolution weight that may be stored weight-normalised
    /// (`<key>.weight_g [cout, 1, 1]`, `<key>.weight_v [cout, …]`):
    /// `w = g · v / ‖v‖` with the norm over every dim but the first.
    fn conv_weight(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let plain = format!("{key}.weight");
        if self.contains(&plain) {
            return self.get(&plain, shape);
        }
        let g = self.get(&format!("{key}.weight_g"), &[shape[0]])?;
        let v = self.get(&format!("{key}.weight_v"), shape)?;
        Ok(fold_weight_norm(&g, &v, shape[0]))
    }
    fn has_conv_weight(&self, key: &str) -> bool {
        self.contains(&format!("{key}.weight"))
            || (self.contains(&format!("{key}.weight_g"))
                && self.contains(&format!("{key}.weight_v")))
    }
}

/// `w[o, :] = g[o] · v[o, :] / ‖v[o, :]‖₂`.
pub fn fold_weight_norm(g: &[f32], v: &[f32], cout: usize) -> Vec<f32> {
    let per = v.len() / cout;
    let mut w = Vec::with_capacity(v.len());
    for o in 0..cout {
        let row = &v[o * per..(o + 1) * per];
        let n = row
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let s = if n > 0.0 { g[o] / n } else { 0.0 };
        w.extend(row.iter().map(|x| x * s));
    }
    w
}

/// The Trim NVFP4 file names modules without Diffusers' `.net.N` / `.0`
/// infixes: `ff.net.0.proj → ff.fc_in`, `ff.net.2 → ff.fc_out`,
/// `attn.to_out.0 → attn.to_out`.
pub fn nvfp4_module(key: &str) -> String {
    key.replace(".ff.net.0.proj", ".ff.fc_in")
        .replace(".ff.net.2", ".ff.fc_out")
        .replace(".attn.to_out.0", ".attn.to_out")
}

fn squeeze(s: &[usize]) -> Vec<usize> {
    s.iter().copied().filter(|&d| d != 1).collect()
}

/// The shards a directory's `*.safetensors.index.json` names, when it has
/// exactly one index (a Diffusers / transformers checkpoint); otherwise
/// every file. LTX-2.5's `transformer/` also holds a duplicate 8-shard set
/// and `connectors/` a single-file copy beside the indexed shards.
fn index_shards(dir: &Path, all: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    let idx: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".safetensors.index.json"))
        .collect();
    let [idx] = idx.as_slice() else {
        return Ok(all);
    };
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(idx)?)
        .map_err(|e| Error::Weights(format!("{}: {e}", idx.display())))?;
    let map = v["weight_map"]
        .as_object()
        .ok_or_else(|| Error::Weights(format!("{}: no weight_map", idx.display())))?;
    let mut names: Vec<&str> = map.values().filter_map(|f| f.as_str()).collect();
    names.sort();
    names.dedup();
    let shards: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
    if let Some(m) = shards.iter().find(|p| !p.is_file()) {
        return Err(Error::Weights(format!(
            "{} names {}, which is missing",
            idx.display(),
            m.display()
        )));
    }
    Ok(shards)
}

/// All `*.safetensors` under one or more directories (or files). Later
/// entries shadow earlier ones, so a variant directory can overlay the base.
pub struct SafetensorsDir {
    maps: Vec<memmap2::Mmap>,
    files: Vec<PathBuf>,
    index: HashMap<String, usize>,
}

impl SafetensorsDir {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_many(&[path.to_path_buf()])
    }

    pub fn open_many(paths: &[PathBuf]) -> Result<Self> {
        let mut files: Vec<PathBuf> = Vec::new();
        for path in paths {
            if path.is_dir() {
                let mut v: Vec<PathBuf> = std::fs::read_dir(path)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
                    .collect();
                v.sort();
                files.extend(index_shards(path, v)?);
            } else if path.is_file() {
                files.push(path.clone());
            } else {
                return Err(Error::Weights(format!("{} does not exist", path.display())));
            }
        }
        if files.is_empty() {
            return Err(Error::Weights(format!("no .safetensors in {:?}", paths)));
        }
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        // `LTX_MADVISE=1`: MADV_SEQUENTIAL on each map and MADV_WILLNEED per tensor.
        // Measured slower from RunPod's FUSE network volume (load 147-167 s vs
        // 118 s without; `docs/runs/2026-11-13-runpod-pro6000-stage`), so it is
        // opt-in; staging the files onto local disk is what pays there.
        let advise = std::env::var_os("LTX_MADVISE").is_some();
        for (i, f) in files.iter().enumerate() {
            let file = std::fs::File::open(f)?;
            let map = map_readonly(&file)?;
            if advise {
                let _ = map.advise(memmap2::Advice::Sequential);
            }
            let st = safetensors::SafeTensors::deserialize(&map)
                .map_err(|e| Error::Weights(format!("{}: {e}", f.display())))?;
            for name in st.names() {
                index.insert(name.to_string(), i);
            }
            maps.push(map);
        }
        Ok(Self { maps, files, index })
    }

    /// The stored bytes of a tensor, without conversion: `(dtype, shape, data)`.
    pub fn raw(&self, name: &str) -> Result<(safetensors::Dtype, Vec<usize>, &[u8])> {
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| Error::Weights(format!("missing tensor `{name}`")))?;
        let st = safetensors::SafeTensors::deserialize(&self.maps[i])
            .map_err(|e| Error::Weights(e.to_string()))?;
        let t = st.tensor(name).map_err(|e| Error::Weights(e.to_string()))?;
        let data = t.data();
        if std::env::var_os("LTX_MADVISE").is_some() {
            let off = data.as_ptr() as usize - self.maps[i].as_ptr() as usize;
            let _ = self.maps[i].advise_range(memmap2::Advice::WillNeed, off, data.len());
        }
        Ok((t.dtype(), t.shape().to_vec(), data))
    }

    /// A tensor's bytes for conversion, borrowed from the map; with
    /// `LTX_PREAD=1`, 1 MiB and up through [`Self::read_into`] (parallel
    /// `pread`s) instead. That did not pay from RunPod's FUSE volume: a cold
    /// 25.6 GB load took 107.9 s through pread and 89.1 s through the map, on
    /// two pods (`docs/runs/2026-11-24-runpod-parity`); staging the files is
    /// what pays there.
    pub fn bytes(
        &self,
        name: &str,
    ) -> Result<(safetensors::Dtype, Vec<usize>, std::borrow::Cow<'_, [u8]>)> {
        let (dt, shape, data) = self.raw(name)?;
        if data.len() < (1 << 20) || !std::env::var("LTX_PREAD").is_ok_and(|v| v == "1") {
            return Ok((dt, shape, std::borrow::Cow::Borrowed(data)));
        }
        let mut buf = vec![0u8; data.len()];
        self.read_into(name, &mut buf)?;
        Ok((dt, shape, std::borrow::Cow::Owned(buf)))
    }

    pub fn contains_raw(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Copy a tensor's stored bytes into `out` (exactly its length) with
    /// parallel `pread`s from the file, not through the memory map: one copy
    /// from the page cache, no page faults, several reads in flight on a
    /// network or cold disk (what fastvideo-rs's read-ahead pool does).
    pub fn read_into(&self, name: &str, out: &mut [u8]) -> Result<()> {
        use rayon::prelude::*;
        use std::os::unix::fs::FileExt;
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| Error::Weights(format!("missing tensor `{name}`")))?;
        let (_, _, data) = self.raw(name)?;
        if data.len() != out.len() {
            return Err(Error::Weights(format!(
                "`{name}` holds {} bytes, the buffer {}",
                data.len(),
                out.len()
            )));
        }
        let off = (data.as_ptr() as usize - self.maps[i].as_ptr() as usize) as u64;
        let file = std::fs::File::open(&self.files[i])?;
        const CHUNK: usize = 8 << 20;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .try_for_each(|(k, c)| file.read_exact_at(c, off + (k * CHUNK) as u64))?;
        Ok(())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    /// Metadata of the first file that has the key.
    pub fn metadata(&self, key: &str) -> Option<String> {
        for m in &self.maps {
            if let Ok((_, meta)) = safetensors::SafeTensors::read_metadata(m) {
                if let Some(v) = meta.metadata().as_ref().and_then(|m| m.get(key)) {
                    return Some(v.clone());
                }
            }
        }
        None
    }

    /// A scalar (shape `[]` or `[1]`) as f32.
    pub fn scalar(&self, name: &str) -> Result<f32> {
        let (_, shape, _) = self.raw(name)?;
        let v = self.get(name, &shape)?;
        v.first()
            .copied()
            .ok_or_else(|| Error::Weights(format!("`{name}` is empty")))
    }
}

#[allow(unsafe_code)]
fn map_readonly(file: &std::fs::File) -> Result<memmap2::Mmap> {
    // SAFETY: weights are read-only inputs; concurrent truncation by another
    // process is outside this program's contract (as for every mmap loader).
    Ok(unsafe { memmap2::Mmap::map(file)? })
}

pub fn bytes_to_f32(dt: safetensors::Dtype, b: &[u8], name: &str) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    Ok(match dt {
        Dtype::F32 => b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::F16 => b
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::BF16 => b
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F64 => b
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        Dtype::I8 => b.iter().map(|&x| x as i8 as f32).collect(),
        Dtype::U8 => b.iter().map(|&x| x as f32).collect(),
        Dtype::I32 => b
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
            .collect(),
        Dtype::I64 => b
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        other => {
            return Err(Error::Weights(format!(
                "`{name}`: unsupported dtype {other:?}"
            )));
        }
    })
}

impl WeightSource for SafetensorsDir {
    fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.raw(name)?.1)
    }

    fn dtype(&self, name: &str) -> Option<safetensors::Dtype> {
        self.raw(name).ok().map(|r| r.0)
    }

    fn stored(&self, key: &str) -> Result<Option<Stored>> {
        use safetensors::Dtype;
        let f32s = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let (_, shape, _) = self.raw(name)?;
            let v = self.get(name, &shape)?;
            Ok((shape, v))
        };
        let bad = |m: String| Error::Weights(format!("`{key}`: {m}"));
        let q8 = format!("{key}.weight.q8");
        let q4 = format!("{key}.weight.q4");
        let mx8 = format!("{key}.weight.mx8");
        let nv = format!("{}::_nvfp4_weight", nvfp4_module(key));
        if self.contains_raw(&mx8) {
            // MXFP8: E4M3 codes [rows, cols] + the swizzled E8M0 scales as stored (crate::export).
            let (dt, shape, _) = self.raw(&mx8)?;
            if dt != Dtype::U8 || shape.len() != 2 {
                return Err(bad(format!("mx8 is {dt:?} {shape:?}")));
            }
            let (sdt, sshape, sdata) = self.raw(&format!("{key}.weight.mxs"))?;
            if sdt != Dtype::U8 || sdata.len() != crate::quant::mx_scale_len(shape[0], shape[1]) {
                return Err(bad(format!(
                    "mxs is {sdt:?} {sshape:?} for codes {shape:?}"
                )));
            }
            let data = self.bytes(&mx8)?.2.into_owned();
            return Ok(Some(Stored::Mxfp8(crate::quant::Mxfp8::from_stored(
                data,
                sdata.to_vec(),
                shape[0],
                shape[1],
            ))));
        }
        if self.contains_raw(&q8) {
            let (dt, shape, data) = self.raw(&q8)?;
            if dt != Dtype::I8 || shape.len() != 2 {
                return Err(bad(format!("q8 is {dt:?} {shape:?}")));
            }
            let (sshape, scales) = f32s(&format!("{key}.weight.scale"))?;
            if sshape.len() != 2 || sshape[0] != shape[0] || shape[1] % sshape[1] != 0 {
                return Err(bad(format!("scale {sshape:?} for codes {shape:?}")));
            }
            let mut codes = vec![0u8; data.len()];
            self.read_into(&q8, &mut codes)?;
            // SAFETY: `u8` and `i8` share size and alignment; the Vec keeps its allocation.
            let codes: Vec<i8> = unsafe {
                let mut c = std::mem::ManuallyDrop::new(codes);
                Vec::from_raw_parts(c.as_mut_ptr() as *mut i8, c.len(), c.capacity())
            };
            return Ok(Some(Stored::Q8(Q8 {
                q: codes,
                scales,
                rows: shape[0],
                cols: shape[1],
                group: shape[1] / sshape[1],
            })));
        }
        if self.contains_raw(&q4) {
            let (dt, shape, data) = self.bytes(&q4)?;
            if dt != Dtype::U8 || shape.len() != 2 {
                return Err(bad(format!("q4 is {dt:?} {shape:?}")));
            }
            let (rows, cols) = (shape[0], 2 * shape[1]);
            let (sshape, scales) = f32s(&format!("{key}.weight.scale"))?;
            let (zshape, zeros) = f32s(&format!("{key}.weight.zero"))?;
            if sshape != zshape || sshape.len() != 2 || sshape[0] != rows || cols % sshape[1] != 0 {
                return Err(bad(format!(
                    "scale {sshape:?} / zero {zshape:?} for codes {shape:?}"
                )));
            }
            return Ok(Some(Stored::Q4(Q4::from_packed(
                &data, scales, zeros, rows, cols,
            ))));
        }
        if self.contains_raw(&nv) {
            let m = nvfp4_module(key);
            let (dt, shape, data) = self.bytes(&nv)?;
            if dt != Dtype::U8 || shape.len() != 2 {
                return Err(bad(format!("nvfp4 codes are {dt:?} {shape:?}")));
            }
            let (rows, cols) = (shape[0], 2 * shape[1]);
            let (sdt, sshape, sdata) = self.raw(&format!("{m}::_nvfp4_weight_scale"))?;
            if sdt != Dtype::U8 || sshape.len() != 2 || sshape[0] != rows.div_ceil(128) * 128 {
                return Err(bad(format!(
                    "nvfp4 scales are {sdt:?} {sshape:?} for codes {shape:?}"
                )));
            }
            let alpha = self.scalar(&format!("{m}::_nvfp4_alpha"))?;
            return Ok(Some(Stored::Nvfp4(Nvfp4::from_stored(
                &data, sdata, alpha, rows, cols, false,
            ))));
        }
        Ok(None)
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (dt, stored, data) = self.bytes(name)?;
        if squeeze(&stored) != squeeze(shape) {
            return Err(Error::Weights(format!(
                "`{name}` is {stored:?}, expected {shape:?}"
            )));
        }
        bytes_to_f32(dt, &data, name)
    }
}

/// A source whose keys are rewritten before lookup (`f(diffusers key) →
/// stored key`): a `transformer.`-prefixed single file is a Diffusers one
/// with a prefix.
pub struct Remapped<S: WeightSource> {
    pub inner: S,
    pub map: Box<dyn Fn(&str) -> String + Send + Sync>,
}

impl<S: WeightSource> WeightSource for Remapped<S> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.inner.get(&(self.map)(name), shape)
    }
    fn contains(&self, name: &str) -> bool {
        self.inner.contains(&(self.map)(name))
    }
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.inner.shape(&(self.map)(name))
    }
    fn stored(&self, key: &str) -> Result<Option<Stored>> {
        self.inner.stored(&(self.map)(key))
    }
    fn dtype(&self, name: &str) -> Option<safetensors::Dtype> {
        self.inner.dtype(&(self.map)(name))
    }
}

/// Deterministic weights for every name a model asks for: `U(−a, a)` with
/// `a = 1/√fan_in` for matrices, `1 + U(−0.1, 0.1)` for norm weights, small
/// values for biases and modulation tables. Same name → same values on
/// every backend.
pub struct Synthetic {
    pub seed: u64,
}

impl WeightSource for Synthetic {
    fn contains(&self, _name: &str) -> bool {
        true
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let n: usize = shape.iter().product();
        let mut h = self.seed;
        for b in name.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
        }
        let mut rng = Rng::new(h);
        let is_norm = (name.contains("norm") && name.ends_with(".weight"))
            || name.ends_with("scale1")
            || name.ends_with("scale2");
        Ok(if is_norm && shape.len() == 1 {
            rng.uniform(n, 0.1).into_iter().map(|v| 1.0 + v).collect()
        } else if name.ends_with(".bias")
            || name.ends_with("alpha")
            || name.ends_with("beta")
            || name.contains("register_tokens")
        {
            rng.uniform(n, 0.1)
        } else if name.contains("adaln_proj") || name.contains("norm_out.linear") {
            // Modulation rows: keep `1 + scale` positive and gates small.
            rng.uniform(n, 0.02)
        } else if name.contains("filter") {
            // Sinc filters are normalised; a flat kernel stands in.
            vec![1.0 / n as f32; n]
        } else {
            let fan_in: usize = shape[1..].iter().product::<usize>().max(1);
            rng.uniform(n, 1.0 / (fan_in as f32).sqrt())
        })
    }
}

pub type Manifest = Vec<(String, Vec<usize>)>;
/// Names in `manifest` that `src` lacks (plain, quantized or weight-normed).
pub fn missing(src: &dyn WeightSource, manifest: &[(String, Vec<usize>)]) -> Vec<String> {
    manifest
        .iter()
        .filter(|(n, _)| {
            if src.contains(n) {
                return false;
            }
            if let Some(k) = n.strip_suffix(".weight") {
                return !(src.has_linear(k) || src.has_conv_weight(k));
            }
            true
        })
        .map(|(n, _)| n.clone())
        .collect()
}

pub fn manifest_params(m: &Manifest) -> usize {
    m.iter().map(|(_, s)| s.iter().product::<usize>()).sum()
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn an_index_picks_its_shards_and_ignores_duplicates() {
        let d = std::env::temp_dir().join(format!("ltx-index-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let t = |name: &str, key: &str, v: f32| {
            let data = v.to_le_bytes().to_vec();
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &data)
                    .unwrap();
            safetensors::serialize_to_file([(key, view)], None, &d.join(name)).unwrap();
        };
        t("m-00001-of-00002.safetensors", "a", 1.0);
        t("m-00002-of-00002.safetensors", "b", 2.0);
        // A stale duplicate set that sorts after the indexed one.
        t("m-00001-of-00008.safetensors", "a", 9.0);
        std::fs::write(
            d.join("m.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{"a":"m-00001-of-00002.safetensors","b":"m-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let s = SafetensorsDir::open(&d).unwrap();
        assert_eq!(s.files().len(), 2);
        assert_eq!(s.get("a", &[1]).unwrap(), vec![1.0]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
