//! Gemma 4's hidden states from text-encoder-rs (`--text-service URL`), in
//! place of a local text encoder: the box then has no `text_encoder*/`, no
//! tokenizer and no Gemma in memory; the connectors stay here.
//!
//! The service's id `gemma-4-12b/ltx2.5@v1` returns, for the prompt's real
//! tokens (stripped, no special tokens, at most 1024), the 49 hidden states
//! `ltx-text` hands the connectors (0 = the embeddings, 48 = final-normed),
//! one row per token: `[n, 49 · 3840]`, state-major within a row, as an
//! `EMB1` blob (text-encoder-rs `encoder_core::format`: `EMB1`, version 1,
//! dtype 1 bf16 / 2 f16 / 3 f32, tokens and dim as big-endian u32, then the
//! little-endian payload).
//!
//! The bearer token is `LTX_TEXT_SERVICE_TOKEN`, never a flag; no error or
//! log line carries it.

use anyhow::{Context, Result, bail};
use std::time::{Duration, Instant};

/// The encoder id of LTX-2.5's text contract on the service.
pub const ENCODER_ID: &str = "gemma-4-12b/ltx2.5@v1";

/// How long a cold service (scaled to zero, loading Gemma) is waited for.
const COLD_WAIT: Duration = Duration::from_secs(900);

pub struct TextService {
    url: String,
    token: Option<String>,
    agent: ureq::Agent,
}

/// One prompt's states: `n` tokens of `dim` values each.
pub struct States {
    pub n: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl States {
    /// Hidden state `l` of every token, `[n, c]` (the connectors' input).
    pub fn layer(&self, l: usize, c: usize) -> Vec<f32> {
        let states = self.dim / c;
        let mut out = Vec::with_capacity(self.n * c);
        for r in 0..self.n {
            let at = (r * states + l) * c;
            out.extend_from_slice(&self.data[at..at + c]);
        }
        out
    }
}

impl TextService {
    pub fn new(base: &str) -> Result<Self> {
        let base = base.trim_end_matches('/');
        if !(base.starts_with("https://") || base.starts_with("http://")) {
            bail!("--text-service: an http(s) URL");
        }
        let token = std::env::var("LTX_TEXT_SERVICE_TOKEN")
            .ok()
            .filter(|t| !t.is_empty());
        Ok(Self {
            url: format!("{base}/v1/{ENCODER_ID}/encode"),
            token,
            agent: ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(30))
                .timeout_read(Duration::from_secs(330))
                // ureq 2 reads the proxy variables but not NO_PROXY.
                .try_proxy_from_env(!loopback(base))
                .build(),
        })
    }

    /// The prompt's states, waiting out a cold start (503 / 429 with
    /// `Retry-After`, a dropped connection) for up to 15 minutes.
    pub fn encode(&self, prompt: &str) -> Result<States> {
        let t0 = Instant::now();
        let body = serde_json::json!({ "prompt": prompt }).to_string();
        let mut tries = 0;
        loop {
            tries += 1;
            let mut req = self
                .agent
                .post(&self.url)
                .set("content-type", "application/json");
            if let Some(t) = &self.token {
                req = req.set("authorization", &format!("Bearer {t}"));
            }
            let wait = match req.send_string(&body) {
                Ok(resp) => {
                    let cache = resp.header("x-cache").unwrap_or("-").to_string();
                    let enc = resp.header("x-encode-ms").unwrap_or("-").to_string();
                    let mut blob = Vec::new();
                    std::io::Read::read_to_end(&mut resp.into_reader(), &mut blob)
                        .context("text service: reading the states")?;
                    let s = unpack(&blob)?;
                    eprintln!(
                        "text service: {} tokens x {} in {:.2}s ({} tries, x-cache {cache}, encode {enc} ms, {:.1} MB)",
                        s.n,
                        s.dim,
                        t0.elapsed().as_secs_f64(),
                        tries,
                        blob.len() as f64 / 1e6
                    );
                    return Ok(s);
                }
                Err(ureq::Error::Status(code @ (429 | 502 | 503 | 504), resp)) => {
                    let after = resp
                        .header("retry-after")
                        .and_then(|v| v.trim().parse::<u64>().ok())
                        .unwrap_or(10)
                        .clamp(1, 60);
                    eprintln!("text service: {code}, again in {after}s");
                    Duration::from_secs(after)
                }
                Err(ureq::Error::Status(code, resp)) => {
                    let msg: String = resp
                        .into_string()
                        .unwrap_or_default()
                        .chars()
                        .take(200)
                        .collect();
                    bail!("text service: HTTP {code}: {msg}");
                }
                Err(ureq::Error::Transport(e)) => {
                    // The error names the URL without a query; the token is a
                    // header and never part of it.
                    eprintln!("text service: {}, again in 10s", e.kind());
                    Duration::from_secs(10)
                }
            };
            if t0.elapsed() + wait > COLD_WAIT {
                bail!("text service: no answer within {}s", COLD_WAIT.as_secs());
            }
            std::thread::sleep(wait);
        }
    }
}

/// `http(s)://localhost…` or `…127.0.0.1…` / `[::1]`: never through a proxy.
fn loopback(url: &str) -> bool {
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or("")
        .split(['/', '?'])
        .next()
        .unwrap_or("");
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    name == "localhost" || name == "::1" || name.starts_with("127.")
}

/// An `EMB1` blob.
pub fn unpack(b: &[u8]) -> Result<States> {
    if b.len() < 14 || &b[..4] != b"EMB1" || b[4] != 1 {
        bail!("text service: not an EMB1 v1 blob ({} bytes)", b.len());
    }
    let n = u32::from_be_bytes(b[6..10].try_into()?) as usize;
    let dim = u32::from_be_bytes(b[10..14].try_into()?) as usize;
    let p = &b[14..];
    let width = match b[5] {
        1 | 2 => 2,
        3 => 4,
        d => bail!("text service: dtype code {d}"),
    };
    if p.len() != n * dim * width {
        bail!(
            "text service: {} payload bytes for {n} x {dim} of {width}",
            p.len()
        );
    }
    let data = match b[5] {
        1 => p
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        2 => p
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        _ => p
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    };
    Ok(States { n, dim, data })
}

/// `n` tokens of `dim` f32 values as an `EMB1` blob (the tests' service).
#[cfg(test)]
pub fn pack_f32(n: usize, dim: usize, data: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(14 + data.len() * 4);
    b.extend_from_slice(b"EMB1");
    b.push(1);
    b.push(3);
    b.extend_from_slice(&(n as u32).to_be_bytes());
    b.extend_from_slice(&(dim as u32).to_be_bytes());
    for v in data {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => {
            // Subnormal: normalise.
            let mut e = -14;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => s | 0x7f80_0000,
        (31, _) => s | 0x7fc0_0000,
        _ => s | (((e - 15 + 127) as u32) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blobs_round_trip_and_layers_slice_state_major() {
        // 2 tokens, 3 states of 2 channels: row r, state l, channel c = 100r + 10l + c.
        let data: Vec<f32> = (0..2)
            .flat_map(|r| {
                (0..3).flat_map(move |l| (0..2).map(move |c| (100 * r + 10 * l + c) as f32))
            })
            .collect();
        let s = unpack(&pack_f32(2, 6, &data)).unwrap();
        assert_eq!((s.n, s.dim), (2, 6));
        assert_eq!(s.layer(1, 2), vec![10.0, 11.0, 110.0, 111.0]);
        // bf16 and f16 payloads of the same small integers.
        let mut bf = b"EMB1\x01\x01".to_vec();
        bf.extend_from_slice(&1u32.to_be_bytes());
        bf.extend_from_slice(&2u32.to_be_bytes());
        for v in [3.0f32, -0.5] {
            bf.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        assert_eq!(unpack(&bf).unwrap().data, vec![3.0, -0.5]);
        assert_eq!(f16_to_f32(0x4200), 3.0);
        assert_eq!(f16_to_f32(0xb800), -0.5);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert!(unpack(b"EMB1\x01\x03\0\0\0\x01\0\0\0\x02").is_err());
    }
}
