//! `ltx download`: fetch the LTX-2.5 weights into `--model-dir`, in the
//! layout `generate` loads.
//!
//! Sources:
//! - Hugging Face (default): `Lightricks/LTX-2.5-Diffusers`, pinned by
//!   `--revision`. The file list (sizes and LFS SHA-256s) comes from the
//!   Hub API at run time — that endpoint is public. The repo itself is
//!   **gated**: file downloads return 401 without an account that has
//!   been granted access, so the downloads send `HF_TOKEN` (the standard
//!   `huggingface_hub` variable) as a Bearer token when it is set, and
//!   fail with a pointer to it when the server answers 401.
//! - R2 (`--source r2`): the private `fv-weights` bucket, tree
//!   `weights/ltx25/<revision>/`. The binary mints its own presigned GETs
//!   (SigV4, 8 h, the same shape `scripts/runpod/make_boot.py` mints with
//!   boto3) from `CLOUDFLARE_API_KEY` / `CLOUDFLARE_ACCOUNT_ID` /
//!   `CLOUDFLARE_TOKEN_ID` — the same names `scripts/r2/r2.py` uses — and
//!   fails with a clear message when any is absent. R2 mode verifies sizes
//!   only: the `manifests/ltx25/<sha>.json` SHA-256 manifest in R2 is not
//!   wired yet (its schema is unverified from here).
//! - `--plan <file>`: a `weights plan` file (`SOURCE [SIZE] DEST
//!   [sha256=HEX]`), e.g. a presigned plan from
//!   `scripts/runpod/make_boot.py --dry-run` or `rr.py presign-get`.
//!
//! The transfer itself is `weights` (the shared ranged-transfer library:
//! parallel ranges, `DEST.part` + `DEST.part.done` resume, skip files
//! already at their size, SHA-256 checked before the rename). On top of
//! that this command pre-hashes files already at their size when their
//! SHA-256 is known, so a corrupted complete file is re-downloaded
//! instead of silently skipped, and it pre-checks free disk space against
//! the bytes still to fetch before downloading anything.
//!
//! Note: `generate --weights int4 | mxfp8` is load-time quantisation
//! only — it does not shrink this download. The full bf16 tree is
//! fetched either way.

use anyhow::{Context, Result, bail};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use weights::{Headers, Item, Options, Source};

/// The Hugging Face repo the loader's layout comes from.
const HF_REPO: &str = "Lightricks/LTX-2.5-Diffusers";
/// The R2 tree (`weights/ltx25/<revision>/`) and its fp8 text-encoder
/// sibling (`weights/ltx25/text_encoder_fp8/<revision>/`).
const R2_TREE: &str = "ltx25";
const R2_TEXT_FP8: &str = "text_encoder_fp8";
/// Presigned URLs live as long as `make_boot.py`'s (8 h).
const PRESIGN_EXPIRY_S: u64 = 8 * 3600;
/// `weights`' range size; the disk pre-check reads `.part.done` in these
/// units (parts this command writes always use it).
const CHUNK: u64 = 64 << 20;

/// The component directories of the checkpoint, by set.
const BASE_DIRS: &[&str] = &[
    "transformer",
    "text_encoder",
    "connectors",
    "vae",
    "audio_vae",
    "vocoder",
    "tokenizer",
];
/// `--two-stage`: the ×2 latent upsampler, under the model directory.
const TWO_STAGE_DIRS: &[&str] = &["latent_upsampler"];
/// `--full`: the full / SFT transformer, beside the distilled one.
const FULL_DIRS: &[&str] = &["transformer_full"];
/// `--extras`: into `--extras-dir` (default `<model-dir>/../ltx25-extras`).
const EXTRAS_DIRS: &[&str] = &[
    "duration_head",
    "prompt_enhancer",
    "processor",
    "diffusion_decoder",
    "temporal_latent_upsampler",
];

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Debug)]
pub enum SourceKind {
    /// `Lightricks/LTX-2.5-Diffusers` on Hugging Face: the file list is
    /// public, but the repo is gated — file downloads send `HF_TOKEN` as
    /// a Bearer token when it is set (see `docs/download.md`).
    Huggingface,
    /// The private `fv-weights` R2 bucket: needs `CLOUDFLARE_API_KEY`,
    /// `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_TOKEN_ID` in the
    /// environment.
    R2,
}

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Debug)]
pub enum TextEncoderKind {
    /// Gemma 4 in bf16 (23.9 GB), the Hugging Face `text_encoder/`.
    Bf16,
    /// The fp8 text encoder (R2 only: `ltx25/text_encoder_fp8`).
    Fp8,
}

#[derive(clap::Args)]
pub struct DownloadArgs {
    /// Where the weights land (what `generate` takes as `--model-dir`).
    #[arg(long, default_value = "ltx25")]
    pub model_dir: PathBuf,
    /// Where the weights come from.
    #[arg(long, value_enum, default_value = "huggingface")]
    pub source: SourceKind,
    /// A `weights plan` file instead of a built-in set: lines
    /// `SOURCE [SIZE] DEST [sha256=HEX]` (a presigned R2 plan from
    /// `scripts/runpod/make_boot.py --dry-run` or `rr.py presign-get`);
    /// relative destinations land under `--model-dir`.
    #[arg(long)]
    pub plan: Option<PathBuf>,
    /// bf16 (the Hugging Face `text_encoder/`) or fp8 (R2 only).
    #[arg(long, value_enum, default_value = "bf16")]
    pub text_encoder: TextEncoderKind,
    /// Also fetch `latent_upsampler/` (the `--two-stage` recipe).
    #[arg(long)]
    pub two_stage: bool,
    /// Also fetch `transformer_full/` (the full / SFT transformer).
    #[arg(long)]
    pub full: bool,
    /// Also fetch the release's extra components (`duration_head/`,
    /// `prompt_enhancer/`, `processor/`, `diffusion_decoder/`,
    /// `temporal_latent_upsampler/`) into `--extras-dir`.
    #[arg(long)]
    pub extras: bool,
    /// Where `--extras` lands; default `<model-dir>/../ltx25-extras`
    /// (the same default `generate` looks in).
    #[arg(long)]
    pub extras_dir: Option<PathBuf>,
    /// The Hugging Face revision (`main`, a branch, or a commit).
    #[arg(long, default_value = "main")]
    pub revision: String,
    /// The R2 revision folder under `weights/ltx25/`; default the newest
    /// (the folder with the newest object, as `make_boot.py` picks it).
    #[arg(long)]
    pub r2_revision: Option<String>,
    /// The R2 bucket for `--source r2`.
    #[arg(long, default_value = "fv-weights")]
    pub r2_bucket: String,
    /// List the files, the sizes and the disk check, and download nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Concurrent ranges across all files.
    #[arg(long, short = 'j', default_value_t = 16)]
    pub jobs: usize,
    /// Seconds between progress lines (0: none).
    #[arg(long, default_value_t = 10)]
    pub progress: u64,
    /// Skip the SHA-256 pass over files already at their size (they are
    /// still skipped by size, as `weights` does).
    #[arg(long)]
    pub no_verify: bool,
}

/// One file to fetch: its source URL and where it lands.
struct Planned {
    url: String,
    dest: PathBuf,
    size: u64,
    sha256: Option<String>,
}

/// What a source yields: the files and the request headers their
/// downloads need (the HF Bearer token; empty for R2 and plans).
struct SourcePlan {
    items: Vec<Planned>,
    headers: Headers,
}

/// A file as a source lists it.
#[derive(Clone, Debug, PartialEq)]
struct Listed {
    size: u64,
    sha256: Option<String>,
}

/// The shard filenames a component's `*.safetensors.index.json` names
/// (`weight_map` values, sorted and deduped — the loader's `index_shards`
/// rule).
fn index_shards(text: &str, index_path: &str) -> Result<Vec<String>> {
    let v: serde_json::Value =
        serde_json::from_str(text).with_context(|| format!("parse {index_path}"))?;
    let map = v["weight_map"]
        .as_object()
        .with_context(|| format!("{index_path}: no weight_map"))?;
    let mut names: Vec<String> = map
        .values()
        .filter_map(|f| f.as_str().map(str::to_string))
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// The files of one component directory from a listing: the index itself,
/// the shards its `weight_map` names (or every `.safetensors` when there
/// is no index), and every other file under the directory. `fetch_index`
/// reads an index file's text from its source. The returned paths are
/// relative to the component directory's parent (e.g. `vae/config.json`).
fn select_component(
    listing: &BTreeMap<String, Listed>,
    dir: &str,
    fetch_index: &dyn Fn(&str) -> Result<String>,
) -> Result<Vec<String>> {
    let prefix = format!("{dir}/");
    let under: Vec<&str> = listing
        .keys()
        .map(String::as_str)
        .filter(|p| p.starts_with(&prefix))
        .collect();
    if under.is_empty() {
        bail!("{dir}/: nothing under it in the source listing");
    }
    let indexes: Vec<&str> = under
        .iter()
        .copied()
        .filter(|p| p.ends_with(".safetensors.index.json"))
        .collect();
    let mut out: Vec<String> = Vec::new();
    match indexes.as_slice() {
        [] => {
            for p in under {
                out.push(p.to_string());
            }
        }
        [idx] => {
            let shards = index_shards(&fetch_index(idx)?, idx)?;
            out.push(idx.to_string());
            for s in shards {
                let p = format!("{prefix}{s}");
                if !listing.contains_key(&p) {
                    bail!("{idx} names {p}, which is not in the source listing");
                }
                out.push(p);
            }
            for p in under {
                if !p.ends_with(".safetensors") {
                    out.push(p.to_string());
                }
            }
        }
        _ => bail!("{dir}/: more than one *.safetensors.index.json, cannot pick shards"),
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// `weights::Item`s for a set of component directories: `select_component`
/// per directory, destinations under `root`.
fn plan_dirs(
    listing: &BTreeMap<String, Listed>,
    dirs: &[&str],
    root: &Path,
    url_for: &dyn Fn(&str) -> String,
    fetch_index: &dyn Fn(&str) -> Result<String>,
) -> Result<Vec<Planned>> {
    let mut out = Vec::new();
    for dir in dirs {
        for rel in select_component(listing, dir, fetch_index)? {
            let meta = &listing[&rel];
            out.push(Planned {
                url: url_for(&rel),
                dest: root.join(&rel),
                size: meta.size,
                sha256: meta.sha256.clone(),
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Hugging Face
// ---------------------------------------------------------------------------

fn hf_resolve(revision: &str, path: &str) -> String {
    format!("https://huggingface.co/{HF_REPO}/resolve/{revision}/{path}")
}

/// The `Authorization` header for Hugging Face file downloads: the repo
/// is gated, so `HF_TOKEN` (an account with access) is sent as a Bearer
/// token when set. The header value is a secret (`weights::Headers`
/// never logs values, and ureq does not forward `Authorization` across
/// the redirect to the CDN — the redirect target is a signed URL).
fn hf_headers(token: Option<&str>) -> Headers {
    let mut h = Headers::new();
    if let Some(t) = token.filter(|t| !t.trim().is_empty()) {
        // `add` validates the name/value; a token is opaque here.
        let _ = h.add("Authorization", &format!("Bearer {t}"));
    }
    h
}

/// A 401 from Hugging Face means the gated repo: point at the token
/// instead of leaving the bare status.
fn hf_401_hint(e: anyhow::Error) -> anyhow::Error {
    if format!("{e:#}").contains("401") {
        anyhow::anyhow!(
            "{e:#}\nHugging Face answered 401: Lightricks/LTX-2.5-Diffusers is a gated repo — request access on huggingface.co and set HF_TOKEN (an account with access) before downloading"
        )
    } else {
        e
    }
}

fn hf_tree(http: &weights::Http, revision: &str) -> Result<BTreeMap<String, Listed>> {
    let url = format!("https://huggingface.co/api/models/{HF_REPO}/tree/{revision}?recursive=true");
    let body = http
        .get(&url, None)
        .with_context(|| format!("GET {url}"))?
        .into_string()
        .context("read the Hugging Face file list")?;
    parse_hf_tree(&body)
}

/// The Hub API's file list: files by path, with sizes and LFS SHA-256s
/// (the `oid` of an LFS file is its SHA-256).
fn parse_hf_tree(body: &str) -> Result<BTreeMap<String, Listed>> {
    let v: serde_json::Value =
        serde_json::from_str(body).context("parse the Hugging Face file list")?;
    let mut out = BTreeMap::new();
    for e in v
        .as_array()
        .context("Hugging Face file list is not an array")?
    {
        if e["type"].as_str() != Some("file") {
            continue;
        }
        let Some(path) = e["path"].as_str() else {
            continue;
        };
        out.insert(
            path.to_string(),
            Listed {
                size: e["size"].as_u64().unwrap_or(0),
                sha256: e["lfs"]["oid"].as_str().map(str::to_string),
            },
        );
    }
    if out.is_empty() {
        bail!("Hugging Face file list for {HF_REPO} is empty");
    }
    Ok(out)
}

fn hf_items(http: &weights::Http, a: &DownloadArgs) -> Result<SourcePlan> {
    let listing = hf_tree(http, &a.revision)?;
    let headers = hf_headers(std::env::var("HF_TOKEN").ok().as_deref());
    let authed = http.clone().with_headers(headers.clone());
    let fetch_index = |rel: &str| -> Result<String> {
        Ok(authed
            .get(&hf_resolve(&a.revision, rel), None)
            .with_context(|| format!("GET {}", hf_resolve(&a.revision, rel)))?
            .into_string()
            .with_context(|| format!("read {rel}"))?)
    };
    let url_for = |rel: &str| hf_resolve(&a.revision, rel);
    let mut dirs: Vec<&str> = BASE_DIRS.to_vec();
    if a.text_encoder == TextEncoderKind::Fp8 {
        // Checked in run(); unreachable in practice.
        bail!(
            "--text-encoder fp8 is not on Hugging Face: the fp8 text encoder lives only in R2 (`ltx25/text_encoder_fp8`); use --source r2"
        );
    }
    if a.two_stage {
        dirs.extend(TWO_STAGE_DIRS);
    }
    if a.full {
        dirs.extend(FULL_DIRS);
    }
    let mut out = plan_dirs(&listing, &dirs, &a.model_dir, &url_for, &fetch_index)?;
    // The repo's index, as `make_boot.py`'s default SUB list carries it.
    if let Some(meta) = listing.get("model_index.json") {
        out.push(Planned {
            url: hf_resolve(&a.revision, "model_index.json"),
            dest: a.model_dir.join("model_index.json"),
            size: meta.size,
            sha256: meta.sha256.clone(),
        });
    }
    if a.extras {
        let root = extras_dir(a);
        out.extend(plan_dirs(
            &listing,
            EXTRAS_DIRS,
            &root,
            &url_for,
            &fetch_index,
        )?);
    }
    Ok(SourcePlan {
        items: out,
        headers,
    })
}

// ---------------------------------------------------------------------------
// R2 (SigV4)
// ---------------------------------------------------------------------------

/// R2 credentials, from the environment (the same names
/// `scripts/r2/r2.py` uses). The secret is the SHA-256 hex of the API
/// token, as R2 derives its S3 credentials.
struct R2 {
    access: String,
    secret: String,
    account: String,
    bucket: String,
}

fn r2_from_env(bucket: &str) -> Result<R2> {
    let mut missing: Vec<&str> = Vec::new();
    let mut get = |name: &'static str| match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => Some(v),
        _ => {
            missing.push(name);
            None
        }
    };
    let (token, account, token_id) = (
        get("CLOUDFLARE_API_KEY"),
        get("CLOUDFLARE_ACCOUNT_ID"),
        get("CLOUDFLARE_TOKEN_ID"),
    );
    if !missing.is_empty() {
        bail!(
            "--source r2 needs R2 credentials, missing {}: set them in the environment (the same names `scripts/r2/r2.py` uses). The `{bucket}` bucket is private — the binary cannot mint presigned URLs without them",
            missing.join(", ")
        );
    }
    Ok(R2 {
        access: token_id.unwrap(),
        secret: sha256_hex(token.unwrap().as_bytes()),
        account: account.unwrap(),
        bucket: bucket.to_string(),
    })
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex(&h.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut m = Hmac::<Sha256>::new_from_slice(key).expect("HMAC accepts any key");
    m.update(msg);
    m.finalize().into_bytes().into()
}

fn signing_key(secret: &str, date: &str, region: &str, service: &str) -> [u8; 32] {
    let k_date = hmac_sha256(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    hmac_sha256(&k_service, b"aws4_request")
}

/// Percent-encode by RFC 3986 (unreserved kept); `/` is kept only when
/// `slash` is set (URI paths), encoded in query values.
fn pct_encode(s: &str, slash: bool) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b'/' if slash => out.push('/'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn encode_path(key: &str) -> String {
    key.split('/')
        .map(|s| pct_encode(s, false))
        .collect::<Vec<_>>()
        .join("/")
}

/// `(YYYYMMDD, YYYYMMDDTHHMMSSZ)` in UTC, without a date crate (Howard
/// Hinnant's civil-from-days algorithm).
fn utc_stamp(now: SystemTime) -> (String, String) {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d) = civil_from_days((secs / 86400) as i64);
    let s = secs % 86400;
    (
        format!("{y:04}{m:02}{d:02}"),
        format!(
            "{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z",
            s / 3600,
            s / 60 % 60,
            s % 60
        ),
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// A presigned `GET` URL for an R2 object, valid `expires_s` seconds.
/// The same shape `make_boot.py` mints with boto3 (SigV4, region `auto`).
fn presign_get(r2: &R2, key: &str, expires_s: u64, now: SystemTime) -> String {
    let (date, stamp) = utc_stamp(now);
    let host = format!("{}.r2.cloudflarestorage.com", r2.account);
    let scope = format!("{date}/auto/s3/aws4_request");
    let query = format!(
        "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={}&X-Amz-Date={stamp}&X-Amz-Expires={expires_s}&X-Amz-SignedHeaders=host",
        pct_encode(&format!("{}/{}", r2.access, scope), false)
    );
    let uri = format!("/{}/{}", r2.bucket, encode_path(key));
    let canonical = format!("GET\n{uri}\n{query}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        sha256_hex(canonical.as_bytes())
    );
    let sig = hex(&hmac_sha256(
        &signing_key(&r2.secret, &date, "auto", "s3"),
        to_sign.as_bytes(),
    ));
    format!("https://{host}{uri}?{query}&X-Amz-Signature={sig}")
}

/// The SigV4 `Authorization` header (and `x-amz-date`) for a request with
/// an empty body — used for `ListObjectsV2`.
fn list_auth(r2: &R2, query: &str, now: SystemTime) -> (String, String) {
    let (date, stamp) = utc_stamp(now);
    let host = format!("{}.r2.cloudflarestorage.com", r2.account);
    let scope = format!("{date}/auto/s3/aws4_request");
    let payload = sha256_hex(b"");
    let canonical = format!(
        "GET\n/{}/\n{query}\nhost:{host}\nx-amz-content-sha256:{payload}\nx-amz-date:{stamp}\n\nhost;x-amz-content-sha256;x-amz-date\n{payload}",
        r2.bucket
    );
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        sha256_hex(canonical.as_bytes())
    );
    let sig = hex(&hmac_sha256(
        &signing_key(&r2.secret, &date, "auto", "s3"),
        to_sign.as_bytes(),
    ));
    (
        format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature={sig}",
            r2.access
        ),
        stamp,
    )
}

struct R2Object {
    key: String,
    size: u64,
    last_modified: String,
}

fn tag<'a>(xml: &'a str, name: &str) -> Option<&'a str> {
    let open = format!("<{name}>");
    let close = format!("</{name}>");
    let s = xml.find(&open)? + open.len();
    let e = xml[s..].find(&close)? + s;
    Some(&xml[s..e])
}

fn xml_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

/// One `ListObjectsV2` page: its objects, whether more follow, and the
/// continuation token.
fn parse_list_xml(text: &str) -> Result<(Vec<R2Object>, bool, Option<String>)> {
    let mut out = Vec::new();
    for block in text.split("<Contents>").skip(1) {
        let block = block.split("</Contents>").next().unwrap_or("");
        let (Some(key), Some(size), Some(last)) = (
            tag(block, "Key"),
            tag(block, "Size"),
            tag(block, "LastModified"),
        ) else {
            continue;
        };
        out.push(R2Object {
            key: xml_unescape(key),
            size: size.parse().with_context(|| format!("<Size> {size}"))?,
            last_modified: last.to_string(),
        });
    }
    let truncated = tag(text, "IsTruncated") == Some("true");
    Ok((
        out,
        truncated,
        tag(text, "NextContinuationToken").map(str::to_string),
    ))
}

/// Every object under `prefix`, following continuation tokens.
fn r2_list(http: &weights::Http, r2: &R2, prefix: &str) -> Result<Vec<R2Object>> {
    let mut out = Vec::new();
    let mut continuation: Option<String> = None;
    loop {
        let mut q = format!(
            "list-type=2&max-keys=1000&prefix={}",
            pct_encode(prefix, false)
        );
        if let Some(t) = &continuation {
            q.push_str(&format!("&continuation-token={}", pct_encode(t, false)));
        }
        let url = format!(
            "https://{}.r2.cloudflarestorage.com/{}?{q}",
            r2.account, r2.bucket
        );
        let (auth, stamp) = list_auth(r2, &q, SystemTime::now());
        let mut headers = Headers::new();
        headers.add("Authorization", &auth)?;
        headers.add("x-amz-date", &stamp)?;
        headers.add("x-amz-content-sha256", &sha256_hex(b""))?;
        let body = http
            .clone()
            .with_headers(headers)
            .get(&url, None)
            .with_context(|| format!("list R2 {}/{prefix}", r2.bucket))?
            .into_string()
            .context("read the R2 listing")?;
        let (objs, truncated, next) = parse_list_xml(&body)?;
        out.extend(objs);
        if !truncated {
            break;
        }
        continuation = next;
        if continuation.is_none() {
            bail!("R2 listing under {prefix} is truncated without a continuation token");
        }
    }
    Ok(out)
}

/// The revision folder under `prefix` (`weights/ltx25/`): the one with
/// the newest object, ignoring a folder that only wraps one more folder
/// (a nested tree, e.g. `text_encoder_fp8/`) — the same rule
/// `make_boot.py` uses. Note the rule's edge: a tree whose revisions hold
/// a single top-level directory (e.g. `ltx25-dev`, only
/// `transformer_full/`) is picked fine with one revision, but with two or
/// more every revision looks like a wrapper — pass `--r2-revision` then.
fn pick_revision(objects: &[R2Object], prefix: &str) -> Result<String> {
    // rev -> (newest LastModified, files directly in it, child folders)
    let mut revs: BTreeMap<String, (String, usize, Vec<String>)> = BTreeMap::new();
    for o in objects {
        let Some(rest) = o.key.strip_prefix(prefix) else {
            continue;
        };
        let Some((rev, _)) = rest.split_once('/') else {
            continue; // a file beside the revisions
        };
        let d = revs
            .entry(rev.to_string())
            .or_insert_with(|| (String::new(), 0, Vec::new()));
        d.0 = d.0.clone().max(o.last_modified.clone());
        let tail = &rest[rev.len() + 1..];
        match tail.split_once('/') {
            None => d.1 += 1,
            Some((child, _)) => {
                if !d.2.contains(&child.to_string()) {
                    d.2.push(child.to_string());
                }
            }
        }
    }
    if revs.is_empty() {
        bail!("no revision under {prefix} in R2");
    }
    let cand: Vec<(&String, &(String, usize, Vec<String>))> = if revs.len() == 1 {
        revs.iter().collect()
    } else {
        revs.iter()
            .filter(|(_, (_, direct, children))| *direct > 0 || children.len() != 1)
            .collect()
    };
    if cand.is_empty() {
        bail!("no revision under {prefix} in R2 (only nested trees?)");
    }
    let (rev, _) = cand
        .iter()
        .max_by(|(_, a), (_, b)| a.0.cmp(&b.0))
        .expect("non-empty");
    Ok(rev.to_string())
}

/// One R2 tree (`weights/<tree>/<revision>/`): its revision, its files
/// by path under the tree, and the bucket prefix they live under.
struct R2Tree {
    rev: String,
    listing: BTreeMap<String, Listed>,
    tree_prefix: String,
}

impl R2Tree {
    fn url_for(&self, r2: &R2, rel: &str) -> String {
        presign_get(
            r2,
            &format!("{}{rel}", self.tree_prefix),
            PRESIGN_EXPIRY_S,
            SystemTime::now(),
        )
    }

    fn fetch_text(&self, http: &weights::Http, r2: &R2, rel: &str) -> Result<String> {
        let key = format!("{}{rel}", self.tree_prefix);
        Ok(http
            .get(&self.url_for(r2, rel), None)
            .with_context(|| format!("GET {key}"))?
            .into_string()
            .with_context(|| format!("read {key}"))?)
    }
}

/// List one tree and pick its revision (`revision`, or the newest by the
/// `make_boot.py` rule). `tree` is e.g. `ltx25`, `ltx25-extras`,
/// `ltx25-dev`, or the nested `ltx25/text_encoder_fp8`.
fn r2_tree(http: &weights::Http, r2: &R2, tree: &str, revision: Option<&str>) -> Result<R2Tree> {
    let prefix = format!("weights/{tree}/");
    let all = r2_list(http, r2, &prefix)?;
    let rev = match revision {
        Some(r) => r.to_string(),
        None => pick_revision(&all, &prefix)?,
    };
    let tree_prefix = format!("{prefix}{rev}/");
    let listing: BTreeMap<String, Listed> = all
        .iter()
        .filter(|o| o.key.starts_with(&tree_prefix))
        .map(|o| {
            (
                o.key[tree_prefix.len()..].to_string(),
                Listed {
                    size: o.size,
                    sha256: None,
                },
            )
        })
        .collect();
    if listing.is_empty() {
        bail!("nothing under {tree_prefix} in R2");
    }
    Ok(R2Tree {
        rev,
        listing,
        tree_prefix,
    })
}

fn r2_items(http: &weights::Http, a: &DownloadArgs) -> Result<SourcePlan> {
    let r2 = r2_from_env(&a.r2_bucket)?;
    let main = r2_tree(http, &r2, R2_TREE, a.r2_revision.as_deref())?;
    eprintln!("R2 {}/{}: revision {}", r2.bucket, R2_TREE, main.rev);
    let fetch_index = |rel: &str| main.fetch_text(http, &r2, rel);
    let url_for = |rel: &str| main.url_for(&r2, rel);
    let mut dirs: Vec<&str> = BASE_DIRS.to_vec();
    if a.text_encoder == TextEncoderKind::Fp8 {
        // The fp8 tree replaces text_encoder/; its files land under it.
        dirs.retain(|d| *d != "text_encoder");
    }
    if a.two_stage {
        dirs.extend(TWO_STAGE_DIRS);
    }
    let mut out = plan_dirs(&main.listing, &dirs, &a.model_dir, &url_for, &fetch_index)?;
    if a.full {
        // `transformer_full/` lives in its own tree, `ltx25-dev`
        // (docs/runs/2026-12-03-runpod-pro6000-first-real).
        let dev = r2_tree(http, &r2, "ltx25-dev", a.r2_revision.as_deref())?;
        eprintln!("R2 {}/ltx25-dev: revision {}", r2.bucket, dev.rev);
        let fetch_dev = |rel: &str| dev.fetch_text(http, &r2, rel);
        let url_dev = |rel: &str| dev.url_for(&r2, rel);
        out.extend(plan_dirs(
            &dev.listing,
            FULL_DIRS,
            &a.model_dir,
            &url_dev,
            &fetch_dev,
        )?);
    }
    if a.text_encoder == TextEncoderKind::Fp8 {
        let fp8 = r2_tree(http, &r2, &format!("{R2_TREE}/{R2_TEXT_FP8}"), None)?;
        eprintln!("R2 {}/{R2_TEXT_FP8}: revision {}", r2.bucket, fp8.rev);
        // The fp8 tree's files are bare names; select them as
        // `text_encoder/` so they land where the loader looks.
        let fp8_listing: BTreeMap<String, Listed> = fp8
            .listing
            .iter()
            .map(|(k, v)| (format!("text_encoder/{k}"), v.clone()))
            .collect();
        let fetch_fp8 =
            |rel: &str| fp8.fetch_text(http, &r2, rel.strip_prefix("text_encoder/").unwrap_or(rel));
        let url_fp8 =
            |rel: &str| fp8.url_for(&r2, rel.strip_prefix("text_encoder/").unwrap_or(rel));
        out.extend(plan_dirs(
            &fp8_listing,
            &["text_encoder"],
            &a.model_dir,
            &url_fp8,
            &fetch_fp8,
        )?);
    }
    if a.extras {
        // The extras are their own tree, `ltx25-extras`
        // (docs/runs/2026-12-04-runpod-pro6000-port-rest).
        let extras = r2_tree(http, &r2, "ltx25-extras", a.r2_revision.as_deref())?;
        eprintln!("R2 {}/ltx25-extras: revision {}", r2.bucket, extras.rev);
        let fetch_ex = |rel: &str| extras.fetch_text(http, &r2, rel);
        let url_ex = |rel: &str| extras.url_for(&r2, rel);
        out.extend(plan_dirs(
            &extras.listing,
            EXTRAS_DIRS,
            &extras_dir(a),
            &url_ex,
            &fetch_ex,
        )?);
    }
    Ok(SourcePlan {
        items: out,
        headers: Headers::new(),
    })
}

// ---------------------------------------------------------------------------
// Disk, verify, fetch
// ---------------------------------------------------------------------------

fn extras_dir(a: &DownloadArgs) -> PathBuf {
    match &a.extras_dir {
        Some(e) => e.clone(),
        None => a.model_dir.join("..").join("ltx25-extras"),
    }
}

/// `DEST.part` / `DEST.part.done` for a destination (the `weights` names).
fn part_paths(dest: &Path) -> (PathBuf, PathBuf) {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    (
        dest.with_file_name(format!("{name}.part")),
        dest.with_file_name(format!("{name}.part.done")),
    )
}

/// Bytes of `dest` already on disk: the file itself when complete, else
/// the ranges its `.part.done` records (in `CHUNK` units).
fn present_bytes(dest: &Path, size: u64) -> u64 {
    if std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() == size) {
        return size;
    }
    let (_, done_path) = part_paths(dest);
    let Ok(done) = std::fs::read_to_string(&done_path) else {
        return 0;
    };
    let n = done
        .lines()
        .filter(|l| l.trim().parse::<u64>().is_ok())
        .count() as u64;
    (n * CHUNK).min(size)
}

/// Bytes `weights::fetch` still has to move for these items.
fn bytes_to_fetch(items: &[Item]) -> u64 {
    items
        .iter()
        .map(|it| {
            let size = it.size.unwrap_or(0);
            size.saturating_sub(present_bytes(&it.dest, size))
        })
        .sum()
}

/// Free bytes on `dir`'s filesystem (`statvfs`); `None` where the platform
/// has no such call (the check is then skipped with a note).
#[cfg(unix)]
fn free_bytes(dir: &Path) -> Result<Option<u64>> {
    use std::os::unix::ffi::OsStrExt;
    let cpath = std::ffi::CString::new(dir.as_os_str().as_bytes())
        .context("destination path is not a C string")?;
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(cpath.as_ptr(), &mut st) != 0 {
            bail!(
                "statvfs {}: {}",
                dir.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(Some(st.f_bavail * st.f_frsize))
    }
}

#[cfg(not(unix))]
fn free_bytes(_dir: &Path) -> Result<Option<u64>> {
    Ok(None)
}

/// Hash the files already at their size when their SHA-256 is known; a
/// mismatch is deleted (with its `.part` state) so the fetch re-downloads
/// it. `weights` alone skips at-size files without hashing.
fn verify_present(items: &[Item], no_verify: bool) -> Result<()> {
    if no_verify {
        return Ok(());
    }
    for it in items {
        let (Some(h), Some(size)) = (&it.sha256, it.size) else {
            continue;
        };
        if !std::fs::metadata(&it.dest).is_ok_and(|m| m.is_file() && m.len() == size) {
            continue;
        }
        eprintln!("verify {}", it.dest.display());
        let got = weights::sha256_file(&it.dest)?;
        if got != *h {
            eprintln!(
                "{}: sha256 mismatch (want {h}, got {got}): re-downloading",
                it.dest.display()
            );
            let (part, done) = part_paths(&it.dest);
            std::fs::remove_file(&it.dest)?;
            std::fs::remove_file(&part).ok();
            std::fs::remove_file(&done).ok();
        }
    }
    Ok(())
}

fn gb(n: u64) -> String {
    format!("{:.2}", n as f64 / 1e9)
}

pub fn run(a: &DownloadArgs) -> Result<()> {
    if a.plan.is_some() {
        for (flag, on) in [
            ("--source", a.source != SourceKind::Huggingface),
            ("--text-encoder", a.text_encoder != TextEncoderKind::Bf16),
            ("--two-stage", a.two_stage),
            ("--full", a.full),
            ("--extras", a.extras),
            ("--revision", a.revision != "main"),
            ("--r2-revision", a.r2_revision.is_some()),
        ] {
            if on {
                bail!("--plan takes a complete file list; {flag} does not apply with it");
            }
        }
    }
    if a.text_encoder == TextEncoderKind::Fp8
        && a.source == SourceKind::Huggingface
        && a.plan.is_none()
    {
        bail!(
            "--text-encoder fp8 is not on Hugging Face: the fp8 text encoder lives only in R2 (`ltx25/text_encoder_fp8`, ~12.9 GB, unverified); use --source r2"
        );
    }
    let http = weights::Http::from_env(Duration::from_secs(20));
    let (items, headers): (Vec<Item>, Headers) = match &a.plan {
        Some(p) => (
            weights::read_plan(p, Some(&a.model_dir))
                .with_context(|| format!("read plan {}", p.display()))?,
            Headers::new(),
        ),
        None => {
            let planned = match a.source {
                SourceKind::Huggingface => hf_items(&http, a).map_err(hf_401_hint)?,
                SourceKind::R2 => r2_items(&http, a)?,
            };
            (
                planned
                    .items
                    .into_iter()
                    .map(|p| {
                        let mut it = Item::new(Source::parse(&p.url), p.dest, Some(p.size));
                        if let Some(h) = p.sha256 {
                            it = it.with_sha256(h);
                        }
                        it
                    })
                    .collect(),
                planned.headers,
            )
        }
    };
    if items.is_empty() {
        bail!("nothing to download");
    }
    let total: u64 = items.iter().map(|i| i.size.unwrap_or(0)).sum();
    let to_fetch = bytes_to_fetch(&items);
    std::fs::create_dir_all(&a.model_dir)?;
    if a.extras {
        std::fs::create_dir_all(extras_dir(a))?;
    }
    // Fail fast on disk space, before downloading anything.
    let free = free_bytes(&a.model_dir)?;
    match free {
        Some(free) if free < to_fetch => {
            bail!(
                "not enough free disk space in {}: need {} GB more to fetch ({} GB total, {} GB free)",
                a.model_dir.display(),
                gb(to_fetch.saturating_sub(free)),
                gb(to_fetch),
                gb(free)
            );
        }
        Some(free) => eprintln!(
            "disk: {} GB to fetch, {} GB free in {}",
            gb(to_fetch),
            gb(free),
            a.model_dir.display()
        ),
        None => eprintln!(
            "disk: {} GB to fetch (free-space check unavailable here)",
            gb(to_fetch)
        ),
    }
    verify_present(&items, a.no_verify)?;
    let to_fetch = bytes_to_fetch(&items); // verify may have deleted files
    println!(
        "download: {} files, {} GB total, {} GB to fetch",
        items.len(),
        gb(total),
        gb(to_fetch)
    );
    if a.dry_run {
        for it in &items {
            println!(
                "{} {} {}",
                it.dest.display(),
                it.size.map_or("?".into(), |s| gb(s) + " GB"),
                it.sha256.as_deref().unwrap_or("-")
            );
        }
        println!("dry run: nothing downloaded");
        return Ok(());
    }
    let dests: Vec<PathBuf> = items.iter().map(|i| i.dest.clone()).collect();
    let done_n = Arc::new(AtomicU64::new(0));
    let total_files = items.len() as u64;
    let opts = Options {
        jobs: a.jobs,
        progress_s: a.progress,
        headers,
        on_event: Some(Arc::new(move |e| {
            if let weights::Event::Done { item } = e {
                let n = done_n.fetch_add(1, Ordering::SeqCst) + 1;
                eprintln!("done [{n}/{total_files}] {}", dests[item].display());
            }
        })),
        ..Options::default()
    };
    let stats = weights::fetch(&items, &opts).map_err(|e| {
        if a.source == SourceKind::Huggingface && a.plan.is_none() {
            hf_401_hint(e)
        } else {
            e
        }
    })?;
    println!(
        "download: {} files, {} skipped, {} GB moved in {:.1}s ({:.2} GB/s)",
        stats.files,
        stats.skipped,
        gb(stats.moved_bytes),
        stats.seconds,
        stats.rate_gbps()
    );
    println!(
        "weights are in {} — next: ltx generate --model-dir {} --prompt ...",
        a.model_dir.display(),
        a.model_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration as StdDuration;

    #[test]
    fn utc_stamp_known_dates() {
        assert_eq!(
            utc_stamp(UNIX_EPOCH),
            ("19700101".to_string(), "19700101T000000Z".to_string())
        );
        assert_eq!(
            utc_stamp(UNIX_EPOCH + StdDuration::from_secs(1369353600)),
            ("20130524".to_string(), "20130524T000000Z".to_string())
        );
        assert_eq!(
            utc_stamp(UNIX_EPOCH + StdDuration::from_secs(1700000000)),
            ("20231114".to_string(), "20231114T221320Z".to_string())
        );
    }

    #[test]
    fn sha256_and_hmac_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 4231 test case 1.
        assert_eq!(
            hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    #[test]
    fn presign_matches_botocore() {
        // Reference vector from botocore 1.44.21 (frozen clock
        // 2013-05-24T00:00:00Z, the AWS docs' example credentials).
        let r2 = R2 {
            access: "AKIDEXAMPLE".into(),
            secret: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
            account: "123456789012".into(),
            bucket: "fv-weights".into(),
        };
        let url = presign_get(
            &r2,
            "weights/ltx25/abc123/config.json",
            28800,
            UNIX_EPOCH + StdDuration::from_secs(1369353600),
        );
        assert_eq!(
            url,
            "https://123456789012.r2.cloudflarestorage.com/fv-weights/weights/ltx25/abc123/config.json?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIDEXAMPLE%2F20130524%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20130524T000000Z&X-Amz-Expires=28800&X-Amz-SignedHeaders=host&X-Amz-Signature=839236f8b14e0b2f267dd0a532e01ebd642732d490e93a48684ba8acc767aec6"
        );
    }

    #[test]
    fn presign_changes_with_inputs() {
        let r2 = R2 {
            access: "AKIDEXAMPLE".into(),
            secret: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
            account: "123456789012".into(),
            bucket: "fv-weights".into(),
        };
        let now = UNIX_EPOCH + StdDuration::from_secs(1369353600);
        let a = presign_get(&r2, "weights/ltx25/abc/config.json", 28800, now);
        let b = presign_get(&r2, "weights/ltx25/abc/other.json", 28800, now);
        let c = presign_get(&r2, "weights/ltx25/abc/config.json", 3600, now);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert!(a.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        assert!(a.contains("X-Amz-SignedHeaders=host"));
    }

    #[test]
    fn list_xml_parses() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Name>fv-weights</Name><Prefix>weights/ltx25/</Prefix><KeyCount>2</KeyCount>
<MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>
<Contents><Key>weights/ltx25/abc/config.json</Key><LastModified>2026-10-11T00:00:00.000Z</LastModified><Size>1440</Size></Contents>
<Contents><Key>weights/ltx25/abc/transformer/a.safetensors</Key><LastModified>2026-10-12T00:00:00.000Z</LastModified><Size>9932336016</Size></Contents>
</ListBucketResult>"#;
        let (objs, truncated, next) = parse_list_xml(xml).unwrap();
        assert!(!truncated && next.is_none());
        assert_eq!(objs.len(), 2);
        assert_eq!(objs[0].key, "weights/ltx25/abc/config.json");
        assert_eq!(objs[0].size, 1440);
        assert_eq!(objs[1].size, 9932336016);
    }

    #[test]
    fn revision_pick_is_newest_and_skips_nested_trees() {
        // Real revisions hold many top-level entries; the nested tree
        // (`text_encoder_fp8/`) holds exactly one more folder and no files
        // of its own — the `make_boot.py` rule.
        let objs = vec![
            R2Object {
                key: "weights/ltx25/aaa/transformer/a".into(),
                size: 1,
                last_modified: "2026-09-01T00:00:00.000Z".into(),
            },
            R2Object {
                key: "weights/ltx25/aaa/vae/b".into(),
                size: 1,
                last_modified: "2026-09-01T00:00:00.000Z".into(),
            },
            R2Object {
                key: "weights/ltx25/bbb/transformer/a".into(),
                size: 1,
                last_modified: "2026-10-11T00:00:00.000Z".into(),
            },
            R2Object {
                key: "weights/ltx25/bbb/vae/b".into(),
                size: 1,
                last_modified: "2026-10-11T00:00:00.000Z".into(),
            },
            // A nested tree: only wraps one more folder, never a revision.
            R2Object {
                key: "weights/ltx25/text_encoder_fp8/eu-20261011/model.safetensors".into(),
                size: 1,
                last_modified: "2026-12-01T00:00:00.000Z".into(),
            },
        ];
        assert_eq!(pick_revision(&objs, "weights/ltx25/").unwrap(), "bbb");
    }

    #[test]
    fn hf_headers_carry_the_token_only_when_set() {
        assert!(hf_headers(None).is_empty());
        assert!(hf_headers(Some("")).is_empty());
        assert!(hf_headers(Some("   ")).is_empty());
        let h = hf_headers(Some("hf_test"));
        assert!(!h.is_empty());
        assert_eq!(h.names().collect::<Vec<_>>(), vec!["Authorization"],);
    }

    #[test]
    fn hf_tree_parses_sizes_and_lfs_sha256() {
        // A slice of the real `Lightricks/LTX-2.5-Diffusers` listing
        // (2026-12-09): directories skipped, LFS `oid` kept as the SHA-256,
        // plain files without one.
        let body = r#"[{"type":"directory","oid":"36c27f91cdb58162f5f3f169d4b778cb5d79049a","size":0,"path":"transformer"},{"type":"file","oid":"253d0bbc8f714bbcb292cf7888113dc13a162361","size":1440,"path":"transformer/config.json"},{"type":"file","oid":"712c8cedee73ea1d1ba096d5da5676ef69ac940a","size":9932336016,"lfs":{"oid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":9932336016,"pointerSize":135},"path":"transformer/diffusion_pytorch_model-00001-of-00004.safetensors"},{"type":"file","oid":"7a5878137dd42231651e1b1c0e242e20ac83e473","size":4990503552,"lfs":{"oid":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","size":4990503552,"pointerSize":135},"path":"transformer/diffusion_pytorch_model-00001-of-00008.safetensors"},{"type":"file","oid":"2333a52194b3e9c6643859589e6dac8ceba144b1","size":446505,"path":"transformer/diffusion_pytorch_model.safetensors.index.json"},{"type":"file","oid":"4741bf6e4132ba23a5537f9d6e74e9a6d613d7cd","size":18683,"path":"tokenizer/chat_template.jinja"}]"#;
        let listing = parse_hf_tree(body).unwrap();
        assert_eq!(listing.len(), 5);
        assert_eq!(
            listing["transformer/diffusion_pytorch_model-00001-of-00004.safetensors"],
            Listed {
                size: 9932336016,
                sha256: Some("a".repeat(64)),
            }
        );
        assert_eq!(
            listing["transformer/config.json"],
            Listed {
                size: 1440,
                sha256: None,
            }
        );
        // The second sharding is listed too; the index decides which one
        // `select_component` fetches (see component_selection_follows_its_index).
        assert!(
            listing.contains_key("transformer/diffusion_pytorch_model-00001-of-00008.safetensors")
        );
    }

    #[test]
    fn component_selection_follows_its_index() {
        let mut listing = BTreeMap::new();
        for (p, s) in [
            ("transformer/config.json", 1440),
            (
                "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
                10,
            ),
            (
                "transformer/diffusion_pytorch_model-00001-of-00008.safetensors",
                11,
            ),
            (
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                100,
            ),
        ] {
            listing.insert(
                p.to_string(),
                Listed {
                    size: s,
                    sha256: None,
                },
            );
        }
        let idx = r#"{"metadata": {}, "weight_map": {"a": "diffusion_pytorch_model-00001-of-00004.safetensors"}}"#;
        let got = select_component(&listing, "transformer", &|_| Ok(idx.to_string())).unwrap();
        assert_eq!(
            got,
            [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            ]
        );
    }

    #[test]
    fn component_without_an_index_takes_everything() {
        let mut listing = BTreeMap::new();
        for p in ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"] {
            listing.insert(
                p.to_string(),
                Listed {
                    size: 1,
                    sha256: None,
                },
            );
        }
        let got = select_component(&listing, "vae", &|_| unreachable!()).unwrap();
        assert_eq!(
            got,
            ["vae/config.json", "vae/diffusion_pytorch_model.safetensors",]
        );
    }

    #[test]
    fn disk_math_counts_complete_and_part_files() {
        let d = std::env::temp_dir().join(format!("ltx-dl-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let done = d.join("a.safetensors");
        std::fs::write(&done, vec![0u8; 100]).unwrap();
        let part = d.join("b.safetensors.part");
        std::fs::write(&part, vec![0u8; CHUNK as usize * 2]).unwrap();
        std::fs::write(d.join("b.safetensors.part.done"), "0\n1\n").unwrap();
        let items = vec![
            Item::new(Source::parse("https://example.invalid/a"), done, Some(100)),
            Item::new(
                Source::parse("https://example.invalid/b"),
                d.join("b.safetensors"),
                Some(CHUNK * 3),
            ),
            Item::new(
                Source::parse("https://example.invalid/c"),
                d.join("c.safetensors"),
                Some(50),
            ),
        ];
        // a is complete (0 to fetch); b has 2 of 3 ranges (1 chunk left);
        // c is absent (50 to fetch).
        assert_eq!(bytes_to_fetch(&items), CHUNK + 50);
        std::fs::remove_dir_all(&d).ok();
    }

    fn test_args(model_dir: PathBuf) -> DownloadArgs {
        DownloadArgs {
            model_dir,
            source: SourceKind::Huggingface,
            plan: None,
            text_encoder: TextEncoderKind::Bf16,
            two_stage: false,
            full: false,
            extras: false,
            extras_dir: None,
            revision: "main".into(),
            r2_revision: None,
            r2_bucket: "fv-weights".into(),
            dry_run: false,
            jobs: 4,
            progress: 0,
            no_verify: false,
        }
    }

    fn test_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ltx-dl-test-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn plan_roundtrip_skips_and_repairs() {
        let d = test_dir("roundtrip");
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let a_bytes: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let b_bytes: Vec<u8> = (0..500).map(|i| (i % 127) as u8).collect();
        std::fs::write(src.join("a.bin"), &a_bytes).unwrap();
        std::fs::write(src.join("b.bin"), &b_bytes).unwrap();
        let ha = weights::sha256_file(&src.join("a.bin")).unwrap();
        let plan = d.join("plan.txt");
        std::fs::write(
            &plan,
            format!(
                "{} 1000 {} sha256={ha}\n{} 500 {}\n",
                src.join("a.bin").display(),
                d.join("model/a.bin").display(),
                src.join("b.bin").display(),
                d.join("model/b.bin").display()
            ),
        )
        .unwrap();
        let mut args = test_args(d.join("model"));
        args.plan = Some(plan);
        run(&args).unwrap();
        assert_eq!(std::fs::read(d.join("model/a.bin")).unwrap(), a_bytes);
        assert_eq!(std::fs::read(d.join("model/b.bin")).unwrap(), b_bytes);
        // Second run: everything is already there, skipped.
        run(&args).unwrap();
        assert_eq!(std::fs::read(d.join("model/a.bin")).unwrap(), a_bytes);
        // Corrupt the hashed file at the same size: the pre-verify pass
        // deletes it and the fetch restores it.
        std::fs::write(d.join("model/a.bin"), vec![7u8; 1000]).unwrap();
        run(&args).unwrap();
        assert_eq!(std::fs::read(d.join("model/a.bin")).unwrap(), a_bytes);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn plan_dry_run_downloads_nothing() {
        let d = test_dir("dryrun");
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("a.bin"), b"hello").unwrap();
        let plan = d.join("plan.txt");
        std::fs::write(
            &plan,
            format!(
                "{} 5 {}\n",
                src.join("a.bin").display(),
                d.join("model/a.bin").display()
            ),
        )
        .unwrap();
        let mut args = test_args(d.join("model"));
        args.plan = Some(plan);
        args.dry_run = true;
        run(&args).unwrap();
        assert!(!d.join("model/a.bin").exists());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn disk_check_fails_fast_before_any_fetch() {
        let d = test_dir("disk");
        let plan = d.join("plan.txt");
        std::fs::write(
            &plan,
            format!(
                "/nonexistent/a.bin 10000000000000 {}\n",
                d.join("model/a.bin").display()
            ),
        )
        .unwrap();
        let mut args = test_args(d.join("model"));
        args.plan = Some(plan);
        let err = run(&args).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("not enough free disk space"), "{msg}");
        assert!(msg.contains("need"), "{msg}");
        assert!(!d.join("model/a.bin").exists());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn r2_without_credentials_fails_clearly() {
        // SAFETY: no other test in this binary touches these variables.
        unsafe {
            std::env::remove_var("CLOUDFLARE_API_KEY");
            std::env::remove_var("CLOUDFLARE_ACCOUNT_ID");
            std::env::remove_var("CLOUDFLARE_TOKEN_ID");
        }
        let mut args = test_args(std::env::temp_dir().join("ltx-dl-test-r2"));
        args.source = SourceKind::R2;
        let err = run(&args).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("CLOUDFLARE_API_KEY"), "{msg}");
        assert!(msg.contains("CLOUDFLARE_ACCOUNT_ID"), "{msg}");
        assert!(msg.contains("CLOUDFLARE_TOKEN_ID"), "{msg}");
        assert!(msg.contains("private"), "{msg}");
    }

    #[test]
    fn fp8_on_huggingface_is_refused() {
        let mut args = test_args(std::env::temp_dir().join("ltx-dl-test-fp8"));
        args.text_encoder = TextEncoderKind::Fp8;
        let err = run(&args).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("fp8"), "{msg}");
        assert!(msg.contains("--source r2"), "{msg}");
    }

    #[test]
    fn plan_conflicts_with_set_flags() {
        let mut args = test_args(std::env::temp_dir().join("ltx-dl-test-plan"));
        args.plan = Some(PathBuf::from("plan.txt"));
        args.two_stage = true;
        let err = run(&args).unwrap_err();
        assert!(format!("{err:#}").contains("--plan"));
    }
}
