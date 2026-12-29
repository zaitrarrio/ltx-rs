//! `ltx serve`: the models of `ltx generate` loaded once, then one clip per HTTP request.
//!
//! `generate` loads the DiT, the text encoder, the VAEs and the vocoder for every clip; a host
//! that makes clip after clip of one recipe (fastvideo-studio's pod) paid that load each time.
//! `serve` takes `generate`'s flags: the ones that decide what is loaded (`--model-dir`,
//! `--weights`, `--attn8`, `--recipe`, `--no-audio`, …) are fixed for the process, and `--prompt`,
//! `--seed`, `--width`, `--height`, `--frames`, `--fps` are the defaults of a request that leaves
//! them out.
//!
//! - `GET /api/info`: `{engine, version, state: loading | ready | failed, ready, error, busy,
//!   jobs_done, load_s, defaults}`.
//! - `POST /api/generate` with a JSON object `{out, prompt?, seed?, width?, height?, frames?,
//!   fps?, cond?, last_cond?, references?}` (`cond: {path, index?, strength?, crf?}` with `--conditions`: a frame
//!   condition from a file under `--out-dir`, as `generate --cond` takes it): runs the clip and answers when it is written, `{out, y4m, wav?, width, height,
//!   frames, fps, steps, seed, seconds: {prompt, denoise, decode, audio, total}}`. `out` is a
//!   relative name under `--out-dir` (no `..`): the clip is `<out-dir>/<out>.y4m` (+ `.wav`).
//!   Requests run one at a time, in order.
//!
//! The listener is for a supervisor on the same host: it binds the address given (default
//! loopback), answers no CORS preflight, and refuses a request that carries an `Origin` header or
//! a body that is not `application/json`, so a web page cannot drive it. The models stay on the
//! thread that loaded them; connections are read on their own threads and hand the job over.

use crate::run::{self, CondOpts, RunArgs};
use anyhow::{Context, Result, bail};
use ltx_core::Backend;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

#[derive(clap::Args, Clone)]
pub struct ServeArgs {
    /// Address to listen on (loopback unless a supervisor needs otherwise).
    #[arg(long, default_value = "127.0.0.1:7863")]
    pub addr: String,
    /// The directory every request's `out` is under.
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Load the video VAE's encoder too, so a request may carry a frame condition (`cond`:
    /// image-to-video, or a clip continued from another's last frames).
    #[arg(long, default_value_t = false)]
    pub conditions: bool,
    /// Load the ×2 latent upsampler too and make two-stage the default of a request
    /// (`generate --two-stage`); a request's `two_stage: false` is single stage.
    #[arg(long, default_value_t = false)]
    pub two_stage: bool,
    /// Stage 2's ladder (distilled | stage2 | N).
    #[arg(long, default_value = "stage2")]
    pub stage2_sigmas: String,
}

/// What this server loaded beyond the base models, and so what a request may ask for:
/// `generate`'s flags decide the load, and are the defaults of a request that says nothing.
#[derive(Clone, Debug, Default)]
pub struct Modes {
    pub conditions: bool,
    pub two_stage: bool,
    pub stage2_sigmas: String,
    /// `--diffusion-decode` and its options, and `--adain-factor` / `--tone-map`.
    pub dec: crate::decode::DecoderArgs,
}

/// A request's chain: `clips` clips, each after the first continued from the last
/// `overlap` frames of the one before (`ltx chain`), `next` the later clips' prompts.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainReq {
    pub clips: usize,
    pub overlap: usize,
    pub next: Vec<String>,
}

/// How one request runs: at most one of a frame condition, a chain, or two stages.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Mode {
    pub cond: Option<CondReq>,
    pub last_cond: Option<CondReq>,
    pub references: Vec<PathBuf>,
    pub chain: Option<ChainReq>,
    pub two_stage: bool,
    pub diffusion_decode: bool,
}

/// The longest chain a request may ask for.
const MAX_CHAIN_CLIPS: usize = 64;

/// `cond`, `chain`, `two_stage` and `diffusion_decode` of a request body against what the
/// server loaded.
pub fn request_mode(out_dir: &Path, body: &Value, modes: &Modes) -> Result<Mode> {
    let flag = |k: &str, default: bool, loaded: bool, what: &str| -> Result<bool> {
        let v = match body.get(k) {
            None | Some(Value::Null) => default,
            Some(v) => v.as_bool().with_context(|| format!("{k}: true or false"))?,
        };
        if v && !loaded {
            bail!("{k}: this server was started without {what}");
        }
        Ok(v)
    };
    let cond = request_cond(out_dir, body, modes.conditions)?;
    let last_cond = request_cond(
        out_dir,
        &json!({"cond": body.get("last_cond")}),
        modes.conditions,
    )?;
    if let Some(last) = &last_cond {
        if cond.as_ref().map(|c| c.index) != Some(0) || last.index != -1 {
            bail!("last_cond requires first at latent 0 and last at latent -1");
        }
    }
    let references = match body.get("references") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(paths)) if (1..=4).contains(&paths.len()) => {
            if !modes.conditions || cond.is_some() {
                bail!("references need --conditions and cannot be combined with cond");
            }
            paths.iter().map(|v| -> Result<PathBuf> {
                let path = out_path(out_dir, v.as_str().context("reference path")?)?;
                if !path.is_file() || !path.canonicalize()?.starts_with(out_dir.canonicalize()?) {
                    bail!("reference must be a file under --out-dir");
                }
                Ok(path)
            }).collect::<Result<Vec<_>>>()?
        }
        Some(_) => bail!("references: 1 to 4 relative image paths"),
    };
    let chain = match body.get("chain") {
        None | Some(Value::Null) => None,
        Some(c) => {
            if !modes.conditions {
                bail!("chain: this server was started without --conditions");
            }
            let Some(o) = c.as_object() else {
                bail!("chain: an object {{clips, overlap?, next?}}");
            };
            for k in o.keys() {
                if !["clips", "overlap", "next"].contains(&k.as_str()) {
                    bail!("chain: unknown field {k:?} (clips, overlap, next)");
                }
            }
            let clips = o
                .get("clips")
                .and_then(Value::as_u64)
                .filter(|n| (1..=MAX_CHAIN_CLIPS as u64).contains(n))
                .with_context(|| format!("chain.clips: 1 to {MAX_CHAIN_CLIPS}"))?
                as usize;
            let overlap = match o.get("overlap") {
                None | Some(Value::Null) => 9,
                Some(v) => v
                    .as_u64()
                    .filter(|n| *n >= 1)
                    .context("chain.overlap: frames, 8k + 1")? as usize,
            };
            let next = match o.get("next") {
                None | Some(Value::Null) => vec![],
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|p| {
                        p.as_str()
                            .map(str::to_string)
                            .context("chain.next: prompts")
                    })
                    .collect::<Result<_>>()?,
                Some(_) => bail!("chain.next: a list of prompts"),
            };
            Some(ChainReq {
                clips,
                overlap,
                next,
            })
        }
    };
    // A chain and a condition are single-stage, VAE-decoded clips: the defaults give way.
    let plain = cond.is_none() && references.is_empty() && chain.is_none();
    let two_stage = flag(
        "two_stage",
        modes.two_stage && plain,
        modes.two_stage,
        "--two-stage",
    )?;
    let diffusion_decode = flag(
        "diffusion_decode",
        modes.dec.diffusion_decode && chain.is_none() && references.is_empty(),
        modes.dec.diffusion_decode,
        "--diffusion-decode",
    )?;
    if !references.is_empty() && (chain.is_some() || diffusion_decode) {
        bail!("references: incompatible with chain or diffusion_decode");
    }
    if cond.is_some() && chain.is_some() {
        bail!("cond and chain: one or the other");
    }
    if two_stage && !plain {
        bail!("two_stage: not with cond or chain (the two-stage recipe is unconditioned)");
    }
    if diffusion_decode && chain.is_some() {
        bail!("diffusion_decode: not with chain");
    }
    Ok(Mode {
        cond,
        last_cond,
        references,
        chain,
        two_stage,
        diffusion_decode,
    })
}

/// A request's frame condition: an image or a video (a file or a directory of frames) under
/// `--out-dir`, at a latent index, as `generate --cond / --cond-index / --cond-strength /
/// --cond-crf` take it.
#[derive(Clone, Debug, PartialEq)]
pub struct CondReq {
    pub path: PathBuf,
    pub index: isize,
    pub strength: f32,
    pub crf: u32,
}

/// `cond` of a request body: `{path, index?, strength?, crf?}`.
pub fn request_cond(out_dir: &Path, body: &Value, enabled: bool) -> Result<Option<CondReq>> {
    let c = match body.get("cond") {
        None | Some(Value::Null) => return Ok(None),
        Some(c) => c,
    };
    if !enabled {
        bail!("cond: this server was started without --conditions");
    }
    let Some(o) = c.as_object() else {
        bail!("cond: an object {{path, index?, strength?, crf?}}");
    };
    for k in o.keys() {
        if !["path", "index", "strength", "crf"].contains(&k.as_str()) {
            bail!("cond: unknown field {k:?} (path, index, strength, crf)");
        }
    }
    let path = o
        .get("path")
        .and_then(Value::as_str)
        .context("cond.path: a file under --out-dir")?;
    let path = out_path(out_dir, path).map_err(|_| {
        anyhow::anyhow!(
            "cond.path: a relative name under the server's --out-dir (no `..`), got {path:?}"
        )
    })?;
    if !path.exists() {
        bail!("cond.path: {} does not exist", path.display());
    }
    let index = match o.get("index") {
        None | Some(Value::Null) => 0,
        Some(v) => v.as_i64().context("cond.index: an integer")? as isize,
    };
    let strength = match o.get("strength") {
        None | Some(Value::Null) => 1.0,
        Some(v) => v
            .as_f64()
            .filter(|s| (0.0..=1.0).contains(s))
            .context("cond.strength: in [0, 1]")? as f32,
    };
    let crf = match o.get("crf") {
        None | Some(Value::Null) => crate::cond::LTX25_IMAGE_CRF,
        Some(v) => v
            .as_u64()
            .filter(|c| *c <= 51)
            .context("cond.crf: 0 (off) to 51")? as u32,
    };
    Ok(Some(CondReq {
        path,
        index,
        strength,
        crf,
    }))
}

/// A request body over this is refused (a prompt is a few KiB).
const MAX_BODY: usize = 64 << 10;
const MAX_HEAD: usize = 16 << 10;

#[derive(Default)]
struct Status {
    backend: String,
    state: &'static str,
    error: Option<String>,
    load_s: Option<f64>,
    busy: bool,
    jobs_done: u64,
}

type Reply = mpsc::Sender<(u16, Value)>;
type JobMsg = (RunArgs, Mode, Reply);

/// `out` as a path under `dir`: relative, no `..`, no root, not empty.
pub fn out_path(dir: &Path, out: &str) -> Result<PathBuf> {
    let p = Path::new(out);
    if out.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        bail!("out: a relative name under the server's --out-dir (no `..`), got {out:?}");
    }
    Ok(dir.join(p))
}

/// The run of one request: the command line's with the request's fields over it.
pub fn request_args(base: &RunArgs, out_dir: &Path, body: &Value) -> Result<RunArgs> {
    let Some(o) = body.as_object() else {
        bail!("the body must be a JSON object");
    };
    let mut a = base.clone();
    let uint = |k: &str| -> Result<Option<u64>> {
        match o.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .map(Some)
                .ok_or_else(|| anyhow::anyhow!("{k}: a non-negative integer")),
        }
    };
    for k in o.keys() {
        if ![
            "out",
            "prompt",
            "seed",
            "width",
            "height",
            "frames",
            "fps",
            "cond",
            "last_cond",
            "references",
            "chain",
            "two_stage",
            "diffusion_decode",
        ]
        .contains(&k.as_str())
        {
            bail!(
                "unknown field {k:?} (out, prompt, seed, width, height, frames, fps, cond, last_cond, references, chain, two_stage, diffusion_decode)"
            );
        }
    }
    let out = o
        .get("out")
        .and_then(Value::as_str)
        .context("out: the clip's name under --out-dir")?;
    a.out = out_path(out_dir, out)?;
    match o.get("prompt") {
        None | Some(Value::Null) => {}
        Some(Value::String(p)) => a.prompt = p.clone(),
        Some(_) => bail!("prompt: a string"),
    }
    if let Some(v) = uint("seed")? {
        a.seed = v;
    }
    if let Some(v) = uint("width")? {
        a.width = Some(v as usize);
    }
    if let Some(v) = uint("height")? {
        a.height = Some(v as usize);
    }
    if let Some(v) = uint("frames")? {
        a.frames = Some(v as usize);
    }
    match o.get("fps") {
        None | Some(Value::Null) => {}
        Some(v) => {
            let f = v
                .as_f64()
                .filter(|f| *f > 0.0 && *f <= 240.0)
                .context("fps: in (0, 240]")?;
            a.fps = f as f32;
        }
    }
    // The canvas is checked before the job waits its turn.
    a.geometry()?;
    Ok(a)
}

fn respond(mut s: &TcpStream, code: u16, body: &Value) {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let text = body.to_string();
    let _ = write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
    let _ = s.flush();
}

struct Head {
    method: String,
    path: String,
    length: usize,
    json: bool,
    origin: bool,
}

fn read_head(r: &mut BufReader<&TcpStream>) -> Result<Head> {
    let mut line = String::new();
    let mut total = 0usize;
    r.read_line(&mut line)?;
    total += line.len();
    let mut parts = line.split_whitespace();
    let (Some(method), Some(path)) = (parts.next(), parts.next()) else {
        bail!("not an HTTP request");
    };
    let mut h = Head {
        method: method.to_string(),
        path: path.split('?').next().unwrap_or(path).to_string(),
        length: 0,
        json: false,
        origin: false,
    };
    loop {
        let mut l = String::new();
        if r.read_line(&mut l)? == 0 {
            bail!("the request ended inside its headers");
        }
        total += l.len();
        if total > MAX_HEAD {
            bail!("headers over {MAX_HEAD} bytes");
        }
        let l = l.trim_end();
        if l.is_empty() {
            break;
        }
        let Some((k, v)) = l.split_once(':') else {
            continue;
        };
        let v = v.trim();
        match k.trim().to_ascii_lowercase().as_str() {
            "content-length" => h.length = v.parse().context("Content-Length")?,
            "content-type" => {
                h.json = v
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            }
            "origin" => h.origin = true,
            _ => {}
        }
    }
    Ok(h)
}

fn info(st: &Mutex<Status>, base: &RunArgs, modes: &Modes) -> Value {
    let s = st.lock().unwrap();
    json!({
        "engine": "ltx",
        "backend": s.backend,
        "synthetic": base.synthetic,
        "variant": if base.full() { "ltx25-full" } else { "ltx25-distilled" },
        "version": env!("CARGO_PKG_VERSION"),
        "state": s.state,
        // h3 / fastwan serve's field, for a supervisor that probes all three alike.
        "ready": s.state == "ready",
        "error": s.error,
        "load_s": s.load_s,
        "busy": s.busy,
        "jobs_done": s.jobs_done,
        "conditions": modes.conditions,
        "last_cond": modes.conditions,
        "references": modes.conditions,
        "chain": modes.conditions,
        "two_stage": modes.two_stage,
        "diffusion_decode": modes.dec.diffusion_decode,
        "defaults": {
            "width": base.width, "height": base.height, "frames": base.frames,
            "fps": base.fps, "seed": base.seed, "audio": !base.no_audio,
            "weights": base.weights, "attn8": base.attn8,
        },
    })
}

fn handle(
    stream: TcpStream,
    st: &Mutex<Status>,
    base: &RunArgs,
    out_dir: &Path,
    jobs: &mpsc::Sender<JobMsg>,
    modes: &Modes,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut r = BufReader::new(&stream);
    let h = match read_head(&mut r) {
        Ok(h) => h,
        Err(e) => return respond(&stream, 400, &json!({"error": format!("{e:#}")})),
    };
    if h.origin {
        return respond(
            &stream,
            403,
            &json!({"error": "requests from a web page are refused"}),
        );
    }
    match (h.method.as_str(), h.path.as_str()) {
        ("GET", "/api/info") => respond(&stream, 200, &info(st, base, modes)),
        ("POST", "/api/generate") => {
            if !h.json {
                return respond(
                    &stream,
                    400,
                    &json!({"error": "Content-Type: application/json"}),
                );
            }
            if h.length > MAX_BODY {
                return respond(
                    &stream,
                    413,
                    &json!({"error": format!("the body is over {MAX_BODY} bytes")}),
                );
            }
            let mut body = vec![0u8; h.length];
            if let Err(e) = r.read_exact(&mut body) {
                return respond(&stream, 400, &json!({"error": format!("body: {e}")}));
            }
            let state = st.lock().unwrap().state;
            if state != "ready" {
                return respond(
                    &stream,
                    503,
                    &json!({"error": format!("the models are {state}"), "state": state}),
                );
            }
            let args = serde_json::from_slice::<Value>(&body)
                .map_err(|e| anyhow::anyhow!("the body is not JSON: {e}"))
                .and_then(|v| {
                    Ok((
                        request_args(base, out_dir, &v)?,
                        request_mode(out_dir, &v, modes)?,
                    ))
                });
            let (args, cond) = match args {
                Ok(a) => a,
                Err(e) => return respond(&stream, 400, &json!({"error": format!("{e:#}")})),
            };
            let (tx, rx) = mpsc::channel();
            if jobs.send((args, cond, tx)).is_err() {
                return respond(&stream, 503, &json!({"error": "the server is stopping"}));
            }
            // The clip takes as long as it takes; the caller sets its own timeout.
            match rx.recv() {
                Ok((code, v)) => respond(&stream, code, &v),
                Err(_) => respond(&stream, 500, &json!({"error": "the job was dropped"})),
            }
        }
        (_, "/api/info") | (_, "/api/generate") => respond(
            &stream,
            405,
            &json!({"error": "GET /api/info, POST /api/generate"}),
        ),
        _ => respond(
            &stream,
            404,
            &json!({"error": "GET /api/info, POST /api/generate"}),
        ),
    }
}

fn one<B: Backend>(
    be: &B,
    a: &RunArgs,
    mode: &Mode,
    m: &crate::models::Loaded<B>,
    modes: &Modes,
    ddec: Option<&ltx_model::diffusion_decoder::DiffusionDecoder<B>>,
) -> Result<Value> {
    if let Some(parent) = a.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let t0 = Instant::now();
    if let Some(c) = &mode.chain {
        // As `ltx chain` runs it: one video and one soundtrack.
        let frames = run::chain_clips(be, a, m, c.clips, c.overlap, &c.next)?;
        let wav = run::path_with(&a.out, ".wav");
        return Ok(json!({
            "out": a.out,
            "y4m": run::path_with(&a.out, ".y4m"),
            "wav": wav.is_file().then_some(wav),
            "frames": frames,
            "clips": c.clips,
            "overlap": c.overlap,
            "seed": a.seed,
            "seconds": {"total": t0.elapsed().as_secs_f64()},
        }));
    }
    let ddec = if mode.diffusion_decode { ddec } else { None };
    let r = if !mode.references.is_empty() {
        crate::ic::reference_clip(be, a, m, &mode.references)?
    } else if mode.two_stage {
        // As `generate --two-stage`.
        run::two_stage_clip(be, a, m, &modes.stage2_sigmas, &modes.dec, ddec)?
    } else {
        let cond = mode.cond.as_ref();
        let opts = CondOpts {
            crf: cond.map_or(0, |c| c.crf),
            audio: None,
            noise_scale: None,
        };
        // As `generate --cond` builds it.
        let mut conditions = Vec::new();
        for c in cond.into_iter().chain(mode.last_cond.as_ref()) {
            let (imgs, _) = crate::media::read_frames(&c.path)?;
            conditions.push(ltx_model::pipeline::FrameCondition {
                frames: crate::cond::condition_frames(&imgs, c.crf)?,
                index: c.index,
                strength: c.strength,
            });
        }
        run::clip(be, a, m, conditions, &opts, ddec.map(|d| (d, &modes.dec)))?
    };
    let t = &r.timings;
    Ok(json!({
        "out": a.out,
        "y4m": run::path_with(&a.out, ".y4m"),
        "wav": r.audio.then(|| run::path_with(&a.out, ".wav")),
        "width": r.geometry.width,
        "height": r.geometry.height,
        "frames": r.geometry.frames,
        "fps": r.geometry.fps,
        "steps": r.steps,
        "stage_steps": r.stage_steps,
        "sigmas": a.sigmas,
        "weights": a.weights,
        "attn8": a.attn8,
        "prompt_source": match m.text.placement() {
            "resident" | "streamed" => "encoder",
            other => other,
        },
        "text_placement": m.text.placement(),
        "seed": a.seed,
        "two_stage": mode.two_stage,
        "diffusion_decode": mode.diffusion_decode,
        "seconds": {
            "prompt": r.prompt_s,
            "denoise": t.steps_s.iter().sum::<f64>(),
            "decode": t.decode_s,
            "audio": t.audio_s,
            "total": t0.elapsed().as_secs_f64(),
        },
    }))
}

pub fn serve<B: Backend>(
    be: &B,
    a: &RunArgs,
    s: &ServeArgs,
    dec: &crate::decode::DecoderArgs,
) -> Result<()> {
    let modes = Modes {
        conditions: s.conditions,
        two_stage: s.two_stage,
        stage2_sigmas: s.stage2_sigmas.clone(),
        dec: dec.clone(),
    };
    if s.two_stage {
        // The canvas must halve, as `generate --two-stage` checks before loading.
        a.geometry_for(true)?;
    }
    if a.enhance_prompt {
        bail!("serve: --enhance-prompt is not served (enhance the prompt before the request)");
    }
    a.geometry()?;
    a.attn8()?;
    std::fs::create_dir_all(&s.out_dir)
        .with_context(|| format!("--out-dir {}", s.out_dir.display()))?;
    let out_dir = s.out_dir.canonicalize()?;
    // Listening before the load: a supervisor sees `loading` instead of a refused connection,
    // and a taken port fails here, not after minutes of loading.
    let listener = TcpListener::bind(&s.addr).with_context(|| format!("bind {}", s.addr))?;
    eprintln!("ltx serve: listening on {}", listener.local_addr()?);
    let st = Arc::new(Mutex::new(Status {
        backend: be.name(),
        state: "loading",
        ..Status::default()
    }));
    let (tx, rx) = mpsc::channel::<JobMsg>();
    {
        let modes = modes.clone();
        let (st, base, out_dir) = (st.clone(), a.clone(), out_dir.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (st, base, out_dir, tx, modes) = (
                    st.clone(),
                    base.clone(),
                    out_dir.clone(),
                    tx.clone(),
                    modes.clone(),
                );
                std::thread::spawn(move || handle(stream, &st, &base, &out_dir, &tx, &modes));
            }
        });
    }
    let t0 = Instant::now();
    let loaded = a.load_with(be, s.conditions, s.two_stage).and_then(|m| {
        let ddec = dec.diffusion_decode.then(|| dec.load(be, a)).transpose()?;
        Ok((m, ddec))
    });
    let (m, ddec) = match loaded {
        Ok(m) => m,
        Err(e) => {
            let mut g = st.lock().unwrap();
            g.state = "failed";
            g.error = Some(format!("{e:#}"));
            return Err(e);
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    {
        let mut g = st.lock().unwrap();
        g.state = "ready";
        g.load_s = Some(load_s);
    }
    eprintln!("ltx serve: ready in {load_s:.1}s");
    for (args, mode, reply) in rx {
        st.lock().unwrap().busy = true;
        let r = one(be, &args, &mode, &m, &modes, ddec.as_ref());
        {
            let mut g = st.lock().unwrap();
            g.busy = false;
            g.jobs_done += 1;
        }
        let _ = match r {
            Ok(v) => reply.send((200, v)),
            Err(e) => {
                eprintln!("ltx serve: {e:#}");
                reply.send((500, json!({"error": format!("{e:#}")})))
            }
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        run: RunArgs,
    }

    fn base() -> RunArgs {
        W::parse_from(["t", "--synthetic", "--prompt", "a fox", "--seed", "7"]).run
    }

    /// Execute both native paths on the tiny synthetic stack during the
    /// image build. No GPU, private weights or remote encoder is involved.
    #[test]
    fn resident_conditioned_video_and_audio() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ltx-media-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let be = ltx_cpu::Cpu;
        let a = base();
        let m = a.load(&be, true)?;
        let modes = Modes { conditions: true, ..Default::default() };
        for (name, level) in [("first.png", 30u8), ("last.png", 200u8)] {
            let image = crate::media::Image::new(64, 64, vec![level; 64 * 64 * 3]);
            crate::media::write_png(&dir.join(name), &image)?;
        }
        let first = json!({"path": "first.png", "index": 0, "crf": 0});
        let last = json!({"path": "last.png", "index": -1, "crf": 0});
        for body in [
            json!({"out":"i2v", "frames":9, "cond": first}),
            json!({"out":"fl2av", "frames":9, "cond": first, "last_cond": last}),
            json!({"out":"ref2va", "frames":9, "references":["first.png","last.png"]}),
        ] {
            let args = request_args(&a, &dir, &body)?;
            let mode = request_mode(&dir, &body, &modes)?;
            let result = one(&be, &args, &mode, &m, &modes, None)?;
            assert_eq!(result["frames"], 9);
            assert_eq!(result["prompt_source"], "synthetic");
            assert_eq!(result["stage_steps"], json!([result["steps"]]));
            for ext in [".y4m", ".wav"] {
                assert!(std::fs::metadata(run::path_with(&args.out, ext))?.len() > 44);
            }
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn first_last_and_in_context_are_distinct() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let enabled = Modes { conditions: true, ..Default::default() };
        let first = json!({"path": "Cargo.toml", "index": 0, "crf": 0});
        let last = json!({"path": "Cargo.toml", "index": -1, "crf": 0});
        let pair = json!({"out":"take", "cond": first, "last_cond": last});
        request_args(&base(), dir, &pair).unwrap();
        let mode = request_mode(dir, &pair, &enabled).unwrap();
        assert_eq!(mode.cond.unwrap().index, 0);
        assert_eq!(mode.last_cond.unwrap().index, -1);
        let refs = json!({"out":"take", "references":["Cargo.toml","Cargo.toml"]});
        request_args(&base(), dir, &refs).unwrap();
        let mode = request_mode(dir, &refs, &enabled).unwrap();
        assert_eq!(mode.references.len(), 2);
        assert!(mode.cond.is_none());
        assert!(request_mode(dir, &refs, &Modes::default()).is_err());
        for bad in [
            json!({"last_cond": last}),
            json!({"cond": first,"last_cond": first}),
            json!({"cond": first,"references":["Cargo.toml"]}),
            json!({"references":["../Cargo.toml"]}),
            json!({"references":[]}),
            json!({"references":["Cargo.toml"],"chain":{"clips":2}}),
        ] {
            assert!(request_mode(dir, &bad, &enabled).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_request_overrides_the_command_lines_defaults() {
        let dir = Path::new("/jobs");
        let a = request_args(&base(), dir, &json!({"out": "j1/out"})).unwrap();
        assert_eq!(
            (a.prompt.as_str(), a.seed, a.out.as_path()),
            ("a fox", 7, Path::new("/jobs/j1/out"))
        );
        let a = request_args(
            &base(),
            dir,
            &json!({"out": "o", "prompt": "an owl", "seed": 9, "width": 96, "height": 64, "frames": 9, "fps": 12}),
        )
        .unwrap();
        assert_eq!((a.prompt.as_str(), a.seed), ("an owl", 9));
        assert_eq!(
            (a.width, a.height, a.frames, a.fps),
            (Some(96), Some(64), Some(9), 12.0)
        );
    }

    #[test]
    fn a_request_cannot_write_outside_the_out_dir_or_name_other_flags() {
        let dir = Path::new("/jobs");
        for out in ["", "/etc/x", "../x", "a/../../x", "./x"] {
            assert!(
                request_args(&base(), dir, &json!({"out": out})).is_err(),
                "{out}"
            );
        }
        assert!(request_args(&base(), dir, &json!({})).is_err());
        assert!(request_args(&base(), dir, &json!([1])).is_err());
        assert!(request_args(&base(), dir, &json!({"out": "o", "model_dir": "/x"})).is_err());
        assert!(request_args(&base(), dir, &json!({"out": "o", "seed": -1})).is_err());
        assert!(request_args(&base(), dir, &json!({"out": "o", "prompt": 3})).is_err());
        // a canvas the VAE cannot hold is refused before the job is queued
        assert!(request_args(&base(), dir, &json!({"out": "o", "width": 65})).is_err());
        assert!(request_args(&base(), dir, &json!({"out": "o", "frames": 10})).is_err());
    }
}
