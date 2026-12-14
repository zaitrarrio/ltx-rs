//! `ltx serve` through the binary on the tiny synthetic stack (CPU): the models load once and
//! clip after clip comes out of the same process.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn http(
    port: u16,
    method: &str,
    path: &str,
    headers: &[&str],
    body: &str,
) -> Option<(u16, serde_json::Value)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n",
        body.len()
    );
    for h in headers {
        req.push_str(h);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    req.push_str(body);
    s.write_all(req.as_bytes()).ok()?;
    let mut text = String::new();
    s.read_to_string(&mut text).ok()?;
    let code = text.split_whitespace().nth(1)?.parse().ok()?;
    let json = serde_json::from_str(text.split_once("\r\n\r\n")?.1).ok()?;
    Some((code, json))
}

fn y4m_frames(p: &std::path::Path) -> usize {
    let d = std::fs::read(p).unwrap();
    d.windows(6).filter(|w| w == b"FRAME\n").count()
}

const JSON: &str = "Content-Type: application/json";

#[test]
fn serve_loads_once_and_makes_clip_after_clip() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-serve-{}", std::process::id()));
    let jobs = dir.join("jobs");
    std::fs::create_dir_all(&dir).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let child = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            "serve",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
        ])
        .args(["--addr", &format!("127.0.0.1:{port}"), "--out-dir"])
        .arg(&jobs)
        .current_dir(&dir)
        .stderr(Stdio::null())
        .spawn()
        .expect("run ltx serve");
    let _server = Server(child);

    let t0 = Instant::now();
    let info = loop {
        if let Some((200, v)) = http(port, "GET", "/api/info", &[], "") {
            if v["state"] == "ready" {
                break v;
            }
            assert_ne!(v["state"], "failed", "{v}");
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "ltx serve did not come up"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(
        (info["engine"].as_str(), info["jobs_done"].as_u64()),
        (Some("ltx"), Some(0)),
        "{info}"
    );
    assert!(info["load_s"].as_f64().unwrap() >= 0.0);
    assert_eq!(
        (info["ready"].as_bool(), info["error"].is_null()),
        (Some(true), true),
        "{info}"
    );

    // The command line's defaults.
    let (code, a) = http(
        port,
        "POST",
        "/api/generate",
        &[JSON],
        r#"{"out": "j1/out"}"#,
    )
    .unwrap();
    assert_eq!(code, 200, "{a}");
    assert_eq!(
        (
            a["frames"].as_u64(),
            a["width"].as_u64(),
            a["seed"].as_u64()
        ),
        (Some(17), Some(64), Some(3)),
        "{a}"
    );
    assert_eq!(y4m_frames(&jobs.join("j1/out.y4m")), 17);
    assert!(
        jobs.join("j1/out.wav").is_file() && a["wav"].is_string(),
        "{a}"
    );

    // A request's own prompt, seed and length, on the same process.
    let (code, b) = http(
        port,
        "POST",
        "/api/generate",
        &[JSON],
        r#"{"out": "j2/out", "prompt": "an owl at night", "seed": 11, "frames": 9}"#,
    )
    .unwrap();
    assert_eq!(code, 200, "{b}");
    assert_eq!(
        (b["frames"].as_u64(), b["seed"].as_u64()),
        (Some(9), Some(11)),
        "{b}"
    );
    assert_eq!(y4m_frames(&jobs.join("j2/out.y4m")), 9);
    assert_ne!(
        std::fs::read(jobs.join("j1/out.y4m")).unwrap(),
        std::fs::read(jobs.join("j2/out.y4m")).unwrap()
    );

    // The same request gives the same clip as the first: nothing carries over between jobs.
    let (code, _) = http(
        port,
        "POST",
        "/api/generate",
        &[JSON],
        r#"{"out": "j3/out"}"#,
    )
    .unwrap();
    assert_eq!(code, 200);
    assert_eq!(
        std::fs::read(jobs.join("j1/out.y4m")).unwrap(),
        std::fs::read(jobs.join("j3/out.y4m")).unwrap()
    );

    // Refused requests leave the server up.
    for (headers, body, want) in [
        (&[JSON][..], r#"{"out": "../escape"}"#, 400),
        (&[JSON][..], r#"{"out": "o", "frames": 10}"#, 400),
        (&[JSON][..], r#"{"out": "o", "weights": "int8"}"#, 400),
        (
            &[JSON][..],
            r#"{"out": "o", "cond": {"path": "c.png"}}"#,
            400,
        ),
        (&[JSON][..], "not json", 400),
        (&["Content-Type: text/plain"][..], r#"{"out": "o"}"#, 400),
        (
            &[JSON, "Origin: https://example.com"][..],
            r#"{"out": "o"}"#,
            403,
        ),
    ] {
        let (code, v) = http(port, "POST", "/api/generate", headers, body).unwrap();
        assert_eq!(code, want, "{body}: {v}");
    }
    assert!(!dir.join("escape.y4m").exists());
    assert_eq!(http(port, "GET", "/nope", &[], "").unwrap().0, 404);
    assert_eq!(http(port, "GET", "/api/generate", &[], "").unwrap().0, 405);
    let (_, info) = http(port, "GET", "/api/info", &[], "").unwrap();
    assert_eq!(
        (
            info["state"].as_str(),
            info["jobs_done"].as_u64(),
            info["busy"].as_bool()
        ),
        (Some("ready"), Some(3), Some(false)),
        "{info}"
    );
}

/// `--conditions`: a request's `cond` is `generate --cond` on the resident models.
#[test]
fn serve_takes_a_frame_condition_as_generate_does() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-serve-cond-{}", std::process::id()));
    let jobs = dir.join("jobs");
    std::fs::create_dir_all(jobs.join("j1")).unwrap();
    let mut im = image::RgbImage::new(64, 64);
    for (x, y, p) in im.enumerate_pixels_mut() {
        *p = image::Rgb([(x * 3) as u8, (y * 3) as u8, 128]);
    }
    im.save(jobs.join("j1/first.png")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let child = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            "serve",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
            "--conditions",
        ])
        .args(["--addr", &format!("127.0.0.1:{port}"), "--out-dir"])
        .arg(&jobs)
        .current_dir(&dir)
        .stderr(Stdio::null())
        .spawn()
        .expect("run ltx serve");
    let _server = Server(child);
    let t0 = Instant::now();
    loop {
        if let Some((200, v)) = http(port, "GET", "/api/info", &[], "") {
            if v["state"] == "ready" {
                assert_eq!(v["conditions"], true, "{v}");
                break;
            }
            assert_ne!(v["state"], "failed", "{v}");
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "ltx serve did not come up"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let (code, a) = http(
        port,
        "POST",
        "/api/generate",
        &[JSON],
        r#"{"out": "j1/out", "cond": {"path": "j1/first.png", "crf": 0}}"#,
    )
    .unwrap();
    assert_eq!(code, 200, "{a}");
    // The same clip from `generate --cond`.
    let o = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            "generate",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
        ])
        .args([
            "--cond",
            "jobs/j1/first.png",
            "--cond-crf",
            "0",
            "--out",
            "g",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(
        std::fs::read(jobs.join("j1/out.y4m")).unwrap()
            == std::fs::read(dir.join("g.y4m")).unwrap(),
        "serve's conditioned clip differs from generate's"
    );
    // And a plain request on the same engine is still the unconditioned clip.
    let (code, _) = http(
        port,
        "POST",
        "/api/generate",
        &[JSON],
        r#"{"out": "j2/out"}"#,
    )
    .unwrap();
    assert_eq!(code, 200);
    let o = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            "generate",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
            "--out",
            "t",
        ])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(o.status.success());
    assert!(
        std::fs::read(jobs.join("j2/out.y4m")).unwrap()
            == std::fs::read(dir.join("t.y4m")).unwrap(),
        "an engine with the encoder loaded changes the plain clip"
    );
    assert_ne!(
        std::fs::read(jobs.join("j1/out.y4m")).unwrap(),
        std::fs::read(jobs.join("j2/out.y4m")).unwrap()
    );
    for body in [
        r#"{"out": "o", "cond": {"path": "../x.png"}}"#,
        r#"{"out": "o", "cond": {"path": "j1/absent.png"}}"#,
        r#"{"out": "o", "cond": {"path": "j1/first.png", "strength": 2}}"#,
        r#"{"out": "o", "cond": "j1/first.png"}"#,
    ] {
        let (code, v) = http(port, "POST", "/api/generate", &[JSON], body).unwrap();
        assert_eq!(code, 400, "{body}: {v}");
    }
}

fn start_serve(dir: &std::path::Path, extra: &[&str]) -> (Server, u16, serde_json::Value) {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let child = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            "serve",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
        ])
        .args(extra)
        .args(["--addr", &format!("127.0.0.1:{port}"), "--out-dir"])
        .arg(dir.join("jobs"))
        .current_dir(dir)
        .stderr(Stdio::null())
        .spawn()
        .expect("run ltx serve");
    let server = Server(child);
    let t0 = Instant::now();
    loop {
        if let Some((200, v)) = http(port, "GET", "/api/info", &[], "") {
            if v["state"] == "ready" {
                return (server, port, v);
            }
            assert_ne!(v["state"], "failed", "{v}");
        }
        assert!(
            t0.elapsed() < Duration::from_secs(180),
            "ltx serve did not come up"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// `ltx <args>` in `dir` on the tiny synthetic stack, with the server's prompt and seed.
fn cli(dir: &std::path::Path, cmd: &str, args: &[&str]) {
    let o = Command::new(env!("CARGO_BIN_EXE_ltx"))
        .args([
            cmd,
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a fox",
            "--seed",
            "3",
        ])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

fn same(a: &std::path::Path, b: &std::path::Path, what: &str) {
    assert!(
        std::fs::read(a).unwrap() == std::fs::read(b).unwrap(),
        "{what}: {} differs from {}",
        a.display(),
        b.display()
    );
}

/// The other modes on the resident models: two stages, the diffusion decoder and a chain
/// each give the bytes of the command they stand in for, and what the server was started
/// with is only the default of a request.
#[test]
fn serve_runs_two_stage_the_diffusion_decoder_and_chains_as_the_commands_do() {
    let dir = std::env::temp_dir().join(format!("ltx-cli-serve-modes-{}", std::process::id()));
    let jobs = dir.join("jobs");
    std::fs::create_dir_all(&jobs).unwrap();
    let (_server, port, info) =
        start_serve(&dir, &["--conditions", "--two-stage", "--diffusion-decode"]);
    for k in ["conditions", "chain", "two_stage", "diffusion_decode"] {
        assert_eq!(info[k], true, "{k}: {info}");
    }
    let post = |body: &str| http(port, "POST", "/api/generate", &[JSON], body).unwrap();

    // The server's defaults: two stages, diffusion-decoded.
    let (code, v) = post(r#"{"out": "a"}"#);
    assert_eq!(code, 200, "{v}");
    assert_eq!(
        (
            v["two_stage"].as_bool(),
            v["diffusion_decode"].as_bool(),
            v["width"].as_u64()
        ),
        (Some(true), Some(true), Some(128)),
        "{v}"
    );
    cli(
        &dir,
        "generate",
        &["--two-stage", "--diffusion-decode", "--out", "ga"],
    );
    same(
        &jobs.join("a.y4m"),
        &dir.join("ga.y4m"),
        "two-stage + diffusion decode",
    );

    // Each turned off by a request: the plain clip, and the single stage with the decoder.
    let (code, v) = post(r#"{"out": "b", "two_stage": false, "diffusion_decode": false}"#);
    assert_eq!(code, 200, "{v}");
    cli(&dir, "generate", &["--out", "gb"]);
    same(&jobs.join("b.y4m"), &dir.join("gb.y4m"), "plain");
    let (code, v) = post(r#"{"out": "c", "two_stage": false}"#);
    assert_eq!(code, 200, "{v}");
    cli(&dir, "generate", &["--diffusion-decode", "--out", "gc"]);
    same(&jobs.join("c.y4m"), &dir.join("gc.y4m"), "diffusion decode");
    let (code, v) = post(r#"{"out": "e", "diffusion_decode": false}"#);
    assert_eq!(code, 200, "{v}");
    cli(&dir, "generate", &["--two-stage", "--out", "ge"]);
    same(&jobs.join("e.y4m"), &dir.join("ge.y4m"), "two-stage");

    // A chain: one video and one soundtrack, as `ltx chain` writes them.
    let (code, v) = post(r#"{"out": "d", "frames": 25, "chain": {"clips": 3, "next": ["a dog"]}}"#);
    assert_eq!(code, 200, "{v}");
    assert_eq!(
        (v["frames"].as_u64(), v["clips"].as_u64()),
        (Some(57), Some(3)),
        "{v}"
    );
    cli(
        &dir,
        "chain",
        &[
            "--frames",
            "25",
            "--clips",
            "3",
            "--next-prompt",
            "a dog",
            "--out",
            "gd",
        ],
    );
    same(&jobs.join("d.y4m"), &dir.join("gd.y4m"), "chain video");
    same(&jobs.join("d.wav"), &dir.join("gd.wav"), "chain audio");

    // Combinations the commands do not have either.
    for body in [
        r#"{"out": "x", "chain": {"clips": 2}, "cond": {"path": "a.y4m"}}"#,
        r#"{"out": "x", "chain": {"clips": 2}, "two_stage": true}"#,
        r#"{"out": "x", "chain": {"clips": 2}, "diffusion_decode": true}"#,
        r#"{"out": "x", "cond": {"path": "a.y4m"}, "two_stage": true}"#,
        r#"{"out": "x", "chain": {"clips": 0}}"#,
        r#"{"out": "x", "chain": {"clips": 2, "extra": 1}}"#,
        r#"{"out": "x", "two_stage": "yes"}"#,
    ] {
        let (code, v) = post(body);
        assert_eq!(code, 400, "{body}: {v}");
    }
    let _ = std::fs::remove_dir_all(&dir);

    // A server without them refuses them, and its plain clip is the same.
    let dir = std::env::temp_dir().join(format!("ltx-cli-serve-plain-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("jobs")).unwrap();
    let (_server, port, info) = start_serve(&dir, &[]);
    assert_eq!(
        (info["two_stage"].as_bool(), info["chain"].as_bool()),
        (Some(false), Some(false)),
        "{info}"
    );
    for body in [
        r#"{"out": "x", "two_stage": true}"#,
        r#"{"out": "x", "diffusion_decode": true}"#,
        r#"{"out": "x", "chain": {"clips": 2}}"#,
    ] {
        let (code, v) = http(port, "POST", "/api/generate", &[JSON], body).unwrap();
        assert_eq!(code, 400, "{body}: {v}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
