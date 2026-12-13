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
