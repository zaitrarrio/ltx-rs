# Gia LTX worker

This worker runs the repository's `ltx serve` binary on CUDA. The Rust process loads the distilled LTX 2.5 pipeline and local Gemma 4 text encoder at startup. No per-request model load, prompt service, Python runtime or embedded weights are required. The Go adapter exposes a small HTTP API and converts the renderer's Y4M and stereo WAV to H.264/AAC MP4 with a restricted FFmpeg build. Only the Rust process can select model flags. Render output paths are generated internally.

## Build and check

From the root of ltx-rs with Docker BuildKit enabled

```sh
docker build --platform linux/amd64 -t ltx-gia:local -f deploy/gia/Dockerfile .
docker image inspect ltx-gia:local --format '{{.Size}}'
docker run --rm --gpus all --entrypoint /bin/ltx ltx-gia:local check --backend cuda
```

The last command needs a compatible GPU. The Docker build checks MP4 creation with a synthetic clip, verifies the dynamic library closure and runs both native programs inside the assembled root filesystem. To run the adapter tests outside Docker, use Go 1.22+ and an FFmpeg binary with libx264 and AAC.

```sh
cd deploy/gia
go test -v worker.go worker_test.go
```

The scratch stage contains the stripped programs, host C/C++ dependencies and a subset of CUDA 12.8 shared libraries. NVIDIA's container runtime supplies the host driver. Keep the model outside the image. Record the actual published image size and digest for each release. The FFmpeg build uses GPL components including x264. Retain their notices and corresponding source for distribution.

## RunPod settings

Use a private [load-balancing endpoint](https://docs.runpod.io/serverless/load-balancing/overview) with FlashBoot enabled on the endpoint, one compatible 96 GB GPU per worker, minimum zero, maximum one and a short idle timeout. The endpoint configuration controls FlashBoot. Verify the setting after creation and measure both a cold load and a subsequent restart. Neither a snapshot nor its speedup is guaranteed.

Mount the project's existing EU-RO-1 network volume at `/runpod-volume`. Confirm UID 65532 can read [the stored int8 tree](../../docs/runs/2026-12-11-runpod-pro6000-quantize-trees/README.md). It includes the transformer, connectors, tokenizer, `text_encoder_int8`, video VAE, audio VAE and vocoder. No download takes place at startup. Keep writable ephemeral storage available in `/tmp`.

| Setting | Value |
| --- | --- |
| PORT and PORT_HEALTH | 8080, HTTP |
| MODEL_DIR | /runpod-volume/weights/ltx25-int8 |
| LTX_TEXT_RESIDENT | 1 |
| GIA_TOKEN | Optional server-only shared secret for the X-Gia-Token header. Configure on both sides if used. |
| GET /ping | 204 during load, 200 after the local Rust API reports ready |
| POST /generate | application/json in, video/mp4 out |

The gateway must enforce Gia login, rate limits and RunPod authentication. Keep RunPod credentials out of browser bundles. Keep public access disabled on the provider endpoint. A busy worker responds with HTTP 429 and a retry interval. Each render is capped at 240 seconds. The caller may specify only the fields below. The example uses a short test clip.

```json
{"prompt":"An amber lighthouse sweeps over the reef at dusk.","seed":42,"frames":9,"width":832,"height":480,"fps":24}
```

Only the prompt is required. Its UTF-8 length is capped at 4,096 bytes. The seed defaults to zero and must fit in an unsigned 32-bit integer. Width, height and fps are fixed as shown. The default length is 121 frames. Valid lengths range from 9 through 121 in increments of eight. Run one short clip before enabling wider traffic. Confirm audio, video, timing, access control and return to zero workers.

## Image-conditioned generation

The same private `POST /generate` accepts a lowercase `mode` in addition to
the clip settings. The resident Rust server runs with `--conditions`, loading
the video VAE encoder once. Every mode retains native video and audio generation.

| Mode | Required media | Inference |
| --- | --- | --- |
| `t2v` (default) | None | Prompt and seed |
| `i2v` | `first_image` | VAE frame condition at latent index 0 |
| `fl2av` | `first_image`, `last_image` | VAE frame conditions at 0 and −1, the last latent position |
| `ref2va` | `references` containing 1–4 images | Separate VAE reference tokens in the native in-context pipeline |

An image is a JSON object with exactly `mime` (`image/png` or `image/jpeg`)
and `b64` (standard padded base64, without a data URI prefix). Maximum size
is 1 MiB per image, 3 MiB combined, 4096 pixels per side and 4,300,000
bytes per request. The worker rejects invalid images, mixed modes, remote
URLs and client-selected paths. It removes the job's private files after
rendering, including on ordinary errors.

The deployed distilled weights supply the in-context transformer. The default
worker does not load a separate character LoRA. A reference is guidance,
and an end keyframe is a learned temporal condition. Check character likeness,
framing and endpoint accuracy visually before approving a take. The image
build runs the Go transport and mux tests and exercises the native
conditioned A/V paths on synthetic CPU weights. Verify the real CUDA model
with a short canary before rolling out.
