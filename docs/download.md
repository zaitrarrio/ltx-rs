# `ltx download`

Fetch the LTX-2.5 weights into `--model-dir`, in the layout `generate`
loads — no `huggingface-cli`, no RunPod pod, no manual shard list.

```bash
ltx download                                  # the base set, ~70 GB, into ./ltx25
ltx download --model-dir ~/weights/ltx25      # somewhere else
ltx download --two-stage --extras             # + latent_upsampler/ + ltx25-extras/ (~82 GB)
ltx download --dry-run                        # list the files and sizes, download nothing
```

Then generate from it:

```bash
ltx generate --model-dir ltx25 --prompt "a fox in a birch forest" --out fox
```

## What it fetches

The base set is what `generate` (distilled recipe) loads — verified
against `Lightricks/LTX-2.5-Diffusers` on 2026-12-09:

| directory | size | notes |
|---|---|---|
| `transformer/` | 37.98 GB | distilled DiT, 4 shards (the `*.safetensors.index.json` names them; the repo also carries a second `-of-00008` sharding, which is **not** fetched) |
| `text_encoder/` | 23.92 GB | Gemma 4 bf16, 5 shards |
| `connectors/` | 6.34 GB | 2 shards |
| `vae/` | 1.45 GB | |
| `audio_vae/` | 0.11 GB | |
| `vocoder/` | 0.26 GB | |
| `tokenizer/` + `model_index.json` | 0.03 GB | |
| **base total** | **~70.09 GB** | |

Optional sets:

| flag | adds | size |
|---|---|---|
| `--two-stage` | `latent_upsampler/` | 1.00 GB |
| `--full` | `transformer_full/` | 37.98 GB (the full / SFT transformer, beside the distilled one) |
| `--extras` | `duration_head/`, `prompt_enhancer/`, `processor/`, `diffusion_decoder/`, `temporal_latent_upsampler/` into `--extras-dir` (default `<model-dir>/../ltx25-extras`) | 11.34 GB |
| `--text-encoder fp8` | replaces `text_encoder/` with the fp8 encoder | ~12.9 GB (reported, not verified here), saving ~11 GB — R2 only, see below |

`generate --weights int4 | mxfp8` is load-time quantisation only: it
does **not** shrink this download. The full bf16 tree is fetched either
way.

## Sources

### Hugging Face (default)

`Lightricks/LTX-2.5-Diffusers` is the canonical source. The file list
(sizes and LFS SHA-256s) is public and needs no credentials — but the
repo itself is **gated**: file downloads answer 401 without an account
that has been granted access. Set `HF_TOKEN` (the standard
`huggingface_hub` variable) before downloading:

```bash
export HF_TOKEN=hf_...
ltx download
```

The token goes out only as an `Authorization: Bearer` header to
`huggingface.co` (never logged; `ureq` does not forward it across the
redirect to the CDN, whose URL is signed on its own). Without it the
command fails at the first file with a pointer to the access request
instead of a bare 401.

The file list comes from the Hub API at run time, pinned by
`--revision` (default `main`), and every file's SHA-256 is verified
after download. Re-running the command resumes: files already at their
size are hashed and skipped, partial files resume from their recorded
ranges (`.part` / `.part.done`, the `weights` library's format — a
`weights plan` run and this command can resume each other).

### R2 (`--source r2`)

The `fv-weights` bucket is private, so the binary mints its own
presigned GETs (SigV4, 8 h, the same shape
`scripts/runpod/make_boot.py` mints with boto3) from the environment:

```bash
export CLOUDFLARE_API_KEY=... CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_TOKEN_ID=...
ltx download --source r2 --model-dir ltx25
```

(the same three names `scripts/r2/r2.py` uses). With any of them absent
the command fails before any network traffic, naming the missing
variables. `--r2-revision` pins the folder under `weights/ltx25/`;
without it the newest revision is picked (the folder with the newest
object, as `make_boot.py` picks it). Trees: `ltx25` (base),
`ltx25-extras` (`--extras`), `ltx25-dev` (`--full`,
`transformer_full/`), `ltx25/text_encoder_fp8` (`--text-encoder fp8`).

R2 mode verifies **sizes only**: the `manifests/ltx25/<sha>.json`
SHA-256 manifest in R2 is not wired yet (its schema is unverified).
`--text-encoder fp8` is R2-only — Hugging Face carries no fp8 text
encoder, and asking for it there is refused with a pointer to R2.

### A plan file (`--plan`)

A `weights plan` file — one `SOURCE [SIZE] DEST [sha256=HEX]` per
line, e.g. a presigned plan from `scripts/runpod/make_boot.py --dry-run`
or `rr.py presign-get` — is downloaded as-is, with relative
destinations under `--model-dir`. This is the escape hatch when the
in-process R2 signing is not wanted. `--plan` does not combine with
`--source` / `--text-encoder` / `--two-stage` / `--full` / `--extras` /
`--revision` / `--r2-revision`.

## Behaviour

- **Disk pre-check first.** Before downloading anything the command
  compares the bytes still to fetch (total minus complete files minus
  recorded `.part` ranges) with the free space on the destination
  filesystem and fails fast with required vs available, e.g.
  `not enough free disk space in ltx25: need 12.40 GB more to fetch
  (70.09 GB total, 57.69 GB free)`.
- **Resume / skip.** A re-run skips files already at their size (and,
  when their SHA-256 is known, hashes them first — a corrupted complete
  file is deleted and re-downloaded instead of silently kept; `--no-verify`
  skips that hashing pass). Partial files resume from their `.part.done`
  record.
- **Progress.** A `weights: … GB, … GB/s` line every `--progress` seconds
  (default 10, 0 disables it), a `done [n/N] <file>` line per finished
  file, and a final summary (files, skipped, GB moved, time, rate).
- **Interrupt and re-run.** Ctrl-C is safe: finished ranges stay
  recorded, no file is renamed until its ranges are all in (and its
  SHA-256, when known, matches).

## Options

```
ltx download --help
```

`--model-dir` (default `ltx25`), `--source huggingface | r2`,
`--plan FILE`, `--text-encoder bf16 | fp8`, `--two-stage`, `--full`,
`--extras`, `--extras-dir`, `--revision`, `--r2-revision`,
`--r2-bucket` (default `fv-weights`), `--dry-run`, `-j N` (concurrent
ranges, default 16), `--progress SECONDS`, `--no-verify`.
