# 2026-12-17: LTX-2.5 time to a clip, with and without text-encoder-rs

The question: on a RunPod box without the volume, how long does it take to get the first clip?
Two ways are compared:
- `local`: weights-rs fetches the whole `ltx25` tree (114.42 GB, 37 files), and Gemma 4 runs on
  the box.
- `service`: weights-rs fetches the tree without `text_encoder/` and `tokenizer/` (90.47 GB,
  26 files), and `ltx generate --text-service` gets Gemma's states from text-encoder-rs
  (`gemma-4-12b/ltx2.5@v1`, gateway `text-encoding.media.gia.sh`, RunPod endpoint
  `te-standard`: scale to zero, 120 s idle, FlashBoot on).

Both use weights-rs v0.5.0 (`weights plan -j 64`, presigned R2 plans) and the same clip:
832×480×121 with audio, distilled recipe, seed 42.

## Box

One pod, RTX PRO 6000 Blackwell Server Edition (595.112.07, 600 W, 97887 MiB), EUR-IS-2,
256 vCPUs, 1007 GB RAM, no volume. Four rounds in this order: service, local, service, local.
Rounds with the same number share a prompt, new to the service each time. Every round deletes
`/w/ltx25` first. `generate` is the whole process, from start to the written clip.

## Results

| round | mode | fetched | fetch | components loaded | prompt encoded | generate | total |
|---|---|---|---|---|---|---|---|
| 1 | service | 90.47 GB | 85.0 s (1.06 GB/s) | 114.2 s | 174.35 s | 315.8 s | **400.8 s** |
| 1 | local | 114.42 GB | 101.6 s | 193.5 s | 0.17 s | 221.3 s | **323.0 s** |
| 2 | service | 90.47 GB | 70.2 s | 118.9 s | 320.30 s | 466.5 s | **536.7 s** |
| 2 | local | 114.42 GB | 87.9 s | 211.4 s | 0.15 s | 239.0 s | **326.9 s** |

The clip itself costs the same in every round: denoise 5.9 s (8 steps), VAE decode 1.25 s,
audio 0.15 s, 121 frames and a 5.01 s wav.

- **What the service saves on the box.**
  - Fetch: 24 GB less, 15–17 s.
  - Load: 80–90 s. Gemma is not read or uploaded, and the DiT loads in 90–95 s in both modes.
- **What it cost: a cold service, both times.**
  - The service answered in 174 s and 320 s, x-cache miss each time. The encode itself took
    136 / 158 ms, and each reply was 9.4–9.8 MB of bf16.
  - The box was already waiting on the service when its load finished, so the whole wait landed
    on the clip.
  - Between the two service rounds the endpoint sat idle for more than its 120 s and scaled to
    zero.
- Local won by 78 s and 210 s.

## Why the service was cold, and FlashBoot

FlashBoot was already on for `te-standard`, and it worked for the container. A probe after the
run (13:22 UTC) got the worker answering in 17 s from idle. What it did not keep was the
encoder: a worker's first request for an id fetches that id's weights-rs plan from the gateway
(`/_weights/plan/<id>`). On the image the endpoint runs (`cuda-36e8a89`, weights-rs v0.4.0), the
files then come through the gateway's own R2 binding (`/_weights/obj`). text-encoder-rs's
placement run measured that path at about 72 MB/s per worker (UMT5's 22.7 GB in 314 s). At that
rate Gemma 4's 23.9 GB take about 330 s, which matches round 2's 320 s. Round 1's 174 s is
consistent with a resume that kept part of the files; the run did not record which.

So the service path, as deployed, does not get weights-rs's speed. The box fetches at 1.06 GB/s,
and the worker behind the service fetches through a Worker at 72 MB/s.

text-encoder-rs#6 (`claude/presigned-weights`) routes the workers' plans through weights-rs's
cache Worker (`weights-cache`, Durable Object shards), with a fallback to R2 for each file. It
needs weights-rs v0.5.0 in the image (`fallback=`). During the probe at 13:22 that rollout was
half done: the gateway had `WEIGHTS_CACHE_SIGN_KEY` (set 13:21:07) but the endpoints still ran
the v0.4.0 image. Every first load failed with `weights-rs … exit status: 1` until the new image
reached the endpoints.

## Not measured

- A warm service: the same rounds with the encoder already loaded, or with the request sent at
  boot so the worker's cold start overlaps the box's 85 s fetch and 114 s load.
- The service after text-encoder-rs#6 is live on the endpoints.
- The clips were not inspected by eye. `cmd1.sh` wrote all four frame strips to one key (a
  presigned link filled before the loop variable existed), so none of them came back
  (fixed in `cmd1.sh` since).

## How the run was made

- The service token was a 32-byte caller token added to the gateway's `AUTH_TOKENS_EXTRA`
  (text-encoder-rs#5). The pod read it from a presigned R2 object and never logged it. The
  RunPod secret named in the request was not in the account.
- The pod has no SSH. It reads `cmd/N.sh` from R2 and uploads its log every 20 s (`log.txt` here,
  URLs scrubbed).

Files:
- `plans.py`: writes the two presigned plans. They are credentials: 0600, never committed.
- `case.sh`: one round.
- `cmd1.sh`: the whole run. It holds `@GET:…@` / `@PUT:…@` placeholders that `render.py` fills.
- `results.txt`, `log.txt`: the run's output.

To run:

    export LTX_RUN=ltx-runpod-$(date -u +%Y%m%d-%H%M)
    python3 scripts/r2/rr.py upload target/release/ltx ltx-bin
    python3 D/plans.py /tmp/p && python3 scripts/r2/rr.py upload /tmp/p/plan-local.txt plan-local.txt \
      && python3 scripts/r2/rr.py upload /tmp/p/plan-service.txt plan-service.txt
    python3 scripts/r2/rr.py upload D/case.sh case.sh
    python3 scripts/r2/rr.py upload TOKEN_FILE te_token
    python3 D/render.py D/cmd1.sh /tmp/cmd1.sh && python3 scripts/r2/rr.py cmd 1 /tmp/cmd1.sh
    LTX_POD_HOURS=2 python3 scripts/runpod/make_boot.py ltx-bin > /tmp/start.txt
    python3 scripts/runpod/pod.py "NVIDIA RTX PRO 6000 Blackwell Server Edition" - - ltx-rs /tmp/start.txt 300

(`D` is this directory.)
