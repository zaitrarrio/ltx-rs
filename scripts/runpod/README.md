# RunPod runs (from h3-rs's scripts)

The pod polls R2 (`h3-runs/<LTX_RUN>/cmd/N.sh`) and uploads each command's
output; no SSH. The EU volume `fv-weights-h3-ltx-500` (`bz0ofkfx45`,
EU-RO-1) holds the `ltx25` tree (`Lightricks/LTX-2.5-Diffusers`, add-only).
R2 credentials: `CLOUDFLARE_API_TOKEN` plus `CLOUDFLARE_ACCOUNT_ID` (default:
the fv-weights account); `CLOUDFLARE_TOKEN_ID` is optional (else read from
Cloudflare's verify endpoint).

    export LTX_RUN=ltx-runpod-$(date -u +%Y%m%d-%H%M)
    cargo build --release -p ltx-cli --no-default-features --features cuda
    python3 scripts/r2/rr.py upload target/release/ltx ltx-bin
    LTX_STAGE="ltx25:transformer,text_encoder,connectors,vae,audio_vae,vocoder,tokenizer" \
      python3 scripts/runpod/make_boot.py ltx-bin > start.txt
    python3 scripts/runpod/pod.py "NVIDIA RTX PRO 6000 Blackwell Server Edition" EU-RO-1 bz0ofkfx45 ltx-rs start.txt 250
    python3 scripts/r2/rr.py cmd 1 cmd1.sh    # … rr.py out 1, rr.py log

The binary lands at `/w/ltx`, the tree at `/w/ltx25`. A command ends the
pod with `terminate`; `LTX_POD_HOURS` (default 4) is the backstop.

Without the volume, name the trees for R2 and pass `-` for the volume and
the data centre (no `dataCenterId`: any data centre with stock):

    LTX_R2="ltx25:transformer,text_encoder,connectors,vae,audio_vae,vocoder,tokenizer,model_index.json ltx25-extras" \
      python3 scripts/runpod/make_boot.py ltx-bin > start.txt
    python3 scripts/runpod/pod.py "NVIDIA RTX PRO 6000 Blackwell Server Edition" - - ltx-rs start.txt 250

`make_boot.py` lists `fv-weights/weights/<TREE>/<REV>/`, presigns every
object for 8 h and puts the plan (`URL SIZE /w/<TREE>/<path>`) into the
boot script; the boot fetches it with weights-rs's `weights plan -j 32`
(its release binary, or `<run>/bin/weights` when uploaded; any failure
falls back to curl per file, skipping files already at their size) before
READY and logs the size and seconds. `TREE@REV` pins a revision; without
it the revision folder with the newest object is taken (a folder that only
wraps one more folder is a nested tree: `ltx25/text_encoder_fp8`).
`TREE:SUB,…` keeps only those top-level entries. With `/workspace/weights`
mounted the boot uses the volume as above and ignores `LTX_R2`.
`make_boot.py … --dry-run` writes `/tmp/ltx-runpod-boot.sh` and prints the
plan's keys and paths without uploading anything.
