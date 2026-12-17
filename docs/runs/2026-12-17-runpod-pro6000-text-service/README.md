# 2026-12-17: LTX-2.5 time to a clip, with and without text-encoder-rs (not yet run)

This run is prepared but has not run yet. The pod needs the text-encoder gateway's caller token,
passed in as a RunPod secret reference. No such secret exists yet.

The question: on a RunPod box without the volume, how long does it take to get the first clip?
Two ways are compared:
- `local`: weights-rs fetches the whole `ltx25` tree (about 114 GB), and Gemma 4 runs on the box.
- `service`: weights-rs fetches the tree without `text_encoder/` and `tokenizer/` (about 90 GB),
  and `ltx generate --text-service` gets Gemma's states from text-encoder-rs
  (`gemma-4-12b/ltx2.5@v1`).

Both use weights-rs v0.5.0 (`weights plan -j 64`) and the same clip: 832×480×121 with audio,
distilled recipe, seed 42.

There are four rounds on one pod, in this order: service, local, service, local. Rounds with the
same number use the same prompt, and each prompt is new to the service. Every round deletes
`/w/ltx25` first. The first service round may include the service's cold start, which
text-encoder-rs's placement run measured at about 190 s for Gemma 4.

Files:
- `plans.py`: writes the two presigned plans. They are credentials: 0600, never committed.
- `case.sh`: one round.
- `cmd1.sh`: the whole run. It holds `@GET:…@` / `@PUT:…@` placeholders that `render.py` fills.

To run:

    export LTX_RUN=ltx-runpod-$(date -u +%Y%m%d-%H%M)
    python3 scripts/r2/rr.py upload target/release/ltx ltx-bin
    python3 D/plans.py /tmp/p && python3 scripts/r2/rr.py upload /tmp/p/plan-local.txt plan-local.txt \
      && python3 scripts/r2/rr.py upload /tmp/p/plan-service.txt plan-service.txt
    python3 scripts/r2/rr.py upload D/case.sh case.sh
    python3 D/render.py D/cmd1.sh /tmp/cmd1.sh && python3 scripts/r2/rr.py cmd 1 /tmp/cmd1.sh
    LTX_POD_HOURS=2 python3 scripts/runpod/make_boot.py ltx-bin > /tmp/start.txt
    LTX_POD_ENV="'LTX_TEXT_SERVICE_TOKEN={{ RUNPOD_SECRET_<name> }}'" \
      python3 scripts/runpod/pod.py "NVIDIA RTX PRO 6000 Blackwell Server Edition" - - ltx-rs /tmp/start.txt 300

(`D` is this directory.)
