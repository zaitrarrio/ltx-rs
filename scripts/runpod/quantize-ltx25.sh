#!/bin/bash
# A pod command (rr.py cmd N scripts/runpod/quantize-ltx25.sh) that makes the
# stored int8 / int4 trees from the volume's `ltx25` and checks them before
# anything is published. Writes only under $Q (container disk); the volume is
# read, never written. Needs /w/ltx (a CUDA build) and /w/ltx25.
#
#   ltx25-int8: transformer/ int8, connectors/ int8, text_encoder_int8/
#   ltx25-int4: transformer/ int4-hqq-g64, connectors/ int8, text_encoder_int8/
#   both: + vae/ audio_vae/ vocoder/ tokenizer/ model_index.json copied from
#   ltx25 (everything a distilled `generate` reads), sha256.txt.
#
# Validation: one 832x480x49 clip from each tree against the same request
# quantized at load from ltx25 (--weights … --connector-weights int8
# --encoder-weights int8), within MIN_DB (default 25) dB PSNR: CUDA's
# int8 / int4 path is not bit-reproducible run to run, so bytes cannot be
# compared there. Frames go to $Q/frames-*.png.
set -euxo pipefail
Q=${Q:-/root/q}
M=/w/ltx25
mkdir -p "$Q"
df -h / /workspace 2>/dev/null || df -h /
nproc; free -g
T0=$(date +%s)
for spec in int8:int8 int4:int4-hqq-g64; do
  name=${spec%%:*}; w=${spec#*:}; out=$Q/ltx25-$name
  /w/ltx quantize --model-dir $M --weights $w --connector-weights int8 --out $out
done
/w/ltx quantize-encoder --model-dir $M --out $Q/ltx25-int8/text_encoder_int8
cp -r $Q/ltx25-int8/text_encoder_int8 $Q/ltx25-int4/
for t in ltx25-int8 ltx25-int4; do
  for c in vae audio_vae vocoder tokenizer model_index.json; do cp -rL $M/$c $Q/$t/; done
  (cd $Q/$t && find . -type f ! -name sha256.txt | sort | xargs sha256sum > sha256.txt)
  du -sb $Q/$t/* | sort -k2; du -sh $Q/$t
done
echo "trees made in $(( $(date +%s) - T0 ))s"

P="a red fox trotting through fresh snow at dawn, soft light, the crunch of its steps"
G="generate --prompt \"$P\" --width 832 --height 480 --frames 49 --seed 7"
# PSNR (dB, average over Y/U/V and frames) between two .y4m clips.
psnr() { ffmpeg -loglevel error -i "$1" -i "$2" -lavfi psnr=stats_file=- -f null - \
  | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^psnr_avg:/) { split($i, a, ":"); s += a[2]; n++ }}
         END { printf "%.2f\n", s / n }'; }
# The CUDA int8 / int4 path is not deterministic run to run (the same command
# twice: 30-32.5 dB apart, docs/runs/2026-12-11-runpod-pro6000-quantize-trees),
# so stored against at-load is held to a PSNR band, not to bytes; the codes
# themselves are bit-identical (crates/ltx-text/tests/stored_quant.rs).
MIN_DB=${MIN_DB:-25}
eval /w/ltx $G --model-dir $M --out $Q/bf16
ffmpeg -loglevel error -y -i $Q/bf16.y4m -vf "select='not(mod(n\,16))'" -vsync 0 $Q/frames-bf16-%02d.png
for spec in int8:int8 int4:int4-hqq-g64; do
  name=${spec%%:*}; w=${spec#*:}
  eval /w/ltx $G --model-dir $Q/ltx25-$name --out $Q/stored-$name
  eval /w/ltx $G --model-dir $M --weights $w --connector-weights int8 --encoder-weights int8 --out $Q/atload-$name
  db=$(psnr $Q/stored-$name.y4m $Q/atload-$name.y4m)
  echo "$name: stored vs at load $db dB; vs bf16: stored $(psnr $Q/stored-$name.y4m $Q/bf16.y4m), at load $(psnr $Q/atload-$name.y4m $Q/bf16.y4m) dB"
  awk -v d="$db" -v m="$MIN_DB" 'BEGIN { exit !(d >= m) }' || { echo "FAIL: $name stored vs at load $db dB < $MIN_DB"; exit 1; }
  ffmpeg -loglevel error -y -i $Q/stored-$name.y4m -vf "select='not(mod(n\,16))'" -vsync 0 $Q/frames-$name-%02d.png
done
ls -la $Q
