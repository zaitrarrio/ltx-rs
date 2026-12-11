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
# --encoder-weights int8); the outputs must be byte-identical. Frames go to
# $Q/frames-*.png.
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
for spec in int8:int8 int4:int4-hqq-g64; do
  name=${spec%%:*}; w=${spec#*:}
  eval /w/ltx $G --model-dir $Q/ltx25-$name --out $Q/stored-$name
  eval /w/ltx $G --model-dir $M --weights $w --connector-weights int8 --encoder-weights int8 --out $Q/atload-$name
  for ext in y4m wav; do
    cmp $Q/stored-$name.$ext $Q/atload-$name.$ext && echo "$name $ext: byte-identical"
  done
  sha256sum $Q/stored-$name.* $Q/atload-$name.*
  ffmpeg -loglevel error -y -i $Q/stored-$name.y4m -vf "select='not(mod(n\,16))'" -vsync 0 $Q/frames-$name-%02d.png
done
eval /w/ltx $G --model-dir $M --out $Q/bf16
ffmpeg -loglevel error -y -i $Q/bf16.y4m -vf "select='not(mod(n\,16))'" -vsync 0 $Q/frames-bf16-%02d.png
ls -la $Q
