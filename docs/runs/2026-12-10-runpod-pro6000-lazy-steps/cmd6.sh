set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
# V2: why new != old (49.8 dB)? Split rule forced, and each switch alone.
FOX='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
V2="/w/h3-bin generate --backend cuda --seed 7 --width 1344 --height 768 --frames 124 --variant fasth3-v2 --model-dir /w/h3-base --transformer /w/h3-8step-mxfp8/transformer.safetensors --weights mxfp8 --decoder-weights mxfp8 --vsa-qk8 --pv8 --tables /workspace/h3-rs/tables/v2.tables --prompt"
TAILN=3
F="H3_CUDA_LT_NTH=0 H3_CUDA_MX_SPLIT_MIN=16384"
clip s-new env $F $V2 "$FOX" --out /root/res/s-new.y4m
clip s-old env $F H3_CUDA_NO_PIN=1 H3_STEP_SYNC=1 $V2 "$FOX" --out /root/res/s-old.y4m
same s-new s-old
clip o-old env H3_CUDA_LT_NTH=0 H3_CUDA_NO_PIN=1 H3_STEP_SYNC=1 $V2 "$FOX" --out /root/res/o-old.y4m
clip o-sync env H3_CUDA_LT_NTH=0 H3_STEP_SYNC=1 $V2 "$FOX" --out /root/res/o-sync.y4m
clip o-nopin env H3_CUDA_LT_NTH=0 H3_CUDA_NO_PIN=1 $V2 "$FOX" --out /root/res/o-nopin.y4m
same o-old v2-new-a; same o-sync v2-new-a; same o-nopin v2-new-a; same o-sync o-old; same o-nopin o-old
