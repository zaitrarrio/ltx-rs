set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
stage ltx25
P='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
LX="/w/ltx-bin generate --backend cuda --model-dir /w/ltx25 --frames 121 --seed 42"
TAILN=10
for r in a b; do
clip lx-new-$r env LTX_CUDA_LT_NTH=0 $LX --weights mxfp8 --attn8 pv8 --prompt "$P" --out /root/res/lx-new-$r
clip lx-old-$r env LTX_CUDA_LT_NTH=0 LTX_CUDA_NO_PIN=1 $LX --weights mxfp8 --attn8 pv8 --prompt "$P" --out /root/res/lx-old-$r
done
clip lx-bf16 env LTX_CUDA_LT_NTH=0 $LX --prompt "$P" --out /root/res/lx-bf16
same lx-new-a lx-old-a; same lx-new-a lx-new-b
ffmpeg -y -loglevel error -i /root/res/lx-new-a.y4m -vf "select=not(mod(n\,24)),scale=320:-1,tile=6x1" -frames:v 1 /root/res/lx-strip.jpg; up /root/res/lx-strip.jpg @PUT:res/lx-strip.jpg@
