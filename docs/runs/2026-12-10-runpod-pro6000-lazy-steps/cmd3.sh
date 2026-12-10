set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
FOX='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
DR='A street drummer plays a fast rhythm on upturned buckets in a sunny plaza, a small crowd clapping along, pigeons scattering, close handheld shot with the sound of the drums and the crowd.'
stage h3-base text_encoder tokenizer vae audio_vae
stage h3-8step-mxfp8
stage longlive-h3
curl -sf -o /root/llh3.tables @GET:/fv-weights/weights/h3-rs/tables/20261210-h3-0.2.0/longlive-h3.adaln.safetensors@ && echo llh3 tables ok
V2T=$(ls /workspace/h3-rs/tables/v2.tables /workspace/weights/h3-rs/tables/v2*.safetensors /workspace/weights/h3-rs/tables/*v2* 2>/dev/null | head -1); echo "v2 tables: $V2T"
V2="/w/h3-bin generate --backend cuda --seed 7 --width 1344 --height 768 --frames 124 --variant fasth3-v2 --model-dir /w/h3-base --transformer /w/h3-8step-mxfp8/transformer.safetensors --weights mxfp8 --decoder-weights mxfp8 --vsa-qk8 --pv8 --tables $V2T"
LH="/w/h3-bin generate --backend cuda --seed 0 --variant longlive-h3 --variant-dir /w/longlive-h3 --model-dir /w/h3-base --tables /root/llh3.tables --weights mxfp8 --pv8 --fast-vae /w/open-h3-regenerate-2k/vae_fast"
PIN="H3_CUDA_LT_NTH=0"
TAILN=10
for r in a b; do
clip v2-new-$r env $PIN $V2 --prompt "$FOX" --out /root/res/v2-new-$r.y4m
clip v2-old-$r env $PIN H3_CUDA_NO_PIN=1 H3_STEP_SYNC=1 $V2 --prompt "$FOX" --out /root/res/v2-old-$r.y4m
clip lh-new-$r env $PIN $LH --prompt "$DR" --out /root/res/lh-new-$r.y4m
clip lh-old-$r env $PIN H3_CUDA_NO_PIN=1 H3_STEP_SYNC=1 $LH --prompt "$DR" --out /root/res/lh-old-$r.y4m
done
same v2-new-a v2-old-a; same v2-new-a v2-new-b; same lh-new-a lh-old-a; same lh-new-a lh-new-b
for n in v2-new-a lh-new-a; do ffmpeg -y -loglevel error -i /root/res/$n.y4m -vf "select=not(mod(n\,24)),scale=320:-1,tile=6x1" -frames:v 1 /root/res/$n-strip.jpg; done
up /root/res/v2-new-a-strip.jpg @PUT:res/v2-strip.jpg@; up /root/res/lh-new-a-strip.jpg @PUT:res/lh-strip.jpg@
rm -f /root/res/*-b.y4m /root/res/*-old-*.y4m
