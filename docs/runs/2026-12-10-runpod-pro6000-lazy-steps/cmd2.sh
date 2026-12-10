set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
# FastWan 2.1 1.3B transformer from R2 (not on the volume); UMT5 from wan22-ti2v-5b (same umt5-xxl), TAEHV taew2_1
mkdir -p /root/fw/transformer; T0=$(date +%s)
curl -sf -o /root/fw/transformer/config.json @GET:/fv-weights/weights/fastwan21-1.3b/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef/transformer/config.json@
curl -sf -o /root/fw/transformer/diffusion_pytorch_model.safetensors @GET:/fv-weights/weights/fastwan21-1.3b/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef/transformer/diffusion_pytorch_model.safetensors@
echo "fastwan transformer $(du -sb /root/fw | cut -f1) bytes in $(( $(date +%s) - T0 )) s"
FW="/w/fastwan-bin generate --backend cuda --transformer /root/fw/transformer --tae /w/longlive-rs/taew2_1.safetensors --text-encoder /w/wan22-ti2v-5b/text_encoder --tokenizer /w/wan22-ti2v-5b/tokenizer/tokenizer.json --width 832 --height 480 --frames 81 --seed 7 --runs 4"
P='A red fox trots through fresh snow at dawn in a quiet pine forest, light wind in the branches.'
TAILN=20
clip fw-new $FW --prompt "$P" --out /root/res/fw-new.y4m
clip fw-old env FASTWAN_CUDA_NO_PIN=1 FASTWAN_STEP_SYNC=1 $FW --prompt "$P" --out /root/res/fw-old.y4m
clip fw-new2 $FW --prompt "$P" --out /root/res/fw-new2.y4m
clip fw-old2 env FASTWAN_CUDA_NO_PIN=1 FASTWAN_STEP_SYNC=1 $FW --prompt "$P" --out /root/res/fw-old2.y4m
same fw-new fw-old; same fw-new fw-new2; same fw-old fw-old2
# LongLive 1.0 (477 frames 832x480) and 2.0 (509 frames 1280x704), TAEHV
C='A chef in a busy restaurant kitchen tosses vegetables in a flaming wok, steam and sparks rising, other cooks moving past behind him, plates set on the pass, cinematic handheld shot.'
LL="/w/longlive-bin long --backend cuda --text-encoder /w/wan22-ti2v-5b/text_encoder --tokenizer /w/wan22-ti2v-5b/tokenizer/tokenizer.json --seed 0"
L1="--frames 477 --variant longlive --transformer /w/longlive-rs/longlive-1.3b.safetensors --lora /w/longlive-rs/longlive-1.3b-lora.safetensors --tae /w/longlive-rs/taew2_1.safetensors"
L2="--frames 509 --variant longlive2 --transformer /w/longlive-rs/longlive2-5b.safetensors --tae /w/longlive-rs/taew2_2.safetensors"
TAILN=8
for r in a b; do
clip ll1-new-$r $LL $L1 --prompt "$C" --out /root/res/ll1-new-$r.y4m
clip ll1-old-$r env LONGLIVE_CUDA_NO_PIN=1 LONGLIVE_STEP_SYNC=1 $LL $L1 --prompt "$C" --out /root/res/ll1-old-$r.y4m
clip ll2-new-$r $LL $L2 --prompt "$C" --out /root/res/ll2-new-$r.y4m
clip ll2-old-$r env LONGLIVE_CUDA_NO_PIN=1 LONGLIVE_STEP_SYNC=1 $LL $L2 --prompt "$C" --out /root/res/ll2-old-$r.y4m
done
same ll1-new-a ll1-old-a; same ll1-new-a ll1-new-b; same ll2-new-a ll2-old-a; same ll2-new-a ll2-new-b
for n in fw-new ll1-new-a ll2-new-a; do ffmpeg -y -loglevel error -i /root/res/$n.y4m -vf "select=not(mod(n\,40)),scale=320:-1,tile=6x1" -frames:v 1 /root/res/$n-strip.jpg; done
up /root/res/fw-new-strip.jpg @PUT:res/fw-strip.jpg@; up /root/res/ll1-new-a-strip.jpg @PUT:res/ll1-strip.jpg@; up /root/res/ll2-new-a-strip.jpg @PUT:res/ll2-strip.jpg@
rm -f /root/res/fw-*.y4m /root/res/ll*-b.y4m
