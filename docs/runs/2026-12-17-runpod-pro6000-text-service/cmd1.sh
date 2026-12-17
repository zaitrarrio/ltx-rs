# LTX-2.5 time to a first clip on a box without the volume: weights-rs
# fetches the tree from R2, then `ltx generate` renders one 832x480x121 clip
# with audio. `local`: the whole tree, Gemma 4 on this box. `service`: no
# text_encoder/ or tokenizer/, Gemma's states from text-encoder-rs.
set -u
mkdir -p /root/res
up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }
# The boot uploads out.log only when a command ends: stream it.
(while :; do sleep 20; up /root/out.log "$OUT_URL"; done) &
nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv,noheader
echo "cpus $(nproc) mem $(free -g | awk '/Mem/{print $2}')G dc ${RUNPOD_DC_ID:-?} disk $(df -h / | tail -1 | awk '{print $4}') free"
curl -sfL -o /w/weights https://github.com/zaitrarrio/weights-rs/releases/download/v0.5.0/weights-x86_64-linux && chmod +x /w/weights && /w/weights --version
curl -sf -o /root/plan-local.txt '@GET:plan-local.txt@'
curl -sf -o /root/plan-service.txt '@GET:plan-service.txt@'
curl -sf -o /root/case.sh '@GET:case.sh@'; . /root/case.sh
TS=https://text-encoding.media.gia.sh
# The gateway caller token (one of its AUTH_TOKENS_EXTRA): a private file of the run, never echoed.
[ -n "${LTX_TEXT_SERVICE_TOKEN:-}" ] || { (umask 077; curl -sf -o /root/.te_token '@GET:te_token@') && export LTX_TEXT_SERVICE_TOKEN=$(cat /root/.te_token); }
[ -n "${LTX_TEXT_SERVICE_TOKEN:-}" ] && echo "service token: set" || echo "service token: MISSING"
curl -s -o /dev/null -w "service health %{http_code} in %{time_total}s\n" $TS/v1/gemma-4-12b/ltx2.5@v1/health
# The token, checked where it costs no GPU (the gateway answers check-ins itself).
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "Authorization: Bearer ${LTX_TEXT_SERVICE_TOKEN:-}" \
  -H "Content-Type: application/json" -d '{"client":"ltx-rs"}' $TS/v1/gemma-4-12b/ltx2.5@v1/checkin)
echo "service check-in: HTTP $code"
[ "$code" = 200 ] || { echo "no usable service token: stopping"; terminate; sleep 600; }
P1='A red fox trots through fresh snow at dawn in a quiet pine forest, its breath steaming, soft wind in the branches.'
P2='An old fisherman mends a net on a wooden pier at sunset, gulls calling overhead, waves lapping against the posts.'
N=1; case_run service "$P1"; up /root/res/results.txt '@PUT:res/results.txt@'
N=1; case_run local "$P1";   up /root/res/results.txt '@PUT:res/results.txt@'
N=2; case_run service "$P2"; up /root/res/results.txt '@PUT:res/results.txt@'
N=2; case_run local "$P2";   up /root/res/results.txt '@PUT:res/results.txt@'
# one placeholder per strip: render.py fills them before the shell runs, so no loop variable
strip() { [ -s /root/res/$1.y4m ] && ffmpeg -y -loglevel error -i /root/res/$1.y4m -vf "select=not(mod(n\,30)),scale=320:-1,tile=5x1" -frames:v 1 /root/res/$1-strip.jpg && up /root/res/$1-strip.jpg "$2"; }
strip service-1 '@PUT:res/service-1-strip.jpg@'
strip local-1 '@PUT:res/local-1-strip.jpg@'
strip service-2 '@PUT:res/service-2-strip.jpg@'
strip local-2 '@PUT:res/local-2-strip.jpg@'
cat /root/res/results.txt
terminate
