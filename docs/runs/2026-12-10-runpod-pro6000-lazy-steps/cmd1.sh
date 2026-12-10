set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
ls /workspace /workspace/h3-rs /workspace/h3-rs/tables 2>&1 | head -30
curl -sf -o /w/fastwan-bin @GET:bin/fastwan@ && curl -sf -o /w/longlive-bin @GET:bin/longlive@ && curl -sf -o /w/ltx-bin @GET:bin/ltx@ && chmod +x /w/*-bin && echo bins ok
for b in fastwan longlive h3 ltx; do /w/$b-bin --version 2>&1 | head -1; done
ls /w/ | tr '\n' ' '; echo; ls /workspace/weights/h3-rs/ /workspace/weights/h3-rs/tables 2>&1 | head; ls /w/longlive-rs/ /w/ltx25 2>&1 | head -30
for b in fastwan longlive h3 ltx; do T0=$(date +%s); timeout 1500 /w/$b-bin check --backend cuda > /root/res/check-$b.log 2>&1; echo "$b check exit $? $(( $(date +%s) - T0 )) s: $(grep -ciE 'fail|mismatch' /root/res/check-$b.log) fail lines"; grep -vE " ok$| ok |^\s*$" /root/res/check-$b.log | tail -6 | cut -c1-200; done
T0=$(date +%s); H3_STREAM_STRESS=1 timeout 1500 /w/h3-bin check --backend cuda > /root/res/check-h3-stress.log 2>&1; echo "h3 check stress exit $? $(( $(date +%s) - T0 )) s"; tail -3 /root/res/check-h3-stress.log
df -h / | tail -1; free -g | head -2; nproc
