# One round: MODE (local | service) and PROMPT. Deletes /w/ltx25, fetches the
# mode's plan with weights-rs, renders one clip, prints the seconds of each.
# Sourced by the commands after common setup: needs W (weights), PLAN_<mode>,
# TS (the service URL), N (round).
case_run() {
  mode=$1; prompt=$2
  rm -rf /w/ltx25 /root/res/$mode-$N.*; sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null
  echo "== round $N $mode $(date -u +%T)"
  t0=$(date +%s.%N)
  /w/weights plan /root/plan-$mode.txt -j 64 --progress 0 2>&1 | sed -E "s#https?://[^ '\"]*#<url>#g" | tail -2
  t1=$(date +%s.%N)
  bytes=$(du -sb /w/ltx25 | cut -f1)
  extra=""; [ "$mode" = service ] && extra="--text-service $TS"
  /w/ltx generate --backend cuda --model-dir /w/ltx25 --seed 42 --prompt "$prompt" --out /root/res/$mode-$N $extra 2>&1 \
    | grep -v -E "^\s*(step|block) " | tail -40
  t2=$(date +%s.%N)
  ok=$( [ -s /root/res/$mode-$N.y4m ] && echo clip || echo NO-CLIP )
  awk -v n="$N" -v m="$mode" -v b="$bytes" -v a="$t0" -v f="$t1" -v g="$t2" -v ok="$ok" 'BEGIN {
    printf "RESULT round=%s mode=%s bytes=%s fetch_s=%.1f generate_s=%.1f total_s=%.1f %s\n", n, m, b, f - a, g - f, g - a, ok }' \
    | tee -a /root/res/results.txt
}
