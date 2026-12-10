# sourced by every command: helpers for timed A/B clips
mkdir -p /root/res
up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }
# clip NAME CMD...: run with GPU memory sampled, wall time, the log's timing lines
clip() { n=$1; shift; echo "=== $n"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /root/res/$n.mem 2>/dev/null & MP=$!
  T0=$(date +%s%3N); timeout 2400 "$@" > /root/res/$n.log 2>&1; rc=$?
  kill $MP 2>/dev/null; echo "$n exit $rc wall $(( $(date +%s%3N) - T0 )) ms peak $(sort -n /root/res/$n.mem | tail -1) MiB"
  grep -vE "fps so far|^\s*$" /root/res/$n.log | grep -iE "load|prompt|denoise|step|decode|audio|total|error|panic|forward|block|fps|wrote" | tail -${TAILN:-12} | cut -c1-220; }
# same A B: byte comparison of two outputs (y4m and, when present, wav)
same() { for e in y4m wav; do a=/root/res/$1.$e; b=/root/res/$2.$e; [ -f $a ] || continue
  if cmp -s $a $b; then echo "$1.$e == $2.$e (byte-identical)"; else echo "$1.$e != $2.$e"; [ $e = y4m ] && ffmpeg -i $a -i $b -lavfi psnr -f null - 2>&1 | grep -o "PSNR.*"; fi; done; }
