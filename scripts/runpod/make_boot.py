"""Write and upload a RunPod pod's bootstrap script; print the start line.

    LTX_RUN=runpod-20261112-1200 python3 make_boot.py BIN_KEY

The pod runs `bash -c "<start line>"` (rp.py create) on
nvidia/cuda:12.8.1-runtime-ubuntu24.04 with the weights volume at
/workspace. The bootstrap installs curl / Vulkan / X11-GL libs / ffmpeg,
fetches the ltx binary from `<run>/BIN_KEY` in the h3-runs bucket, links
/w/<tree> to /workspace/weights/<tree> for every tree there (`stage TREE
[SUB...]` in a command copies a tree, or parts of it, onto the container
disk and repoints the link; `LTX_STAGE="TREE[:SUB,SUB] ..."` does it at
boot, before READY: the volume reads at 0.8-1.9 GB/s into the copy but
the loader pages it at 0.2 GB/s, so staging pays from the first load;
size the container disk for it), then runs
`<run>/cmd/N.sh` for N = 1..40 as they appear (rr.py cmd N FILE),
uploading `<run>/out/N.log` after each (rr.py out N). The boot log is
`<run>/boot.log` (rr.py log). The pod never exits on its own: a command terminates it through the REST API with the key in its
env (`terminate` below, which first uploads the command's output so far), and
`LTX_POD_HOURS` (default 4) arms a backstop that does the same.

A pod without the volume (pod.py VOLUME `-`) gets its weights from R2:
`LTX_R2="TREE[@REV][:SUB,SUB] ..."` names `fv-weights` trees, and the boot
fetches them onto the container disk at /w/<TREE>/<path> with weights-rs's
`weights plan` (`-j 64`, `LTX_WEIGHTS_JOBS`; curl per file when the CLI fails) before READY.
TREE is the folder under `weights/` (a nested one such as
`longlive-plug/wan22-ti2v-5b-cfg` too); its subfolders are revisions, and
without `@REV` the one with the newest object (LastModified) is taken,
ignoring subfolders that only wrap one more folder (`ltx25/
text_encoder_fp8/eu-20261011/`: a nested tree, named as `ltx25/
text_encoder_fp8`). SUBs keep only those top-level entries of the tree.
The picks are printed. Presigned GETs last 8 h. The CLI is
`<run>/LTX_WEIGHTS_BIN` (default bin/weights) when uploaded, else
`LTX_WEIGHTS_URL` (weights-rs's release; "" means curl per file). The boot
picks the mode itself: /workspace/weights present means the volume
(LTX_R2 ignored, links and LTX_STAGE as before), else the R2 trees. Size the
container disk for them.

`--dry-run` lists and presigns but uploads nothing: it writes the boot
script to /tmp/ltx-runpod-boot.sh and prints the plan's keys and paths.
"""
import os, shlex, sys
exec(open(os.path.join(os.path.dirname(__file__), "..", "r2", "r2.py")).read())
args = [a for a in sys.argv[1:] if a != "--dry-run"]; dry = len(args) < len(sys.argv) - 1
run = os.environ["LTX_RUN"]; B = os.environ.get("LTX_BUCKET", "h3-runs"); EXP = 6 * 3600
hours = float(os.environ.get("LTX_POD_HOURS", "4"))
get = lambda b, k, exp=EXP: s3.generate_presigned_url("get_object", Params={"Bucket": b, "Key": k}, ExpiresIn=exp)
put = lambda k: s3.generate_presigned_url("put_object", Params={"Bucket": B, "Key": k}, ExpiresIn=EXP)


def r2_tree(spec):
    """`TREE[@REV][:SUB,...]` -> (TREE, REV, [(key, size, /w/TREE/path)])."""
    tree, _, subs = spec.partition(":")
    tree, _, rev = tree.partition("@")
    tree, subs = tree.strip("/"), [x.strip("/") for x in subs.split(",") if x]
    base = f"weights/{tree}/"
    objs = [o for page in s3.get_paginator("list_objects_v2").paginate(Bucket="fv-weights", Prefix=base)
            for o in page.get("Contents", [])]
    if not rev:
        revs = {}  # folder -> [newest LastModified, files directly in it, child folders]
        for o in objs:
            r, _, rest = o["Key"][len(base):].partition("/")
            if not rest:
                continue  # a file beside the revisions
            d = revs.setdefault(r, [o["LastModified"], 0, set()])
            d[0] = max(d[0], o["LastModified"])
            if "/" in rest:
                d[2].add(rest.split("/")[0])
            else:
                d[1] += 1
        cand = revs if len(revs) == 1 else {r: d for r, d in revs.items() if d[1] or len(d[2]) != 1}
        if not cand:
            sys.exit(f"LTX_R2 {spec}: no revision under {base}; name one of {sorted(revs)} as {tree}/SUB or {tree}@REV")
        rev = max(cand, key=lambda r: cand[r][0])
        print(f"R2 {tree}: revision {rev} (newest of {sorted(cand)})", file=sys.stderr)
    pre = base + rev.strip("/") + "/"
    out = []
    for o in objs:
        rel = o["Key"][len(pre):]
        if not o["Key"].startswith(pre) or not rel:
            continue
        if subs and not any(rel == x or rel.startswith(x + "/") for x in subs):
            continue
        if any(c.isspace() for c in o["Key"]):
            sys.exit(f"LTX_R2 {spec}: a key with whitespace cannot go in a plan: {o['Key']!r}")
        out.append((o["Key"], o["Size"], f"/w/{tree}/{rel}"))
    if not out:
        sys.exit(f"LTX_R2 {spec}: nothing under {pre}" + (f" matching {subs}" if subs else ""))
    return tree, rev, out


plan = [f for spec in os.environ.get("LTX_R2", "").split() for f in r2_tree(spec)[2]]
if plan:
    print(f"R2 plan: {len(plan)} files, {sum(z for _, z, _ in plan) / 1e9:.2f} GB", file=sys.stderr)
    # The CLI: a build uploaded to <run>/LTX_WEIGHTS_BIN wins, else weights-rs's
    # static release binary (LTX_WEIGHTS_URL; "" falls back to curl per file).
    WBIN = os.environ.get("LTX_WEIGHTS_BIN", "bin/weights")
    WURL = os.environ.get("LTX_WEIGHTS_URL", "https://github.com/zaitrarrio/weights-rs/releases/download/v0.5.0/weights-x86_64-linux")
    # -j 64: weights-rs docs/runs/2026-12-16-runpod-weights-v0.4.0 (R2 -> EU-RO-1, 6 GB: 16.1 s vs 18.7 s at 32).
    WJOBS = int(os.environ.get("LTX_WEIGHTS_JOBS", "64"))
    try:
        s3.head_object(Bucket=B, Key=f"{run}/{WBIN}")
        wbin_url, wbin_from = get(B, f"{run}/{WBIN}"), f"{run}/{WBIN}"
    except Exception:
        wbin_url, wbin_from = (WURL or None), WURL
    print("weights CLI: " + (wbin_from if wbin_url else "none (curl per file)"), file=sys.stderr)
# With the volume: link its trees and stage; without it: fetch the LTX_R2 trees.
r2_fetch = ["echo 'no volume and no LTX_R2 trees: /w holds only the binary'"]
if plan:
    trees = " ".join(sorted({shlex.quote(d.split("/")[2]) for _, _, d in plan}))
    r2_fetch = (["cat > /root/r2-plan.txt <<'EOF2'"] + [f"{get('fv-weights', k, 8 * 3600)} {z} {d}" for k, z, d in plan]
                + ["EOF2", f"echo 'R2: {len(plan)} files, {sum(z for _, z, _ in plan)} bytes'; T0=$(date +%s)",
                   # Any failure of the CLI falls back to curl per file, skipping files already at their size.
                   (f"{{ curl -sfL -o /w/weights {shlex.quote(wbin_url)} && chmod +x /w/weights && "
                    f"{{ /w/weights plan /root/r2-plan.txt -j {WJOBS} --progress 30 || {{ echo 'FAILED weights plan: curl per file'; false; }}; }}; }} || "
                    if wbin_url else "")
                   + "xargs -P 8 -n 3 sh -c '[ \"$(stat -c %s \"$2\" 2>/dev/null)\" = \"$1\" ] || "
                     "{ mkdir -p \"$(dirname \"$2\")\" && curl -sf --retry 5 -o \"$2\" \"$0\"; } || echo \"FAILED $2\"' < /root/r2-plan.txt",
                   f'echo "weights $(cd /w && du -csh {trees} | tail -1 | cut -f1) in $(( $(date +%s) - T0 ))s"'])
N = 40
L = ["#!/bin/bash", "set -u", "LOG=/root/boot.log", "exec >>$LOG 2>&1",
     f"LOGPUT={shlex.quote(put(run + '/boot.log'))}",
     'up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }',
     # A command that terminates the pod would lose its own output: upload the in-flight out.log first.
     # The key goes through a header file, never a command line: commands run under
     # `set -x`, and an echoed `Authorization: Bearer …` ended up in two committed logs.
     # RunPod injects a pod-scoped RUNPOD_API_KEY into every pod, and that key terminates its own pod
     # through GraphQL. An account key passed in the pod's env replaces it, and RunPod answers an
     # account key from inside a pod with 401 `{"error":{}}` (2026-11-24), so pods get no account key.
     '{ umask 077; printf "Authorization: Bearer %s\\n" "$RUNPOD_API_KEY" > /root/.rp-auth; }',
     'terminate() { [ -n "${OUT_URL:-}" ] && up /root/out.log "$OUT_URL"; up $LOG "$LOGPUT"; '
     # REST first; GraphQL when it fails (a 2026-11-18 pod could not resolve rest.runpod.io).
     'curl -sSf -X DELETE -A ltx-rs-pod/1 -H @/root/.rp-auth "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" && echo "terminate: REST ok" || '
     '{ r=$(curl -sS -X POST -A ltx-rs-pod/1 -H @/root/.rp-auth -H "Content-Type: application/json" '
     '-d "{\\"query\\":\\"mutation { podTerminate(input: {podId: \\\\\\"$RUNPOD_POD_ID\\\\\\"}) }\\"}" https://api.runpod.io/graphql); '
     'echo "terminate: GraphQL $r"; up $LOG "$LOGPUT"; }; }',
     # stage TREE [SUB...]: copy /workspace/weights/TREE (or only its SUB directories, the rest
     # symlinked back to the volume) onto the container disk with 8 parallel cp streams, then point
     # /w/TREE at the copy. Idempotent (cp -n). Prints bytes and seconds: the volume's read rate.
     'stage() { t=$1; shift; src=/workspace/weights/$t; dst=/root/w/$t; mkdir -p "$dst"; T0=$(date +%s); '
     'if [ $# -eq 0 ]; then subs=$(cd "$src" && ls -A | tr "\\n" " "); else subs="$*"; for e in "$src"/* "$src"/.[!.]*; do '
     '[ -e "$e" ] && ln -sfn "$e" "$dst/$(basename "$e")"; done; fi; '
     'for sub in $subs; do [ -L "$dst/$sub" ] && rm -f "$dst/$sub"; (cd "$src" && find "$sub" -type d -exec mkdir -p "$dst/{}" \\; && '
     'find "$sub" -type f -print0 | xargs -0 -P 8 -n 2 cp --update=none --parents -t "$dst"); done; '
     'b=$(cd "$src" && du -sbL $subs | awk \'{s+=$1} END {print s}\'); dt=$(( $(date +%s) - T0 )); '
     'bad=$(cd "$src" && find $subs -type f -printf "%s %p\\n" | while read z f; do [ "$(stat -c %s "$dst/$f" 2>/dev/null)" = "$z" ] || echo "$f"; done | wc -l); '
     'echo "staged $t [$subs]: $b bytes in $dt s ($(( b / (dt > 0 ? dt : 1) / 1000000 )) MB/s), $bad files wrong"; ln -sfn "$dst" "/w/$t"; }',
     'export -f up terminate stage; export LOG LOGPUT',
     f'(sleep {int(hours * 3600)}; echo "backstop: terminating after {hours} h"; while :; do terminate; sleep 120; done) &',
     '(while true; do sleep 20; up $LOG "$LOGPUT"; done) &',
     'echo "== boot $(date -u) pod $RUNPOD_POD_ID"', "nvidia-smi",
     # The volume, when the pod has one, is mounted at /workspace with the trees under weights/.
     '[ -d /workspace/weights ] && VOL=1 || VOL=; echo "weights: ${VOL:+volume}${VOL:-R2}"',
     "free -g; nproc; df -h / ${VOL:+/workspace}",
     "export DEBIAN_FRONTEND=noninteractive",
     "apt-get update -qq && apt-get install -y -qq curl ca-certificates libvulkan1 vulkan-tools ffmpeg "
     "libx11-6 libxext6 libegl1 libgl1 libglvnd0 >/dev/null && echo 'apt ok'",
     "mkdir -p /w",
     "if [ -n \"$VOL\" ]; then",
     "mkdir -p /workspace/weights /workspace/ltx-rs",
     'for t in /workspace/weights/*/; do t=${t%/}; ln -sfn "$t" "/w/$(basename "$t")"; done; ls -la /w',
     "fi",
     f"curl -sf -o /w/ltx {shlex.quote(get(B, run + '/' + args[0]))} && chmod +x /w/ltx && echo 'binary ok'",
     "if [ -n \"$VOL\" ]; then",
     ":"] + [f"stage {item.split(':')[0]} {' '.join(item.split(':')[1].split(',')) if ':' in item else ''}".rstrip()
             for item in os.environ.get("LTX_STAGE", "").split()] + [
     "else"] + r2_fetch + ["fi",
     'up $LOG "$LOGPUT"', "echo READY",
     "CMD=(" + " ".join(shlex.quote(get(B, f"{run}/cmd/{i}.sh")) for i in range(1, N + 1)) + ")",
     "OUT=(" + " ".join(shlex.quote(put(f"{run}/out/{i}.log")) for i in range(1, N + 1)) + ")",
     f"for i in $(seq 0 {N - 1}); do",
     '  until curl -sf -o /root/cmd.sh "${CMD[$i]}"; do sleep 10; done',
     '  echo "== cmd $((i+1)) $(date -u)"',
     '  export OUT_URL="${OUT[$i]}"; (cd /w && timeout 7200 bash /root/cmd.sh) > /root/out.log 2>&1; echo "exit $?" >> /root/out.log',
     '  up /root/out.log "${OUT[$i]}"; up $LOG "$LOGPUT"', "done",
     "echo 'all 40 commands ran'; terminate; sleep 600"]
path = "/tmp/ltx-runpod-boot.sh"
open(path, "w").write("\n".join(L) + "\n")
if dry:
    for k, z, d in plan:
        print(f"{k} {z} {d}", file=sys.stderr)
    print(f"dry run: {path} written, nothing uploaded", file=sys.stderr)
    sys.exit(0)
s3.upload_file(path, B, run + "/boot.sh")
url = get(B, run + "/boot.sh")
print("export DEBIAN_FRONTEND=noninteractive; (apt-get update -qq && apt-get install -y -qq curl ca-certificates) >/root/pre.log 2>&1; "
      f"curl -sf -o /root/boot.sh '{url}' && bash /root/boot.sh; sleep 3600")
