#!/usr/bin/env python3
"""Two `weights plan` files for `fv-weights/weights/ltx25/<rev>/` onto /w/ltx25:
`local` (what `ltx generate` reads with its own text encoder) and `service`
(the same without `text_encoder/` and `tokenizer/`). URLs presigned for 8 h;
the files are credentials (0600), never printed. Env as scripts/r2/r2.py.

    plans.py OUTDIR
"""
import os, sys
exec(open(os.path.join(os.path.dirname(__file__), "../../../scripts/r2/r2.py")).read())
REV = "426936f8b22dc28e4def61e515478b0b7e4a53cc"
BASE = f"weights/ltx25/{REV}/"
SUBS = {"local": ["transformer", "text_encoder", "connectors", "vae", "audio_vae", "vocoder", "tokenizer", "model_index.json"]}
SUBS["service"] = [s for s in SUBS["local"] if s not in ("text_encoder", "tokenizer")]
objs = [o for p in s3.get_paginator("list_objects_v2").paginate(Bucket="fv-weights", Prefix=BASE) for o in p.get("Contents", [])]
out = sys.argv[1]
for mode, subs in SUBS.items():
    rows = [o for o in objs if o["Key"][len(BASE):].split("/")[0] in subs]
    path = os.path.join(out, f"plan-{mode}.txt")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        for o in rows:
            url = s3.generate_presigned_url("get_object", Params={"Bucket": "fv-weights", "Key": o["Key"]}, ExpiresIn=8 * 3600)
            f.write(f"{url} {o['Size']} /w/ltx25/{o['Key'][len(BASE):]}\n")
    print(f"{mode}: {len(rows)} files, {sum(o['Size'] for o in rows) / 1e9:.2f} GB", file=sys.stderr)
