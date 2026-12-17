#!/usr/bin/env python3
"""Fill a command template's `@GET:KEY@` / `@PUT:KEY@` with 6-hour presigned
URLs of `<LTX_RUN>/KEY` in h3-runs (the committed scripts keep the
placeholders). Env as scripts/r2/r2.py.

    render.py TEMPLATE OUT
"""
import os, re, sys
exec(open(os.path.join(os.path.dirname(__file__), "../../../scripts/r2/r2.py")).read())
run = os.environ["LTX_RUN"]
def url(m):
    op = "get_object" if m.group(1) == "GET" else "put_object"
    return s3.generate_presigned_url(op, Params={"Bucket": "h3-runs", "Key": f"{run}/{m.group(2)}"}, ExpiresIn=6 * 3600)
src = open(sys.argv[1]).read()
fd = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write(re.sub(r"@(GET|PUT):([^@]+)@", url, src))
