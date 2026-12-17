"""S3 client for Cloudflare R2 from a Cloudflare API token (R2 read/write).

R2 derives S3 credentials from the token: access key = token id, secret =
sha256(token). Needs boto3. Env: CLOUDFLARE_API_TOKEN (the token);
CLOUDFLARE_ACCOUNT_ID (default: the fv-weights account); CLOUDFLARE_TOKEN_ID,
else asked of Cloudflare's verify endpoint (account-owned tokens verify under
the account, user tokens under /user).
"""
import hashlib, json, os, urllib.error, urllib.request
import boto3
from botocore.config import Config
ACCOUNT = os.environ.get("CLOUDFLARE_ACCOUNT_ID") or "0cd06fd37ee4e07de370821cb3852a8a"
if not os.environ.get("CLOUDFLARE_API_TOKEN"):
    raise SystemExit("r2.py: set CLOUDFLARE_API_TOKEN (a Cloudflare API token with R2 read/write)")
tok = os.environ["CLOUDFLARE_API_TOKEN"].strip()


def _token_id():
    if os.environ.get("CLOUDFLARE_TOKEN_ID"):
        return os.environ["CLOUDFLARE_TOKEN_ID"]
    for path in (f"accounts/{ACCOUNT}/tokens/verify", "user/tokens/verify"):
        req = urllib.request.Request("https://api.cloudflare.com/client/v4/" + path,
                                     headers={"authorization": "Bearer " + tok})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["result"]["id"]
        except urllib.error.HTTPError:
            continue
    raise SystemExit("r2.py: Cloudflare token did not verify (account or user)")


s3 = boto3.client("s3", endpoint_url=f"https://{ACCOUNT}.r2.cloudflarestorage.com",
    aws_access_key_id=_token_id(),
    aws_secret_access_key=hashlib.sha256(tok.encode()).hexdigest(),
    region_name="auto", config=Config(signature_version="s3v4"))
