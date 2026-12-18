"""Send presigned ZOS reads to the Cuihu shared-volume downloader."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote, urlsplit

SOURCE_ID = "48043isq8f132ki7aohkv7930"
DURATION = 43200
PREFIX = "liuzipeng/s3_5_panmodal_megacorpus/"
FOLDSEEK = PREFIX + "shield/foldseek_target_db/"
DESTINATION = "/mnt/c20250608/liuzipeng/data/zos_staging"

# The program travels in argv. Its request data travels separately on stdin.
DOWNLOADER = r"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import urllib.request
from xml.etree import ElementTree


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def opener(proxy):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"https": proxy} if proxy else {}), NoRedirect()
    )


def download(root, proxy, key, url):
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid destination")
    destination = root.joinpath(*parts)
    with opener(proxy).open(url, timeout=120) as response:
        size = int(response.headers["Content-Length"])
        if response.status != 200 or size < 0:
            raise ValueError("Invalid object response")
        if destination.is_file() and destination.stat().st_size == size:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = None
        try:
            with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                                    suffix=".partial", delete=False) as stream:
                partial = Path(stream.name)
                shutil.copyfileobj(response, stream, length=1024 * 1024)
                if stream.tell() != size:
                    raise ValueError("Incomplete object")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(partial, destination)
            if destination.parent.name == "bin":
                destination.chmod(0o755)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
    return True


def main():
    request = json.load(sys.stdin)
    proxy = request["proxy"]
    if "list" in request:
        with opener(proxy).open(request["list"], timeout=120) as response:
            xml = ElementTree.parse(response).getroot()
        keys = [entry.findtext("{*}Key") for entry in xml.findall("{*}Contents")]
        next_token = xml.findtext("{*}NextContinuationToken")
        if xml.findtext("{*}IsTruncated") == "true" and not next_token:
            raise ValueError("Missing continuation token")
        print(json.dumps({"keys": keys, "next": next_token}))
        return
    root = Path(request["destination"])
    failures, downloaded = [], 0
    with ThreadPoolExecutor(max_workers=request["workers"]) as executor:
        futures = [executor.submit(download, root, proxy, key, url)
                   for key, url in request["objects"].items()]
        for i, future in enumerate(futures):
            try:
                downloaded += future.result()
            except Exception:
                failures.append(i)
    print(json.dumps({"failed": failures, "downloaded": downloaded}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("ZOS request failed")
"""


def _query(parameters):
    return "&".join(f"{quote(key, safe='')}={quote(value, safe='')}" for key, value in sorted(parameters.items()))


def presign_get(sts, key="", *, parameters=None, now=None):
    """Sign a path-style GET with the temporary session token in the query."""
    endpoint = urlsplit(sts["endpoint"])
    if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None or (
        endpoint.path not in ("", "/") or endpoint.query or endpoint.fragment
    ):
        raise ValueError("Expected an HTTPS ZOS endpoint")
    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    day = timestamp[:8]
    region = sts["region"]
    scope = f"{day}/{region}/s3/aws4_request"
    path = quote(f"/{sts['bucket']}/{key}", safe="/")
    algorithm = "AWS4-HMAC-SHA256"
    query = _query(dict(parameters or {}, **{
        "X-Amz-Algorithm": algorithm,
        "X-Amz-Credential": f"{sts['access_key_id']}/{scope}",
        "X-Amz-Date": timestamp,
        "X-Amz-Expires": str(DURATION),
        "X-Amz-Security-Token": sts["session_token"],
        "X-Amz-SignedHeaders": "host",
    }))
    canonical = f"GET\n{path}\n{query}\nhost:{endpoint.netloc}\n\nhost\nUNSIGNED-PAYLOAD"
    string_to_sign = f"{algorithm}\n{timestamp}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    signing_key = ("AWS4" + sts["secret_access_key"]).encode()
    for part in (day, region, "s3", "aws4_request"):
        signing_key = hmac.digest(signing_key, part.encode(), "sha256")
    signature = hmac.new(signing_key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    return f"https://{endpoint.netloc}{path}?{query}&X-Amz-Signature={signature}"


def mint_sts(compute):
    # The Zenith client uses anonymous TemporaryFile buffers for its SSH response.
    # Keep those buffers in RAM before allowing it to request credentials.
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    if not any(line.split()[4] == "/dev/shm" and line.split(" - ", 1)[1].split()[0] == "tmpfs" for line in mounts):
        raise RuntimeError("Zenith STS requires a memory-backed /dev/shm")
    result = subprocess.run(
        [str(compute), "zenith", "api", "POST", "/pt/api/ai/files/bucket-sts"],
        input=json.dumps({"source_id": SOURCE_ID, "duration_seconds": DURATION}),
        text=True, capture_output=True, timeout=150, env=dict(os.environ, TMPDIR="/dev/shm"),
    )
    if result.returncode:
        raise RuntimeError("Zenith STS request failed")
    try:
        sts = json.loads(result.stdout)
        fields = ("endpoint", "region", "bucket", "access_key_id", "secret_access_key", "session_token")
        if sts.get("vendor") != "ctyun" or not all(isinstance(sts[k], str) and sts[k] for k in fields):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RuntimeError("Zenith returned invalid ZOS credentials") from None
    return sts


def cuihu_request(compute, payload, *, proxy=None):
    try:
        result = subprocess.run(
            [str(compute), "cuihu", "ssh", "python3", "-c", DOWNLOADER],
            input=json.dumps(dict(payload, proxy=proxy)), text=True, capture_output=True, timeout=DURATION,
        )
        if result.returncode == 0:
            response = json.loads(result.stdout)
            if isinstance(response, dict):
                return response
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    raise RuntimeError("Cuihu downloader did not return a valid response") from None


def foldseek_objects(compute, sts, *, proxy=None):
    parameters = {"list-type": "2", "prefix": FOLDSEEK}
    while True:
        page = cuihu_request(compute, {"list": presign_get(sts, parameters=parameters)}, proxy=proxy)
        for key in page["keys"]:
            if not key.startswith(FOLDSEEK):
                raise RuntimeError("ZOS listing returned an unexpected object")
            if not key.endswith("/"):
                yield key
        if not page["next"]:
            return
        if page["next"] == parameters.get("continuation-token"):
            raise RuntimeError("ZOS listing did not advance")
        parameters["continuation-token"] = page["next"]


def fetch(compute, chunks, workers, *, proxy=None):
    sts = mint_sts(compute)
    foldseek = list(foldseek_objects(compute, sts, proxy=proxy))
    if FOLDSEEK + "shield_db" not in foldseek:
        raise RuntimeError("Foldseek shield database is missing from ZOS")
    objects = {name: PREFIX + "shield/" + name for name in
               ("layer1_clean_acc_fam.tsv.gz", "layer1_forbidden_accs.txt.gz",
                "strict_30.dmnd", "homolog_50.dmnd", "bin/diamond")}
    objects.update((key.removeprefix(PREFIX + "shield/"), key) for key in foldseek)
    for index in chunks:
        name = f"uniref90_chunk{index:04d}.fa.gz"
        objects[name] = PREFIX + "raw/seq_sources/" + name
    response = cuihu_request(compute, {
        "objects": {name: presign_get(sts, key) for name, key in objects.items()},
        "destination": DESTINATION, "workers": workers,
    }, proxy=proxy)
    failed, downloaded = response.get("failed"), response.get("downloaded")
    if not isinstance(failed, list) or type(downloaded) is not int or not 0 <= downloaded <= len(objects):
        raise RuntimeError("Cuihu downloader returned invalid transfer counts")
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(objects)} ZOS objects failed to download")
    return downloaded, len(objects)


def configured_chunks():
    configs = Path(__file__).resolve().parents[2] / "configs/capacity_scaling"
    return sorted({
        index for study in ("cath_pfam_benchmark", "mmseqs_natural")
        for index in json.loads((configs / f"{study}_study.json").read_text())["uniref90_chunk_indices"]
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", type=Path, default=Path.home() / "compute/bin/compute")
    parser.add_argument("--chunks", nargs="+", type=int, choices=range(21, 63), default=configured_chunks())
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--proxy", default=os.environ.get("INFOSD_ZOS_PROXY"))
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.chunks)) != len(args.chunks):
        parser.error("Use a positive worker count and distinct chunk indices")
    try:
        downloaded, total = fetch(args.compute, args.chunks, args.workers, proxy=args.proxy)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    except Exception:
        parser.exit(1, "ZOS staging failed\n")
    print(f"Published {downloaded} of {total} objects. The rest already matched by size.")


if __name__ == "__main__":
    main()
