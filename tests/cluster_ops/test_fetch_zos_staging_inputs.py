"""Check SigV4, secret handling and atomic publishing without cluster calls."""

from datetime import datetime, timezone
import hashlib
import hmac
from io import BytesIO
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.cluster_ops import fetch_zos_staging_inputs as fetcher


STS = dict(endpoint="https://zos.example", bucket="test", region="test-1", vendor="ctyun",
           access_key_id="stub-access", secret_access_key="stub-secret", session_token="stub/token+=")


def test_sigv4_signs_encoded_path_and_session_token():
    url = fetcher.presign_get(STS, "folder/a b+%#", now=datetime(2026, 12, 17, tzinfo=timezone.utc))
    path = "/test/folder/a%20b%2B%25%23"
    query = ("X-Amz-Algorithm=AWS4-HMAC-SHA256"
             "&X-Amz-Credential=stub-access%2F20261217%2Ftest-1%2Fs3%2Faws4_request"
             "&X-Amz-Date=20261217T000000Z&X-Amz-Expires=43200"
             "&X-Amz-Security-Token=stub%2Ftoken%2B%3D&X-Amz-SignedHeaders=host")
    canonical = f"GET\n{path}\n{query}\nhost:zos.example\n\nhost\nUNSIGNED-PAYLOAD"
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    message = f"AWS4-HMAC-SHA256\n20261217T000000Z\n20261217/test-1/s3/aws4_request\n{digest}"
    date = hmac.digest(b"AWS4stub-secret", b"20261217", "sha256")
    region = hmac.digest(date, b"test-1", "sha256")
    service = hmac.digest(region, b"s3", "sha256")
    signing_key = hmac.digest(service, b"aws4_request", "sha256")
    signature = hmac.digest(signing_key, message.encode(), "sha256").hex()
    assert url == f"https://zos.example{path}?{query}&X-Amz-Signature={signature}"


def test_fetch_passes_signed_requests_only_on_stdin(monkeypatch, capsys):
    calls = []

    def run(argv, *, input, text, capture_output, timeout, env=None):
        assert text and capture_output
        assert not any("stub" in arg or "X-Amz-" in arg for arg in argv)
        payload = json.loads(input)
        calls.append(payload)
        if argv[1] == "zenith":
            assert argv[2:] == ["api", "POST", "/pt/api/ai/files/bucket-sts"]
            assert env["TMPDIR"] == "/dev/shm"
            assert payload == {"source_id": fetcher.SOURCE_ID, "duration_seconds": 43200}
            response = STS
        else:
            assert argv[1:5] == ["cuihu", "ssh", "python3", "-c"]
            if "list" in payload:
                query = parse_qs(urlsplit(payload["list"]).query)
                assert query["prefix"] == [fetcher.FOLDSEEK]
                if "continuation-token" in query:
                    assert query["continuation-token"] == ["next page"]
                    response = {"keys": [fetcher.FOLDSEEK + "shield_db.index"], "next": None}
                else:
                    response = {"keys": [fetcher.FOLDSEEK + "shield_db"], "next": "next page"}
            else:
                assert "stub-secret" not in input
                response = {"failed": [], "downloaded": 8}
        return SimpleNamespace(returncode=0, stdout=json.dumps(response))

    monkeypatch.setattr(fetcher.subprocess, "run", run)
    assert fetcher.fetch("compute", [22], 2) == (8, 8)
    objects = calls[-1]["objects"]
    assert urlsplit(objects["uniref90_chunk0022.fa.gz"]).path == (
        f"/test/{fetcher.PREFIX}raw/seq_sources/uniref90_chunk0022.fa.gz"
    )
    assert "bin/diamond" in objects and "layer1_forbidden_accs.txt.gz" in objects
    assert "foldseek_target_db/shield_db.index" in objects
    assert capsys.readouterr() == ("", "")


def test_failed_ssh_discards_secret_bearing_output(monkeypatch):
    secret = fetcher.presign_get(STS, "object")
    monkeypatch.setattr(fetcher.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=secret, stderr=secret))
    with pytest.raises(RuntimeError, match="^Cuihu downloader did not return a valid response$") as error:
        fetcher.cuihu_request("compute", {"list": secret})
    assert error.value.__cause__ is None


def test_remote_downloader_publishes_only_complete_objects(tmp_path):
    worker = {"__name__": "worker"}
    exec(fetcher.DOWNLOADER, worker)

    def response(content):
        stream = BytesIO(content)
        stream.headers = {"Content-Length": "3"}
        stream.status = 200
        return SimpleNamespace(open=lambda url, timeout: stream)

    worker["opener"] = lambda proxy: response(b"ab")
    with pytest.raises(ValueError, match="Incomplete object"):
        worker["download"](tmp_path, "proxy", "nested/object", "url")
    assert not list((tmp_path / "nested").iterdir())
    worker["opener"] = lambda proxy: response(b"abc")
    assert worker["download"](tmp_path, "proxy", "nested/object", "url")
    worker["opener"] = lambda proxy: response(b"xyz")
    assert not worker["download"](tmp_path, "proxy", "nested/object", "url")
    assert (tmp_path / "nested/object").read_bytes() == b"abc"
