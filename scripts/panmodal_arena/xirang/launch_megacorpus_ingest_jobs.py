#!/usr/bin/env python3
"""Create or stop 0-GPU Xirang CPU pods that drain the MegaCorpus ingestion queue.

Each pod (4C/8G, specId 3303, the only CPU spec the queue grants) fetches `boot_megacorpus_ingest_worker.sh` from
the hub and runs it with its worker id and the code/shield bundles. The hub address and token are read from
`MEGACORPUS_HUB_URL` / `MEGACORPUS_HUB_TOKEN` at launch and exist only inside the submitted job body (written to a
mode-600 temporary file, deleted after submission); nothing secret is printed or stored in the repository.

  launch_megacorpus_ingest_jobs.py create --first 0 --count 28 --code-bundle _bundles/<code>.tar \
      --shield-bundle _bundles/<shield>.tar
  launch_megacorpus_ingest_jobs.py stop --name-prefix infosd-megacorpus-ingest-

`create` refuses, before creating anything, a count that would take ingestion (its running or queuing pods plus the
dev box, which draws on the same queue quota) past `--core-ceiling`, ingestion's standing share of the queue.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

PROJECT_ID = "0ce30509a8d1455e93590648f0eb1dd9"
COMPUTE = str(Path.home() / "compute/bin/compute")
NAME_PREFIX = "infosd-megacorpus-ingest-"
CPU_SPEC = {"cpu": 4, "memory": 8, "specId": 3303}
IMAGE = "ehub.ctcdn.cn/esx-batchcom/jupyter-pytorch2.6.0-cuda12.4:latest"
BOOT_REL = "_bundles/boot_megacorpus_ingest_worker.sh"
DEVBOX_CORES = 4  # the dev box, counted against the same queue quota as the pods


def xirang_api(endpoint: str, body: dict | Path) -> dict:
    arg = f"@{body}" if isinstance(body, Path) else json.dumps(body)
    out = subprocess.run([COMPUTE, "xirang", "api", endpoint, arg], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        tail = re.sub(r"[0-9a-f]{32}|\b(?:\d{1,3}\.){3}\d{1,3}\b", "<redacted>", (out.stderr + out.stdout)[:1500])
        raise RuntimeError(f"compute xirang api {endpoint} failed (rc={out.returncode}): {tail}")
    doc = json.JSONDecoder().raw_decode(out.stdout[out.stdout.index("{"):])[0]
    status = (doc.get("returnObj") or {}).get("status") or {}
    if str(doc.get("statusCode")) != "200" or status.get("code", "ok") != "ok":
        raise RuntimeError(f"{endpoint} rejected: {status or doc.get('message')}")
    return doc


def active_jobs() -> list[dict]:
    """Running or queuing training jobs of the project queue (`name`, `state`, `trainingJobId`)."""
    doc = xirang_api(
        "listTrainingJobs",
        {"projectId": PROJECT_ID, "state": ["Running", "Queuing"], "pageNum": 1, "pageNo": 1, "pageSize": 100},
    )

    def walk(o: object) -> list[dict]:
        if isinstance(o, dict):
            for v in o.values():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "trainingJobId" in v[0]:
                    return v
                found = walk(v)
                if found:
                    return found
        return []

    return walk(doc)


def start_command(worker_id: str, code_bundle: str, shield_bundle: str) -> str:
    """A Python bootstrap (the platform gateway rejects shell download-and-run start commands)."""
    url, token = os.environ["MEGACORPUS_HUB_URL"], os.environ["MEGACORPUS_HUB_TOKEN"]
    code = (
        "import os,urllib.request as u;e=os.environ;"
        f"e.update(MEGACORPUS_HUB_URL={url!r},MEGACORPUS_HUB_TOKEN={token!r});"
        f"q=u.Request(e['MEGACORPUS_HUB_URL']+'/file/'+{BOOT_REL!r},headers={{'X-Megacorpus-Token':e['MEGACORPUS_HUB_TOKEN']}});"
        "p='/var/tmp/boot_megacorpus_ingest_worker.sh';"
        "open(p,'wb').write(u.build_opener(u.ProxyHandler({})).open(q,timeout=900).read());"
        f"os.execv('/bin/bash',['bash',p,{worker_id!r},{code_bundle!r},{shield_bundle!r}])"
    )
    return f"/opt/conda/bin/python3 -c {shlex.quote(code)}"


def cmd_create(args: argparse.Namespace) -> None:
    active = {str(j.get("name")) for j in active_jobs()}
    names = [f"{NAME_PREFIX}{i:02d}" for i in range(args.first, args.first + args.count)]
    n_new = sum(name not in active for name in names)
    held = CPU_SPEC["cpu"] * sum(name.startswith(NAME_PREFIX) for name in active) + DEVBOX_CORES
    if held + CPU_SPEC["cpu"] * n_new > args.core_ceiling:
        raise SystemExit(
            f"{n_new} new pods would take ingestion from {held} to {held + CPU_SPEC['cpu'] * n_new} cores, over its "
            f"ceiling of {args.core_ceiling}; nothing created"
        )
    for i, name in zip(range(args.first, args.first + args.count), names):
        if name in active:
            print(f"{name}: already active, skipped", flush=True)
            continue
        body = {
            "projectId": PROJECT_ID, "queueId": 81150, "regionName": "sc-neijiang-1", "regionId": 187,
            "name": name, "jobName": name, "trainingJobName": name,
            "description": "InfoSD MegaCorpus CPU ingestion worker (leased work queue)",
            "trainingMode": "PyTorch",
            "nodeConfigs": [{
                **CPU_SPEC, "gpu": 0, "gpuModel": "CPU", "instanceCount": 1, "nodeRole": "Worker",
                "specType": "GENERAL", "imageAddress": IMAGE,
                "startCommand": start_command(f"w{i:02d}", args.code_bundle, args.shield_bundle),
            }],
            "storageConfigs": [], "envConfigs": {},
        }
        fd, tmp = tempfile.mkstemp(prefix="megacorpus_job_", suffix=".json")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(body, fh)
            xirang_api("createTrainingJob", Path(tmp))
        finally:
            os.unlink(tmp)
        print(f"{name}: created", flush=True)


def cmd_stop(args: argparse.Namespace) -> None:
    for j in active_jobs():
        name = str(j.get("name", ""))
        if name.startswith(args.name_prefix) and (not args.queued_only or j.get("state") == "Queuing"):
            xirang_api("stopTrainingJob", {"projectId": PROJECT_ID, "trainingJobId": j["trainingJobId"]})
            print(f"{name}: stop requested", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--first", type=int, required=True)
    c.add_argument("--count", type=int, required=True)
    c.add_argument("--code-bundle", required=True)
    c.add_argument("--shield-bundle", required=True)
    c.add_argument(
        "--core-ceiling",
        type=int,
        default=180,
        help="Cores ingestion may hold on the queue, its pods and the dev box together (default: 180).",
    )
    c.set_defaults(func=cmd_create)
    s = sub.add_parser("stop")
    s.add_argument("--name-prefix", required=True)
    s.add_argument("--queued-only", action="store_true", help="Withdraw only pods still waiting for CPU quota.")
    s.set_defaults(func=cmd_stop)
    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
