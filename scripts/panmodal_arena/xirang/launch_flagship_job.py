#!/usr/bin/env python3
"""Create or stop Xirang flagship training jobs from `flagship_job_template.json` + a launch spec (run on the hub).

`create` uploads the launch spec to `<run_dir>/launch_spec.json` on shared storage, renders the job template with
the node count, job name and a bootstrap start command, and submits it with `compute xirang api createTrainingJob`.
The file-hub address and token are never stored in the repository: they are read from `INFOSD_HUB_URL` /
`INFOSD_HUB_TOKEN` or, with `--hub-from-job NAME`, from the start command of an existing job in the project queue.
The rendered job body exists only in a mode-600 temporary file that is deleted after submission, and nothing secret
is printed.

`flagship_track_a_launch_spec.json` is the production Track-A spec; `create` refuses it until every `<PLACEHOLDER>` is
filled in. To stop a run, put `stop_and_checkpoint.json` under `<run_dir>/control/`: the trainer seals `ckpt_latest.pt`,
the boot uploads it and the job exits (`stop` is only for a job that does not). Relaunching with the same `run_dir`
resumes from that checkpoint; the boot never applies the same control file content twice. The trainer's milestone
retention cap prunes only node 0's `/dev/shm` copies: every milestone checkpoint uploaded to `<run_dir>` stays there.

  launch_flagship_job.py create --name infosd-flagship-<suffix> --nodes 7 --spec launch_spec.json \
      --bundle _bundles/infosd_flagship_<commit>.tar --hub-from-job <existing-job-name>
  launch_flagship_job.py stop --name infosd-flagship-<suffix>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PROJECT_ID = "0ce30509a8d1455e93590648f0eb1dd9"
STORAGE_ROOT = "/home/dataset-assist-0/liuzipeng"
COMPUTE = str(Path.home() / "compute/bin/compute")
TEMPLATE = Path(__file__).with_name("flagship_job_template.json")
SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.:/@+=,-]+$")
REQUIRED_SPEC_KEYS = ("nnodes", "track", "run_dir", "index_dir", "shard_root", "sizing_json")
BOOTSTRAP = (
    "import os,shutil,sys,tarfile,urllib.request as u;e=os.environ;"
    "e.update(INFOSD_HUB_URL={url!r},INFOSD_HUB_TOKEN={token!r},INFOSD_LAUNCH_SPEC={spec!r});"
    "r='/dev/shm/infosd_flagship';shutil.rmtree(r,True);d=r+'/repo';os.makedirs(d);"
    "q=u.Request(e['INFOSD_HUB_URL']+'/file/'+{bundle!r},headers={{'X-Arena-Token':e['INFOSD_HUB_TOKEN']}});"
    "tarfile.open(fileobj=u.urlopen(q,timeout=900),mode='r|').extractall(d);"
    "os.execv(sys.executable,[sys.executable,'-u',d+'/scripts/panmodal_arena/xirang/boot_flagship.py'])"
)


def xirang_api(endpoint: str, body: dict | Path) -> dict:
    arg = f"@{body}" if isinstance(body, Path) else json.dumps(body)
    out = subprocess.run([COMPUTE, "xirang", "api", endpoint, arg], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"compute xirang api {endpoint} failed (rc={out.returncode}): {out.stderr.strip()[-400:]}")
    doc = json.loads(out.stdout)
    status = (doc.get("returnObj") or {}).get("status") or {}
    if str(doc.get("statusCode")) != "200" or status.get("code", "ok") != "ok":
        raise RuntimeError(f"{endpoint} rejected: {status or doc.get('message')}")
    return doc


def find_jobs(name: str) -> list[dict]:
    jobs: list[dict] = []
    page = 1
    while True:
        ro = xirang_api("listTrainingJobs", {"projectId": PROJECT_ID, "pageNum": page, "pageSize": 100})["returnObj"]
        batch = ro.get("trainingJobs") or []
        jobs += [j for j in batch if j.get("name") == name]
        if len(batch) < 100:
            return sorted(jobs, key=lambda j: j.get("createTime", ""), reverse=True)
        page += 1


def hub_credentials(args: argparse.Namespace) -> tuple[str, str]:
    if args.hub_from_job:
        found = find_jobs(args.hub_from_job)
        if not found:
            raise SystemExit(f"no job named {args.hub_from_job!r} in the project")
        job = xirang_api("getTrainingJob", {"projectId": PROJECT_ID, "trainingJobId": found[0]["trainingJobId"]})
        cmd = job["returnObj"]["trainingJob"]["nodeConfigs"][0]["startCommand"]
        # Accept both the header-style start commands of other jobs and this launcher's own bootstrap
        m_url = re.search(r"(http://[0-9A-Za-z.\-]+:\d+)/file/", cmd) or re.search(
            r"INFOSD_HUB_URL=['\"](http://[0-9A-Za-z.\-]+:\d+)['\"]", cmd
        )
        m_tok = re.search(r"(?:X-Arena-Token|INFOSD_HUB_TOKEN)['\"]?\s*[:=]\s*['\"]?([0-9a-f]{32})", cmd)
        if not (m_url and m_tok):
            raise SystemExit(f"could not find a hub address and token in the start command of {args.hub_from_job!r}")
        return m_url.group(1), m_tok.group(1)
    url, token = os.environ.get("INFOSD_HUB_URL", ""), os.environ.get("INFOSD_HUB_TOKEN", "")
    if not (url and token):
        raise SystemExit("set INFOSD_HUB_URL and INFOSD_HUB_TOKEN or pass --hub-from-job")
    return url, token


def cmd_create(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_SPEC_KEYS if k not in spec]
    if missing:
        raise SystemExit(f"launch spec lacks {missing}")
    unfilled = re.findall(r"<[A-Z_]+>", json.dumps(spec))
    if unfilled:
        raise SystemExit(f"launch spec still has placeholders {sorted(set(unfilled))}")
    if int(spec["nnodes"]) != int(args.nodes):
        raise SystemExit(f"--nodes {args.nodes} disagrees with spec nnodes={spec['nnodes']}")
    if find_jobs(args.name) and not args.allow_duplicate_name:
        raise SystemExit(f"a job named {args.name!r} already exists; choose a new name or pass --allow-duplicate-name")
    spec_rel = f"{spec['run_dir']}/launch_spec.json"
    url, token = hub_credentials(args)
    for value in (url, token, spec_rel, args.bundle, args.name):
        if not SAFE_VALUE.match(value):
            raise SystemExit("refusing to render a start command from a value with shell-special characters")
    start = 'python3 -c "' + BOOTSTRAP.format(url=url, token=token, spec=spec_rel, bundle=args.bundle) + '"'
    body = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    body["name"] = args.name
    body["description"] = args.description
    body["nodeConfigs"][0]["instanceCount"] = int(args.nodes)
    body["nodeConfigs"][0]["startCommand"] = start
    if args.dry_run:
        body["nodeConfigs"][0]["startCommand"] = "<rendered at submission; contains the hub address and token>"
        print(json.dumps(body, indent=2))
        return 0

    subprocess.run(
        [COMPUTE, "xirang", "copy", str(Path(args.spec).resolve()), f"{STORAGE_ROOT}/{spec_rel}"],
        check=True, capture_output=True,
    )
    fd, tmp = tempfile.mkstemp(prefix="flagship_job_", suffix=".json")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(body, fh)
        resp = xirang_api("createTrainingJob", Path(tmp))
    finally:
        Path(tmp).unlink(missing_ok=True)
    ro = resp.get("returnObj") or {}
    print(json.dumps({"created": args.name, "nodes": int(args.nodes), "launch_spec": spec_rel,
                      "trainingJobId": ro.get("trainingJobId") or ro.get("jobId"), "status": ro.get("status")}))
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    active = [j for j in find_jobs(args.name) if j.get("state") in ("Running", "Queuing", "Pending", "Starting")]
    if not active:
        raise SystemExit(f"no active job named {args.name!r}")
    for job in active:
        xirang_api("stopTrainingJob", {"projectId": PROJECT_ID, "trainingJobId": job["trainingJobId"]})
        print(json.dumps({"stopped": args.name, "previous_state": job.get("state")}))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--name", required=True, help="Job name, e.g. infosd-flagship-<suffix>")
    c.add_argument("--nodes", type=int, required=True, help="Number of 8xA100 nodes")
    c.add_argument("--spec", type=Path, required=True, help="Local launch spec JSON (no secrets)")
    c.add_argument("--bundle", required=True, help="Code bundle path relative to the shared storage root")
    c.add_argument("--description", default="InfoSD flagship pretraining")
    c.add_argument("--hub-from-job", default=None, help="Existing job whose start command carries the hub address")
    c.add_argument("--allow-duplicate-name", action="store_true")
    c.add_argument("--dry-run", action="store_true", help="Print the job body with the start command redacted")
    s = sub.add_parser("stop")
    s.add_argument("--name", required=True)
    args = p.parse_args()
    return cmd_create(args) if args.cmd == "create" else cmd_stop(args)


if __name__ == "__main__":
    raise SystemExit(main())
