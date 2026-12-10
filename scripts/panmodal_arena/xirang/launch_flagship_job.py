#!/usr/bin/env python3
"""Create or stop Xirang flagship jobs from `flagship_job_template.json` + a launch spec (run on the hub).

`create` uploads the launch spec to `<run_dir>/launch_spec.json` on shared storage, renders the job template with
the node count and shape (`gpus_per_node` in the spec: 8 for training nodes, 4 for the milestone-evaluation node
type), job name and a bootstrap start command, and submits it with `compute xirang api createTrainingJob`. A spec
with a `milestone_eval` block starts one milestone evaluation instead of training (see `boot_flagship.py`); the
milestone-evaluation watcher (`scripts/cluster_ops/watch_milestone_eval_requests.py`) creates those through
`submit_job`.
The file-hub address and token are never stored in the repository: they are read from `INFOSD_HUB_URL` /
`INFOSD_HUB_TOKEN` or, with `--hub-from-job NAME`, from the start command of an existing job in the project queue.
The rendered job body exists only in a mode-600 temporary file that is deleted after submission, and nothing secret
is printed.

`flagship_track_a_launch_spec.json` is the production Track-A spec; `create` refuses it until every `<PLACEHOLDER>` is
filled in. A training spec carries a top-level `seed` and the `epoch_plan` settings (see
`src/infosd/panmodal_arena/epoch_shard_plan.py`): the boot passes the seed to the epoch plan and to the trainer as
`--seed` (so `trainer_args` must not set one), stages and trains one epoch's shards at a time and stages the next
epoch's at each epoch boundary. To stop a run, put `stop_and_checkpoint.json` under `<run_dir>/control/`: the trainer
seals `ckpt_latest.pt`, the boot uploads it and the job exits (`stop` is only for a job that does not). Relaunching with the same `run_dir`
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
JOB_NAME = re.compile(r"^[a-z][a-z0-9-]{2,30}[a-z0-9]$")  # Xirang accepts 4-32 characters of [a-z0-9-]
TRAINING_SPEC_KEYS = ("nnodes", "track", "run_dir", "index_dir", "shard_root", "seed", "epoch_plan")
EVAL_SPEC_KEYS = ("nnodes", "run_dir", "milestone_eval")
# Queue node types: 8 x A100 (training) and 4 x A100 (milestone evaluation; fits the CPU quota left by training)
NODE_SHAPES = {
    8: {"specId": 3241, "cpu": 96, "memory": 960, "gpu": 8},
    4: {"specId": 3252, "cpu": 48, "memory": 480, "gpu": 4},
}
ACTIVE_STATES = ("Running", "Queuing", "Pending", "Starting")
BOOTSTRAP = (
    "import os,shutil,sys,tarfile,urllib.request as u;e=os.environ;"
    "e.update(INFOSD_HUB_URL={url!r},INFOSD_HUB_TOKEN={token!r},INFOSD_LAUNCH_SPEC={spec!r},INFOSD_JOB_NAME={name!r});"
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


def list_jobs() -> list[dict]:
    """All jobs of the project (name, state, ids, times; start commands are never read here)."""
    jobs: list[dict] = []
    page = 1
    while True:
        ro = xirang_api("listTrainingJobs", {"projectId": PROJECT_ID, "pageNum": page, "pageSize": 100})["returnObj"]
        batch = ro.get("trainingJobs") or []
        jobs += [{k: j.get(k) for k in ("name", "state", "trainingJobId", "createTime")} for j in batch]
        if len(batch) < 100:
            return jobs
        page += 1


def find_jobs(name: str) -> list[dict]:
    return sorted((j for j in list_jobs() if j["name"] == name), key=lambda j: j.get("createTime") or "", reverse=True)


def hub_credentials(hub_from_job: str | None) -> tuple[str, str]:
    if hub_from_job:
        found = find_jobs(hub_from_job)
        if not found:
            raise SystemExit(f"no job named {hub_from_job!r} in the project")
        job = xirang_api("getTrainingJob", {"projectId": PROJECT_ID, "trainingJobId": found[0]["trainingJobId"]})
        cmd = job["returnObj"]["trainingJob"]["nodeConfigs"][0]["startCommand"]
        # Accept both the header-style start commands of other jobs and this launcher's own bootstrap
        m_url = re.search(r"(http://[0-9A-Za-z.\-]+:\d+)/file/", cmd) or re.search(
            r"INFOSD_HUB_URL=['\"](http://[0-9A-Za-z.\-]+:\d+)['\"]", cmd
        )
        m_tok = re.search(r"(?:X-Arena-Token|INFOSD_HUB_TOKEN)['\"]?\s*[:=]\s*['\"]?([0-9a-f]{32})", cmd)
        if not (m_url and m_tok):
            raise SystemExit(f"could not find a hub address and token in the start command of {hub_from_job!r}")
        return m_url.group(1), m_tok.group(1)
    url, token = os.environ.get("INFOSD_HUB_URL", ""), os.environ.get("INFOSD_HUB_TOKEN", "")
    if not (url and token):
        raise SystemExit("set INFOSD_HUB_URL and INFOSD_HUB_TOKEN or pass --hub-from-job")
    return url, token


def validate_spec(spec: dict) -> None:
    keys = EVAL_SPEC_KEYS if "milestone_eval" in spec else TRAINING_SPEC_KEYS
    missing = [k for k in keys if k not in spec]
    if missing:
        raise SystemExit(f"launch spec lacks {missing}")
    unfilled = re.findall(r"<[A-Z_]+>", json.dumps(spec))
    if unfilled:
        raise SystemExit(f"launch spec still has placeholders {sorted(set(unfilled))}")
    if int(spec.get("gpus_per_node", 8)) not in NODE_SHAPES:
        raise SystemExit(f"gpus_per_node must be one of {sorted(NODE_SHAPES)}")
    if "--seed" in (spec.get("trainer_args") or []):
        raise SystemExit("the seed is the launch spec's top-level seed; remove --seed from trainer_args")


def render_job_body(*, name: str, description: str, nodes: int, gpus_per_node: int, start: str) -> dict:
    body = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    body["name"] = name
    body["description"] = description
    body["nodeConfigs"][0].update(NODE_SHAPES[int(gpus_per_node)])
    body["nodeConfigs"][0]["instanceCount"] = int(nodes)
    body["nodeConfigs"][0]["startCommand"] = start
    return body


def submit_job(*, name: str, spec_path: Path, bundle: str, hub: tuple[str, str], description: str,
               dry_run: bool = False) -> dict:
    """Upload the launch spec to `<run_dir>/launch_spec.json` and create the job; return a secret-free summary."""
    if not JOB_NAME.match(name):
        raise SystemExit(f"job name {name!r} must be 4-32 characters of [a-z0-9-], starting with a letter")
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    validate_spec(spec)
    spec_rel = f"{spec['run_dir']}/launch_spec.json"
    url, token = hub
    for value in (url, token, spec_rel, bundle, name):
        if not SAFE_VALUE.match(value):
            raise SystemExit("refusing to render a start command from a value with shell-special characters")
    start = 'python3 -c "' + BOOTSTRAP.format(url=url, token=token, spec=spec_rel, bundle=bundle, name=name) + '"'
    gpus = int(spec.get("gpus_per_node", 8))
    body = render_job_body(name=name, description=description, nodes=int(spec["nnodes"]), gpus_per_node=gpus, start=start)
    if dry_run:
        body["nodeConfigs"][0]["startCommand"] = "<rendered at submission; contains the hub address and token>"
        return body
    remote_dir = f"{STORAGE_ROOT}/{spec['run_dir']}"  # `compute xirang copy` needs the directory to exist
    subprocess.run([COMPUTE, "xirang", "ssh", "mkdir", "-p", remote_dir], check=True, capture_output=True)
    subprocess.run(
        [COMPUTE, "xirang", "copy", str(Path(spec_path).resolve()), f"{STORAGE_ROOT}/{spec_rel}"],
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
    return {"created": name, "nodes": int(spec["nnodes"]), "gpus_per_node": gpus, "launch_spec": spec_rel,
            "trainingJobId": ro.get("trainingJobId") or ro.get("jobId"), "status": ro.get("status")}


def cmd_create(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    validate_spec(spec)
    if int(spec["nnodes"]) != int(args.nodes):
        raise SystemExit(f"--nodes {args.nodes} disagrees with spec nnodes={spec['nnodes']}")
    if find_jobs(args.name):  # Xirang refuses a name that any job in the project has used, stopped ones included
        raise SystemExit(f"a job named {args.name!r} already exists; choose a new name")
    hub = ("http://dry-run:1", "0" * 32) if args.dry_run else hub_credentials(args.hub_from_job)
    out = submit_job(name=args.name, spec_path=args.spec, bundle=args.bundle, hub=hub,
                     description=args.description, dry_run=args.dry_run)
    print(json.dumps(out, indent=2 if args.dry_run else None))
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    active = [j for j in find_jobs(args.name) if j.get("state") in ACTIVE_STATES]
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
    c.add_argument("--nodes", type=int, required=True, help="Number of nodes (must equal the spec's nnodes)")
    c.add_argument("--spec", type=Path, required=True, help="Local launch spec JSON (no secrets)")
    c.add_argument("--bundle", required=True, help="Code bundle path relative to the shared storage root")
    c.add_argument("--description", default="InfoSD flagship pretraining")
    c.add_argument("--hub-from-job", default=None, help="Existing job whose start command carries the hub address")
    c.add_argument("--dry-run", action="store_true", help="Print the job body with the start command redacted")
    s = sub.add_parser("stop")
    s.add_argument("--name", required=True)
    args = p.parse_args()
    return cmd_create(args) if args.cmd == "create" else cmd_stop(args)


if __name__ == "__main__":
    raise SystemExit(main())
