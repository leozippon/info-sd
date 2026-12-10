#!/bin/bash
# Publish the committed code (git HEAD) as the code bundle a flagship or capacity-control job boots from.
# Usage (from the repository, with the `compute` CLI on PATH): publish_flagship_code_bundle.sh
#
# The bundle is `git archive HEAD`, so uncommitted work in the tree is excluded by construction rather than by
# remembering to check -- several agents share this tree, and a bundle built from the tree would ship a half-finished
# edit into a run measured in weeks. Because `git archive` omits `.git/`, the tar also carries
# `.git_provenance.json`, which is how the trainer resolves the commit it records in every step-log header: without
# it a fourteen-day run logs `git_commit: unknown` and loses the field every audit of its segments reads. The
# recorded worktree state is clean, which describes the artifact rather than the machine that built it -- the bundle
# is exactly HEAD whatever the tree looked like. That distinction is worth reading twice before "fixing" it to
# report the live tree: on the night this was written the tree was dirty continuously, several agents holding
# uncommitted work in it, and every bundle published from it was still exactly HEAD. Recording the tree's
# dirtiness here would describe a machine nobody will ever look at, against code that does not contain it.
set -euo pipefail
REMOTE="${1:-/home/dataset-assist-0/liuzipeng}"
COMMIT_SHORT=$(git rev-parse --short=7 HEAD)
COMMIT_FULL=$(git rev-parse HEAD)
EMPTY_SHA256=$(printf '' | sha256sum | cut -d' ' -f1)
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/tree" "$STAGE/up"
git archive HEAD | tar -x -C "$STAGE/tree"
cat > "$STAGE/tree/.git_provenance.json" <<JSON
{
  "git_commit": "$COMMIT_FULL",
  "git_worktree_dirty": false,
  "git_worktree_status_sha256": "$EMPTY_SHA256"
}
JSON
name="infosd_flagship_${COMMIT_SHORT}.tar"
tar --sort=name --owner=0 --group=0 --mtime=@0 -C "$STAGE/tree" -cf "$STAGE/up/$name" .
digest=$(sha256sum "$STAGE/up/$name" | cut -d' ' -f1)
compute xirang copy "$STAGE/up/" "$REMOTE/_bundles/"
remote_digest=$(compute xirang ssh sha256sum "$REMOTE/_bundles/$name" | cut -d' ' -f1)
if [ "$digest" != "$remote_digest" ]; then
  echo "upload digest mismatch for _bundles/$name: local $digest, remote $remote_digest" >&2
  exit 1
fi
echo "published _bundles/$name commit $COMMIT_FULL sha256 ${digest:0:16}"
