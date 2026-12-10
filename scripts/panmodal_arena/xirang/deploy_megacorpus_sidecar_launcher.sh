#!/bin/bash
# Deploy the committed sidecar launcher (megacorpus_ingest_sidecar_boot.sh) where GPU jobs fetch it, on the dev box
# that mounts the shared storage. The launcher is taken from the published code bundle (the hub's code pointer), and
# the one credential line, `export MEGACORPUS_HUB_URL=... MEGACORPUS_HUB_TOKEN=...`, from the mode-600 file
# <dir>/megacorpus_hub_credentials.env, which never enters the repository. The deployed copy (mode 600) is the
# committed file with that line inserted as line 2; the script checks this after writing and prints no credential.
# Usage: deploy_megacorpus_sidecar_launcher.sh <megacorpus_root> <dir of the deployed launcher>
set -euo pipefail
ROOT="${1:?megacorpus root}"
DIR="${2:?launcher directory}"
CRED="$DIR/megacorpus_hub_credentials.env"
DST="$DIR/megacorpus_ingest_sidecar_boot.sh"
REL=scripts/panmodal_arena/xirang/megacorpus_ingest_sidecar_boot.sh
[ "$(stat -c %a "$CRED")" = 600 ] || { echo "$CRED must be mode 600" >&2; exit 1; }
[ "$(grep -c '' "$CRED")" = 1 ] && grep -qE '^export MEGACORPUS_HUB_URL=[^ ]+ MEGACORPUS_HUB_TOKEN=[^ ]+$' "$CRED" \
  || { echo "$CRED must hold exactly one 'export MEGACORPUS_HUB_URL=... MEGACORPUS_HUB_TOKEN=...' line" >&2; exit 1; }
bundle="$ROOT/$(cat "$ROOT/_bundles/infosd_megacorpus_ingest.tar.current")"
body=$(mktemp); out="$DIR/.$(basename "$DST").deploy"
trap 'rm -f "$body" "$out"' EXIT
tar -xOf "$bundle" "./$REL" > "$body"
[ "$(head -1 "$body")" = "#!/bin/bash" ] || { echo "$REL does not start with #!/bin/bash" >&2; exit 1; }
umask 077
{ head -1 "$body"; cat "$CRED"; tail -n +2 "$body"; } > "$out"
chmod 600 "$out"
mv -f "$out" "$DST"
want=$(sha256sum < "$body" | cut -c1-64)
got=$(sed 2d "$DST" | sha256sum | cut -c1-64)
[ "$want" = "$got" ] || { echo "deployed launcher differs from $REL" >&2; exit 1; }
echo "deployed $REL from $(basename "$bundle"): sha256 $want (without the credential line); mode $(stat -c %a "$DST")"
