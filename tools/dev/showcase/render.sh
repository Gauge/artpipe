#!/bin/bash
# Usage: [SCRIPT=orbitview.py] render.sh spec.json
# Review-only renders through a Blender flatpak (CPU Cycles). Set ARTPIPE_HOME to the runtime home
# and BLENDER_SCRATCH to a writable scratch folder; both are mounted into the sandbox.
set -eu
H=$(dirname "$(readlink -f "$0")")
REPO=$(readlink -f "$H/../../..")
HOME_DIR=${ARTPIPE_HOME:-$REPO}
spec=$(readlink -f "$1")
B=${BLENDER_SCRATCH:-$HOME_DIR/data/artpipe/tmp/showcase-blender}
mkdir -p "$B"/{tmp,cache,config,data}
exec flatpak run --unshare=network --filesystem="$HOME_DIR" --filesystem="$REPO" --filesystem="$B" \
  --env=TMPDIR="$B/tmp" --env=XDG_CACHE_HOME="$B/cache" --env=XDG_CONFIG_HOME="$B/config" --env=XDG_DATA_HOME="$B/data" \
  --env=BLENDER_USER_CONFIG="$B/config" --env=OCIO="$REPO/tools/artpipe/sprite.ocio" --env=PYTHONPYCACHEPREFIX="$B/cache/pycache" \
  org.blender.Blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python "$H/${SCRIPT:-animview.py}" -- "$spec"
