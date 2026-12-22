#!/usr/bin/env bash
# Removes LOKIEDITZ. Your videos are never touched.
#   ./uninstall.sh            keep saved projects
#   ./uninstall.sh --purge    remove those too
#   ./uninstall.sh --yes      do not ask
set -euo pipefail
: "${HOME:?HOME is not set}"
APP="$HOME/.local/bin/lokieditz"
if [ ! -x "$APP" ]; then APP="$(command -v lokieditz || true)"; fi
if [ -z "$APP" ]; then echo "LOKIEDITZ is not installed."; exit 0; fi
exec "$APP" uninstall "$@"
