#!/usr/bin/env bash
# lay.sh WORK: the two packages as Blood wants them, side by side under one workspace.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: lay.sh WORK}
mkdir -p "$work"/{hwmon,supervisor}
cp "$here/workspace.blood" "$work/"
for f in package parse reader config guard capture latch replay main; do cp "$here/../hwmon/$f.blood" "$work/hwmon/"; done
for f in "$here"/*.blood "$here/shim.c"; do [[ $f == */workspace.blood ]] || cp "$f" "$work/supervisor/"; done
