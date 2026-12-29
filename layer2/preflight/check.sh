#!/usr/bin/env bash
# Offline check for layer2/preflight/, run inside ../../box.sh (no network, no GPU devices, NVIDIA libs masked).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-preflight.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp -r "$here" "$work/preflight"
bash "$here/../../box.sh" "$work" /usr/bin/python3 -IB -m unittest discover -s "$work/preflight" -p 'test_*.py' -v
bash "$here/../../box.sh" "$work" /usr/bin/python3 -IB "$work/preflight/checker.py" \
  "$work/preflight/fixtures/clean_spare" --now 2026-12-27T12:05:00Z --json > "$work/smoke.json"
echo "PASSED"
