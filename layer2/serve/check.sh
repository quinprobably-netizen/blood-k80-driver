#!/usr/bin/env bash
# check.sh [--engine DIR] [--supervisor DIR] [--mutants | --soak SECONDS [SEED] | TEST...]
#
# Tests of the server, in the sandbox of box.sh, without a network, a card or the host's /dev and /sys. All of them if none is named.
#
#   --engine DIR      a folder like the work folder of engine/check.sh: `scalar`, for the simulated card also `fake`, `simulator/` and
#                     `projection/`, and `real`, the worker for a card, which gets none here. Only read, and copied. Without it the
#                     engine tests use ../dist/fitq-decode alone.
#   --supervisor DIR  what ../supervisor/build.sh has written: `k80-supervisor` and its .sha256. The handoff is then tested with that
#                     program too, on a synthetic board. SYNTHETIC is the script that makes the board, ../supervisor/synthetic.py by default.
#   TEST              such as test_guard, test_engine.Simulated or test_engine.Simulated.test_chat
#   --mutants         take one rule out at a time instead, and see whether a test notices
#   --soak            servers with random clients and one random fault each instead, one after another for that long
#
#   TOKENIZERS       folder that holds the Python package `tokenizers` 1.0
#   TOKENIZER_JSON   the checkpoint's own tokenizer.json, SHA-256 d1a79d69...
#
# test_input, test_guard, test_native and test_session need nothing but Python and this repository. Everything together takes more than two minutes, so it belongs in the
# build queue: bash check.sh ...
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$(dirname "$here")")
packages=${TOKENIZERS:?set TOKENIZERS to Python site-packages containing tokenizers}
table=${TOKENIZER_JSON:?set TOKENIZER_JSON to tokenizer.json}
synthetic=${SYNTHETIC:-$here/../supervisor/synthetic.py}
shared=("$here/../engine/decode/config.blood" "$here/../engine/lease/guard.c")  # each has a number that has to be the same here
engine=
supervisor=
while [[ ${1:-} == --engine || ${1:-} == --supervisor ]]; do
    folder=$(realpath -e -- "${2:?$1 needs a folder}")
    if [[ $1 == --engine ]]; then engine=$folder; else supervisor=$folder; fi
    shift 2
done
decoder=${engine:+$engine/scalar}
decoder=${decoder:-$here/../dist/fitq-decode}

# Only what the named tests use.
wanted=" ${*:-everything}"
needs=()
if [[ $wanted =~ \ (everything|--mutants|--soak|test_(chat|server|handoff|engine)) ]]; then needs+=("$packages/tokenizers/__init__.py" "$table"); fi
if [[ $wanted =~ \ (everything|--mutants|test_engine) ]]; then needs+=("$decoder"); fi
if [[ $wanted =~ \ (everything|--mutants|test_input) ]]; then needs+=("${shared[@]}"); fi
if [[ $supervisor ]]; then needs+=("$supervisor/k80-supervisor" "$supervisor/k80-supervisor.sha256" "$synthetic"); fi
for f in "${needs[@]}"; do
    [[ -f $f ]] || { echo "check.sh: $f is missing" >&2; exit 2; }
done

work=$(mktemp -d "$HOME/.cache/tmp/k80-serve.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{site,scratch,engine,supervisor,shared}
cp -r "$here" "$work/serve"
for f in "${shared[@]}"; do if [[ -f $f ]]; then cp "$f" "$work/shared/"; fi; done
if [[ -f $table && -d $packages/tokenizers ]]; then
    cp -r "$packages/tokenizers" "$work/site/"
    cp "$table" "$work/tokenizer.json"
fi
if [[ -f $decoder ]]; then cp "$decoder" "$work/engine/scalar"; fi
simulated=
if [[ $engine && -e $engine/fake ]]; then
    simulated=yes
    cp "$engine/fake" "$work/engine/"
    cp -rL "$engine/simulator" "$engine/projection" "$work/engine/"
fi
if [[ $engine && -e $engine/real ]]; then cp "$engine/real" "$work/engine/"; fi
if [[ $supervisor ]]; then
    (cd "$supervisor" && sha256sum --quiet -c k80-supervisor.sha256)
    cp "$supervisor/k80-supervisor" "$work/supervisor/"
    cp "$synthetic" "$work/supervisor/synthetic.py"
fi
if [[ $# == 0 ]]; then
    set -- test_input test_chat test_guard test_native test_session test_server test_handoff.Double test_engine.Scalar
    if [[ $simulated ]]; then set -- "$@" test_engine.Simulated; else echo "without --engine: nothing runs on the simulated card"; fi
    if [[ -e $work/engine/real ]]; then set -- "$@" test_engine.Native; fi
    if [[ $supervisor ]]; then set -- "$@" test_handoff.Real; else echo "without --supervisor: double.py is the only supervisor"; fi
    if [[ $simulated && $supervisor ]]; then set -- "$@" test_engine.Supervised; fi
fi
(cd "$work" && find engine supervisor -maxdepth 1 -type f -exec sha256sum {} +)

inside() {
    bash "$root/box.sh" "$work" env SERVE_WORK="$work" SERVE_SCRATCH="$work/scratch" SERVE_ENGINE="$work/engine" \
        SERVE_SUPERVISOR="$work/supervisor" PYTHONPATH="$work/site:$work/serve/tests" python3 -uB "$@"
}
if [[ ${1:-} == --mutants ]]; then
    inside "$work/serve/tests/mutants.py"
    exit
fi
if [[ ${1:-} == --soak ]]; then
    inside "$work/serve/tests/soak.py" "${2:?--soak needs a number of seconds}" "${@:3}"
    exit
fi
inside - "$@" <<'RUN'
import importlib.metadata
import sys
import unittest
from pathlib import Path

import bench

for path in sorted(bench.SERVE.rglob("*.py")):
    compile(path.read_text(), str(path), "exec")
try:
    tokenizers = importlib.import_module("tokenizers").__version__
except ImportError:
    tokenizers = "not here"
print(f"Python {sys.version.split()[0]}, tokenizers {tokenizers}", flush=True)
bad = 0
for name in sys.argv[1:]:
    suite = unittest.defaultTestLoader.loadTestsFromName(name)
    # The tests listen on 127.0.0.1. That has to be the sandbox's own.
    assert {line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]} == {"lo"}, "this is the host's network"
    print(f"\n== {name}, {suite.countTestCases()} tests", flush=True)
    done = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    bad += not done.wasSuccessful() or not done.testsRun or len(done.skipped) > 0
sys.exit(1 if bad else 0)
RUN
echo "check.sh: all passed"
