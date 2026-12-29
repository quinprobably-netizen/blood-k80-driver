#!/usr/bin/env bash
# Everything about the supervisor that can be checked without a K80, in ../../box.sh: no network, no /sys, no device.
#
#   check.sh [TEST...]             fast build, unit tests, then the program on synthetic boards. TEST is such as test_supervisor.Hanging
#   check.sh --release [TEST...]   the optimized build, twice from different folders, which has to give the same bytes
#   check.sh --mutants [WORD...]   plants one mistake at a time and sees that a test notices. WORD picks those with it in their name
#   check.sh --guest [KERNEL]      boots a kernel in QEMU, the image of the running one if none is given, and reads its files there. Not on remote build host
#
# From the root of the project, in the build queue:
#   bash layer2/supervisor/check.sh --release
set -euo pipefail
umask 077
mode=--dev
case ${1:-} in --release | --mutants | --guest) mode=$1; shift ;; esac
here=$(cd "$(dirname "$0")" && pwd)
layer=$(dirname "$here")
work=$(mktemp -d "$HOME/.cache/tmp/k80-supervisor.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
bash "$here/lay.sh" "$work"
mkdir "$work"/{scratch,lease}
cp -r "$here/tests" "$here/synthetic.py" "$layer/serve" "$work/"
cp -r "$here/tests/ways_out" "$work/"
echo 'Workspace { members: ["hwmon", "supervisor", "ways_out"] }' > "$work/workspace.blood"
cp "$layer"/engine/lease/guard.[ch] "$layer/drm_ffi/drm_worker.h" "$here"/tests/{reader,bent}.c "$work/lease/"
cp "$layer/hwmon/guard-camp2-card.json" "$work/"
if [[ $mode == --release ]]; then
    mkdir "$work/again"
    bash "$here/lay.sh" "$work/again"
elif [[ $mode == --guest ]]; then
    mkdir "$work/guest"
    cp "$here"/tests/guest/{package,main}.blood "$work/guest/"
    cp "$here/tests/guest/probe.blood" "$work/supervisor/"
    echo 'Workspace { members: ["hwmon", "supervisor", "guest"] }' > "$work/workspace.blood"
fi

bash "$layer/../box.sh" "$work" env SUPERVISOR_WORK="$work" bash -euo pipefail -s -- "$mode" "$@" <<'INSIDE'
mode=$1
shift
test ! -e /sys && test ! -e /dev/kmsg
if [[ $mode == --guest ]]; then
    clang -std=gnu17 -Wall -Wextra -Werror -O2 -static tests/guest/init.c -o init
    blood build --dev supervisor.main -o ./k80-supervisor
    blood build --dev guest.main -o ./probe
    exec python3 -uB tests/guest/drive.py "${1:-/usr/lib/modules/$(uname -r)/vmlinuz}"
fi
clang -std=gnu17 -Wall -Wextra -Werror -O2 -Ilease lease/reader.c lease/guard.c -o reader
clang -std=gnu17 -Wall -Wextra -Werror -O2 -shared -fPIC lease/bent.c -o bent.so
if [[ $mode == --mutants ]]; then exec python3 -uB tests/mutants.py "$@"; fi
(cd supervisor && blood check && blood lint | tee ../lint && blood test --engine native $mode)
grep -qx 'ok: 0 lint findings' lint
clang -std=gnu17 -Wall -Wextra -Wconversion -Wno-sign-conversion -Wshadow -Werror -O2 -c supervisor/shim.c -o /dev/null
blood build "$mode" supervisor.main -o ./k80-supervisor
blood build "$mode" ways_out.main -o ./ways-out
[[ $(readelf -Wd k80-supervisor | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p') == libc.so.6 ]]
if [[ $mode == --release ]]; then
    (cd again && blood build --release supervisor.main -o ./k80-supervisor)
    cmp k80-supervisor again/k80-supervisor
    echo "second build from another folder: identical"
    sha256sum k80-supervisor
fi
if [[ $# == 0 ]]; then set -- test_supervisor; fi
cd tests
python3 -uB - "$@" <<'RUN'
import sys
import unittest

suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
done = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
sys.exit(0 if done.wasSuccessful() and done.testsRun and not done.skipped else 1)
RUN
INSIDE
echo "check.sh: all passed"
