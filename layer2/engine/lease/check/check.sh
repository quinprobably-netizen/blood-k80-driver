#!/usr/bin/env bash
# The lease and drm_worker.c together, offline in ../../../../box.sh. No device, no Blood. Most of the time goes into waiting:
#   bash check.sh
#   bash check.sh --mutants    plant mistakes instead, see that a test notices
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer=$(cd "$here/../../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-lease.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp "$layer"/drm_ffi/{drm_worker.c,drm_worker.h,linux_ops.c,fake_drm.c,worker_check.c} "$here"/../guard.[ch] "$here"/{card.c,card.h,guard_check.c,mutants.py,reads.txt} "$work/"
bash "$layer/../box.sh" "$work" bash -euo pipefail -s -- "${1:-}" <<'TEST'
if [ "$1" = --mutants ]; then exec python3 -I mutants.py; fi
flags=(-std=gnu11 -Wall -Wextra -Werror -g -O1 -Wl,--wrap=clock_gettime)
# What guard.c asks sysfs goes to card.c. guard.c itself is compiled as it is for the program.
card=(-Wl,--wrap=readlink card.c guard_check.c -lpthread)
modes=(start sticky during hang pace change revoke deadline end dies visible board)

# Without the flag the worker has to be the program it was before there was a lease.
for level in 0 2; do
    clang -std=gnu11 -Wall -Wextra -Werror -O$level -c drm_worker.c -o with.o
    python3 -I - <<'CUT' > without.c
keep = [True]
for line in open("drm_worker.c"):
    if line == "#ifdef K80_SERVE_LEASE\n": keep.append(False)
    elif len(keep) > 1 and line == "#else\n": keep[-1] = True
    elif len(keep) > 1 and line == "#endif\n": keep.pop()
    elif keep[-1]: print(line, end="")
CUT
    clang -std=gnu11 -Wall -Wextra -Werror -O$level -c without.c -o without.o
    ! grep K80_SERVE_LEASE without.c
    cmp <(objdump -dr --no-addresses with.o | tail -n +4) <(objdump -dr --no-addresses without.o | tail -n +4)
done
if nm with.o | grep -i guard; then exit 1; fi
echo "no flag: drm_worker.o has the same code as without the lines for the lease"

clang "${flags[@]}" drm_worker.c card.c guard_check.c -lpthread -o bare
clang "${flags[@]}" -DK80_SERVE_LEASE drm_worker.c guard.c "${card[@]}" -o plain
bare=$(./bare calls off)
[ "$(./plain calls off)" = "$bare" ]
echo "a session without the flag, and with it but no start: $bare. With a lease: $(./plain calls)"

# A guard for the simulated card doesn't look at the board, so it must not get into a program with the real calls.
clang "${flags[@]}" -DK80_SERVE_LEASE -DFITQ_TEST_DEVICE drm_worker.c guard.c "${card[@]}" -o simulated
./simulated simulated
real=(-std=gnu11 -Wall -Wextra -Werror -O2 -fPIC -shared -Wl,-z,defs -DK80_SERVE_LEASE drm_worker.c guard.c linux_ops.c -lpthread -o real.so)
clang "${real[@]}"
if clang "${real[@]}" -DFITQ_TEST_DEVICE 2> link.txt; then echo "a guard without the board was linked with the real calls" >&2; exit 1; fi
grep -q fake_drm_count link.txt
echo "links: the program with linux_ops.c, and not if its guard was built for the simulated card"

for name in thread address,undefined; do
    clang "${flags[@]}" -DK80_SERVE_LEASE -fsanitize=$name -fno-sanitize-recover=all drm_worker.c guard.c "${card[@]}" -o checked
    export TSAN_OPTIONS=halt_on_error=1:exitcode=66 ASAN_OPTIONS=detect_leaks=0
    echo "== $name"
    for mode in "${modes[@]}"; do ./checked "$mode"; done
    ./checked fixtures < reads.txt
    # The worker's own tests, for everybody who builds with the flag and never starts the guard.
    clang "${flags[@]}" -DK80_SERVE_LEASE -fsanitize=$name -fno-sanitize-recover=all drm_worker.c guard.c fake_drm.c worker_check.c -lpthread -o worker
    for mode in clock rollback clean hang hang-before; do ./worker $mode; done
    echo "worker_check: 5 modes with the flag and no start"
done
TEST
echo PASSED
