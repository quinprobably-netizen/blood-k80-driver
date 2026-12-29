#!/usr/bin/env bash
# Run by link.sh inside the device-free build box. No host disk or GPU in QEMU.
set -euo pipefail
for node in /dev/dri /dev/kvm /dev/nvidiactl /sys/bus/pci; do
    test ! -e "$node" || { echo "unexpected $node in build sandbox" >&2; exit 1; }
done
kernel=linux-7.4-rc7
sha256sum -c --strict drm_ffi.sha256
cc -Wall -Wextra -Werror -Os -static init.c -o init
cat > files <<'LIST'
dir /dev 0755 0 0
dir /dev/dri 0755 0 0
dir /proc 0555 0 0
dir /sys 0555 0 0
dir /tmp 1777 0 0
dir /lib64 0755 0 0
dir /usr 0755 0 0
dir /usr/lib 0755 0 0
slink /lib /usr/lib 0777 0 0
nod /dev/console 0600 0 0 c 5 1
nod /dev/null 0666 0 0 c 1 3
file /init init 0755 0 0
file /lib64/ld-linux-x86-64.so.2 /usr/lib/ld-linux-x86-64.so.2 0755 0 0
file /usr/lib/libc.so.6 /usr/lib/libc.so.6 0755 0 0
file /drm_ffi drm_ffi 0755 0 0
file /modules modules 0444 0 0
LIST
python3 -IB - <<'PY'
from pathlib import Path
from subprocess import check_output
from graphlib import TopologicalSorter
def field(path, name):
    return check_output(["modinfo", "-F", name, str(path)], text=True).strip().replace("-", "_")
mods = {field(path, "name"): path for path in Path("linux-7.4-rc7").rglob("*.ko")}
deps = {"nouveau": None, "vgem": None}
while any(v is None for v in deps.values()):
    name = next(k for k in deps if deps[k] is None)
    deps[name] = list(filter(None, field(mods[name], "depends").split(",")))
    for dep in deps[name]:
        deps.setdefault(dep, None)
# Check the no-device case before registering the software render node.
deps["vgem"].append("nouveau")
with open("files", "a") as files, open("modules", "w") as order:
    for name in TopologicalSorter(deps).static_order():
        print(f"file /{name}.ko {mods[name]} 0444 0 0", file=files)
        print(f"/{name}.ko", file=order)
PY
"$kernel/scripts/gen_init_cpio" files > ramfs
if ! timeout 150 qemu-system-x86_64 -accel tcg -cpu max -smp 1 -m 1536 -nodefaults -no-reboot \
    -machine q35 -device pcie-root-port,bus=pcie.0,addr=2,chassis=1,id=empty \
    -nic none -display none -monitor none -serial file:console.log \
    -kernel "$kernel/arch/x86/boot/bzImage" -initrd ramfs \
    -append 'console=ttyS0,115200 panic=1 -- k80_guest=1'; then
    tail -55 console.log
    exit 1
fi
tr -d '\r' < console.log > guest.log
if grep -Ei 'WARNING:|BUG:|oops:|Kernel panic|K80-GUEST FAIL|unknown symbol|Call Trace:|lockdep is turned off' guest.log ||
   ! grep -qx 'K80-GUEST PASS' guest.log || ! grep -Fq 'Refused { 0: 2 }' guest.log ||
   [ "$(grep -Fc 'Refused { 0: 19 }' guest.log)" != 2 ] ||
   ! grep -qx 'DRM_IOCTL_VERSION: vgem' guest.log; then
    tail -60 guest.log
    exit 1
fi
python3 -IB - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from checker import AER_FILES, AER_ROOTPORT_FILES, _parse_aer_file
log = Path("guest.log").read_text()
def capture(name):
    begin, end = f"BEGIN {name}\n", f"END {name}\n"
    if log.count(begin) != 1 or log.count(end) != 1:
        raise SystemExit(f"missing or duplicate guest evidence for {name}")
    return log.split(begin)[1].split(end)[0]
count = sum(_parse_aer_file(capture(name), key, name) for name, key in AER_FILES)
if count != 57 or any(capture(name) != "0\n" for name in AER_ROOTPORT_FILES):
    raise SystemExit("bad guest PCIe counters")
print("Linux sysfs on virtual root port: 57 AER counters and three root port totals, all zero")
PY
grep -E '^Linux version |^loaded |^nouveau PCI|^no answer:|^verification failed:|^DRM_IOCTL_VERSION|^K80-GUEST|^reboot: Power down' guest.log
