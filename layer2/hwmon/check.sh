#!/usr/bin/env bash
# Offline check of the K80 hwmon reader and its replay guard, inside box.sh of the project root:
# no network, no /dev/dri, no /dev/nvidia*, no host /sys reads, no .blood store left behind.
# Usage:
#   check.sh                    # fast --dev build: unit, adverse fixture, CLI, latch and random-trace checks
#   check.sh --release          # the same, optimized, and a second build that has to be byte-identical
#   OUT=DIR check.sh --release  # also keep the checked binary, its SHA-256 and both guard configs
#   check.sh --mutants          # plants one mistake at a time and sees that a test notices
# From this folder:
#   bash check.sh --release
set -euo pipefail
umask 077

mode=--dev
case "${1:-}" in
  --release | --mutants) mode=$1; shift ;;
esac
if [ "$#" -ne 0 ] || [[ -n ${OUT:-} && $mode != --release ]]; then
  echo "usage: check.sh [--release | --mutants], OUT needs --release" >&2
  exit 2
fi

here=$(cd "$(dirname "$0")" && pwd)
root=$here
until [ -f "$root/box.sh" ]; do
  [ "$root" != / ] || { echo "no box.sh above $here" >&2; exit 2; }
  root=$(dirname "$root")
done
work=$(mktemp -d "$HOME/.cache/tmp/k80-hwmon.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

sources=(workspace package parse reader config guard capture latch replay main hwmon_tests guard_tests replay_tests)
configs=(guard-camp2-card.json guard-no-ecc.json)
mkdir -p "$work"/{hwmon,evidence}
for name in "${sources[@]}"; do cp "$here/$name.blood" "$work/hwmon/"; done
for name in "${configs[@]}" guard_check.py; do cp "$here/$name" "$work/hwmon/"; done

if [ "$mode" = --mutants ]; then
  bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/hwmon/guard_check.py" "$work/hwmon" --mutants
  echo PASSED
  exit
fi

# Read-only copies of the files the guard's limits come from. guard_check.py compares every number.
cp "$root"/sense/supervisor/{limits,pace,supervisor,profile}.blood "$work/evidence/"
cp "$root/camp2/README.md" "$work/evidence/camp2.md"

bash "$root/box.sh" "$work" /usr/bin/python3 -IB - "$work" "$mode" <<'PY'
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path(sys.argv[1])
MODE = sys.argv[2]
PKG = WORK / "hwmon"


def fail(msg: str) -> None:
    print(f"FAILED: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def run(cmd: list[str], cwd: Path = PKG, want: int = 0) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=300)
    if p.returncode != want:
        fail(f"exit {p.returncode} (want {want}) for {' '.join(cmd)}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
    return p


def write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_die(root: Path, slot: str, chip: str, temp: str = "45000\n", power: str | None = None) -> Path:
    d = root / slot
    c = d / "hwmon" / chip
    c.mkdir(parents=True, exist_ok=True)
    write_file(d / "vendor", "0x10de\n")
    write_file(d / "device", "0x102d\n")
    write_file(c / "name", "nouveau\n")
    write_file(c / "temp1_input", temp)
    if power is not None:
        write_file(c / "power1_input", power)
    return d


# 1. Confirm sandbox isolation (no GPU nodes)
for dev in ("/dev/dri", "/dev/nvidia0", "/dev/nvidiactl", "/sys/bus/pci"):
    if os.path.exists(dev):
        fail(f"{dev} is visible inside box.sh")

# 2. Blood check, lint (0 findings), native unit + adverse fixture tests
run(["blood", "check"])
lint = run(["blood", "lint"])
if lint.stdout.strip() != "ok: 0 lint findings" or lint.stderr.strip():
    fail(f"unexpected lint output:\n{lint.stdout}{lint.stderr}")
print(lint.stdout.strip())
test_res = run(["blood", "test", "--engine", "native", MODE])
print(test_res.stdout.strip())

# 3. Build CLI binary and verify end-to-end stdout/stderr/exit codes on mock fixtures
binary = str(PKG / "hwmon-reader")
run(["blood", "build", MODE, "hwmon.main", "-o", binary])
libraries = [line.split("[")[-1].split("]")[0] for line in run(["readelf", "-Wd", binary]).stdout.splitlines()
             if "(NEEDED)" in line]
if libraries != ["libc.so.6"]:
    fail(f"unexpected dependencies: {libraries}")

# 3a. Valid board WITH power1_input on both dies
f_pwr = WORK / "fixtures/with_power"
make_die(f_pwr, "0000:03:00.0", "hwmon0", "45000\n", "34500000\n")
make_die(f_pwr, "0000:04:00.0", "hwmon1", "48500\n", "38250000\n")
ok_pwr = run([binary, "read", "--root", str(f_pwr), "0000:03:00.0", "0000:04:00.0"])
if ok_pwr.stderr:
    fail(f"unexpected stderr on valid read: {ok_pwr.stderr}")
doc = json.loads(ok_pwr.stdout)
assert doc["die0"]["temp_millicelsius"] == 45000
assert doc["die1"]["temp_millicelsius"] == 48500
assert doc["die0"]["power_microwatts"] == 34500000
assert doc["die1"]["power_microwatts"] == 38250000
assert doc["combined_power_microwatts"] == 72750000
caps = doc["capabilities"]
assert caps["temperature"] is True
assert caps["power_usage"] == "BothDies"
assert caps["power_cap_enforcement"] is False
assert caps["ecc_counters"] is False
assert caps["retired_pages"] is False
assert caps["telemetry_authorized"] is False
assert "power_usage" not in caps["missing_nvml_capabilities"]
for gap in ("power_cap_enforcement", "ecc_counters", "retired_pages", "clock_telemetry", "throttle_reasons", "compute_process_isolation"):
    assert gap in caps["missing_nvml_capabilities"], f"missing {gap}"

# 3b. Valid board WITHOUT power1_input (must report null, never 0)
f_nopwr = WORK / "fixtures/no_power"
make_die(f_nopwr, "0000:83:00.0", "hwmon2", "51000\n", None)
make_die(f_nopwr, "0000:84:00.0", "hwmon3", "53000\n", None)
ok_nopwr = run([binary, "read", "--pretty", "--root", str(f_nopwr), "0000:83:00.0", "0000:84:00.0"])
if ok_nopwr.stderr:
    fail(f"unexpected stderr on valid no-power read: {ok_nopwr.stderr}")
doc2 = json.loads(ok_nopwr.stdout)
assert doc2["die0"]["power_microwatts"] is None
assert doc2["die1"]["power_microwatts"] is None
assert doc2["combined_power_microwatts"] is None
assert doc2["capabilities"]["power_usage"] == "Unsupported"
assert "power_usage" in doc2["capabilities"]["missing_nvml_capabilities"]
assert doc2["capabilities"]["telemetry_authorized"] is False

# Partial rail visibility cannot yield a board total, in either order.
write_file(f_nopwr / "0000:84:00.0/hwmon/hwmon3/power1_input", "21500000\n")
for a, b in [("83", "84"), ("84", "83")]:
    partial = run([binary, "read", "--root", str(f_nopwr), f"0000:{a}:00.0", f"0000:{b}:00.0"])
    report = json.loads(partial.stdout)
    assert report["combined_power_microwatts"] is None
    assert report["capabilities"]["power_usage"] == "SingleDieOnly"
    assert report["capabilities"]["telemetry_authorized"] is False
    assert "power_usage_incomplete_single_die" in report["capabilities"]["missing_nvml_capabilities"]
print("hwmon: libc only, two, one or zero visible power readings, no lease authorization")

# 3c. Adverse CLI fixtures (all must exit 1 with empty stdout)
def expect_fail(args: list[str], needle: str, code: int = 1) -> None:
    p = run([binary, *args], want=code)
    if p.stdout:
        fail(f"expected empty stdout for {args}, got: {p.stdout}")
    if needle not in p.stderr:
        fail(f"expected {needle!r} in stderr for {args}, got: {p.stderr}")

expect_fail(["read", "--root", str(f_pwr), "0000:03:00.0", "0000:03:00.0"], "duplicate PCI")
expect_fail(["read", "--root", str(f_pwr), "0000:03:00.0", "/sys/bus/pci/devices/0000:04:00.0"], "escapes root")
expect_fail(["read", "--root", str(f_pwr), "0000:03:00.0", "../no_power/0000:84:00.0"], "escapes root")

f_bad = WORK / "fixtures/bad"
make_die(f_bad, "d0", "hwmon0", "45000\n", "0\n")
make_die(f_bad, "d1", "hwmon1", "46000\n", None)
expect_fail(["read", "--root", str(f_bad), "d0", "d1"], "outside valid range")

write_file(f_bad / "d0/hwmon/hwmon0/power1_input", "35000000\n")
(f_bad / "d0/hwmon/hwmon9").mkdir()
expect_fail(["read", "--root", str(f_bad), "d0", "d1"], "ambiguous hwmon")
shutil.rmtree(f_bad / "d0/hwmon/hwmon9")

(f_bad / "d0/hwmon/hwmon0/temp1_input").unlink()
expect_fail(["read", "--root", str(f_bad), "d0", "d1"], "temp1_input")
write_file(f_bad / "d0/hwmon/hwmon0/temp1_input", "45000\n")

write_file(f_bad / "d1/hwmon/hwmon1/name", "amdgpu\n")
expect_fail(["read", "--root", str(f_bad), "d0", "d1"], "unexpected hwmon driver")
write_file(f_bad / "d1/hwmon/hwmon1/name", "nouveau\n")

# Unreadable existing power1_input must fail closed (never degrade to null)
unreadable_pwr = f_bad / "d1/hwmon/hwmon1/power1_input"
write_file(unreadable_pwr, "35000000\n")
os.chmod(unreadable_pwr, 0)
try:
    expect_fail(["read", "--root", str(f_bad), "d0", "d1"], "denied")
finally:
    os.chmod(unreadable_pwr, 0o600)

# Duplicate global hwmon ID across two separate dirs
f_dupchip = WORK / "fixtures/dupchip"
make_die(f_dupchip, "d0", "hwmon0", "45000\n", None)
make_die(f_dupchip, "d1", "hwmon0", "46000\n", None)
expect_fail(["read", "--root", str(f_dupchip), "d0", "d1"], "duplicate hwmon chip")

# 3d. Usage errors (exit 2)
expect_fail([], "usage:", code=2)
expect_fail(["read", str(f_pwr / "0000:03:00.0")], "usage:", code=2)
expect_fail(["read", "--bogus", "a", "b"], "usage:", code=2)

print("cli smoke + adverse fixture checks: ok")
PY

bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/hwmon/guard_check.py" "$work/hwmon" "$work/evidence" "$work/hwmon/hwmon-reader"

if [ "$mode" = --release ]; then
  # From a different directory and an empty store.
  mkdir "$work/again"
  for name in "${sources[@]}"; do cp "$here/$name.blood" "$work/again/"; done
  bash "$root/box.sh" "$work" /bin/sh -c 'cd again && blood build --release hwmon.main -o hwmon-reader >/dev/null'
  cmp "$work/hwmon/hwmon-reader" "$work/again/hwmon-reader"
  echo "second build from another directory: identical"
fi

if [ -n "$(find "$here" -name .blood -print -quit)" ]; then
  echo "a .blood store was left in $here" >&2
  exit 1
fi
if [[ -n ${OUT:-} ]]; then
  mkdir -p "$OUT"
  install -m 700 "$work/hwmon/hwmon-reader" "$OUT/hwmon-reader"
  for name in "${configs[@]}"; do install -m 600 "$here/$name" "$OUT/$name"; done
  (cd "$OUT"; sha256sum hwmon-reader > hwmon-reader.sha256; sha256sum --strict -c hwmon-reader.sha256)
fi
echo PASSED
