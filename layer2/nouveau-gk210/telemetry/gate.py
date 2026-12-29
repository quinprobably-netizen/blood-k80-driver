#!/usr/bin/env python3
"""May a live supervisor trust what this nouveau says about a Tesla K80? The answer is never yes.

usage: gate.py KERNEL [PATCH...]

KERNEL is a Linux source tree and is only read. The patches go in order, without fuzz, onto a private copy of nouveau. Then each
value that the supervisor asks the kernel for is looked for in the code.

Status
  3  refused. The report names every value without a source, and every candidate for one, which no GK210 has confirmed
  1  no answer: no source tree, a patch that does not apply, or a search that does not even find what has to be there
  2  usage
There is no status for yes. Source code cannot show that a counter moves or that a limit holds, so a source that looks complete is
refused as well. README.md says what would prove one.
"""
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REFUSED, NO_ANSWER, USAGE = 3, 1, 2

# What README.md was written from. The number of a directory is the one that this prints in the kernel tree:
#   find DIRECTORY -type f | LC_ALL=C sort | xargs sha256sum | sha256sum
NOUVEAU = "drivers/gpu/drm/nouveau"
AUDITED = {
    NOUVEAU: "68c7e6dc13e368297749a3f03f63bafc7c7eb1f5f86adab8d8fa868c99417b34",
    "drivers/hwmon/hwmon.c": "e612524c0d6b1ff4414dcbef1d925ad048cb633be4ede823da8f85679f8a5d77",
    "include/linux/hwmon.h": "655e875adf122f7c15f0f7a5213d17d4ee4db67ec355e1a5df7842d3d65ab102",
}
PATCHES = ["6e351b3a2b3cdc660bdcfd0110703a2c8b1e2390e3d443606016441d7ceaafc5"]  # gk210-bringup.patch

CHIPS, HWMON, SENSE = "nvkm/engine/device/base.c", "nouveau_hwmon.c", "nvkm/subdev/iccsense/base.c"
L2, SHADERS, MEMORY = "nvkm/subdev/ltc/gf100.c", "nvkm/engine/gr/gf100.c", "nvkm/subdev/fb/ramgf100.c"
BUDGET = "nvkm/subdev/bios/power_budget.c"
FIRMWARE = "nvkm/subdev/gsp/rm/"  # asks a GSP, which chips before Turing do not have. Not searched

READ_ALL = r"\bnvkm_iccsense_read_all\((?!struct\b)"
CAP = r"\bHWMON_P_CAP\b|\bhwmon_power_cap\b|\bpower1_cap\b"
ECC = r"(?<![A-Za-z0-9])(?:ecc|ECC|Ecc)|(?<=[a-z])(?:Ecc|ECC)"
ECC_BITS = r"\bECC_(?:SEC|DED)_ERROR\b"  # names for the log
INFOROM = r"(?i)info_?rom"
RETIRED = r"(?i)retired?_?pages?|pages?_?retire|bad_?pages?|pages?_?offlin|blacklist"


class NoAnswer(Exception):
    """The gate could not look, or would not have seen a source if there were one."""


def number(kernel, name):
    def of(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    at = kernel / name
    if at.is_file():
        return of(at)
    files = sorted(str(p.relative_to(kernel)) for p in at.rglob("*") if p.is_file() and not p.is_symlink())
    if not files:
        raise NoAnswer(f"{at} is not there")
    return hashlib.sha256("".join(f"{of(kernel / f)}  {f}\n" for f in files).encode()).hexdigest()


def apply(patch, tree):
    text = patch.read_bytes()
    if not re.search(rb"^@@ ", text, re.M):
        raise NoAnswer(f"{patch} changes nothing")
    done = subprocess.run(["patch", "-s", "-f", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "-r", "-", "-d", tree],
                          input=text, capture_output=True)
    if done.returncode:
        said = (done.stdout + done.stderr).decode(errors="replace").strip().split("\n")[0]
        raise NoAnswer(f"{patch} does not apply: {said}")


class Code:
    """nouveau without its comments, line by line."""

    COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)

    def __init__(self, root):
        self.files = {}
        for path in sorted(root.rglob("*")):
            name = str(path.relative_to(root))
            if path.is_file() and re.search(r"\.(c|h|fuc\w*)$", name) and not name.startswith(FIRMWARE):
                self.files[name] = self.strip(path.read_text(errors="replace")).split("\n")

    @classmethod
    def strip(cls, text):
        return cls.COMMENT.sub(lambda m: m[0] if m[0][0] in "\"'" else re.sub(r"[^\n]", " ", m[0]), text)

    def find(self, pattern, file=None, but=None):
        """[(file:line, text)] of the lines that match, also after `but` has been taken out of them."""
        look = re.compile(pattern)
        return [(f"{name}:{n}", line.strip()) for name in ([file] if file else self.files)
                for n, line in enumerate(self.files.get(name, ()), 1) if look.search(re.sub(but, "", line) if but else line)]

    def known(self, what, pattern, file):
        """The same for something that has to be there. If it is not, finding nothing else says nothing."""
        hits = self.find(pattern, file)
        if not hits:
            raise NoAnswer(f"{file} does not have {what}, so a search for more of it would prove nothing")
        return hits

    def chip(self):
        """(its table, file:line, the units in it) for chipset 0xf2, or None if this nouveau does not know it."""
        case = self.find(r"case 0x0f2:.*&\w+;", CHIPS)
        if not case:
            self.known("a table of chips", r"case 0x0f1:.*&\w+;", CHIPS)
            return None
        table = re.search(r"&(\w+);", case[0][1])[1]
        at, _ = self.known(table, rf"^{table} = {{", CHIPS)[0]
        units = []
        for line in self.files[CHIPS][int(at.split(":")[1]):]:
            if line.startswith("}"):
                break
            units += re.findall(r"^\s*\.(\w+)\s*=\s*{", line)
        if "gsp" in units:
            raise NoAnswer(f"{table} has a GSP, and {FIRMWARE} is not searched")
        return table, at, units


def places(hits):
    """nvkm/a.c:1, :2, nvkm/b.c:3"""
    said, last = [], None
    for at, _ in hits:
        file, line = at.split(":")
        said.append(f":{line}" if file == last else at)
        last = file
    return ", ".join(said)


def row(status, what, why=""):
    print(f"  {status:<8}  {what:<27}{why}".rstrip())


def candidates(hits):
    """What was found where nothing was before. It is shown and believed by nobody."""
    for at, text in hits[:3]:
        row("", "", f"{at}: {text}")
    if hits[3:]:
        row("", "", f"and {len(hits) - 3} more")


def report(code, sources, audited):
    """Prints what each value has for a source. If a search does not work, it prints nothing."""
    chip = code.chip()
    table, at, units = chip or ("", "", [])
    unknown = "" if chip else "chipset 0xf2 is unknown to this source"

    # What has to be there comes first.
    asked = code.known("a request for the power sensors", r"\bHWMON_P_INPUT\b", HWMON)[0]
    power = code.known("a read of the power sensors", READ_ALL, HWMON)[0]
    code.known("nvkm_iccsense_read_all()", r"^nvkm_iccsense_read_all\(struct", SENSE)
    heat = code.known("a read of the temperature", r"= nvkm_therm_temp_get\(", HWMON)[0]
    own = code.known("nouveau's own files", r"\bSENSOR_DEVICE_ATTR\(", HWMON)
    bits = [hit for file in (L2, SHADERS) for bit in ("SEC", "DED")
            for hit in code.known(f"ECC_{bit}_ERROR", rf'"ECC_{bit}_ERROR"', file)]
    code.known("a table of the VBIOS", r"^nvbios_power_budget_header\(", BUDGET)
    memory = code.known("the start of the allocator", r"\bnvkm_mm_init\(&ram->vram", MEMORY)

    print("REFUSED. This nouveau cannot feed a live supervisor on a Tesla K80.\n\nThe source. Line numbers are those after the patches")
    for name, digest in sources:
        print(f"  {digest[:16]}  {name}")
    if audited:
        print("  audited: README.md was written from exactly this")
    else:
        print("  NOT AUDITED: README.md was written from something else. Read the difference before using this list")

    print("\nIn the source, and not yet seen on a GK210")
    for value, unit, hit in ("temp1_input", "therm", heat), ("power1_input", "iccsense", power):
        if unit in units:
            row("", value, f"{hit[0]}: {hit[1]}")
        else:
            row("missing", value, unknown or f"{table} has no .{unit} ({at})")

    print("\npower1_cap: a limit that something enforces")
    cap = [
        ("a clock", "something nouveau can slow down", [(at, f"{table} has a .clk")] if "clk" in units else [],
         unknown or f"{table} has no .clk ({at})"),
        ("a comparison", "something that slows it down above the limit",
         [hit for hit in code.find(READ_ALL) if not hit[0].startswith(HWMON)],
         f"the hwmon file is the only reader of the power sensors ({power[0]})"),
        ("a file", "HWMON_P_CAP, after the other two", code.find(CAP), f"hwmon is asked for {asked[1].rstrip('),')} ({asked[0]})"),
    ]
    for part, needs, hits, why in cap:
        row("unproven" if hits else "missing", part, needs)
        candidates(hits) if hits else row("", "", f"now: {why}")
    without = int(not all(hits for _, _, hits, _ in cap))

    print("\nmemory_health: one file with the values below")
    hits = code.find(r"\bmemory_health\b")
    row("unproven" if hits else "missing", "the file", "all values at once, or an error")
    candidates(hits) if hits else row("", "", f"now: nouveau's own files have other names ({places(own)})")

    groups = [
        ("Live. The die has to be asked on every read. Only these can show how the memory is now", [
            ("ecc_enabled", "the register that says whether this die runs with ECC"),
            ("volatile_corrected", "counts from video memory, L2 and the shader units"),
            ("volatile_uncorrected", "the same for errors that were not corrected"),
        ], code.find(ECC, but=ECC_BITS), f"ECC is four names of error bits for the log, nothing else ({places(bits)})"),
        ("Record. The InfoROM keeps it across drivers. A baseline to compare with, never a sign of health", [
            ("lifetime_dram_corrected", "the ECC record in this die's InfoROM"),
            ("lifetime_dram_uncorrected", "the same"),
            ("retired_single_bit", "the list of retired pages in this die's InfoROM"),
            ("retired_double_bit", "the same"),
        ], code.find(INFOROM), "nothing reads an InfoROM"),
        ("Driver. What nouveau itself has done about bad pages. Unknown is an error here, not 0", [
            ("retired_pending", "a driver that marks a page at its error, until a load has taken it out"),
            ("retired_excluded", "a count of the pages that the allocator really does not have"),
        ], code.find(RETIRED), f"the allocator gets its memory without a look at retired pages ({places(memory)})"),
    ]
    for title, values, hits, why in groups:
        print(f"\n  {title}")
        for value, needs in values:
            row("unproven" if hits else "missing", value, needs)
        candidates(hits) if hits else row("", "", f"now: {why}")
        without += 0 if hits else len(values)
    print(f"\n{without} of 10 values are without a source. No module has been proven on a GK210, and this program cannot prove one."
          "\nREADME.md says what would.")


def main(arguments):
    if not arguments or arguments[0].startswith("-"):
        print(__doc__, file=sys.stderr)
        return USAGE
    kernel, patches = Path(arguments[0]), [Path(p) for p in arguments[1:]]
    scratch = Path.home() / ".cache/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        numbers = {name: number(kernel, name) for name in AUDITED}
        applied = [hashlib.sha256(p.read_bytes()).hexdigest() for p in patches]
        with tempfile.TemporaryDirectory(prefix="k80-gate.", dir=scratch) as work:
            shutil.copytree(kernel / NOUVEAU, Path(work) / NOUVEAU)
            for patch in patches:
                apply(patch, work)
            code = Code(Path(work) / NOUVEAU)
        report(code, [*numbers.items(), *zip([p.name for p in patches], applied)], numbers == AUDITED and applied == PATCHES)
    except (NoAnswer, OSError) as why:
        print(f"NO ANSWER, and that is no yes either: {why}", file=sys.stderr)
        return NO_ANSWER
    return REFUSED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
