"""Plant one mistake at a time in guard.c or drm_worker.c and see that a test notices. check.sh --mutants runs this in its copy."""
import subprocess
import sys
from pathlib import Path

G, W = "guard.c", "drm_worker.c"
MUTANTS = [
    ("a lease of 480 ms is still good", G, "age >= LEASE_ENDS_MS", "age > LEASE_ENDS_MS", "fixtures"),
    ("any pace above 100 is good", G, "    if (percent > 100) return lose(EKEYREJECTED);\n", "", "start"),
    ("a page without seals is taken", G, "(seals & fixed) != fixed || ", "", "start"),
    ("a refused start leaves the worker without a guard", G, "    atomic_store(&on, 1);\n    return why;", "    atomic_store(&on, why == 0);\n    return why;", "start"),
    ("a start after a device call is taken", G, "late ? EBUSY : page_of_environment()", "0 && late ? EBUSY : page_of_environment()", "start"),
    ("a bad lease is forgotten once the page is good again", G, "    int why = atomic_load(&lost);\n    if (why != 0) return why;\n", "    atomic_store(&lost, 0);\n", "sticky"),
    ("no look at the lease before a call", W, "k80_guard_stops() ? -1 : (call)", "(call)", "sticky"),
    ("no look at the lease before an ioctl", G, "int k80_guard_ioctl(uint64_t file, int fd, uint32_t request, void *record, uint64_t rest_until) {\n    if (stopped() != 0) return -1;",
     "int k80_guard_ioctl(uint64_t file, int fd, uint32_t request, void *record, uint64_t rest_until) {\n    if (k80_drm_quarantined()) return -1;", "sticky"),
    ("no look at the lease before a mapping", W, "    if (k80_guard_stops() != 0) return refusal();\n", "", "sticky"),
    ("a result is handed out after the lease has ended", W, "if (result >= 0 && k80_guard_stops() != 0) result = refusal();", ";", "during"),
    ("the guard asks on after a call that never came back", G, "    if (k80_drm_quarantined()) {\n        errno = ESHUTDOWN;\n        return -1;\n    }\n    return k80_guard_stops();", "    return k80_guard_stops();", "hang"),
    ("no rest", G, "if (now - d->ended >= owed) {", "if (now - d->ended >= owed || 1) {", "pace"),
    ("half the rest", G, "+ d->lowest - 1) / d->lowest;", "+ d->lowest - 1) / d->lowest / 2;", "pace"),
    ("nobody looks at the other die during a rest", G, "        if (look(other) != 0) return -1;\n", "", "pace"),
    ("the pace of the moment and not the lowest", G, "if (pace_now < dies[i].lowest) dies[i].lowest = pace_now;", "dies[i].lowest = pace_now;", "change"),
    ("the lease is not looked at during a rest", G, "        if (stopped() != 0) return -1;\n        uint64_t now", "        uint64_t now", "revoke"),
    ("a rest of any length", G, "        if (now >= until || wait > until - now) return refuse(ETIME);\n", "        (void)until;\n", "deadline"),
    ("the caller's buffer decides when a launch is over", G, "GEM_CPU_PREP && look(d) != 0) return -1;", "GEM_CPU_PREP && over(d) != 0) return -1;", "end"),
    ("a new buffer may stand in while a launch runs", G, "d->witness != 0 || d->busy || ", "d->witness != 0 || ", "end"),
    ("a buffer counts after it was unmapped", G, "case (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND: forget(d, record); break;", "case (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND: break;", "end"),
    ("a buffer counts after its handle was closed", G, "->handle == d->witness) d->witness = 0;", "->handle == d->witness) (void)0;", "end"),
    ("a launch while the last one runs", G, "        if (!d->busy) {\n            uint64_t owed", "        {\n            uint64_t owed", "end"),
    ("a die may be opened twice", G, "if (dies[i].device == device) return refuse(EEXIST);", ";", "dies"),
    ("work by GEM_PUSHBUF", G, "    case (uint32_t)DRM_IOCTL_NOUVEAU_GEM_PUSHBUF: return refuse(EPERM);\n", "", "dies"),
    ("a worker without a board", G, "s == NULL || strlen(s) != sizeof like - 1) return EDESTADDRREQ;", "s == NULL) return 0;\n    if (strlen(s) != sizeof like - 1) return EDESTADDRREQ;", "board"),
    ("an empty board counts as none", G, "s == NULL || strlen(s) != sizeof like - 1) return EDESTADDRREQ;", "s == NULL) return EDESTADDRREQ;\n    if (*s == 0) return 0;\n    if (strlen(s) != sizeof like - 1) return EDESTADDRREQ;", "board"),
    ("a board of any length", G, "strlen(s) != sizeof like - 1", "strlen(s) < sizeof like - 1", "board"),
    ("any text of the right length is a board", G, "s[i] != like[i])\n            return EDESTADDRREQ;", "s[i] != like[i])\n            continue;", "board"),
    ("a slot outside the five-bit range", G, "address[8] > '1'", "address[8] > 'f'", "board"),
    ("a board with one die twice", G, "return strcmp(board[0], board[1]) != 0 ? 0 : EDESTADDRREQ;", "return 0;", "board"),
    ("nobody asks which die was opened first", G, "if (check_die(device) != 0) return -1;", "if (die_count == 1 && check_die(device) != 0) return -1;", "board"),
    ("nobody asks which die was opened second", G, "if (check_die(device) != 0) return -1;", "if (die_count == 0 && check_die(device) != 0) return -1;", "board"),
    ("the dies of the board in any order", G, "memcmp(got, want, (size_t)n) != 0", "(memcmp(got + 9, board[0], 12) != 0 && memcmp(got + 9, board[1], 12) != 0)", "board"),
    ("the beginning of the right answer", G, "n != bytes || ", "", "board"),
    ("an answer that was cut off", G, "got[32];", "got[21];", "board"),
    ("a node that the kernel doesn't know", G, "n < 0 ? errno : ", "n < 0 ? 0 : ", "board"),
    ("after a wrong die the right one may be opened", G, "return why == 0 ? 0 : refuse(why);", "errno = why;\n    return why == 0 ? 0 : -1;", "board"),
    ("no look at the lease before sysfs is asked", G, "    if (stopped() != 0) return -1;\n    ssize_t n", "    ssize_t n", "during"),
    ("an answer from after the end of the lease", G, "    if (stopped() != 0) return -1;\n    return why == 0", "    return why == 0", "board"),
    ("the simulated card takes a board", G, "return getenv(\"NANO_GUARD_BOARD\") == NULL ? 0 : EDESTADDRREQ;", "return 0;", "simulated"),
    ("the simulated card takes an empty board", G, "getenv(\"NANO_GUARD_BOARD\") == NULL ?", "getenv(\"NANO_GUARD_BOARD\") == NULL || *getenv(\"NANO_GUARD_BOARD\") == 0 ?", "simulated"),
]
BUILD = ["clang", "-std=gnu11", "-w", "-g", "-O1", "-DK80_SERVE_LEASE", "drm_worker.c", "guard.c", "card.c", "guard_check.c",
         "-Wl,--wrap=clock_gettime", "-Wl,--wrap=readlink", "-lpthread", "-o", "mutant"]

here = Path(".")
missed = 0
for what, file, old, new, mode in MUTANTS:
    source = (here / file).read_text()
    if source.count(old) != 1:
        sys.exit(f"{what}: the text is in {file} {source.count(old)} times")
    (here / file).write_text(source.replace(old, new))
    try:
        subprocess.run(BUILD + ["-DFITQ_TEST_DEVICE"] * (mode == "simulated"), check=True)
        with open("reads.txt") as reads:
            r = subprocess.run(["timeout", "120", "./mutant", mode], stdin=reads, capture_output=True, text=True)
    finally:
        (here / file).write_text(source)
    missed += r.returncode == 0
    lines = (r.stderr.strip() or "NOT NOTICED").splitlines()
    print(f"{'noticed' if r.returncode else 'MISSED '} by {mode:9} {what}: {lines[0][:150]}", flush=True)
print(f"{len(MUTANTS) - missed} of {len(MUTANTS)} planted mistakes noticed")
sys.exit(missed != 0)
