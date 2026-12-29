"""Takes one rule out at a time. The test beside it has to fail then, or it doesn't check that rule. Started by check.sh --mutants.
With words on the command line, only the mistakes with one of them in their name."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ["SUPERVISOR_WORK"])
HEALTHY, BREACH, BEGIN, ARGUMENTS, END, HANG = ("Healthy.", "Breaches.", "Beginnings.", "Arguments.", "Ends.", "Hanging.")
MISSING, OUT, PAGE, POLICY = BEGIN + "test_missing_source", END + "test_ways_out_that_nobody_takes", ARGUMENTS + "test_page", ARGUMENTS + "test_policy"
MUTANTS = [
    # name, file, what is there, what is put in its place, the test that has to notice. "unit: " is a test of supervisor_tests.blood.
    ("a trap keeps the lease", "shim.c", "_exit(int status) {\n    take_back();\n", "_exit(int status) {\n", OUT),
    ("a crash keeps the lease", "shim.c", "    (void)context;\n    take_back();\n", "    (void)context;\n", OUT),
    ("a lease for an old look", "shim.c", "now - began >= limit)", "now - began >= limit + now)", OUT),
    ("a lease after a revocation", "shim.c", " || atomic_load(&over)", "", OUT),
    ("a word from somebody else", "shim.c", "else if (!atomic_compare_exchange_strong(w, &expected, next)) why = 1;", "else { (void)expected; atomic_store(w, next); }",
     END + "test_foreign_word"),
    ("a page that can shrink", "shim.c", "(seals & fixed) != fixed", "fixed == 0", PAGE),
    ("a page in use", "shim.c", "if ((uint32_t)now != 0) {", "if (0) {", PAGE),
    ("the reader outlives the supervisor", "shim.c", "prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || ", "", HANG + "test_killed_meanwhile"),
    ("the reader has the page's descriptor", "shim.c", "if (close_range(line + 1, ~0U, 0) != 0) leave(1);", "", END + "test_what_the_reader_has"),
    ("the reader has the guard's pipes", "shim.c", "dup2(nothing, 0) != 0 || dup2(nothing, 1) != 1 || dup2(nothing, 2) != 2", "0", END + "test_what_the_reader_has"),
    ("a link in the way", "shim.c", "RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS | ", "", MISSING),
    ("something that is no file", "shim.c", "(kind == FOLDER ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode))", "(kind != FOLDER || S_ISDIR(st.st_mode))", MISSING),
    ("a tree without its mark", "shim.c", "memcmp(mark, MARK, sizeof MARK - 1) != 0", "MARK[0] == 0", MISSING),
    ("the input ends unseen", "shim.c", ".fd = ended == STILL ? input : -1", ".fd = input > 0 ? input : -1", END + "test_end_of_input"),
    ("commands on the input", "shim.c", "end_with(INPUT_TALKS)", "end_with(INPUT_ENDED)", END + "test_input_that_talks"),
    ("a signal waits for a read", "shim.c", "if (ended >= SIGNAL) return ENDED;", "", HANG + "test_signal_meanwhile"),
    ("a read without a deadline", "shim.c", "if (passed(deadline)) {", "if (0) {", HANG + "test_driver_that_hangs"),
    ("only the usual signals", "shim.c", "    sigfillset(&ends);\n", "    sigemptyset(&ends);\n    sigaddset(&ends, SIGTERM);\n    sigaddset(&ends, SIGINT);\n",
     END + "test_signals"),
    ("a clock that stops", "shim.c", "now != 0 && until > now", "until > now", OUT),
    ("a stuck reader isn't mentioned", "shim.c", "    return reader_pid;\n", "    return 0;\n", END + "test_reader_that_survives"),

    ("a late read is a wish to end", "files.blood", "if got == LATE {", "if got == LATE && Shim.ended() == 0 {", HANG + "test_end_of_input_meanwhile"),
    ("nobody says what hangs", "files.blood", "    Shim.phase(std.bytes.of_str(name))\n", "", HANG + "test_driver_that_hangs"),

    ("the deadline of this look", "watch.blood", "(if w.opening { began } else { w.began_ns }) + w.stale_ns", "began + w.stale_ns", HANG + "test_driver_that_hangs"),
    ("the time when a look ended", "watch.blood", "Shim.lease_renew(w.began_ns, ", "Shim.lease_renew(Shim.now(), ", HANG + "test_driver_that_hangs_for_a_moment"),
    ("the first line before the first look", "watch.blood", "    let _first = w.look()?\n", "", BEGIN + "test_wrong_from_the_start"),
    ("a source that goes away is only missing", "watch.blood", "if w.opening { Stop.Lacking { what: [why] } } else { Stop.Breach { why } }", "Stop.Lacking { what: [why] }",
     BREACH + "test_source_that_goes_away"),
    ("a sleep", "watch.blood", "if slept > SLEEP_NS || slept < 0 - SLEEP_NS {", "if false {", END + "test_machine_that_slept"),
    ("a new taint", "watch.blood", "if taint != w.taint {", "if false {", BREACH + "test_kernel_log"),
    ("a taint from before", "watch.blood", "if worst_taint(w.taint) is", "if worst_taint(0) is", BEGIN + "test_wrong_from_the_start"),
    ("a die that fell off the bus", "watch.blood", "if std.enc.hex_str(id) != std.enc.hex_str(IDENTITY) {", "if false {", BREACH + "test_readings"),
    ("errors that a device counts", "watch.blood", "if error is .Some(line) {", 'if error is .Some(line) && line == "" {', BREACH + "test_pcie_errors"),
    ("errors that nobody counts", "watch.blood", "if error is .Some(what) {", 'if error is .Some(what) && what == "" {', BREACH + "test_pcie_errors"),
    ("errors that reach the root port", "watch.blood", "if count != 0 {", "if false {", BREACH + "test_pcie_errors"),
    ("an old sample", "watch.blood", ".within(asked, answered, synthetic)", ".within(0, std.u64.MAX, synthetic)", BREACH + "test_a_driver_that_samples"),
    ("a retired page in use", "watch.blood", "if retired_in_use(h) is .Some(why) {", 'if retired_in_use(h) is .Some(why) && why == "" {', BREACH + "test_memory"),
    ("hwmon's guard isn't asked", "watch.blood", "if w.guard.first_fault() is .Some(t) {", 'if w.guard.first_fault() is .Some(t) && t.detail == "" {', BREACH + "test_readings"),
    ("warnings about the switch", "watch.blood", "KernelLog.new(board.devices, ", "KernelLog.new([], ", BREACH + "test_kernel_log"),

    ("errors that the firmware keeps", "board.blood", 's.leads(name, service, "driver", "/bus/pci_express/drivers/aer")?', "", MISSING),
    ("another driver", "board.blood", 's.leads("$name driver", folder, "driver", "/bus/pci/drivers/nouveau")?', "", MISSING),
    ("another module", "board.blood", 's.leads("the module of the driver nouveau", driver, "module", "/module/nouveau")?', "", MISSING),
    ("another build", "board.blood", "if have != want {", "if false {", MISSING),
    ("another vendor", "board.blood", 's.expect("$name vendor", folder, "vendor", "0x10de\\n")?', "", MISSING),
    ("two hwmon devices", "board.blood", "names.len() == 1 && ", "", MISSING),
    ("errors of the switch", "board.blood", "for i in 1..shared {", "for i in 1..2 {", BREACH + "test_pcie_errors"),

    ("a sleep that no clock shows", "log.blood", "if !opening && falls_asleep(r) {", "if false {", BREACH + "test_kernel_log"),
    ("a sleep before the watch", "log.blood", "if !opening && falls_asleep(r) {", "if falls_asleep(r) {", BEGIN + "test_sleep_before_the_watch"),
    ("records that are gone", "log.blood", "if r.number != log.next {", "if false {", "unit: a gap in the log is odd"),
    ("a program that writes BUG", "log.blood", "    if r.facility != 0 { return .None }\n", "", "unit: what in the log ends a watch"),
    ("a containment event", "log.blood", 't.contains("containment event") || ', "", "unit: what in the log ends a watch"),
    ("a warning", "log.blood", "if r.level > 4 {", "if r.level > 3 {", "unit: whose warnings count"),
    ("accepted more than once", "log.blood", "!log.known[i].seen && ", "", "unit: an accepted record counts once"),
    ("accepted during the watch", "log.blood", "    if opening {\n", "    if true {\n", "unit: an accepted record counts once"),

    ("a counter that is missing", "texts.blood", "if lines.len() < names.len() {", "if false {", "unit: an error file in another form"),
    ("only the total counts", "texts.blood", "if count > 0 && found is .None {", "if count > 0 && i + 1 == names.len() {", "unit: every error counter"),
    ("only what can't be corrected", "texts.blood", "if uncorrectable == 0 && correctable == 0 {", "if uncorrectable == 0 {", "unit: a device's own registers"),
    ("registers out of reach", "texts.blood", " || std.bytes.load_u32_le(capability, 0) & 0xffff != ERRORS", "", "unit: a device's own registers"),
    ("registers that only root may read", "texts.blood", "if head.len() != 4 {", "if false {", MISSING),
    ("a number of another form", "texts.blood", "(text.byte(0) != '0' || text.len() == 1)", "true", "unit: an error file in another form"),
    ("ECC that is off", "texts.blood", "if values[2] != 1 {", "if false {", "unit: memory health"),
    ("another abi", "texts.blood", "if values[0] != 1 {", "if false {", "unit: memory health"),
    ("a sample from before the question", "texts.blood", "if asked_ns <= ns && ns <= answered_ns {", "if ns <= answered_ns {", "unit: a sample lies within"),
    ("a kernel that says `now`", "texts.blood", "if synthetic { .Some(asked_ns) } else { .None }", ".Some(asked_ns)", "unit: a sample lies within"),
    ("a device above 1f", "texts.blood", " && s.byte(8) <= '1'", "", "unit: addresses"),
    ("a function above 7", "texts.blood", "s.byte(11) <= '7'", "s.byte(11) <= '9'", "unit: addresses"),
    ("a machine check from before", "texts.blood", '(4, "a machine check")', '(40, "a machine check")', "unit: taint"),
    ("two cards", "texts.blood", "if same < 3 || a.len() != same + 2 || b.len() != same + 2 {", "if same < 3 {", "unit: the way to two dies"),

    ("another policy", "policy.blood", "demand(have == want, ", "demand(true, ", POLICY),
    ("a policy without ECC", "policy.blood", "demand(p.guard.require_ecc, ", "demand(true, ", POLICY),
    ("a policy without a cap", "policy.blood", "demand(p.guard.require_enforced_cap, ", "demand(true, ", POLICY),
    ("a breach that somebody accepts", "policy.blood", "demand(!always_wrong(", "demand(true || !always_wrong(", POLICY),
    ("looser limits", "policy.blood", "hwmon.InputError { detail } => fail Stop.Unusable { why: \"the policy's guard, $detail\" }", "hwmon.InputError { .. } => {}", POLICY),
    ("a second look that is always late", "policy.blood", "demand(p.guard.stale_ms >= STALE_MS_MIN, ", "demand(true, ", POLICY),

    ("a tree for live", "main.blood", "demand(mode != .Live || root is .None, ", "demand(true, ", ARGUMENTS + "test_command_line"),
    ("the dies the other way round", "main.blood", " && dies[0] < dies[1]", "", ARGUMENTS + "test_command_line"),
    ("a synthetic board that says live", "main.blood", 'if synthetic { "synthetic" } else { "live" }', '"live"', HEALTHY + "test_first_line_and_leases"),
    ("the reader inherits the page", "main.blood", "    let failed = Shim.begin(", "    let _early = Shim.lease_open(page)\n    let failed = Shim.begin(", END + "test_what_the_reader_has"),
    ("a reason that the guard cuts off", "main.blood", "const REASON_BYTES: u64 = 380", "const REASON_BYTES: u64 = 3800", BEGIN + "test_long_reason"),
]


def run(command, cwd, seconds=120):
    try:
        done = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return 124, f"it took longer than {seconds} s"
    return done.returncode, done.stdout


def attempt(test):
    """Whether the test passes, None if it can't be built or run, and what was printed."""
    if test.startswith("unit: "):
        code, text = run(["blood", "test", "--engine", "native", "--dev", "-k", test[6:]], WORK / "supervisor")
        row = re.search(r"executed=(\d+) passed=\d+ failed=(\d+) skipped=0 refused=0", text)
        return (code == 0 if row and int(row[1]) and (code == 0) == (row[2] == "0") else None), text
    entries = [("supervisor.main", "k80-supervisor")] + [("ways_out.main", "ways-out")] * (test == OUT)
    for entry, out in entries:
        code, text = run(["blood", "build", "--dev", entry, "-o", f"./{out}"], WORK)
        if code:
            return None, text
    code, text = run([sys.executable, "-uB", "-m", "unittest", f"test_supervisor.{test}"], WORK / "tests")
    ran = re.search(r"^Ran 1 test ", text, re.M) and "Failed to load" not in text and "_FailedTest" not in text
    return (code == 0 if ran else None), text


def main(words):
    began = time.monotonic()
    chosen = [row for row in MUTANTS if not words or any(w in row[0] for w in words)]
    # A test that fails anyway would notice everything.
    for test in dict.fromkeys(row[4] for row in chosen):
        good, text = attempt(test)
        if not good:
            sys.exit(f"{test} fails without a mistake:\n{text[-3000:]}")
    missed = 0
    for name, file, there, instead, test in chosen:
        path = WORK / "supervisor" / file
        text = path.read_text()
        assert text.count(there) == 1, (name, text.count(there))
        path.write_text(text.replace(there, instead))
        try:
            since = time.monotonic()
            good, said = attempt(test)
        finally:
            path.write_text(text)
        missed += good is not False
        print(f"{'noticed' if good is False else 'MISSED ' if good else 'BROKEN '}  {name}: {test}, {time.monotonic() - since:.1f} s", flush=True)
        if good is not False:
            print(said[-1500:], flush=True)
    print(f"{len(chosen) - missed} of {len(chosen)} planted mistakes were noticed in {time.monotonic() - began:.0f} s")
    return 1 if missed or not chosen else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
