"""Runs in box.sh on the private copy that check.sh made. See there."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUN, CODES, PLANNER = "execute/run.blood", "planner/codes.blood", "planner/main.blood"
TESTS = 42

# One mistake each: what stands in run.blood, once, and what takes its place. A test has to fail, not the compiler.
MUTANTS = {
    "no patience": ("if patience == 0 { fail .Request }", ""),
    "sizes cut to 32 bits": ("rows > fitq37.MOST_ROWS || inputs > fitq37.MOST_INPUTS || ", ""),
    "number 0": ("first == 0 || ", ""),
    "last number": (" || first == std.u32.MAX", ""),
    "nothing read back": ("!= w.bytes { fail .NotWritten(w.slot) }", "!= w.bytes && patience == 0 { fail .NotWritten(w.slot) }"),
    "one number for both fences": ("if s is .Input { first } else { first + 1 })?", "first)?"),
    "waits for the first number twice": ("f.submit(.Project, f.first + 1)?", "f.submit(.Project, f.first)?"),
    "old fence": ("if fence(d, slots, at.fence)? != 0 {", "if fence(d, slots, at.fence)? != 0 && slots.is_empty() {"),
    "fence before kernel": ("""        let over = idle(d, slots, t.s)?
        let seen = fence(d, slots, place(t.s).fence)?
""", """        let seen = fence(d, slots, place(t.s).fence)?
        let over = idle(d, slots, t.s)?
"""),
    "kernel still busy": ("        t.number = 0\n        t.left = patience\n", "        return true\n"),
    "one patience for both waits": ("        t.left = patience\n", ""),
    "foreign number": ("if seen != 0 { fail .Foreign(t.s, seen) }", ""),
    "given up": ("if over { fail .GivenUp(t.s) }", ""),
    "no scratch check": ("for v in 0..f.vectors { judge(bytes, .Input, v * each, f.inputs + f.inputs / 128, each)? }", ""),
    "sums not checked": ("v * each, f.inputs + f.inputs / 128, each)?", "v * each, f.inputs, f.inputs)?"),
    "nothing behind the sums": ("v * each, f.inputs + f.inputs / 128, each)?", "v * each, f.inputs + f.inputs / 128, f.inputs + f.inputs / 128)?"),
    "second scratch not checked": ("for v in 0..f.vectors { judge(", "for v in 0u64..1 { judge("),
    "second scratch keeps the last run's": ("unwritten(vectors * (inputs + 128))", "unwritten(inputs + 128)"),
    "second y keeps the last run's": ("unwritten(y_words(vectors * rows, slots[Y]))", "unwritten(rows)"),
    "y of the first alone": ("let rows = f.vectors * f.rows", "let rows = f.rows"),
    "the program for one": ("cache.codes.program(kernel, vectors, order)", "cache.codes.program(kernel, 1, order)"),
    "the program for the other order": ("cache.codes.program(kernel, vectors, order)", "cache.codes.program(kernel, vectors, .Card)"),
    "no health after the first": ("            f.ask(.Input)?\n            f.at = .InputHealth", "            f.submit(.Project, f.first + 1)?\n            f.at = .Project"),
    "one health question at the end": ("            f.ask(.Project)?\n            f.at = .LastHealth", "            f.at = .Down\n            return .Done"),
    "health not waited for": ("if !f.turn.look(", "if !(f.at is .InputHealth | .ProjectHealth | .LastHealth) && !f.turn.look("),
    "health not waited for in healthy": ("    ask(d, s)?\n    wait(d, slots, Turn.new(s, 0, patience), patience)?\n", "    ask(d, s)?\n"),
    "begins twice": ("if f.at != .Staged { fail .Request }", ""),
    "polls before it begins": ("if f.at == .Staged { fail .Request }", ""),
    "gives y too early": ("if f.at != .Down { fail .Request }", ""),
    "looks again when it is over": ("if f.at == .Down { return .Done }", ""),
    "goes on after a trouble": ("    f.lost = .Some(why)\n", ""),
    "the wrong stage is damaged": (".Damaged(if kernel is .Input { .Input } else { .Project })", ".Damaged(if kernel is .Input { .Project } else { .Input })"),
    "fault passes for clean": ("if !(health is .Clean) { fail .Faulted(s) }", ""),
    "hole in the output": ("else if word == queue.UNWRITTEN {", "else if word == queue.UNWRITTEN && all == 0 {"),
    "not a number": ("else if word & 0x7f800000 == 0x7f800000 {", "else if word & 0x7f800000 == 0x7f800000 && all == 0 {"),
    "overrun": ("if word != queue.UNWRITTEN { fail .Overrun(s, i) }", ""),
    "nothing behind y": ("std.num.min(rows + 128, y.buffer.bytes / 4)", "rows"),
    "guard past the buffer": ("std.num.min(rows + 128, y.buffer.bytes / 4)", "rows + 128"),
    "other fence": ("fence: block(slots[at.fence])", "fence: block(slots[other.fence])"),
    "other code": ("..block(slots[at.code])", "..block(slots[other.code])"),
    "other descriptor": ("writes.push(Write { slot: at.descriptor,", "writes.push(Write { slot: place(.Input).descriptor,"),
    "code without its tail": ("for _ in 0..CODE_TAIL { code.push(0) }", ""),
    "half a page": ("b.bytes % queue.PAGE != 0", "false"),
    "no buffer": ("b.handle == 0 || ", ""),
    "misaligned": ("if m.at % queue.PAGE != 0 { fail .Slot(i, .Misaligned) }", ""),
    "kernel's addresses": (" || m.at >= queue.KERNEL_AT || b.bytes > queue.KERNEL_AT - m.at", ""),
    "stack anywhere": ("i == STACK && !(b.place is .Video) || ", ""),
    "output on the card": (" || i != STACK && i >= Y && !(b.place is .System)", ""),
    "same handle": ("b.handle == o.handle || ", ""),
    "same name": ("b.name == o.name || ", ""),
    "same window": ("|| window ||", "||"),
    "same page": (" || m.at < e.at + o.bytes && e.at < m.at + b.bytes", ""),
    "half a mask": ("if may_miss(i, decoder) && absent(m) { continue }", "if may_miss(i, decoder) && b.handle == 0 { continue }"),
    "old data stays in the cache": ("4 * word).to_u64() != want {", "4 * word).to_u64() != want && word != 7 {"),
    "any descriptor": (" && fits(record[..256], registers, blocks, bank_at)", ""),
    "any constants": (" && record[256..768] == bank", ""),
    "any launch words": (" && record[768..] == commands[LAUNCH_AT..LAUNCH_AT + 24]", ""),
    "smaller stack": ("const STACK_EACH: u64 = 0x20000", "const STACK_EACH: u64 = 0x10000"),
    "decoder may leave nothing out": (" || decoder && (i == 2 || i == 3)", ""),
    "decoder's arrays on the card": ("if decoder && i < 2 && !(b.place is .System) && !(i == 0 && b.place is .Visible) { fail .Slot(i, .WrongPlace) }", ""),
    "visible window cannot alias": ("&& !(b.place is .Video) && !(o.place is .Video)", "&& b.place is .System && o.place is .System"),
    # A run without the input transform.
    "turned: written over by the input stage": ("if from is .Project { writes.retain { w => !place(.Input).has(w.slot) } }", ""),
    "turned: only the scratch is spared": ("!place(.Input).has(w.slot)", "w.slot != SCRATCH"),
    "turned: the scratch is not spared": (" || slot == p.out", ""),
    "turned: starts with the input stage": ("if f.from is .Input { (f.first, Leg.Input) } else { (f.first + 1, Leg.Project) }", "(f.first, Leg.Input)"),
    "turned: submits the input stage": ("f.submit(f.from, number)", "f.submit(.Input, number)"),
    "turned: the other number": ("(f.first + 1, Leg.Project)", "(f.first, Leg.Project)"),
    "turned: waits for the input stage": ("(f.first + 1, Leg.Project)", "(f.first + 1, Leg.Input)"),
    "turned: any number of vectors": ("if vectors != 1 && vectors != 2 { fail .Request }", ""),
    "turned: one vector for two": (".Project, format, rows, inputs, vectors, slots", ".Project, format, rows, inputs, 1, slots"),
}
# The same for the planner.
MORE = {
    "a changed program passes": (CODES, "if sealed(kernel, vectors, order, c.kept[i].registers, c.kept[i].code) != c.kept[i].seal { fail .Damaged(kernel) }", ""),
    "a changed program is resealed": (CODES, "!= c.kept[i].seal { fail .Damaged(kernel) }",
                                      "!= c.kept[i].seal { c.kept[i].seal = sealed(kernel, vectors, order, c.kept[i].registers, c.kept[i].code) }"),
    "seal without the kernel": (CODES, "${kernel.name()} $vectors ${order_tag(order)} $registers ", "$vectors ${order_tag(order)} $registers "),
    "seal without the vectors": (CODES, "${kernel.name()} $vectors ${order_tag(order)} $registers ", "${kernel.name()} ${order_tag(order)} $registers "),
    "seal without the order": (CODES, "${kernel.name()} $vectors ${order_tag(order)} $registers ", "${kernel.name()} $vectors $registers "),
    "seal without the registers": (CODES, "${kernel.name()} $vectors ${order_tag(order)} $registers ", "${kernel.name()} $vectors ${order_tag(order)} "),
    "seal without the code": (CODES, "    hash.update(code)\n", ""),
    "a changed kernel goes unnoticed": (CODES, " || c.kept[i].kernel != kernel", ""),
    "a changed number of vectors goes unnoticed": (CODES, " || c.kept[i].vectors != vectors", ""),
    "a changed order goes unnoticed": (CODES, " || c.kept[i].order != order", ""),
    "a lost slot compiles again": (CODES, "for p in c.kept { if p.kernel == kernel && p.vectors == vectors && p.order == order { fail .Damaged(kernel) } }", ""),
    "a lost slot whenever the other is there": (CODES, "p.kernel == kernel && p.vectors == vectors && p.order == order", "p.kernel == kernel"),
    "compiles every time": (CODES, "    let i = c.slots[key] ?? c.kept.len()\n", """    let i = c.slots[key] ?? c.kept.len()
    if i < c.kept.len() {
        let fresh = try { if order == .Compat { fitq37.build_compat(kernel, vectors)? } else if vectors == 2 { fitq37.build_pair(kernel)? } else { fitq37.build(kernel)? } } catch { why => fail .Compiler(why) }
        if fresh.bytes().into_vec() == c.kept[i].code { c.kept[i].registers = fresh.registers }
    }
"""),
    "one slot for one and two": (CODES, "at + (vectors - 1) * fitq37.ALL.len() + (if order == .Compat { 2 * fitq37.ALL.len() } else { 0 })", "at + (if order == .Compat { 2 * fitq37.ALL.len() } else { 0 })"),
    "one slot for card and compat": (CODES, "+ (if order == .Compat { 2 * fitq37.ALL.len() } else { 0 })", ""),
    "any number of vectors": (CODES, "if vectors != 1 && vectors != 2 { fail .Compiler(.Name) }", ""),
    "compiles for one": (CODES, "else if vectors == 2 { fitq37.build_pair(kernel)? }", "else if false { fitq37.build_pair(kernel)? }"),
    "room for one": (PLANNER, "for i in 5..8 { sizes[i] *= vectors }", ""),
    "scratch for one": (PLANNER, "for i in 5..8 {", "for i in 5..7 {"),
    "no marker for two": (PLANNER, "if vectors == 2 { bank.put_u32_le(0x18c, 2) }", ""),
    "the marker for one as well": (PLANNER, "if vectors == 2 { bank.put_u32_le(0x18c, 2) }", "bank.put_u32_le(0x18c, 2)"),
    "twice the blocks": (PLANNER, "rows / 128, bank, spans[12]", "vectors * rows / 128, bank, spans[12]"),
    "the projection's program twice": (PLANNER, "append_launch(mut out, rotate,", "append_launch(mut out, project,"),
    "the input's program twice": (PLANNER, "append_launch(mut out, project,", "append_launch(mut out, rotate,"),
    "code without room for the tail": (PLANNER, "rotate.code.len() + 256", "rotate.code.len()"),
}


def stop(why):
    print(f"FAILED: {why}", file=sys.stderr)
    sys.exit(1)


def run(*args):
    r = subprocess.run(args, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    return r.returncode, r.stdout


def tests(*args):
    """Executed, passed, failed, and the text."""
    _, out = run("blood", "test", "planner", "execute", *args)
    seen = re.search(r"executed=(\d+) passed=(\d+) failed=(\d+) skipped=0 refused=0", out)
    return (*map(int, seen.groups()), out) if seen else (0, 0, 0, out)


def mutants():
    all = {**{name: (RUN, *change) for name, change in MUTANTS.items()}, **MORE}
    good = {file: (HERE / file).read_text() for file in (RUN, CODES, PLANNER)}
    for name, (file, old, _) in all.items():
        if good[file].count(old) != 1:
            stop(f"{name}: {good[file].count(old)} places in {file}")
    missed = []
    for name, (file, old, new) in all.items():
        (HERE / file).write_text(good[file].replace(old, new))
        executed, _, failed, out = tests()
        (HERE / file).write_text(good[file])
        if executed != TESTS:
            stop(f"{name}: did not run\n{out[-3000:]}")
        first = re.search(r"^(?:execute|planner)\.(.*) \(depth", out, re.M)
        print(f"{name}: {f'{failed} failed, first: {first[1]}' if failed else 'NOT NOTICED'}", flush=True)
        if not failed:
            missed.append(name)
    if missed:
        stop(f"not noticed: {', '.join(missed)}")
    print(f"mutants: all {len(all)} noticed")


def main():
    mode = sys.argv[1:]
    if mode not in ([], ["--release"], ["--mutants"]):
        stop("usage: check.sh [--release | --mutants]")
    code, out = run("blood", "check")
    if code or "ok: check" not in out:
        stop(out[-5000:])
    _, out = run("blood", "lint")
    # run.blood calls it. Lint counts only what an entry reaches, and the one entry here is the planner's own.
    known = "planner.Codes.program: warning lint[unwired_export]"
    ours = [line for line in out.splitlines() if ("execute" in line or "planner" in line) and not line.startswith(known)]
    if ours:
        stop("lint: " + "\n".join(ours))
    print("blood check: ok, blood lint: nothing new in execute and planner")
    if mode == ["--mutants"]:
        return mutants()
    executed, passed, failed, out = tests(*(["--release"] if mode else []))
    if (executed, passed, failed) != (TESTS, TESTS, 0):
        stop(out[-5000:])
    print(f"tests{' (release)' if mode else ''}: {passed} of {executed} passed")


main()
