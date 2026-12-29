"""Plants one mistake at a time in ../decode/parity.blood and sees that a test of parity_tests.blood notices.

usage: check.sh --mutants. It runs this in a private copy, as every mistake is written into the source.

Exit 0 only if all of them are caught. One that doesn't compile counts as missed. The line of `power_above` for 0 is not
among them: without it the step of an input that is all zeros is another one, and no number changes.
"""
import re
import subprocess
import sys
from pathlib import Path

SOURCE = Path("decode/parity.blood")
MUTANTS = [
    # The step.
    ("no room for rounding to steps", "(STEPS - most * turned.len().to_f64() / 2.0)", "STEPS"),
    ("steps half as large", "    let each = step(turned, most)\n", "    let each = step(turned, most) / 2.0\n"),
    ("steps twice as large", "    let each = step(turned, most)\n", "    let each = step(turned, most) * 2.0\n"),
    ("a power of two below", "((x.to_bits() >> 52) + 1) << 52", "(x.to_bits() >> 52) << 52"),
    ("only numbers above 0 count", "std.f64.max(up, down)", "up"),
    ("only numbers below 0 count", "std.f64.max(up, down)", "down"),
    ("both signs count together", "std.f64.max(up, down)", "(up + down)"),
    ("the centre for the largest level", "2.0 * PACKINGS[f.code].centre", "PACKINGS[f.code].centre"),
    ("twice the largest level", "2.0 * PACKINGS[f.code].centre", "4.0 * PACKINGS[f.code].centre"),
    # The parts.
    ("towards zero", "std.f64.round_ties_even(v.to_f64() / each)", "std.f64.trunc(v.to_f64() / each)"),
    ("no low part", "[turned[i] - high[i] for i in 0..x.len()]", "[turned[i] - turned[i] for i in 0..x.len()]"),
    ("the low part of the input as it came", "[turned[i] - high[i] for i in 0..x.len()]", "[x[i] - high[i] for i in 0..x.len()]"),
    ("no input signs", "let turned = [signed(x[i], signs, i) for i in 0..x.len()]", "let turned = [x[i] for i in 0..x.len()]"),
    ("only the first 128 turned", "for b in 0..(x.len() / 128) { transform(", "for b in 0..1 { transform("),
    # What the kernel finds in the scratch.
    ("factors one place on", "std.f32.from_bits(PLACES[i % 4])", "std.f32.from_bits(PLACES[(i + 1) % 4])"),
    ("one wrong factor", "[0x5f800000, 0x5b800000, 0x57800000, 0x5f800000]", "[0x5f800000, 0x5b800000, 0x57800000, 0x5b800000]"),
    ("sums in FP32", "{ sum += x.to_f64() }", "{ sum = (sum.to_f32() + x).to_f64() }"),
    ("no sums", "        out.push(sum.to_f32().to_bits())\n", "        out.push(if sum == sum { 0 } else { 1 })\n"),
    # Which call gets what.
    ("parts of another input", "r.input == c.input && r.most", "r.most"),
    ("parts for other levels", "r.most == most && ", ""),
    ("parts for other signs", " && std.slice.eq(w.input_signs(r.matrix), signs)", ""),
    ("the high part twice", "input: 2 * place + i", "input: 2 * place + i * 0"),
    ("the parts of the first input for all", "input: 2 * place + i", "input: i"),
    ("answers of the first call for all", "[added(got[2 * i], got[2 * i + 1])", "[added(got[0 * i], got[0 * i + 1])"),
    ("the high answer alone", "(high[r].to_f64() + low[r].to_f64()).to_f32()", "high[r]"),
    ("the low answer taken off", "(high[r].to_f64() + low[r].to_f64()).to_f32()", "(high[r].to_f64() - low[r].to_f64()).to_f32()"),
    # What is refused, and what the model asks for.
    ("too many or too few answers", "    if got.len() != parts.calls.len() { return [] }\n", ""),
    ("answers of two lengths", "    if high.len() != low.len() { return [] }\n", ""),
    ("a matrix that isn't there", "        if c.matrix >= w.index.tensors.len() || c.input >= stage.inputs.len() { fail .Refused }\n", ""),
    ("an input of another length", "stage.inputs[c.input].len() != t.inputs || ", ""),
    ("the host in its own arithmetic", "    m.arithmetic = .Original\n", ""),
    ("projections as a whole", "    m.parity = true\n", ""),
    ("whole projections after a refusal", "if m.parity { in_parts(w, stage)? }",
     "if m.parity { in_parts(w, stage) catch { Fault.Refused => Projector.run(stage)?, Fault.Lost => fail .Lost } }"),
    ("whole projections after any failure", "if m.parity { in_parts(w, stage)? }", "if m.parity { in_parts(w, stage) catch { _ => Projector.run(stage)? } }"),
]


def blood(*command):
    p = subprocess.run(["blood", *command], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def tests():
    return blood("test", "decode/parity_tests.blood", "--release", "--timeout", "180")


def main():
    text = SOURCE.read_text()
    for name, old, _ in MUTANTS:
        assert text.count(old) == 1, f"{name}: this stands in the source {text.count(old)} times"
    status, said = tests()
    assert status == 0, f"the tests fail without a mistake:\n{said[-2000:]}"
    missed = []
    for name, old, new in MUTANTS:
        SOURCE.write_text(text.replace(old, new))
        status, said = blood("check")
        if status:
            missed.append(name)
            print(f"{name}: does not compile\n{said[:700]}")
            continue
        status, said = tests()
        failed = re.findall(r"^decode\.(.+?) \(depth", said, re.M)
        if not status or not failed:
            missed.append(name)
        print(f"{name}: {len(failed)} failed" + (f", first: {failed[0]}" if failed else ""))
    SOURCE.write_text(text)
    if missed:
        sys.exit(f"{len(missed)} of {len(MUTANTS)} planted mistakes were missed: " + ", ".join(missed))
    print(f"{len(MUTANTS)} planted mistakes, all caught")


if __name__ == "__main__":
    main()
