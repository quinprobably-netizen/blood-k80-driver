"""Compares the `decode` program with the K80 engine's CPU code and with oracle.py, on small models with random weights.

usage: check.py DECODE EMPTY_DIR
"""
import hashlib
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import oracle
import reference

# FP32 sums in another order differ by a few 1e-6 here. An error in a formula, a sign or an order gives 1e-3 and more.
NEAR = 5e-5
CONTEXT = 80


def decode(program, *args, status=0):
    p = subprocess.run([program, *map(str, args)], capture_output=True)
    assert p.returncode == status, f"{args}: exit {p.returncode}, {p.stderr.decode()}"
    assert status == 0 or not p.stdout, f"{args}: refused, but wrote {len(p.stdout)} bytes"
    return p.stdout


def model(program, root, seed, formats):
    root.mkdir()
    decode(program, "fixture", root, seed, *formats)
    return root / "config.json", root / "index", root


def compare(name, got, want, names):
    """The largest distance. The best token after each run has to be the same."""
    worst = 0.0
    for (piece, a), (_, b) in zip(oracle.pieces(got, names), oracle.pieces(want, names), strict=True):
        d = oracle.distance(a, b)
        assert d < NEAR, f"{name}, {piece}: {d:.1e}"
        assert not piece.startswith("scores") or a.index(max(a)) == b.index(max(b)), f"{name}, {piece}: another best token"
        worst = max(worst, d)
    return worst


def three_ways(program, engine, root, seed, formats, runs):
    files = model(program, root, seed, formats)
    tokens = [int(t) for r in runs for t in r.split(",")]
    ends, n = [], 0
    for r in runs:
        n += r.count(",") + 1
        ends.append(n - 1)
    exact = oracle.fixture(root)
    names = oracle.flatten(*exact.run(tokens), ends)
    truth = struct.pack(f"<{sum(len(x) for _, x in names)}f", *(v for _, x in names for v in x))
    assert exact.closest > 1e-4, f"something was chosen by {exact.closest:.1e} only. Take other tokens"
    ours = decode(program, "trace", *files, *runs)
    theirs = subprocess.run([engine, root, root / "index", *runs], capture_output=True, check=True).stdout
    used = Counter(exact.w.entries[k][3] for k in exact.w.known if exact.w.entries[k][0] == "P")
    print(f"seed {seed}, {len(tokens)} tokens in {len(runs)} runs, {exact.ties} ties, matrices used by words a tile {dict(sorted(used.items(), key=lambda x: int(x[0])))}")
    print(f"  decode and the K80 engine {compare('K80 engine', ours, theirs, names):.1e}, decode and the oracle {compare('oracle', ours, truth, names):.1e}")
    # One by one: the same bits in every score and in what is remembered.
    single = decode(program, "trace", *files, *tokens)
    kept = sum(4 * len(x) for n, x in names if n.startswith("layer"))
    vocabulary = 4 * len(names[0][1])
    assert single[-kept:] == ours[-kept:]
    for i, end in enumerate(ends):
        assert single[end * vocabulary:(end + 1) * vocabulary] == ours[i * vocabulary:(i + 1) * vocabulary]
    return files, exact


def long_text(program, engine, files):
    """More tokens in one run than a group has, up to a full context. Too long for the oracle."""
    text = [(37 * i + 5) % 256 for i in range(CONTEXT)]
    runs = [",".join(map(str, text[:70])), ",".join(map(str, text[70:79])), str(text[79])]
    ours = decode(program, "trace", *files, *runs)
    theirs = subprocess.run([engine, files[2], files[1], *runs], capture_output=True, check=True).stdout
    assert len(ours) == len(theirs)
    a, b = (struct.unpack(f"<{len(x) // 4}f", x) for x in (ours, theirs))
    names = [(f"scores after run {i + 1}", a[256 * i:256 * (i + 1)]) for i in range(3)] + [("everything remembered", a[768:])]
    print(f"a full context of {CONTEXT}, 70 tokens at once: decode and the K80 engine {compare('long text', ours, theirs, names):.1e}")


class Server:
    def __init__(self, program, files):
        self.p = subprocess.Popen([program, "serve", *map(str, files)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.p.stdout.readline() == "READY cpu 128\n"

    def ask(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().rstrip("\n")

    def top(self, line, exact, text):
        """Asks for scores and compares the 20 best with those of the oracle after `text`."""
        words = self.ask(line).split()
        assert words[0] == "TOP" and int(words[1]) == len(text), words
        scores = exact.run(text)[0][-1]
        want = sorted(range(len(scores)), key=lambda i: -scores[i])[:20]
        assert [int(t) for t in words[5::2]] == want
        assert all(abs(float(s) - scores[t]) < 1e-4 for t, s in zip(want, words[6::2], strict=True))
        return words[5:]

    def close(self):
        out, _ = self.p.communicate("QUIT\n")
        assert self.p.returncode == 0 and not out


def sessions(program, files, exact):
    s = Server(program, files)
    assert s.ask("GENERATE 1 0 1 1").startswith("TOKENS ERROR no scores")
    first = s.top("PROMPT 5 9 200", exact, [5, 9, 200])
    for wrong in ("STEP 256", "STEP", "MORE 1 -2", "PROMPT 7 9999999999", "PUSH x", "STEP" + 78 * " 1", "TELL 5", "", "GENERATE 1 3.0 1 1", "GENERATE 1 1 1 -4"):
        assert "ERROR" in s.ask(wrong), wrong
    s.top("STEP 7", exact, [5, 9, 200, 7])
    text = [5, 9, 200, 7]
    for seed, temperature, top_p, count in ((42, 0.8, 0.95, 6), (43, 1.5, 1, 6), (44, 0, 1, 3)):
        words = s.ask(f"GENERATE {count} {temperature} {top_p} {seed}").split()
        got = [int(t) for t in words[1:]]
        assert words[0] == "TOKENS" and len(got) == count, words
        scores, numbers = exact.run(text + got)[0], oracle.Random(seed)
        want = [oracle.choose(scores[len(text) + i - 1], numbers, temperature, top_p) for i in range(count)]
        assert got == want, f"{got} and not {want}"
        text += got
    # A stop token ends the text and is not part of it.
    likely = max(range(256), key=exact.run(text)[0][-1].__getitem__)
    assert s.ask(f"GENERATE 4 0 1 1 {likely}") == "TOKENS"
    assert s.ask("CLEAR") == "CLEARED"
    assert s.top("STEP 5 9 200", exact, [5, 9, 200]) == first
    assert s.ask("FIRST 1 2").startswith("OK 2 ")
    assert s.ask("PUSH 3").startswith("OK 3 ")
    assert s.ask("GENERATE 1 0 1 1").startswith("TOKENS ERROR no scores")
    s.top("STEP 4", exact, [1, 2, 3, 4])
    s.close()
    print(f"serve: 5 sets of best tokens, {len(text) - 4} chosen tokens and a stop as the oracle has them, 12 lines that had to fail")


def refusals(program, files, work):
    config, index, root = files
    decode(program, status=2)
    decode(program, "trace", *files, "5,256", status=2)
    decode(program, "trace", *files, "5", "5,,6", status=2)
    decode(program, "trace", *files, ",".join(["1"] * (CONTEXT + 1)), status=2)
    decode(program, "check", index, config, status=2)
    decode(program, "check", work / "nothing", index, status=2)
    # A file that is one byte short, and one that is missing.
    broken = work / "broken"
    broken.mkdir()
    for n in (1, 3, 4):
        name = f"model-{n:05d}-of-00010.safetensors"
        (broken / name).write_bytes((root / name).read_bytes()[: -1 if n == 3 else None])
    decode(program, "trace", config, index, broken, "5", status=2)
    (broken / "model-00003-of-00010.safetensors").unlink()
    decode(program, "trace", config, index, broken, "5", status=2)
    print("refusals: 8, each with exit 2 and nothing on standard output")


def main():
    program, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    assert not any(work.iterdir()), "the folder has to be empty"
    for line in (reference.HERE / "reference" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((reference.HERE / "reference" / name).read_bytes()).hexdigest() == digest, name
    engine = reference.build(work / "engine")
    every = tuple(oracle.FORMATS)
    files, exact = three_ways(program, engine, work / "all", 7, every, ["5,9,200", "7", "7,31,99,250,0,128", "1", "2", "3"])
    three_ways(program, engine, work / "three", 1, (16, 32, 48), ["5", "9", "200,7,7,31", "99,250,0,128"])
    three_ways(program, engine, work / "six", 23, (12, 14, 20, 36, 40, 44), ["250,250,250,250", "1,2,3,4,5,6,7,8", "9", "250"])
    long_text(program, engine, files)
    sessions(program, files, exact)
    refusals(program, files, work)
    print("all as expected")


if __name__ == "__main__":
    main()
