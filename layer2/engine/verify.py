"""Offline integration at the stdin / device / stdout boundary of the real worker."""
from pathlib import Path
from collections import Counter
import json
import os
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_vectors import DIGESTS, error, vectors
from simulator import device
import oracle
import jobs

LEFT, RIGHT, FLAG = "/fake/nouveau", "/fake/peer", "--on-the-spare-k80"
MODES = ["--video-weights", "--video-kv", "--fuse-pairs"]
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), "
                    rb"channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")


def insist(ok, *why):
    if not ok:
        raise AssertionError(why)


def counts(result):
    match = REPORT.search(result.stderr)
    insist(match, result.args, result.returncode, result.stderr)
    return tuple(map(int, match.groups()))


def payload(code, dual=True, frames=1):
    parts = list(vectors(code))[:1 + int(dual)]
    a = parts[0][1]
    header = struct.pack("<5I", a.rows, parts[-1][1].rows if dual else 0, a.inputs, int(a.mask is not None), frames)
    blob = bytearray(header + jobs.pack(a.input_signs))
    expected = []
    for _, job, y in parts:
        insist(job.input_signs == a.input_signs and job.x == a.x, code)
        blob += jobs.pack(job.streams) + jobs.pack(job.row_scales) + jobs.pack(job.output_signs) + (job.mask or b"")
        expected.extend(y)
    for i in range(frames):
        blob += jobs.pack([w ^ (0x80000000 if i % 2 else 0) for w in a.x])
    args = ["./fake", "pair", LEFT, RIGHT, code, FLAG] if dual else ["./fake", "project", LEFT, code, FLAG]
    return args, bytes(blob), expected


def run(args, data, status, timeout=30, **env):
    r = device.run(args, data, env={"FAKE_DRM_REPORT": "1", **env}, timeout=timeout)
    insist(r.returncode == status and (status == 0 or not r.stdout), r.args, env, r.returncode, len(r.stdout), r.stderr)
    insist(not r.unfired, env, r.unfired, r.stderr)
    seen = counts(r)
    insist(seen[1:3] == (0, 0), seen, r.stderr)
    if status == 0:
        insist(not any(seen[4:]), seen, r.stderr)
    if status == 2:
        insist(not any(seen), seen, r.stderr)
    return r


def refuse():
    args, data, _ = payload("fq4")
    for bad in (args[:-1], args[:3] + [LEFT] + args[4:], args[:-2] + ["fq1", FLAG],
                ["./fake", "project", LEFT, "fq4", FLAG]):
        run(bad, data, 2)
    for bad in (b"", data[:19], data[:-1], data + b"!", data[:-4] + struct.pack("<I", 0x7fc00001)):
        run(args, bad, 2)
    for at, value in [(0, 0), (0, 127), (0, 0xffffffff), (1, 0), (2, 0), (2, 16512),
                      (3, 2), (4, 0), (4, 1025), (4, 0xffffffff)]:
        run(args, data[:at*4] + struct.pack("<I", value) + data[at*4+4:], 2)
    scales = 20 + 128//8 + 8*8*128
    run(args, data[:scales] + struct.pack("<I", 0x7f800000) + data[scales+4:], 2)
    run(args[:3] + ["/fake/alias"] + args[4:], data, 1)
    print("admission: 20 malformed requests, zero device calls; two different names for one device refused")

    for option in [*MODES, "--copy-engine", "--parity", "--exact"]:
        run(["./fake", option, *args[1:]], data, 2)
    trace = ["trace", LEFT, RIGHT, "config", "index", "root", "7", FLAG]
    run(["./fake", "--copy-engine", *trace], b"", 2)
    for bad in (trace[:-1], [*trace, FLAG], ["--unknown", *trace], ["--video-kv", *trace],
                ["--exact", "--parity", *trace], ["--parity", "--exact", *trace], ["--exact", "--exact", *trace]):
        run(["./fake", *MODES, *bad], b"", 2)
    run(["./fake", *MODES, "serve", LEFT, RIGHT, "config", "index", "root", FLAG], b"", 2)
    print("model modes: no diagnostic flags, repeated options, bad acknowledgement or unleased service")


def equivalent(code, dual, frames):
    args, data, expected = payload(code, dual, frames)
    result = run(args, data, 0)
    want = 2 * frames * (2 if dual else 1)
    insist(len(result.launches) == counts(result)[3] == want, result.stderr, result.launches)
    for i, launch in enumerate(result.launches):
        insist(launch["die"] == (i // 2 % (1+int(dual))) and launch["kind"] == ("input", "project")[i%2], launch)
    # Reuse the same sealed buffer and scratch, not just the same answer.
    for side in range(1 + int(dual)):
        seen = [i["arguments"] for i in result.launches if i["die"] == side]
        insist(all(v == seen[0] for v in seen), code, seen)
    words = jobs.unpack(result.stdout)
    insist(len(words) == frames * len(expected), len(words))
    for frame in range(frames):
        part = words[frame*len(expected):(frame+1)*len(expected)]
        if frame % 2:
            part = [v ^ 0x80000000 for v in part]
        start = 0
        for side, job, y in list(vectors(code))[:1+int(dual)]:
            relative = error(part[start:start+len(y)], y)
            insist(relative <= 1e-4, code, side, frame, relative)
            start += len(y)
    return result


def faults():
    args, data, _ = payload("fq4", frames=2)
    calls = counts(equivalent("fq4", True, 2))[0]
    for fault in ("0:partial:128", "1:partial:127", "1:after:y:0:0", "1:before:bank:320:0",
                  "2:fault", "6:partial:0", "7:after:y:8:7"):
        r = run(args, data, 1, FITQ_TEST_FAULTS=fault)
        insist(len(r.launches) == int(fault[0])+1, fault, r.launches, r.stderr)
    r = run(args, data, 1, FAKE_DRM_FAULT=f"{calls-1}:errno:5")
    insist(len(r.launches) == 8 and counts(r)[0] == calls, counts(r), r.stderr)
    print("faults: scratch, y, bank, second die, second frame, last close all withhold the entire result")


# The v4c fixture has a stored and an uploaded stream on each die. Interleave
# the former as on disk. Only the Blood worker splits and reorders it again.
UNITS = {12: 0x3e19eed5, 14: 0x3e24ed9b, 16: 0x3e004030, 20: 0x3e05617a, 32: 0x3df62acf,
         36: 0x3dfce181, 40: 0x3d073d59, 44: 0x3d1ddc2b, 48: 0x3d116618}


def stored(code, expected):
    directory = Path("files")
    directory.mkdir(exist_ok=True)
    jobs_by_die = [job for _, job, _ in vectors(code)]
    a, b = jobs_by_die
    stream = bytearray()
    for col in range(a.inputs // 16):
        for job in jobs_by_die:
            size = job.rows // 16 * job.tile_words
            stream.extend(jobs.pack(job.stored[col * size:(col+1) * size]))
    scales = len(stream)
    stream.extend(jobs.pack(a.row_scales + b.row_scales))
    # Deliberately misalign the signs as in the original index.
    stream.extend(b"XX")
    signs = len(stream)
    stream.extend(jobs.pack(a.input_signs))
    output = len(stream)
    stream.extend(jobs.pack(a.output_signs + b.output_signs))
    mask = 0
    if a.mask is not None:
        mask = len(stream)
        stream.extend(a.mask + b.mask)
    base = 1 << 40  # file 1, offset 0 in nano1
    unit, = struct.unpack("<f", jobs.pack([UNITS[a.tile_words]]))
    (directory/"model-00001-of-00010.safetensors").write_bytes(stream)
    (directory/"index").write_text(f"nano1 1 0 {len(stream)}" + " 0"*9 +
                                   f"\nlayer P {a.rows+b.rows} {a.inputs} {a.tile_words} {unit} {base} {base+scales} {base+signs} {base+output} {base+mask if mask else 0}\n")
    args = ["./fake", "matrix", LEFT, RIGHT, "files/index", "files", "layer", FLAG]
    out = run(args, jobs.pack(a.x), 0)
    insist(out.stdout == expected and len(out.launches) == 4, code, out.stderr)
    insist(any(x["peer_busy"] for x in out.launches), "paired matrix submitted serially", code, out.launches)


def scalar(*args, data=b""):
    r = subprocess.run(["./scalar", *args], input=data, capture_output=True, timeout=30)
    insist(r.returncode == 0, args, r.stderr)
    return r.stdout


def tiles():
    # Published shape. Integer operands keep every intermediate exact in FP32.
    rows, width = 2048, 256
    a = [[(i * width + j) % 31 - 15 for j in range(width)] for i in range(rows)]
    b = [i % 13 - 6 for i in range(rows)]
    dot = [sum(x * y for x, y in zip(row, b)) for row in a]
    mix = [sum(x * y for x, y in zip(col, b)) for col in zip(*a)]
    gathered = [v for i in (0, 1023, 1024, 2047, 1024, 5) for v in a[i]]
    words = dot + mix + gathered
    result = run(["./fake", "tile-probe"], b"", 0, timeout=150)
    insist(result.stdout == struct.pack(f"<{len(words)}f", *words), "wrong tile join")
    kinds = Counter(x["kind"] for x in result.launches)
    insist(kinds == {"dot": 2, "mix": 2, "gather": 3}, kinds)
    print("tiles: 2048 x 256 attention, row and column splits, repeated and unsorted KV positions agree with integer oracle")


def tokens(formats=tuple(UNITS)):
    root = Path("model")
    root.mkdir(exist_ok=True)
    scalar("fixture", str(root), "174", *map(str, formats))
    files = ["model/config.json", "model/index", "model"]
    args = ["./fake", "trace", LEFT, RIGHT, *files, "7", "15", FLAG]
    for variable, value, error in (("FAKE_DRM_BAR", 16 << 20, b"Aperture"), ("FAKE_DRM_VRAM", 64 << 20, b"Budget")):
        short = run([args[0], "--video-weights", *args[1:]], b"", 1, **{variable: str(value)})
        insist(error in short.stderr and not short.launches, variable, short.stderr)
    print("video admission: insufficient aperture and free memory refused before either die launched")
    expected = scalar("trace", *files, "7", "15")
    r = run(args, b"", 0, timeout=210)
    insist(len(expected) > 2 * 256 * 4 and expected == r.stdout, "scores or state differ", r.stderr)
    # This reference unpacks dense weights and evaluates the entire sequence
    # in higher precision. It does not use the Blood forward pass or its cache.
    scores, saved = oracle.fixture(root).run([7, 15])
    truth = oracle.flatten(scores, saved, [0, 1])
    distances = [(oracle.distance(values, numbers), name) for (name, values), (_, numbers)
                 in zip(oracle.pieces(r.stdout, truth), truth, strict=True)]
    insist(all(e <= 1e-4 for e, _ in distances), distances)
    print(f"independent dense reference: {len(truth)} arrays, max relative L2 {max(distances)[0]:.8g}")
    kinds = Counter(i["kind"] for i in r.launches)
    insist(all(kinds[name] for name in ("input", "project", "dot", "mix", "scale", "rank")), kinds)
    pending = sum(i["peer_busy"] for i in r.launches)
    insist(pending > 0 and {i["die"] for i in r.launches} == {0, 1}, "missing peer")
    # The weights of multiple matrices must actually share backing objects.
    for die in (0, 1):
        jobs_here = [x for x in r.launches if x["die"] == die and x["kind"] == "project"]
        views = {at for x in jobs_here for name, at in x["arguments"].items() if name in device.ROLES[:5] and at}
        mapped = max(x["mappings"] for x in jobs_here)
        insist(0 < mapped - 27 < len(views), die, mapped, len(views))
        print(f"die {die}: {len(views)} weight addresses, {mapped} mappings including workspaces")
    print(f"decoder: {pending} launches with compute pending on the other die, {dict(kinds)}")
    print(f"decoder: scores and cache agree bitwise over two feeds, {len(expected)} bytes, {len(r.launches)} launches")
    args = ["./fake", "generate", LEFT, RIGHT, *files, "7", "2", "13", "0.85", "0.92", FLAG]
    run(args[:-5] + ["0", *args[-4:]], b"", 2)
    run(args[:-6] + ["256", *args[-5:]], b"", 2)
    reply = scalar("serve", *files, data=b"PROMPT 7\nGENERATE 2 0.85 0.92 13\nQUIT\n")
    found = re.search(rb"^TOKENS (\d+) (\d+)$", reply, re.M)
    insist(found, reply)
    want = list(map(int, found.groups()))
    result = run(args, b"", 0, timeout=300)
    insist(jobs.unpack(result.stdout) == want and len(result.launches) > len(r.launches), want, result.stderr)
    print(f"decoder: sampled tokens {want} agree, {len(result.launches)} launches including both generated tokens")
    enabled = run([args[0], *MODES, *args[1:]], b"", 0, timeout=300)
    insist(enabled.stdout == result.stdout, "model options changed the sampled tokens", enabled.stderr)
    # No scores or token prefix from a failed run, and no fallback to scalar.
    first = lambda kind: next(i for i, v in enumerate(result.launches) if v["kind"] == kind)
    for kind in ("project", "dot", "rank"):
        flip = run(args, b"", 1, FITQ_TEST_FAULTS=f"{first(kind)}:after:y:0:0")
        insist(b"Mismatch" in flip.stderr, kind, flip.stderr)
    i = next(i for i, v in enumerate(result.launches) if v["die"] == 1 and v["kind"] == "input")
    bad = run(args, b"", 1, FITQ_TEST_FAULTS=f"{i}:fault")
    insist(b"Lost" in bad.stderr, bad.stderr)
    print("decoder: wrong finite projection, dot and rank, and peer fault all withhold the answer")

    # Force the partial KV selection on the second position, within one
    # prefill batch. The unmodified fixture selects six, so this path is rare.
    conf = json.loads(Path(files[0]).read_bytes())
    conf["text_config"]["dsa_topk"] = 1
    Path("sparse.json").write_text(json.dumps(conf))
    sparse = ["sparse.json", *files[1:], "7,15"]
    cmd = ["./fake", "trace", LEFT, RIGHT, *sparse, FLAG]
    batch = run(cmd, b"", 0, timeout=210)
    insist(batch.stdout == scalar("trace", *sparse), "batched sparse KV result differs")
    selected = [i for i, x in enumerate(batch.launches) if x["kind"] == "gather"]
    insist(len(selected) >= 2, "missing KV gather")
    partial = run(cmd, b"", 1, timeout=210, FITQ_TEST_FAULTS=f"{selected[-1]}:partial:0")
    insist(b"Unwritten" in partial.stderr, partial.stderr)
    print("batch: causal KV selection agrees with scalar, partial gather withholds the entire trace")
    resident_batch(cmd, batch)


def resident_batch(cmd, baseline):
    """Count actual stores and inspect the mappings the submitted programs used."""
    for flag in MODES:
        one = run([cmd[0], flag, *cmd[1:]], b"", 0, timeout=240)
        insist(one.stdout == baseline.stdout, flag, "changed scores or KV history")
        projections = [v for v in one.launches if v["kind"] == "project"]
        gathers = [v for v in one.launches if v["kind"] == "gather"]
        insist(projections and gathers, flag, "expected projections and sparse attention")
        insist(all(("streams" in v["video"]) == (flag == "--video-weights") for v in projections), flag, "weights")
        insist(all(("streams" in v["video"]) == (flag == "--video-kv") for v in gathers), flag, "cache")
        insist(any(len(v["tokens"]) == 2 for v in projections) == (flag == "--fuse-pairs"), flag, "pairing")
    print("sparse batch: each option independently changed only the requested behavior")
    request = [cmd[0], *MODES, *cmd[1:]]
    fused = run(request, b"", 0, timeout=240)
    insist(fused.stdout == baseline.stdout, "resident pair changed scores or KV history")
    before = [v for v in baseline.launches if v["kind"] == "project"]
    after = [v for v in fused.launches if v["kind"] == "project"]
    insist(len(after) < len(before) == sum(len(v["tokens"]) for v in after),
           "expected fewer launches for the same projections", len(before), len(after))
    for die in (0, 1):
        jobs_here = [v for v in after if v["die"] == die]
        insist(any(len(v["tokens"]) == 2 for v in jobs_here), "no fused work on die", die)
        for v in jobs_here:
            insist("streams" in v["video"], "packed data outside video memory", v)
            for i, token in enumerate(v["tokens"]):
                insist(token["words"] == v["rows"] and token["out"] == v["arguments"]["y"] + 4*i*v["rows"],
                       "incomplete or misplaced answer", v)
    insist(any(v["kind"] in ("dot", "mix", "gather") and "streams" in v["video"] for v in fused.launches),
           "no attention launch read video memory")
    print(f"resident prefill: {len(before)} projections in {len(after)} launches, scores and state unchanged")

    # No BAR query or CPU mapping of video memory is allowed here. Exercise
    # both dies, the paired programs and the sparse KV cache together.
    copied = [cmd[0], "--copy-engine", *request[1:]]
    staged = run(copied, b"", 0, timeout=240, FAKE_DRM_BAR="none")
    insist(staged.stdout == fused.stdout, "copy engine changed scores or history")
    def schedule(result):
        return Counter((v["die"], v["kind"], tuple(v["video"]), len(v.get("tokens", []))) for v in result.launches)
    insist(schedule(staged) == schedule(fused), "copy engine changed compute placement")
    for skip in ("0", "1"):
        lost = run(copied, b"", 1, timeout=60, FAKE_DRM_BAR="none", FAKE_DRM_SKIP=skip)
        insist(b"Mismatch" in lost.stderr or b"NotCopied" in lost.stderr, skip, lost.stderr)
    print("copy engine: identical sparse trace without worker BAR1 access, skipped transfers withheld the answer")

    # A good first vector and a fence cannot certify the other vector.
    i, launch = next((i, v) for i, v in enumerate(fused.launches)
                     if v["kind"] == "project" and len(v["tokens"]) == 2)
    rows = launch["rows"]
    for fault, reason in [("partial:0:1", b"Unwritten"), (f"after:y:{4*rows}:0", b"Mismatch")]:
        rejected = run(request, b"", 1, timeout=240, FITQ_TEST_FAULTS=f"{i}:{fault}")
        insist(reason in rejected.stderr, fault, rejected.stderr)
    print("resident prefill: a missing or damaged second answer withholds both")


def parity():
    """Each projection on two parts of its input. The host has turned both, so the card gets the projection alone."""
    files = ["model/config.json", "model/index", "model", "7,15", "3"]
    expected = scalar("parity", *files)
    insist(expected != scalar("trace", *files), "this model cannot tell parity from the usual arithmetic")
    command = ["trace", LEFT, RIGHT, *files, FLAG]
    counts = {}
    for options in (["--parity"], ["--parity", "--fuse-pairs"], [*MODES, "--copy-engine", "--parity"]):
        width = 2 if "--fuse-pairs" in options else 1
        r = run(["./fake", *options, *command], b"", 0, timeout=300)
        insist(r.stdout == expected, options, "the scores or the state are not those of decode parity", r.stderr)
        projections = [(i, v) for i, v in enumerate(r.launches) if v["kind"] == "project"]
        insist({v["die"] for _, v in projections} == {0, 1} and not any(v["kind"] == "input" for v in r.launches), options)
        insist(all(len(v["tokens"]) == width for _, v in projections), options, "a part went without the other")
        insist(any(v["kind"] == "dot" for v in r.launches), options, "the decoder's own launches are missing")
        counts[tuple(options)] = len(projections)
    single, *paired = counts.values()
    insist(all(2 * n == single for n in paired), counts)
    # The second part alone: a wrong word of its input, then a wrong word of its answer, both finite.
    i, launch = projections[0]
    for fault in (f"before:scratch:{4 * (launch['inputs'] + 128) + 3}:7", f"after:y:{4 * launch['rows']}:0"):
        bad = run(["./fake", *options, *command], b"", 1, timeout=300, FITQ_TEST_FAULTS=f"{i}:{fault}")
        insist(b"Mismatch" in bad.stderr, fault, bad.stderr)
    print(f"parity: {len(expected)} bytes agree with decode parity, {single} projections alone, {paired[0]} in pairs, also with every other "
          "option. A wrong word in the second part withholds the trace")


def exact():
    """Bit-exact original engine rounding: host compat math + compat SM37 kernels (1- and 2-vector) + compat CPU replay."""
    files = ["model/config.json", "model/index", "model", "7,15", "3"]
    expected = scalar("compat", *files)
    insist(expected != scalar("trace", *files), "this model cannot tell exact from default arithmetic")
    insist(expected != scalar("parity", *files), "this model cannot tell exact from split parity")
    command = ["trace", LEFT, RIGHT, *files, FLAG]
    counts = {}
    first_by_die = {}
    paired_launch = None
    for options in (["--exact"], ["--exact", "--fuse-pairs"], [*MODES, "--copy-engine", "--exact"]):
        env = {"FAKE_DRM_BAR": "none"} if "--copy-engine" in options else {}
        r = run(["./fake", *options, *command], b"", 0, timeout=360, **env)
        insist(r.stdout == expected, options, "scores or state differ from decode compat", r.stderr)
        projections = [(i, v) for i, v in enumerate(r.launches) if v["kind"] == "project"]
        inputs = [v for v in r.launches if v["kind"] == "input"]
        insist({v["die"] for _, v in projections} == {0, 1} and inputs, options, "missing dies or input kernel")
        insist(any(v["kind"] == "dot" for v in r.launches), options, "decoder math launches missing")
        if "--fuse-pairs" in options:
            for die in (0, 1):
                widths = {len(v["tokens"]) for _, v in projections if v["die"] == die}
                insist(widths == {1, 2}, options, die, widths, "expected real paired launches and odd tails")
            if paired_launch is None:
                paired_launch = next((i, v) for i, v in projections if len(v["tokens"]) == 2)
        else:
            insist(all(len(v["tokens"]) == 1 for _, v in projections), options)
            for die in (0, 1):
                first_by_die[die] = next(i for i, v in projections if v["die"] == die)
        counts[tuple(options)] = len(projections)
    single = counts[("--exact",)]
    insist(all(n < single for opts, n in counts.items() if "--fuse-pairs" in opts), counts)
    # Sparse KV selection with exact + fuse-pairs.
    sparse = ["sparse.json", "model/index", "model", "7,15", "3"]
    rs = run(["./fake", "--exact", "--fuse-pairs", "trace", LEFT, RIGHT, *sparse, FLAG], b"", 0, timeout=360)
    insist(rs.stdout == scalar("compat", *sparse), "sparse exact fused trace differs from decode compat", rs.stderr)
    # Corrupt output word on either die (single) and in the second vector (paired): must withhold the entire trace.
    for die in (0, 1):
        bad = run(["./fake", "--exact", *command], b"", 1, timeout=300, FITQ_TEST_FAULTS=f"{first_by_die[die]}:after:y:0:0")
        insist(b"Mismatch" in bad.stderr, die, bad.stderr)
    pi, pv = paired_launch
    bad_pair = run(["./fake", "--exact", "--fuse-pairs", *command], b"", 1, timeout=300,
                   FITQ_TEST_FAULTS=f"{pi}:after:y:{4 * pv['rows']}:0")
    insist(b"Mismatch" in bad_pair.stderr, bad_pair.stderr)
    print(f"exact: {len(expected)} bytes match decode compat bitwise, {single} projections alone, "
          f"{counts[('--exact', '--fuse-pairs')]} with fuse-pairs (real pairs + odd tails on both dies), "
          "sparse+video+copy-engine exact, corrupted words on either die and 2nd paired vector withheld output")


def real():
    binary = Path("real").read_bytes()
    for forbidden in (b"FITQ_TEST_FD", b"FAKE_DRM_", b"libcuda.so", b"libnvidia"):
        insist(forbidden not in binary, forbidden)
    args, data, _ = payload("fq2", False)
    r = subprocess.run(["./real", *args[1:]], input=data, capture_output=True, timeout=5,
                       env=dict(os.environ, FAKE_DRM_REPORT="1"))
    insist(r.returncode == 1 and not r.stdout and b"Driver" in r.stderr and b"fake:" not in r.stderr, r.stderr)
    print("production binary: no fake hooks or NVIDIA library names; nonexistent node refused")


if __name__ == "__main__":
    real()
    refuse()
    equivalent("fq2", False, 3)
    for code in DIGESTS:
        stored(code, equivalent(code, True, 1).stdout)
        print(f"{code}: paired launches from upload and stored order agree with reference")
    faults()
    tiles()
    tokens()
    parity()
    exact()
