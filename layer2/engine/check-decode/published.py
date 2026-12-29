"""One comparison at the size of the published model, with the K80 engine's CPU code as it is.

usage: published.py [--order] [--host] DECODE CONFIG INDEX EMPTY_DIR [RUN...]

--order also runs the C++ engine with only the projection arithmetic changed to the sm_37 order.
--host includes --order and two more controls for host multiply-adds and scalar math.
These comparisons are diagnostic. The original engine and original limit still decide success.

CONFIG and INDEX are those of the published model: 40 layers and 29,664 tensors with their shapes and formats. The weights
are not. They are random numbers, and tensors share them: each one starts somewhere else in the same pool. So this says
that the sizes, the names and the order of the layers are right, and nothing about what the model answers.
Allow 2.5 GB of disk. The first three-token run took 1,341 s for Blood and 55 s for the original C++ engine.
"""
import argparse
import array
import hashlib
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import oracle
import reference

NEAR = 1e-4
PLACE = 1 << 40
VALUES = 1 << 21
VOCABULARY, HIDDEN = 262144, 3072


def packed_length(name):
    """About what fixture.blood gives the rows of these matrices."""
    end = name.rsplit(".", 1)[-1]
    return {"o_gate_proj": 1.5, "lm_head": 2.0, "w2": 0.7, "shared_w2": 0.7, "routed_expert_up_proj": 0.7}.get(end, 1.0)


def middle_and_size(name):
    root = math.sqrt(3 / HIDDEN)
    for end, kind in {
        "_logit": (0, 2), "conv1d.weight": (0.2, 0.8), "A_log": (0.5, 0.5), "dt_bias": (-2.5, 1), "router_biases": (0, 0.1),
        "k_norm.bias": (0, 0.5), "input_norm.bias": (0, 0.5), "beta_proj.weight": (0, 1.5 * root), "decay_proj.weight": (0, root),
        "gate.weight": (0, 1.5 * root), "indexer_wk.weight": (0, root), "indexer_wq_b.weight": (0, root),
        "indexer_weights_proj.weight": (0, root), "norm.weight": (1, 0.5),
    }.items():
        if name.endswith(end):
            return kind
    raise ValueError(name)


def pool(chance, kind, middle, size):
    raw = array.array("f", (middle + size * (2 * chance.random() - 1) for _ in range(VALUES)))
    if kind == "BF16":
        return array.array("H", array.array("H", raw.tobytes())[1::2]).tobytes()
    return raw.tobytes() if kind == "F32" else struct.pack(f"<{VALUES}e", *raw)


def make(index, root, tokens):
    """File 1 has the streams, signs and masks, file 2 all other numbers, file 3 the embedding with rows for `tokens`."""
    chance = random.Random(5)
    lines = index.read_text().splitlines()
    assert lines[0].split()[:2] == ["nano1", "29664"]
    streams = VOCABULARY // 16 * (HIDDEN // 16) * 48 * 4 + (1 << 24)
    masks = 1 << 20
    with open(root / "model-00001-of-00010.safetensors", "wb") as f:
        for _ in range(streams >> 24):
            f.write(chance.randbytes(1 << 24))
        f.write(bytes(b > 31 for b in chance.randbytes(masks)))
    pools, numbers = {}, bytearray()

    def somewhere(kind, middle, size, n):
        """The place of n values in the pool of this kind."""
        key, width = (kind, middle, size), 2 if kind in ("F16", "BF16") else 4
        if key not in pools:
            pools[key] = len(numbers)
            numbers.extend(pool(chance, kind, middle, size))
        return 2 * PLACE + pools[key] + width * chance.randrange(VALUES - n + 1)

    out = []
    for line in lines[1:]:
        name, kind, rows, inputs, *rest = line.split()
        rows, inputs = int(rows), int(inputs)
        if kind == "P":
            words, unit = int(rest[0]), rest[1]
            size = rows // 16 * (inputs // 16) * words * 4
            each = packed_length(name) / math.sqrt(inputs)
            places = [
                PLACE + 4 * chance.randrange((streams - size) // 4 + 1), somewhere("F32", each, each / 2, rows),
                PLACE + 2 * chance.randrange((streams - inputs) // 2), PLACE + 2 * chance.randrange((streams - rows) // 2),
                PLACE + streams + chance.randrange(masks - rows + 1) if int(rest[6]) else 0,
            ]
            out.append(" ".join(map(str, (name, "P", rows, inputs, words, unit, *places))))
        elif name == "embed_tokens.weight":
            out.append(f"{name} {kind} {rows} {inputs} {3 * PLACE}")
        else:
            out.append(f"{name} {kind} {rows} {inputs} {somewhere(kind, *middle_and_size(name), rows * inputs)}")
    (root / "model-00002-of-00010.safetensors").write_bytes(numbers)
    with open(root / "model-00003-of-00010.safetensors", "wb") as f:
        f.truncate(2 * VOCABULARY * HIDDEN)
        for t in tokens:
            f.seek(2 * t * HIDDEN)
            f.write(pool(chance, "BF16", 0, 1.7)[:2 * HIDDEN])
    sizes = [0, streams + masks, len(numbers), 2 * VOCABULARY * HIDDEN] + [0] * 7
    (root / "index").write_text("\n".join([" ".join(["nano1", "29664", *map(str, sizes)]), *out]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", action="store_true")
    parser.add_argument("--host", action="store_true")
    for name in ("program", "config", "index", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    program, config, index, work = (p.resolve() for p in (args.program, args.config, args.index, args.work))
    runs = args.runs or ["5,262143", "1000"]
    assert not any(work.iterdir()), "the folder has to be empty"
    engine = reference.build(work / "engine", published=True)
    root = work / "model"
    root.mkdir()
    make(index, root, sorted({int(t) for r in runs for t in r.split(",")}))
    print(subprocess.run([program, "check", config, root / "index"], capture_output=True, check=True, text=True).stdout.splitlines()[0])
    def trace(command, name):
        start = time.monotonic()
        data = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
        (work / f"{name}.bin").write_bytes(data)
        print(f"  {name}: {time.monotonic() - start:.0f} s, {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}", flush=True)
        return array.array("f", data)

    theirs = trace([engine, root, root / "index", *runs], "original")
    ours = trace([program, "trace", config, root / "index", root, *runs], "blood")
    print("Blood against the original C++ engine")
    failures = compare(ours, theirs, index, runs)
    if args.order or args.host:
        import order

        def control(exe, name, detail):
            print(f"Control only, Blood against C++ with {detail}")
            controlled = trace([exe, root, root / "index", *runs], name)
            differences = compare(ours, controlled, index, runs)
            print(f"  {name}: {'outside' if differences else 'within'} limit, identical bytes: {ours.tobytes() == controlled.tobytes()}")

        ordered = work / "ordered"
        control(reference.build(ordered, published=True, projection=order.projection), "ordered", "sm_37 projection order")
        if args.host:
            import host
            control(host.build(ordered, work / "explicit", blood_math=False), "explicit", "sm_37 order and explicit host FMAs")
            control(host.build(ordered, work / "matched", blood_math=True), "matched", "both changes and Blood exp, log1p, tanh")
    if failures:
        raise AssertionError("Blood against original C++: " + ", ".join(failures))
    print("the original comparison passed at the published size")


def compare(ours, theirs, index, runs):
    """Report every component before failing. A score mismatch must not hide an earlier cache mismatch."""
    assert len(ours) == len(theirs)
    past = sum(r.count(",") + 1 for r in runs)
    parts = [(f"scores after run {i + 1}", VOCABULARY) for i in range(len(runs))]
    lines = [line.split(" ", 4) for line in index.read_text().splitlines()[1:]]
    attention = {int(n.split(".")[1]) for n, *_ in lines if n.endswith("indexer_wk.weight")}
    for l in range(40):
        parts += [(f"layer {l} {k}", n * past) for k, n in (("keys", 256), ("values", 256), ("index", 128))] if l in attention else [
            (f"layer {l} state", 24 * 128 * 64), (f"layer {l} filter", 3 * 16896)]
    at, worst, failures = 0, {}, []
    for name, n in parts:
        a, b = ours[at:at + n], theirs[at:at + n]
        at += n
        if len(a) != n:
            raise ValueError(f"short trace at {name}: {len(a)} of {n} floats")
        if not all(map(math.isfinite, b)):
            d = math.inf
        elif not any(b):
            d = math.inf if any(a) else 0.0
        else:
            d = oracle.distance(a, b)
        kind = name.split()[-1] if name.startswith("layer") else "scores"
        worst[kind] = max(worst.get(kind, (0, "")), (d, name))
        if name.startswith("scores"):
            order = [sorted(range(n), key=lambda i: -x[i])[:20] for x in (a, b)]
            print(f"  {name}: distance {d:.6g}, best token {order[0][0]} and {order[1][0]}, best 20 {'the same' if order[0] == order[1] else 'differ'}")
            if order[0][0] != order[1][0]:
                failures.append(f"{name}: different top token")
        elif d >= NEAR:
            print(f"  {name}: distance {d:.6g} exceeds the limit")
    assert at == len(ours)
    for kind, (d, name) in worst.items():
        print(f"  largest distance in {kind}: {d:.6g} ({name})")
        if not d < NEAR:
            failures.append(f"{name}: {d:.6g} >= {NEAR}")
    return failures


if __name__ == "__main__":
    main()
