"""Check the Blood owner against the reviewed, digest-pinned GC vectors inside box.sh."""
import math
from pathlib import Path
import struct


def read(path):
    lines = iter(path.read_text("ascii").splitlines())
    if next(lines) != "fitq-v4c-vectors 1":
        raise ValueError(f"{path}: wrong vector format")
    meta, data = {}, {}
    for line in lines:
        if line.startswith("#"):
            continue
        if line == "end" and next(lines, None) is None:
            return meta, data
        tag, key, *args = line.split()
        if tag == "meta" and key not in meta:
            meta[key], = args
            continue
        if tag != "data" or key in data:
            raise ValueError(f"{path}: {line}")
        kind, n = args
        words = []
        while len(words) < int(n):
            words.extend(int(w, 16) for w in next(lines).split())
        if len(words) != int(n) or kind not in ("u8", "f32", "u32"):
            raise ValueError(f"{path}: {key}")
        data[key] = words
    raise ValueError(f"{path}: no end")


def floats(words):
    return struct.unpack(f"<{len(words)}f", struct.pack(f"<{len(words)}I", *words))


def error(got, want, mask):
    if len(got) != len(want):
        return math.inf
    y = floats(got)
    if not all(map(math.isfinite, y)) or any(not on and v != 0 for on, v in zip(mask, y)):
        return math.inf
    ref = floats(want)
    return math.dist(y, ref) / math.hypot(*ref)


def compare(name, code, run, check, clean):
    m, data = read(Path("vectors") / f"{name}.txt")
    cols, masked = int(m["n_in"]), int(m["masked"])
    rows = [int(m[f"d{d}.rows"]) for d in range(2)]
    reorders = code not in (2, 4, 8)
    if (m["name"] != name or int(m["code"]) != code or int(m["reorders"]) != reorders
            or float(m["tolerance_l2"]) != 1e-4 or sum(rows) != int(m["n_out"])
            or len(data["mask"]) != masked * sum(rows)):
        raise ValueError(f"{name}: inconsistent metadata")

    path = Path("tmp/vector.bin").resolve()
    with path.open("wb") as f:
        f.write(struct.pack("<5I", code, cols, *rows, masked))
        for key in ("x", "scales", "input_signs", "output_signs", "d0.stored", "d1.stored"):
            f.write(struct.pack(f"<{len(data[key])}I", *data[key]))
        f.write(bytes(data["mask"]))

    for mode in (("v4", "raw") if reorders else ("v4",)):
        r = run(str(path), mode)
        if not check("v4c clean run", r.code == 0 and not r.err and r.log and r.log[-1].endswith(clean),
                     f"{name} {mode} exit {r.code} {r.err} {r.log[-1:]}"):
            continue
        words = list(map(int, r.out.splitlines()))
        at = 0
        for d in range(2):
            key = f"d{d}."
            correct = data[key + "upload"]
            stored = data[key + "stored"]
            size = len(correct)
            chunks = words[at]
            bank = words[at + 1:at + 1 + size]
            at += size + 1
            slab = 8 * int(m["words_per_tile"]) if mode == "v4" and reorders else 1
            cap = 1024 // slab * slab
            count = (size + cap - 1) // cap
            warps = int(m[key + "warps"])
            launch = (f"die={d} func=fitq_project_{name} grid={rows[d] // 128},1,1 "
                      f"block=32,{warps},1 shared={warps * 512} ")
            check("v4c launch geometry", sum(launch in c for c in r.calls) == 1, f"{name} {key} {launch}")
            check("v4c bank readback", chunks == count and bank == (correct if mode == "v4" else stored)
                  and (bank == correct) == (mode == "v4"), f"{name} {mode} die {d}: {chunks}/{count} uploads")
        result = words[at:]
        check("v4c row count", len(result) == sum(rows), f"{name} {mode}: got {len(result)} rows")
        for d in range(2):
            key = f"d{d}."
            first = int(m[key + "first_row"])
            part = slice(first, first + rows[d])
            mask = data["mask"][part]
            rel = error(result[part], data[key + "y"], mask)
            what = f"{name} die {d} relative L2 {rel:.8g}"
            if mode == "v4":
                check("v4c CPU output", rel <= 1e-4, what)
            else:
                wrong = error(result[part], data[key + "y_not_reordered"], mask)
                check("v4c skipped reorder caught", math.isfinite(rel) and rel > 1e-4 and wrong <= 1e-4,
                      f"{what}, against y_not_reordered {wrong:.8g}")
            print(f"  {mode} {what}", flush=True)
