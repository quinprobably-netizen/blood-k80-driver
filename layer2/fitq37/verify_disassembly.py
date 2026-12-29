"""Compare all words and instructions, including tails, with the offline NVIDIA tools."""
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path("projection/verify").resolve()))
import decode


def insist(ok, where):
    if not ok:
        raise SystemExit(f"mismatch: {where}")


def canon(text):
    # NVIDIA may print the same immediate as decimal, scientific or hex.
    # Compare floating constants by their exact FP32 bits and IMUL32I by
    # its full 32-bit two's-complement encoding. Leave registers untouched.
    prefix, _, operand = text.rpartition(", ")
    if text.startswith(("FMUL ", "FMUL32I ")) and re.fullmatch(r"-?(?:0x[0-9a-f]+|[0-9.e+-]+)", operand):
        n = int(operand, 16) if operand.startswith("0x") else struct.unpack("<I", struct.pack("<f", float(operand)))[0]
        return prefix, n
    if text.startswith("IMUL32I "):
        return prefix, int(operand, 0) & 0xffffffff
    return text


def check(name, rows, source):
    raw = (out / (name + ".bin")).read_bytes()
    insist(raw and len(raw) % 64 == 0, name)
    offsets = [at for at in range(0, len(raw), 8) if at % 64]
    insist([r[0] for r in rows] == offsets, (name, source, "missing, repeated or reordered instruction"))
    blood = {}
    if not name.startswith("fitq_"):
        for line in (out / (name + ".lst")).read_text().splitlines():
            if line.startswith("0x"):
                addr, value, text = line.split(" ", 2)
                at = int(addr, 16)
                insist(int(value, 16) == struct.unpack_from("<Q", raw, at)[0], (name, at))
                blood[at] = text
        insist(sorted(blood) == list(range(0, len(raw), 8)), (name, "incomplete listing"))
    for at, said, w, stall in rows:
        insist(w == struct.unpack_from("<Q", raw, at)[0], (name, source, at, "word"))
        control, = struct.unpack_from("<Q", raw, at & ~63)
        insist(stall == ((control >> (2 + (at % 64 - 8))) & 255), (name, source, at, "control"))
        mine = blood[at] if blood else decode.decode(w, at)
        insist(mine and canon(mine) == canon(said), (name, source, hex(at), mine, said))
    return len(rows)


out = Path("out")
names = {p.stem for p in out.glob("*.bin")}
expected = {"packed2_affine", "packed2_dot4", "fq2_partial", "fq2_affine", "fq4_partial", "fq4_affine", "fitq_input"}
expected.update("fitq_project_" + code for code in "fq1p5 fq1p75 fq2 fq2p5 fq4 fq4p5 fq5 fq5p5 fq6".split())
insist(names == expected, names ^ expected)
for source in ("nvdisasm", "cuobjdump"):
    listings = decode.listing(out / source)
    insist(set(listings) == names, (source, set(listings) ^ names))
    for family in ("packed", "projection"):
        chosen = [n for n in names if n.startswith("fitq_") == (family == "projection")]
        count = sum(check(n, listings[n], source) for n in sorted(chosen))
        print(f"{family}: {source} matches {len(chosen)} kernels, {count} instructions and all control fields")
