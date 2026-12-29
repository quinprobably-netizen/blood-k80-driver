"""Read NVIDIA's disassembly of our ELF and run it on the CPU against the fixed v4c C++ vectors."""
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path("projection/verify").resolve()))
import decode
import jobs
import machine
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_launch

DIGESTS = {
    "fq1p5": "dad3f00da9842524611ef608ab439bb1f1402eabd6b143ebe7c9b18dda662da0",
    "fq1p75": "23ca2f0446d23942369ce8d9b404a2957ad09be16178182f57769362f5384614",
    "fq2": "fdcb7af9d455f2a600c3a66b33b6a1c95f33ff9422893fcb40f78d2b3d04512e",
    "fq2p5": "f02be7e6c2a4a83147c8e16f6e8a5511f662e2a836d96ce0501b49505175c018",
    "fq4": "41ce43363c892eae14b9aa5511ecfc29c3543bf9c31508ed286506bcfbbe127d",
    "fq4p5": "3ced26fc88a3d67b3e93cf593a5d3054f6c858e2a92038126443805fc7dac378",
    "fq5": "2da5cfc0398dcc3267c64755fd759f398c04b85c7785365bc62e49c8fedb2b09",
    "fq5p5": "d45252856c966410e2089890bf34d9e11eb0f4a044226442db45d3aeb51bfe29",
    "fq6": "678c72eb525aec72e6bea2fdbf2b06c5fef9d84b1e72007c62713b9b044c75d0",
}


def vectors(code):
    raw = Path(f"vectors/{code}.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[code]:
        raise ValueError("reference changed: " + code)
    lines = iter(raw.decode("ascii").splitlines())
    fields, meta = {}, {}
    for line in lines:
        if line.startswith("meta "):
            _, key, value = line.split()
            meta[key] = value
        if line.startswith("data "):
            _, key, kind, count = line.split()
            words = []
            while len(words) < int(count):
                words.extend(int(x, 16) for x in next(lines).split())
            if len(words) != int(count):
                raise ValueError(key)
            fields[key] = bytes(words) if kind == "u8" else words
    for side in ("d0", "d1"):
        first, rows = (int(meta[f"{side}.{key}"]) for key in ("first_row", "rows"))
        job = SimpleNamespace(code=code, inputs=int(meta["n_in"]), rows=rows, x=fields["x"],
                              streams=fields[f"{side}.upload"], stored=fields[f"{side}.stored"],
                              tile_words=int(meta["words_per_tile"]), input_signs=fields["input_signs"],
                              row_scales=fields["scales"][first:first + rows],
                              output_signs=fields["output_signs"][first//32:(first+rows)//32],
                              mask=fields["mask"][first:first + rows] if int(meta["masked"]) else None)
        yield side, job, fields[f"{side}.y"]


def error(result, want):
    if len(result) != len(want):
        raise ValueError("short output")
    a = [machine.f32(w) for w in result]
    b = [machine.f32(w) for w in want]
    return math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b)) / math.fsum(y*y for y in b))


def main():
    programs = {name: machine.Program([(at, text) for at, text, _, _ in rows])
                for name, rows in decode.listing("out/cuobjdump").items() if name.startswith("fitq_")}
    for code in DIGESTS:
        layer = "fitq_project_" + code
        for side, job, expected in vectors(code):
            scratch = jobs.run(programs["fitq_input"], "fitq_input", job)
            result = jobs.run(programs[layer], layer, job, scratch)
            planned = verify_launch.run(programs, job, adverse=(side == "d0" and code == "fq4"))
            if planned != result:
                raise SystemExit(f"{code} {side}: native descriptor result disagrees with direct launch")
            relative = error(result, expected)
            if not relative <= 1e-4:
                raise SystemExit(f"{code} {side}: relative L2 {relative} exceeds 1e-4")
            # A displaced output row must not pass even if the projection is masked.
            if not error(result[1:] + result[:1], expected) > 1e-4:
                raise SystemExit(f"{code} {side}: displaced rows not detected")
            print(f"{code} {side}: {len(expected)} rows, relative L2 {relative:.8g}, displaced rows rejected")
    print("native launch pairs: 18 bank and descriptor pairs agree bitwise with direct launches")
    for index, code in enumerate(DIGESTS):
        rows, inputs = [(384, 256), (256, 384), (256, 128)][index % 3]
        job = jobs.Job(code, rows, inputs, 171)
        layer = "fitq_project_" + code
        scratch = jobs.run(programs["fitq_input"], "fitq_input", job)
        expected = jobs.run(programs[layer], layer, job, scratch)
        if verify_launch.run(programs, job) != expected:
            raise SystemExit(f"{code}: wrong output from unequal grid dimensions")
    print("native launch pairs: unequal input and output grids verified for all nine formats")


if __name__ == "__main__":
    main()
