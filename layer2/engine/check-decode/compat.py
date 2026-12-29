"""The acceptance of `decode compat`: 40 layers at the published size against the K80 engine's CPU code as it is.

usage: compat.py DECODE CONFIG INDEX EMPTY_DIR [RUN...]

published.py asks the same of `trace`, which computes in the order of the kernels and misses the limit (published.log).
`compat` computes the decoder and its projections in the arithmetic of the original engine. A pass says that the rest of
the decoder is right. It says nothing about the kernels' arithmetic, and no device or worker uses `compat`.

Model, tokens, comparison and limit are those of published.py. Exit 0 only if every array is closer than 0.0001 and the
best token after each run is the same. The files of the engine must have the digests in reference/SHA256SUMS.
Allow 2.5 GB of disk and five minutes.
"""
import argparse
import array
import hashlib
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import check_compat
import published
import reference


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trace(command, path):
    start = time.monotonic()
    with open(path, "wb") as f:
        subprocess.run(command, stdout=f, check=True)
    data = path.read_bytes()
    print(f"  {path.name}: {time.monotonic() - start:.0f} s, {len(data)} bytes, SHA-256 {digest(path)}", flush=True)
    return array.array("f", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "config", "index", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    program, config, index, work = (p.resolve() for p in (args.program, args.config, args.index, args.work))
    runs = args.runs or ["5,262143", "1000"]
    assert not any(work.iterdir()), "the folder has to be empty"
    assert published.NEAR == 1e-4, "the limit has changed"
    sources = reference.HERE / "reference"
    for line in (sources / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        assert digest(sources / name) == expected, f"{name} is not the original"
    engine = reference.build(work / "engine", published=True)
    for name in reference.SIZES:
        assert (work / "engine" / name).read_bytes() == (sources / name).read_bytes(), f"{name} was changed for the build"
    root = work / "model"
    root.mkdir()
    published.make(index, root, sorted({int(t) for r in runs for t in r.split(",")}))
    print(check_compat.toolchain())
    for name, path in (("program", program), ("config", config), ("layout", index), ("index of the synthetic model", root / "index")):
        print(f"  {digest(path)}  {name}")
    print(subprocess.run([program, "check", config, root / "index"], capture_output=True, check=True, text=True).stdout.splitlines()[0])
    theirs = trace([engine, root, root / "index", *runs], work / "original.bin")
    ours = trace([program, "compat", config, root / "index", root, *runs], work / "compat.bin")
    print("Blood in the arithmetic of the original engine, against that engine")
    failures = published.compare(ours, theirs, index, runs)
    print(f"  identical bytes: {'yes' if ours.tobytes() == theirs.tobytes() else 'no'}")
    if failures:
        raise AssertionError("compat against original C++: " + ", ".join(failures))
    print("PASS: the original comparison at the published size, for compat")


if __name__ == "__main__":
    main()
