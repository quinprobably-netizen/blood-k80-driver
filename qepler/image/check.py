"""Checks a finished image of the ten kernels, offline. check.sh builds one and starts this inside box.sh.

  check.py IMAGE --tool FITQ37 [--host LAUNCH.SO] [--pins FILE] [--driver LIBRARY] [--faults]

FITQ37 is the compiler, asked only for the numbers of its CPU reference. Everything else comes out of IMAGE.
"""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "layer2/fitq37/projection/verify")]
import cubin
import evidence
import faults
import hazards
import jobs
import launch
import machine
import r470
import words

REFERENCES = "uniform", "varied"
LIMITS = evidence.Limits()


def reference(name, compat=False):
    """An image that NVIDIA's assembler made. Kept as hex, since this repository takes in no *.cubin."""
    folder = "compat" if compat else "nvidia"
    return bytes.fromhex((HERE / f"{folder}/{name}.hex").read_text("ascii"))


def names_for(how):
    return launch.COMPAT_NAMES if getattr(how, "compat", False) else launch.NAMES


def container(data, how):
    kernels = cubin.Image(data).kernels()
    wanted = names_for(how)
    return [] if list(kernels) == wanted else [f"other names or another order: {list(kernels)}"]


def abi(data, how):
    """Header, arguments and constant bank as in the image of NVIDIA's that ran on this card."""
    known = dict(evidence.rows("abi.tsv"))
    if getattr(how, "compat", False):
        known = {k.replace("fitq_input", "fitq_compat_input").replace("fitq_project_", "fitq_compat_project_"): v
                 for k, v in known.items()}
    mine = evidence.told(data, names_for(how))
    return [f"{name}: {mine[name]} instead of {facts}" for name, facts in known.items() if mine[name] != facts]


def assembler(data, how):
    """The same file comes out when NVIDIA's own ten kernels get this code."""
    kernels, wrong = cubin.Image(data).kernels(), []
    for name in REFERENCES:
        made = cubin.transplant(reference(name, getattr(how, "compat", False)), kernels)
        wrong += [f"{name}: {d}" for d in cubin.differences(data, made)]
    return wrong


def code(data, how):
    return [f"{n}: {w}" for n, k in cubin.Image(data).kernels().items() for w in launch.code_facts(k, how.limits)]


def waits(data, how):
    return [f"{n}: {w}" for n, k in cubin.Image(data).kernels().items() for w in launch.waits(k, how.limits)[0]]


def host(data, how):
    """What our own host asks of a file before it hands it to the driver."""
    path = Path(how.scratch) / "image.cubin"
    path.write_bytes(data)
    call = how.host.k80_validate_cubin_file
    call.argtypes, call.restype = [ctypes.c_char_p], ctypes.c_int32
    return [] if call(bytes(path)) == 0 else ["k80_validate_cubin_file turns it down"]


def run(data, how, sizes=((256, 256), (128, 384))):
    """Every kernel with arguments that go through its own metadata."""
    kernels, wrong = cubin.Image(data).kernels(), []
    real = machine.launch
    ready = {name: jobs.program(k.code) for name, k in kernels.items()}

    def through(kernel):
        def start(program, memory, params, *more):
            slots = [params[2 * n] | params[2 * n + 1] << 32 for n in range(8)] + params[16:]
            return real(program, memory, launch.bank(kernel, slots), *more)
        return start

    def do(name, *args, **more):
        machine.launch = through(kernels[name])
        role = "fitq_input" if name == input_name else name
        try:
            return jobs.run(ready[name], role, *args, **more)
        finally:
            machine.launch = real

    def oracle(name, job, scratch=None):
        if name == input_name:
            data = jobs.pack([0, job.inputs, 0] + job.input_signs + job.x)
            return jobs.unpack(subprocess.run([how.tool, "oracle", name], input=data, capture_output=True, check=True).stdout)
        return jobs.oracle(how.tool, name, job, scratch)

    input_name = "fitq_compat_input" if getattr(how, "compat", False) else "fitq_input"
    prefix = "fitq_compat_project_" if getattr(how, "compat", False) else "fitq_project_"
    for name in names_for(how):
        kind = name.removeprefix(prefix) if "project" in name else "fq2"
        try:
            for rows, inputs in sizes:
                job = jobs.Job(kind, rows, inputs, "image")
                scratch = jobs.worn(oracle(input_name, job), inputs)
                if name == input_name:
                    if do(name, job) != scratch:
                        wrong.append(f"{name}: other numbers than the reference for {rows} by {inputs}")
                    continue
                results = {}
                for what, mask in ("no mask", None), ("ones", bytes([1]) * rows), ("0 and 1", bytes(r % 3 != 1 for r in range(rows))):
                    job.mask = mask
                    results[what] = y = do(name, job, scratch)
                    if y != oracle(name, job, scratch):
                        wrong.append(f"{name}: other numbers than the reference for {rows} by {inputs}, mask {what}")
                kept = [w if r % 3 != 1 else 0 for r, w in enumerate(results["ones"])]
                if results["ones"] != results["no mask"] or results["0 and 1"] != kept or jobs.FILL in kept:
                    wrong.append(f"{name}: the mask does something else than to put +0.0 in its rows")
            # Any height but 1 has to leave everything alone, and so do half and double the width.
            job.mask = None
            for shape in [(32, h) for h in (2, 4, 8, 16, 32)] + [(16, 1), (64, 1)]:
                if set(do(name, job, scratch, shape=shape, blind=True)) != {jobs.FILL}:
                    wrong.append(f"{name}: writes in a block of {shape[0]} by {shape[1]}")
        except (machine.Fault, ValueError, KeyError, subprocess.CalledProcessError) as e:
            wrong.append(f"{name}: {type(e).__name__}: {e}")
    return wrong


def driver(data, how):
    """The linker of the driver that will load it takes the image, and hands back the same code."""
    path, out = Path(how.scratch) / "driver.cubin", Path(how.scratch) / "linked.cubin"
    path.write_bytes(data)
    out.unlink(missing_ok=True)
    # In a process of its own: a broken image can take the library down with it.
    did = subprocess.run([sys.executable, "-B", HERE / "r470.py", how.driver, path, out], capture_output=True, text=True, timeout=120)
    if did.returncode or not out.exists():
        said = did.stdout.strip() or did.stderr.strip()[-200:]
        return [f"exit {did.returncode}, {said}"]
    mine, theirs = evidence.sections(data), evidence.sections(out.read_bytes())
    return [f"{name}: changed" for name in mine if name.startswith((".text.", ".nv.constant0.")) and theirs.get(name) != mine[name]]


def pins(data, how):
    known = {name: sha for sha, name in (line.split() for line in how.pins.read_text("ascii").splitlines())}
    mine = {n: hashlib.sha256(k.code).hexdigest() for n, k in cubin.Image(data).kernels().items()} | {"all": hashlib.sha256(data).hexdigest()}
    return [f"{n}: another digest than recorded" for n in mine if known.get(n) != mine[n]]


def attempt(check, data, how):
    try:
        return check(data, how)
    except (cubin.Bad, ValueError, IndexError, KeyError, OverflowError) as e:
        return [f"{type(e).__name__}: {e}"]


def references(compat=False):
    """The rules hold for NVIDIA's own files, and its code reads the block's shape where ours does."""
    data = {name: reference(name, compat) for name in REFERENCES}
    for a in REFERENCES:
        kernels = cubin.Image(data[a]).kernels()
        for b in REFERENCES:
            if cubin.transplant(data[b], kernels) != data[a]:
                raise SystemExit(f"{a} into {b} doesn't give {a}")
        below = {w.bank[1] for k in kernels.values() for _, w, _ in launch.instructions(k.code) if w and w.bank and w.bank[1] < 0x140}
        special = {w.special for k in kernels.values() for _, w, _ in launch.instructions(k.code) if w and w.kind == "S2R"}
        if below != launch.DRIVER or not special <= set(launch.SPECIAL):
            raise SystemExit(f"{a}: NVIDIA's code reads {sorted(below)} and {sorted(special)}")


def table(data, limits=LIMITS):
    """The shortest distances in the image beside NVIDIA's, by families."""
    out = {}
    for kernel in cubin.Image(data).kernels().values():
        for key, cycles, *least in launch.waits(kernel, limits)[1]:
            key = evidence.grouped(key)
            out[key] = min(out.get(key, (hazards.FAR,)), (cycles, *least))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path)
    p.add_argument("--tool", required=True)
    p.add_argument("--host")
    p.add_argument("--pins", type=Path)
    p.add_argument("--driver")
    p.add_argument("--compat", action="store_true")
    p.add_argument("--faults", action="store_true")
    p.add_argument("--table", action="store_true")
    p.add_argument("--scratch", default=".")
    how = p.parse_args()
    how.limits = evidence.Limits(compat=how.compat)
    data = how.image.read_bytes()
    print(f"image: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")
    references(how.compat)
    checks = {"container": container, "abi": abi, "assembler": assembler, "code": code, "waits": waits}
    if how.host:
        how.host = ctypes.CDLL(how.host, mode=1)
        checks["host"] = host
    if how.driver:
        checks["driver"] = driver
    if how.pins:
        checks["pins"] = pins
    checks["run"] = run
    failed = False
    for name, check in checks.items():
        began = time.monotonic()
        wrong = attempt(check, data, how)
        failed |= bool(wrong)
        print(f"{name}: {'ok' if not wrong else f'{len(wrong)} wrong'} ({time.monotonic() - began:.1f} s)", *wrong[:8], sep="\n  " if wrong else "", flush=True)
    if how.table and not failed:
        for key, least in sorted(table(data, how.limits).items()):
            print("\t".join(map(str, (*key, *least))))
    if how.faults and not failed:
        quick = [c for c in checks if c not in ("run", "driver", "host", "pins")]
        missed = 0
        for name, (bad, wanted) in faults.all_of(data).items():
            if bad == data:
                raise SystemExit(f"{name}: nothing was changed")
            noticed = [c for c in quick if attempt(checks[c], bad, how)]
            if wanted == "run" and attempt(run, bad, how):
                noticed.append("run")
            for more in "host", "driver":
                if more in checks and attempt(checks[more], bad, how):
                    noticed.append(more)
            missed += wanted not in noticed
            print(f"fault: {name}: {'noticed by ' + ', '.join(noticed) if noticed else 'NOT NOTICED'}{'' if wanted in noticed else f', but {wanted} was to notice'}", flush=True)
        failed |= bool(missed)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
