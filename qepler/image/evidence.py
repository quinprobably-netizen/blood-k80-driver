"""Makes the tables in nvidia/ from listings of NVIDIA's code, and reads them again.

  evidence.py LISTING...     what cuobjdump -sass printed, writes nvidia/pairs.tsv and nvidia/forms.tsv
  evidence.py --abi CUBIN    a K80 image known to run, writes nvidia/abi.tsv

pairs.tsv  the fewest cycles that NVIDIA leaves in each kind of dependency, how often it occurs, and where the shortest is
abi.tsv    how that image hands the arguments to the ten kernels, and nothing else of it
forms.tsv  the instruction forms (operands at 0) that its code has, and how often
Files are named by the first 12 digits of the SHA-256 of their code words, not by their kernels.
"""
import collections
import hashlib
from pathlib import Path
import sys

import cubin
import hazards
import launch
import listing
import words

HERE = Path(__file__).resolve().parent
# Fewer examples than this say little about the shortest distance there can be.
ENOUGH = 20
FP64 = {"DADD", "DMUL", "F2F.F64.F32", "F2F.F32.F64"}


def grouped(key):
    """The key by families of instructions.

    Keep FP64 producers distinct (`DADD`/`DMUL` latency 10, `DMUL` reuse 3, `F2F` latency 9) while
    grouping FP64 consumers with arithmetic (they share the arithmetic read/write pipeline stages).
    """
    what, first, place, second, role = key
    sf = hazards.family(second)
    if sf in FP64:
        sf = "arithmetic"
    return what, hazards.family(first), place, sf, role


def gather(paths):
    pairs, times, forms, files, disagree = {}, collections.Counter(), collections.Counter(), {}, []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            kernels = listing.read(f)
        digest = hashlib.sha256(b"".join(w.to_bytes(8, "little") for c in kernels.values() for _, _, w, _ in c)).hexdigest()[:12]
        # The same image twice would count everything twice.
        if digest in files:
            continue
        files[digest] = Path(path).stem, len(kernels), sum(map(len, kernels.values()))
        for code in kernels.values():
            def note(key, cycles, at):
                times[key] += 1
                if key not in pairs or cycles < pairs[key][0]:
                    pairs[key] = cycles, digest, at
            hazards.witness(code, note)
            for at, text, word, _ in code:
                wrong = words.compare(word, at, text)
                if wrong:
                    disagree.append(f"{text}: {wrong}")
                elif words.read(word, at):
                    forms[words.read(word, at).kind, words.form(word)] += 1
    return pairs, times, forms, files, disagree


def write(paths, out_dir=None, prefix=""):
    pairs, times, forms, files, disagree = gather(paths)
    odd = [d for d in disagree if not d.startswith("LOP.OR.X ")]
    if odd:
        raise SystemExit(f"words.py reads {len(odd)} words otherwise than NVIDIA: {odd[:3]}")
    base = Path(out_dir) if out_dir else HERE / "nvidia"
    with open(base / f"{prefix}pairs.tsv", "w", encoding="utf-8") as f:
        f.write("# Shortest distances in cycles in NVIDIA's sm_37 code. Made by evidence.py, see README.md.\n")
        for digest, (name, kernels, words_) in sorted(files.items(), key=lambda x: x[1]):
            f.write(f"# {digest} {name}, {kernels} kernels, {words_} words\n")
        f.write("# dependency\tfirst\tplace\tsecond\trole\tcycles\ttimes\tfile\taddress of the second\n")
        for key in sorted(pairs):
            cycles, digest, at = pairs[key]
            f.write("\t".join(key) + f"\t{cycles}\t{times[key]}\t{digest}\t{at:#x}\n")
    with open(base / f"{prefix}forms.tsv", "w", encoding="utf-8") as f:
        f.write("# Instruction forms in the same code, with every operand at 0. Made by evidence.py.\n")
        for (kind, form), n in sorted(forms.items()):
            f.write(f"{kind}\t{form:#018x}\t{n}\n")
    print(f"{len(files)} files, {sum(k for _, k, _ in files.values())} kernels, {sum(w for _, _, w in files.values())} words, "
          f"{sum(forms.values())} of them known here and read as NVIDIA reads them, {len(pairs)} kinds of dependency")


def rows(name, folder="nvidia"):
    for line in (HERE / folder / name).read_text("utf-8").splitlines():
        if line[0] != "#":
            yield line.split("\t")


class Limits:
    """The least cycles for each kind of dependency."""

    def __init__(self, compat=False):
        self.compat = compat
        self.exact, self.wide = {}, {}
        sources = [("nvidia", "pairs.tsv")]
        form_sources = [("nvidia", "forms.tsv")]
        if compat:
            sources.append(("compat", "fp64-pairs.tsv"))
            form_sources.append(("compat", "fp64-forms.tsv"))
        for folder, name in sources:
            for *key, cycles, times, _, _ in rows(name, folder):
                key = tuple(key)
                c, t = int(cycles), int(times)
                if key in self.exact:
                    self.exact[key] = min(self.exact[key][0], c), self.exact[key][1] + t
                else:
                    self.exact[key] = c, t
                g = grouped(key)
                least, seen = self.wide.get(g, (hazards.FAR, 0))
                self.wide[g] = min(least, c), seen + t
        self.forms = {}
        for folder, name in form_sources:
            for _, form, n in rows(name, folder):
                f = int(form, 16)
                self.forms[f] = self.forms.get(f, 0) + int(n)

    def least(self, key):
        """(cycles, examples, why) or None if NVIDIA's code has nothing to compare with.

        All arithmetic has one latency there, whatever reads the result, so families count together. A place that is
        written again is safe once arithmetic may write it: loads and exchanges write later than that.
        """
        what, first, place, second, role = grouped(key)
        ways = [((what, first, place, second, role), "same families")]
        if what in ("reuse", "rewrite") and second in ("load", "SHFL"):
            ways.append(((what, first, place, "arithmetic", role), "as before arithmetic"))
        found = [(*self.wide[w], why) for w, why in ways if self.wide.get(w, (0, 0))[1] >= ENOUGH]
        if found:
            return min(found)
        found = self.exact.get(key)
        return (*found, "same kinds, few examples") if found else None


def sections(data):
    """Name -> content. Unlike cubin.py it also reads images that hold more than ours."""
    head = cubin.HEADER.unpack_from(data)
    rows = [cubin.SECTION.unpack_from(data, head[6] + 64 * n) for n in range(head[12])]
    names = rows[head[13]][4]
    return {data[names + s[0]:data.index(b"\0", names + s[0])].decode(): data[s[4]:s[4] + s[5]] for s in rows if s[1] != cubin.NOBITS}


def told(data, names=None):
    """What an image says about the launch of our ten names."""
    head, own = cubin.HEADER.unpack_from(data), sections(data)
    out = {"header": f"{data[:16].hex()} {head[1]} {head[2]} {head[3]:#x} {head[7]:#x}"}
    for kernel in (names or launch.NAMES):
        facts = []
        for form, tag, value in cubin.records(own[f".nv.info.{kernel}"]):
            if tag == cubin.PARAM_BANK:
                facts.append(f"{tag:#x}:{value[1]:#x}")
            elif tag == cubin.PARAM:
                facts.append(f"{tag:#x}:" + ",".join(f"{v:#x}" for v in value))
            elif tag in (cubin.API, cubin.PARAM_BYTES):
                facts.append(f"{tag:#x}:{value if form != cubin.SIZED else value[0]:#x}")
        out[kernel] = " ".join(facts) + f" bank:{len(own[f'.nv.constant0.{kernel}']):#x}"
    return out


def write_abi(path):
    with open(HERE / "nvidia/abi.tsv", "w", encoding="utf-8") as f:
        data = Path(path).read_bytes()
        f.write(f"# Launch metadata of the K80 image with SHA-256 {hashlib.sha256(data).hexdigest()}\n")
        for name, facts in told(data).items():
            f.write(f"{name}\t{facts}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--abi":
        write_abi(*sys.argv[2:])
        raise SystemExit
    if sys.argv[1] == "--compat-fp64":
        write(sys.argv[2:], out_dir=HERE / "compat", prefix="fp64-")
        raise SystemExit
    write(sys.argv[1:])
