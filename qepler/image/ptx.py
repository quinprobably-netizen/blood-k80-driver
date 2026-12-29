"""Prints the PTX from which NVIDIA's assembler makes the references in nvidia/.

  ptx.py uniform   the ten kernels by name and arguments, all with the same small body
  ptx.py varied    the same ten with bodies that differ in length, registers, EXITs and reads of the block number
  ptx.py hex FILE  what the assembler made, as the text that nvidia/ keeps
  ptx.py feeds     one instruction feeding the next, for pairs that finished kernels rarely have
"""
import sys

NAMES = ["fitq_input"] + [f"fitq_project_{c}" for c in ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")]
COMPAT_NAMES = ["fitq_compat_input"] + [f"fitq_compat_project_{c}" for c in ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")]
HEAD = ".version 7.4\n.target sm_37\n.address_size 64\n"


def entry(name, body):
    # Eight pointers, then n_out and n_in.
    params = [f"  .param .u64 {name}_param_{k}" for k in range(8)] + [f"  .param .u32 {name}_param_{k}" for k in (8, 9)]
    lines = "\n".join("  " + line for line in body)
    return f".visible .entry {name}(\n" + ",\n".join(params) + f"\n)\n{{\n{lines}\n}}\n"


def body(name, exits, live, reads):
    """A kernel that leaves early in `exits` places, keeps `live` values at once and reads `reads` parts of the block number.

    One or two of them. For a read of the third NVIDIA adds a record of its own, which ours don't need.
    """
    out = [".reg .pred %p<20>;", ".reg .b32 %r<400>;", ".reg .f32 %f<400>;", ".reg .b64 %rd<20>;",
           f"ld.param.u64 %rd1, [{name}_param_6];", f"ld.param.u32 %r1, [{name}_param_8];", "mov.u32 %r6, %tid.x;",
           "mov.u32 %r4, %ntid.x;", "mov.u32 %r5, %ntid.y;", "add.u32 %r7, %r4, %r5;"]
    for k in range(reads):
        out += [f"mov.u32 %r{10 + k}, %ctaid.{'xyz'[k]};", f"add.u32 %r7, %r7, %r{10 + k};"]
    for k in range(exits):
        out += [f"setp.ge.u32 %p{k + 1}, %r7, %r1;", f"@%p{k + 1} bra L{k};", f"add.u32 %r7, %r7, {k + 3};"]
    out += ["shl.b32 %r9, %r6, 2;", "cvt.u64.u32 %rd2, %r9;", "add.u64 %rd4, %rd1, %rd2;"]
    for k in range(live):
        out += [f"ld.global.f32 %f{k + 1}, [%rd4+{4 * k * 33}];"]
    for k in range(live):
        out += [f"fma.rn.f32 %f{101 + k}, %f{1 + k}, %f{1 + (k + 1) % live}, %f{1 + (k + 2) % live};"]
    for k in range(live):
        out += [f"st.global.f32 [%rd4+{4 * k * 33 + 65536}], %f{101 + (k * 7) % live};"]
    out += ["st.global.u32 [%rd4], %r7;"]
    for k in range(exits):
        out += [f"L{k}:"]
    return out + ["ret;"]


# How x becomes y, by name. The k-th word of a load goes through each.
FEED = {
    "shfl": ["shfl.bfly.b32 %y{k}, %x{k}, 4, 31;"], "shfl_lane": ["shfl.idx.b32 %y{k}, %r9, %x{k}, 31;"],
    "imul": ["mul.lo.s32 %y{k}, %x{k}, -1531928365;"], "shr": ["shr.u32 %y{k}, %x{k}, 5;"], "shl": ["shl.b32 %y{k}, %x{k}, 5;"],
    "and": ["and.b32 %y{k}, %x{k}, 252645135;"], "add": ["add.s32 %y{k}, %x{k}, 12345;"],
    "fmul": ["mul.f32 %f1, %x{k}, 0f3DB504F3;", "mov.b32 %y{k}, %f1;"],
    "shfl_shfl": ["shfl.bfly.b32 %z{k}, %x{k}, 4, 31;", "shfl.bfly.b32 %y{k}, %z{k}, 8, 31;"],
    "shfl_imul": ["shfl.bfly.b32 %z{k}, %x{k}, 4, 31;", "mul.lo.s32 %y{k}, %z{k}, -1531928365;"],
    "fmul_fmul": ["mul.f32 %f1, %x{k}, 0f3DB504F3;", "mul.f32 %f2, %f1, 0f5F800000;", "mov.b32 %y{k}, %f2;"],
    "imul_shfl": ["mul.lo.s32 %z{k}, %x{k}, -1531928365;", "shfl.bfly.b32 %y{k}, %z{k}, 8, 31;"],
    "shr_shfl": ["shr.u32 %z{k}, %x{k}, 5;", "shfl.bfly.b32 %y{k}, %z{k}, 8, 31;"],
}
WIDTHS = {1: ("ld.global.b32 %x0, [%rd1];", "st.global.b32 [%rd2], %y0;"),
          2: ("ld.global.v2.b32 {%x0, %x1}, [%rd1];", "st.global.v2.b32 [%rd2], {%y0, %y1};"),
          4: ("ld.global.v4.b32 {%x0, %x1, %x2, %x3}, [%rd1];", "st.global.v4.b32 [%rd2], {%y0, %y1, %y2, %y3};")}


def feeds():
    out = []
    for how, lines in FEED.items():
        for n, (load, store) in WIDTHS.items():
            name = f"{how}_{32 * n}"
            out += [f".visible .entry {name}(.param .u64 {name}_a, .param .u64 {name}_b)\n{{",
                    "  .reg .b32 %x<4>;", "  .reg .b32 %y<4>;", "  .reg .b32 %z<4>;", "  .reg .b32 %r<10>;", "  .reg .f32 %f<3>;",
                    "  .reg .b64 %rd<9>;", f"  ld.param.u64 %rd1, [{name}_a];", f"  ld.param.u64 %rd2, [{name}_b];",
                    # Each lane has its own address, or the assembler sees that an exchange changes nothing.
                    "  mov.u32 %r9, %tid.x;", f"  mul.wide.u32 %rd3, %r9, {4 * n};", "  add.u64 %rd1, %rd1, %rd3;",
                    "  add.u64 %rd2, %rd2, %rd3;", "  " + load]
            out += ["  " + line.format(k=k) for k in range(n) for line in lines]
            out += ["  " + store, "  ret;", "}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    # The assembler lists the kernels of a file from the last one to the first.
    args = sys.argv[1:]
    compat = "--compat" in args
    args = [a for a in args if a != "--compat"]
    names = COMPAT_NAMES if compat else NAMES
    if args == ["uniform"]:
        print(HEAD + "\n".join(entry(n, body(n, 1, 1, 2)) for n in names[::-1]), end="")
    elif args == ["varied"]:
        print(HEAD + "\n".join(entry(n, body(n, k % 6, 2 + 6 * k, 1 + k % 2)) for k, n in reversed(list(enumerate(names)))), end="")
    elif args == ["feeds"]:
        print(HEAD + feeds(), end="")
    elif args[:1] == ["hex"] and len(args) == 2:
        with open(args[1], "rb") as f:
            data = f.read()
        print("\n".join(data[n:n + 64].hex() for n in range(0, len(data), 64)))
    else:
        raise SystemExit(__doc__)
