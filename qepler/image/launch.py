"""What a launch of these kernels needs: the code against its metadata, and the code run with arguments that go through it.

The host hands ten slots of 64 bits to cuLaunchKernel (`k80_launch_u64` in ../../cuda/launch.c). The driver copies from each
slot the bytes that the metadata names, to the place that it names. `bank` does the same, so that a wrong offset or
width gives the kernel wrong arguments here too.
"""
import struct

import hazards
import words

NAMES = ["fitq_input"] + [f"fitq_project_{c}" for c in ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")]
COMPAT_NAMES = ["fitq_compat_input"] + [f"fitq_compat_project_{c}" for c in ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")]
SLOTS = [8] * 8 + [4] * 2
# What the driver itself puts below the arguments: block width, block height, top of the stack.
DRIVER = {0x28, 0x2C, 0x44}
# Lane, block number in x and y. NVIDIA's code reads the same numbers for the same names.
SPECIAL = {0x21: "SR_TID.X", 0x25: "SR_CTAID.X", 0x26: "SR_CTAID.Y"}
SELF, NOP = 0x12007FFFFC1C003C, 0x85800000001C3C02


def words_of(code):
    return struct.unpack(f"<{len(code) // 8}Q", code)


def instructions(code):
    """[(address, Word or None, control byte)] and the code words, without the control words."""
    all_ = words_of(code)
    return [(8 * n, words.read(w, 8 * n), all_[n & ~7] >> 2 + 8 * (n % 8 - 1) & 0xFF) for n, w in enumerate(all_) if n % 8]


def live(code):
    """The part before the ending: up to the last EXIT."""
    listed = instructions(code)
    last = max((n for n, (_, w, _) in enumerate(listed) if w and w.kind == "EXIT"), default=-1)
    return listed[:last + 1]


def code_facts(kernel, limits):
    """Everything wrong with the words of a kernel, and with what its metadata says about them."""
    wrong, code, all_ = [], kernel.code, words_of(kernel.code)

    def need(what, right, more=""):
        if not right:
            wrong.append(f"{what} {more}".rstrip())
    for n in range(0, len(all_), 8):
        need("control word", all_[n] >> 58 == 2 and all_[n] & 3 == 0, f"at {8 * n:#x}")
    listed, body = instructions(code), live(code)
    unknown = [at for at, w, _ in listed if w is None]
    need("unknown instruction", not unknown, f"at {unknown[0]:#x}" if unknown else "")
    need("no EXIT", body)
    if wrong:
        return wrong
    for at, w, hint in body:
        n = at // 8
        need("an instruction form that NVIDIA's code never has", words.form(all_[n]) in limits.forms, f"at {at:#x}: {all_[n]:#018x}")
        need("control byte", hazards.cycles(hint) is not None and hint != hazards.ISSUE_BOTH, f"{hint:#x} at {at:#x}")
        need("joins, but nothing sets a place to join", not w.joins, f"at {at:#x}")
        if w.bank:
            bank, offset = w.bank
            width = w.bank_bytes
            whole = any(a <= offset and offset + width <= a + size for a, size in ((kernel.param_at + p, s) for p, s in kernel.params.values()))
            need("reads a constant that nobody sets", bank == 0 and offset % width == 0 and (whole or (width == 4 and offset in DRIVER)), f"c[{bank:#x}][{offset:#x}] at {at:#x}")
        if w.kind == "S2R":
            need("special register", w.special in SPECIAL, f"{w.special:#x} at {at:#x}")
        if w.wide > 1:
            data = all_[n] >> 2 & 0xFF
            need("a wide register that is not aligned", data == words.RZ or data % w.wide == 0, f"at {at:#x}")
        for reg, width in w.wide_regs:
            need("a wide register that is not aligned", reg == words.RZ or reg % width == 0, f"at {at:#x}")
        if w.offset is not None:
            address = all_[n] >> 10 & 0xFF
            need("an address that is not aligned", address % 2 == 0 and address != words.RZ, f"at {at:#x}")
        if w.kind == "BRA":
            # NVIDIA names the control word where the target is the first of a group, and nothing outside the kernel.
            need("branch target", 0 <= w.target < len(code) and w.target % 8 == 0 and w.target % 64 != 8, f"{w.target:#x} at {at:#x}")
    ending = [(at, all_[at // 8]) for at, _, _ in listed[len(body):]]
    need("ending", ending and ending[0][1] == SELF and all(w == NOP for _, w in ending[1:]))
    used = 1 + max((int(p[1:]) for _, w, _ in body for p in [p for p, _ in w.reads] + w.writes if p[0] == "R"), default=0)
    need("registers", kernel.registers == used and used <= 255, f"{kernel.registers} are set aside and {used} used")
    exits = [at for at, w, _ in body if w.kind == "EXIT"]
    blocks = [at for at, w, _ in body if w.kind == "S2R" and w.special in (0x25, 0x26, 0x27)]
    need("list of EXITs", kernel.exits == exits, f"{kernel.exits} and in the code {exits}")
    need("list of reads of the block number", kernel.block_reads == blocks, f"{kernel.block_reads} and in the code {blocks}")
    need("stack", kernel.stack == (0, 0, 0) and body[0][1].bank == (0, 0x44))
    need("metadata that asks for more than this code uses", not kernel.other, str(kernel.other))
    return wrong


def waits(kernel, limits):
    """(problems, [(family key, cycles here, least at NVIDIA's, its examples, why)])."""
    body = live(kernel.code)
    unknown = [at for at, w, _ in body if w is None]
    if unknown or not body:
        return [f"unknown instruction at {unknown[0]:#x}" if unknown else "no EXIT"], []
    try:
        found = hazards.distances(body)
    except ValueError as e:
        return [str(e)], []
    wrong, rows = [], []
    for key, (cycles, first, second) in found.items():
        # Nothing is left of a result after this long, whatever made it.
        if cycles >= hazards.FAR:
            continue
        least = limits.least(key)
        if least is None:
            wrong.append(f"{' '.join(key)}: {cycles} cycles from {first:#x} to {second:#x}, and NVIDIA's code has no such pair")
            continue
        rows.append((key, cycles, *least))
        if cycles < least[0]:
            wrong.append(f"{' '.join(key)}: {cycles} cycles from {first:#x} to {second:#x}, NVIDIA leaves {least[0]}")
    return wrong, rows


def signature(kernel):
    """The launch as the metadata has it: where the arguments start, how many bytes, and (offset, bytes) of each."""
    return kernel.param_at, kernel.param_bytes, tuple(kernel.params[n] for n in range(len(kernel.params)))


def bank(kernel, slots):
    """The words from c[0x0][0x140] on, as the driver makes them from slots of 64 bits."""
    if len(slots) != len(kernel.params):
        raise ValueError(f"{kernel.name} takes {len(kernel.params)} arguments, not {len(slots)}")
    out = bytearray(kernel.param_bytes)
    for n, slot in enumerate(slots):
        at, size = kernel.params[n]
        out[at:at + size] = struct.pack("<Q", slot)[:size]
    if kernel.param_at != 0x140:
        raise ValueError(f"{kernel.name}: the arguments start at {kernel.param_at:#x}")
    return list(struct.unpack(f"<{len(out) // 4}I", out))
