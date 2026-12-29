"""Planted faults: name -> (the image with one thing wrong, the check that has to notice)."""
import struct

import cubin
import launch


def put(data, at, form, value):
    out = bytearray(data)
    struct.pack_into(form, out, at, value)
    return bytes(out)


def all_of(data, name=None):
    image = cubin.Image(data)
    kernels = image.kernels()
    compat = "fitq_compat_input" in kernels
    input_name = "fitq_compat_input" if compat else "fitq_input"
    if name is None:
        name = "fitq_compat_project_fq4" if compat else "fitq_project_fq4"
    peer_name = "fitq_compat_project_fq5" if compat else "fitq_project_fq5"
    k, own, text = kernels[name], image.by_name[f".nv.info.{name}"], image.by_name[f".text.{name}"]
    header = image.sections_at + 64 * image.sections.index(text)
    symbol = image.by_name[".symtab"].at + 24 * k.number

    def record(tag, nth=0):
        """Where the value of a record starts."""
        at = 0
        for form, t, value in cubin.records(own.data):
            size = 4 * len(value) if form == cubin.SIZED else 0
            if t == tag:
                if not nth:
                    return own.at + at + (4 if form == cubin.SIZED else 2)
                nth -= 1
            at += 4 + size
        raise KeyError(tag)

    def word(at):
        return struct.unpack_from("<Q", data, text.at + at)[0]

    def code(at, w):
        return put(data, text.at + at, "<Q", w)

    def hint(at, value):
        """The same code, where the instruction at `at` leaves another number of cycles."""
        group, n = at & ~63, at % 64 // 8 - 1
        return code(group, word(group) & ~(0xFF << 2 + 8 * n) | value + 0x1F << 2 + 8 * n)
    body = launch.live(k.code)

    def first(kind, more=lambda w: True):
        return next(at for at, w, _ in body if w.kind == kind and more(w))
    height = next(at for at, w, _ in body if w.bank == (0, 0x2C))
    back = next((at, w) for at, w, _ in body if w.kind == "BRA" and w.target < at)
    # The last of a row of exchanges, the one that waits for all their results.
    waiting = next(at for at, w, h in body if w.kind == "SHFL" and h - 0x1F >= 10)
    exchange, load = first("SHFL"), first("LD.128") if any(w.kind == "LD.128" for _, w, _ in body) else first("LD.64")
    other = next(n for n in kernels if n not in (name, input_name))
    shared = image.by_name[".nv.info"]
    registers = next(shared.at + 12 * n + 8 for n in range(shared.size // 12)
                     if struct.unpack_from("<BBHI", shared.data, 12 * n)[1::2] == (cubin.REGISTERS, k.number))
    swapped = {n: v for n, v in kernels.items()}
    swapped[name], swapped[peer_name] = kernels[peer_name], kernels[name]
    mask_at = record(cubin.PARAM, 9 - 4) + 4
    exits = record(cubin.EXITS)
    first_in_group = ((back[1].target & ~63) + 8 - back[1].target) & 0xFFFFFF
    out = {
        "cut off by a byte": (data[:-1], "container"),
        "a byte too long": (data + b"\0", "container"),
        "for another card (sm_35)": (put(data, 48, "<I", 0x230523), "container"),
        "of another ABI": (put(data, 8, "<B", 8), "container"),
        "of a newer toolkit": (put(data, 20, "<I", 0x7E), "container"),
        "a symbol that names the next section": (put(data, symbol + 6, "<H", struct.unpack_from("<H", data, symbol + 6)[0] + 1), "container"),
        "a symbol that is no entry point": (put(data, symbol + 5, "<B", 0), "container"),
        "a symbol of the wrong size": (put(data, symbol + 16, "<Q", text.size - 64), "container"),
        "code that belongs to another symbol": (put(data, header + 44, "<I", text.info & 0xFF000000 | kernels[other].number), "container"),
        "too few registers in the section only": (put(data, header + 44, "<I", text.info - (1 << 24)), "container"),
        "too few registers in both places": (put(put(data, header + 44, "<I", text.info - (1 << 24)), registers, "<I", k.registers - 1), "code"),
        "an argument at another offset": (put(data, mask_at + 2, "<H", 0x28), "container"),
        "a pointer of four bytes": (put(data, mask_at + 4, "<I", 0x11F000), "abi"),
        "two arguments with each other's position": (put(put(data, mask_at, "<H", 5), record(cubin.PARAM, 9 - 5) + 4, "<H", 4), "container"),
        "fewer bytes of arguments": (put(data, record(cubin.PARAM_BYTES), "<H", 0x40), "container"),
        "an EXIT that the list has elsewhere": (put(data, exits, "<I", k.exits[0] + 8), "code"),
        "a read of the block number that the list has elsewhere": (put(data, record(cubin.BLOCK_READS), "<I", k.block_reads[0] + 8), "code"),
        "two kernels under each other's name": (cubin.transplant(data, swapped), "run"),
        "a branch to the first instruction of a group": (code(back[0], (word(back[0]) & ~(0xFFFFFF << 23)) | (((((word(back[0]) >> 23) & 0xFFFFFF) + first_in_group) & 0xFFFFFF) << 23)), "code"),
        "a branch into another kernel": (code(back[0], word(back[0]) + (1 << 20 << 23)), "code"),
        "the block's height never looked at": (code(height, word(height) - (1 << 23)), "run"),
        "an exchange with one cycle to its result": (hint(waiting, 1), "waits"),
        "the first instruction too early": (hint(8, 8), "waits"),
        "an instruction of the next generation": (code(load, 0xEED2000000070000), "code"),
        "a load through an odd register": (code(load, word(load) + (1 << 10)), "code"),
        "a constant that nobody sets": (code(8, word(8) + (1 << 23)), "code"),
        "a join without a place to join": (code(exchange, word(exchange) | 1 << 22), "code"),
        "an exchange under another mask": (code(exchange, word(exchange) ^ 1 << 35), "code"),
    }
    if compat:
        dadd = first("DADD")
        dadd_wait = next(at for at, w, h in body if w.kind == "DADD" and h - 0x1F >= 10)
        f2f = first("F2F.F64.F32")
        out["an unaligned FP64 register pair"] = (code(dadd, word(dadd) | (1 << 10)), "code")
        out["an FP64 conversion with one cycle to its reader"] = (hint(f2f, 1), "waits")
        out["an FP64 add shortened below ten cycles"] = (hint(dadd_wait, 9), "waits")
    return out
