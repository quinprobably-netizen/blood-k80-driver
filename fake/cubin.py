"""Synthetic CUDA-shaped ELF files for the offline fake driver only."""
import os
import struct


def make_cubin(path, entries):
    """Build a minimal valid 64-bit little-endian EM_CUDA (190) ELF with `.text.<name>` sections."""
    shstr = bytearray(b"\0.shstrtab\0")
    name_offs = []
    for name in entries:
        name_offs.append(len(shstr))
        shstr.extend(f".text.{name}\0".encode())
    n_sec = 2 + len(entries)
    phoff = 64
    shoff = phoff + 56
    str_off = shoff + n_sec * 64
    code_off = (str_off + len(shstr) + 15) & ~15
    total = code_off + 16
    buf = bytearray(total)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH", buf, 0,
        b"\x7fELF\x02\x01\x01" + b"\0" * 9,
        2, 190, 1, 0, phoff, shoff, 0, 64, 56, 1, 64, n_sec, 1,
    )
    struct.pack_into("<IIQQQQQQ", buf, phoff, 1, 5, code_off, 0, 0, 16, 16, 16)
    struct.pack_into("<IIQQQQIIQQ", buf, shoff + 64, 1, 3, 0, 0, str_off, len(shstr), 0, 0, 1, 0)
    for idx, off in enumerate(name_offs):
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + (2 + idx) * 64, off, 1, 6, 0, code_off, 16, 0, 0, 16, 0)
    buf[str_off:str_off + len(shstr)] = shstr
    buf[code_off:code_off + 16] = b"\x00" * 16
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(buf)
    return path
