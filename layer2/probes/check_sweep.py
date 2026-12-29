"""Check a saved probe result against the intended run. Reads no device."""
import hashlib
import re
import struct
import sys


def round32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def expected(mode, program, lanes, rounds):
    sides = 1 if mode == "probe" else 2
    signed = program in {"dequant", "offset"}
    add = program.endswith("offset")
    block = bytearray()
    previous = [None] * sides
    # The byte schedule repeats every 256 steps. Inputs reset at multiples
    # of four and the reset vector's period divides 256.
    for j in range(min(256, rounds)):
        current = []
        for side in range(sides):
            values = []
            for i in range(lanes):
                q = (37*i + 19*j + 83*side - 3) & 255
                if signed and q > 127:
                    q -= 256
                x = previous[1-side][i] if sides == 2 and j % 4 else (8 - ((i+j+3*side) & 31))/4
                values.append(round32(q/2 + x if add else q/2 * x))
            current.append(values)
            block.extend(struct.pack(f"<{lanes}f", *values))
        previous = current
    h = hashlib.sha256()
    for _ in range(rounds // 256):
        h.update(block)
    h.update(block[:(rounds % 256) * sides * lanes * 4])
    return h.hexdigest()


def check(mode, program, lanes, rounds, raw):
    if mode not in {"probe", "contexts", "dual"} or program not in {"dequant", "offset", "unsigned_weight", "unsigned_offset"}:
        raise ValueError("unknown probe or program")
    if not (1 <= lanes <= 1024 and 1 <= rounds <= 100000):
        raise ValueError("out of range")
    fields = raw.decode("ascii").removesuffix("\n").split(" ")
    if len(fields) != 6 or fields[:3] != [program, str(lanes), str(rounds)] or not raw.endswith(b"\n"):
        raise ValueError("unexpected record")
    for slot, fence in enumerate(fields[3:5]):
        if not re.fullmatch(r"(0|[1-9][0-9]{0,9})(,(0|[1-9][0-9]{0,9})){3}", fence):
            raise ValueError("invalid fence field")
        words = list(map(int, fence.split(",")))
        wanted = (rounds, 0) if mode == "probe" else (2*rounds-1, 2*rounds)
        if max(words) > 0xffffffff or words[0] != wanted[slot] or (mode == "probe" and slot and any(words)):
            raise ValueError("unexpected fence")
    if fields[-1] != expected(mode, program, lanes, rounds):
        raise ValueError("wrong output digest")


if __name__ == "__main__":
    try:
        _, mode, program, lanes, rounds = sys.argv
        check(mode, program, int(lanes), int(rounds), sys.stdin.buffer.read(257))
    except (ValueError, OverflowError) as e:
        sys.exit(f"rejected: {e}")
    print("digest and sequence match")
