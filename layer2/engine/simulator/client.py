"""A small program over drm_worker.c and fake_drm.c, for check.py alone. It does by hand what a FITQ executor has to do, with
nothing from the Blood packages but the planner's bytes:

  client.py LIBRARY PLANNER < job     y of every projection on standard output, or status 1 and nothing there

`job` is a pickle that check.py wrote. A projection with 2 for `vectors` is one input and one projection launch for two tokens: x
holds both, and so does what comes back. With `resident` all projections of a die and shape share one set of 19 buffers. The rest
of its keys spoil something: `unmap` takes buffers away before the launch, `alias` maps one buffer in the place of another,
`patch` changes words of the planner's records.
"""
import ctypes
import pickle
import struct
import subprocess
import sys
import time

UNWRITTEN = struct.pack("<I", 0xFFA5A5A5)
SILENT = -1000000
LIMIT_MS = 30000


class Failed(Exception):
    pass


class File:
    """One die: one address space with one channel."""

    def __init__(self, lib, die):
        self.lib = lib
        path = b"/fake/peer" if die else b"/fake/nouveau"
        self.file = self.said("open", (lib.k80_drm_open_peer if die else lib.k80_drm_open)(path, len(path), LIMIT_MS))
        self.next = 1 << 32
        self.number = 0
        self.ioctl(3, 0x50, struct.pack("<2Q", 0xF000000000, 0x1000000000))
        self.channel, = struct.unpack_from("<i", self.ioctl(3, 0x42, struct.pack("<2I", 0xFFFFFFFF, 1).ljust(88, b"\0")), 8)
        self.ioctl(1, 0x44, struct.pack("<iIi", self.channel, 0xA1C0, 0xA1C0))

    def said(self, what, code):
        if code < 0:
            raise Failed(f"{what}: {'silent' if code == SILENT else code}")
        return code

    def ioctl(self, way, number, record, array=None, pointer=0):
        r = ctypes.create_string_buffer(record, len(record))
        words = (ctypes.c_uint32 * 2)(pointer, 0)
        request = way << 30 | len(record) << 16 | 0x64 << 8 | number
        self.said(f"ioctl {number:#x}", self.lib.k80_drm_ioctl(self.file, request, r, len(record), words, 2 if array else 0, array, len(array or b""), LIMIT_MS))
        return r.raw

    def buffer(self, size, video=False, at=None):
        """(address, handle, window, bytes) of a mapped buffer."""
        r = self.ioctl(3, 0x80, struct.pack("<2I3Q4I", 0, 2 if video else 0x1C, size + 4095 & ~4095, 0, 0, 0, 0, 0, 0))
        handle, _, size, _, window = struct.unpack_from("<2I3Q", r)
        if at is None:
            at = self.next
        self.next = max(self.next, at + size + 0x3FFFF & ~0x1FFFF)
        self.bind(0, handle, at, size)
        return at, handle, window, size

    def bind(self, op, handle, at, size):
        self.ioctl(3, 0x51, struct.pack("<I", 1).ljust(40, b"\0"), struct.pack("<4I3Q", op, 0, handle, 0, at, 0, size), 32)

    def drop(self, b):
        self.bind(1, 0, b[0], b[3])
        self.said("unmap", self.lib.k80_drm_unmap(self.file, b[2], LIMIT_MS))
        self.ioctl(1, 0x09, struct.pack("<2I", b[1], 0))

    def store(self, b, data, start=0):
        self.said("store", self.lib.k80_drm_store(self.file, b[2], b[3], start, data, len(data), LIMIT_MS))

    def load(self, b, size, start=0):
        out = ctypes.create_string_buffer(size)
        self.said("load", self.lib.k80_drm_load(self.file, b[2], b[3], start, out, size, LIMIT_MS))
        return out.raw

    def execute(self, push=None):
        self.ioctl(3, 0x52, struct.pack("<2I", self.channel, 1 if push else 0).ljust(40, b"\0"), struct.pack("<Q2I", *push, 0) if push else None, 32)

    def idle(self, b):
        try:
            self.ioctl(1, 0x82, struct.pack("<2I", b[1], 1))
        except Failed as e:
            if str(e).endswith(": -16"):
                return False
            raise
        return True

    def close(self):
        self.ioctl(1, 0x43, struct.pack("<i", self.channel))
        self.said("close", self.lib.k80_drm_close(self.file, LIMIT_MS))


def commands(code, stack, launch, fence, number):
    """The setup of Mesa's nve4_compute.c, the planner's six words and nouveau's fence."""
    def send(method, *data, channel=1):
        return [1 << 29 | len(data) << 16 | channel << 13 | method // 4, *data]

    def wide(n):
        return n >> 32, n & 0xFFFFFFFF
    words = send(0, 0xA1C0) + send(0x790, *wide(stack)) + send(0x2E4, 0, 0x20000, 0xFF) + send(0x2F0, 0, 0x20000, 0xFF)
    words += send(0x77C, 0xFF000000) + send(0x214, 0xFE000000) + send(0x1608, *wide(code)) + send(0x310, 0x400)
    words += [3 << 29 | 64 << 16 | 1 << 13 | 0x248 // 4] + [0x38000 | 63 - i for i in range(64)]
    words += [4 << 29 | 1 << 13 | 0x110 // 4] + send(0x1698, 0x1001)
    words += list(launch) + send(0x10, *wide(fence), number, 2, 0, channel=0)
    return struct.pack(f"<{len(words)}I", *words)


class Set:
    """The 19 buffers of one projection."""

    def __init__(self, card, p, codes):
        self.card = card
        rows, inputs, count = p["rows"], p["inputs"], p["vectors"]
        two = "2" if count == 2 else ""
        self.programs = f"fitq_input{two}", f"fitq_project{two}_{p['format']}"
        # Behind the second y is room for what a block too many would write, as in the executor.
        sizes = [len(p["streams"]), 4 * rows, inputs // 8, rows // 8, rows,
                 4 * inputs * count, 4 * rows * count + (512 if count == 2 else 0), 4 * (inputs + 128) * count]
        for name in self.programs:
            sizes += [len(codes[name]) + 256, 512, 256]
        # The streams lie across a multiple of 4 GiB.
        at = (card.next + 0x1FFFF >> 32) + 1 << 32
        self.b = [card.buffer(sizes[0], at=at - 4096)] + [card.buffer(n) for n in sizes[1:]]
        self.b += [card.buffer(13 * 0x20000, video=True)] + [card.buffer(4096) for _ in range(4)]
        # Fresh code never changes afterwards.
        for slot, name in zip((8, 11), self.programs):
            card.store(self.b[slot], codes[name])
        self.sizes = sizes

    def drop(self):
        for b in self.b:
            self.card.drop(b)


def launch(card, s, slot, record, step, patch=()):
    """One stage: descriptor and bank, commands, fence. Returns once the kernel has nothing left to do."""
    b, record = s.b, bytearray(record)
    for at, word in patch:
        struct.pack_into("<I", record, at, word)
    record = bytes(record)
    card.store(b[slot + 2], record[:256])
    card.store(b[slot + 1], record[256:768])
    card.number += 1
    text = commands(b[slot][0], b[14][0], struct.unpack("<6I", record[768:]), b[17 + step][0], card.number)
    card.store(b[15 + step], text)
    card.store(b[17 + step], bytes(16))
    card.execute((b[15 + step][0], len(text)))
    until = time.monotonic() + 30
    while True:
        over = card.idle(b[17 + step])
        seen, = struct.unpack("<I", card.load(b[17 + step], 4))
        if seen == card.number:
            return
        if seen or over or time.monotonic() > until:
            raise Failed(f"fence of stage {step}: {seen}")
        time.sleep(0.0001)


def healthy(card, b):
    card.execute()
    while not card.idle(b):
        time.sleep(0.0001)


def missing(data):
    return [n for n in range(len(data) // 4) if data[4 * n:4 * n + 4] == UNWRITTEN]


def snapshot(card, s):
    return [card.load(b, b[3]) for b in s.b[:14]]


def project(card, s, p, planner, spoil):
    rows, inputs, count, b = p["rows"], p["inputs"], p["vectors"], s.b
    spans = [(b[n][0], s.sizes[n]) for n in range(14)]
    if p["mask"] is None:
        spans[4] = 0, 0
    request = struct.pack("<2I", rows, inputs) + b"".join(struct.pack("<2Q", *x) for x in spans)
    plan = subprocess.run([planner, p["format"]], input=request, capture_output=True)
    if plan.returncode or len(plan.stdout) != 2 * 792:
        raise Failed(f"planner: {plan.stderr.decode()}")
    patch = [list(spoil.get("patch", {}).get(step, ())) for step in (0, 1)]
    if count == 2:
        # The planner's tool plans for one vector. For two its records differ in the registers and in the mark behind the sizes.
        patch = [[(4 * 46, spoil["registers"][name] << 24), (256 + 0x18C, 2)] + more for name, more in zip(s.programs, patch)]
    for n, name in enumerate(("streams", "row_scales", "input_signs", "output_signs", "mask", "x")):
        if p[name] is not None:
            card.store(b[n], p[name])
    card.store(b[6], UNWRITTEN * (s.sizes[6] // 4))
    card.store(b[7], UNWRITTEN * (s.sizes[7] // 4))
    for to, source in spoil.get("alias", ()):
        card.bind(0, b[source][1], b[to][0], b[to][3])
    for n in spoil.get("unmap", ()):
        card.bind(1, 0, b[n][0], b[n][3])
    before = snapshot(card, s)
    launch(card, s, 8, plan.stdout[:792], 0, patch[0])
    # A vector's sums and their total for each block, then a gap up to the next vector.
    filled = [(4 * (inputs + 128) * n, 4 * (inputs + 128) * n + 4 * (inputs + inputs // 128)) for n in range(count)]
    scratch = card.load(b[7], s.sizes[7])
    absent = [n for n, (low, high) in enumerate(filled) if missing(scratch[low:high])]
    if absent:
        raise Failed(f"words of scratch never came{f', vectors {absent}' if count == 2 else ''}")
    launch(card, s, 11, plan.stdout[792:], 1, patch[1])
    early = card.load(b[6], 4 * rows * count)
    while not card.idle(b[6]):
        time.sleep(0.0001)
    # Two questions, as the native session asks them.
    healthy(card, b[6])
    healthy(card, b[6])
    y = card.load(b[6], 4 * rows * count)
    absent = [n for n in range(count) if missing(y[4 * rows * n:4 * rows * (n + 1)])]
    if early != y or absent:
        raise Failed(f"words of y never came{f', vectors {absent}' if count == 2 else ''}")
    # Not a byte may have changed but the words that the kernels store, and the records that this program wrote itself.
    after = snapshot(card, s)
    before[6] = y + before[6][len(y):]
    for low, high in filled:
        before[7] = before[7][:low] + after[7][low:high] + before[7][high:]
    changed = [n for n in range(14) if n not in (9, 10, 12, 13) and before[n] != after[n]]
    if changed and not spoil.get("changes"):
        raise Failed(f"buffers {changed} changed")
    return y


def main():
    lib = ctypes.CDLL(sys.argv[1])
    for name in ("open", "open_peer", "ioctl", "store", "load", "unmap", "close"):
        getattr(lib, "k80_drm_" + name).restype = ctypes.c_int64
    p8, u64, u32, size = ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t
    lib.k80_drm_open.argtypes = lib.k80_drm_open_peer.argtypes = [p8, size, u32]
    lib.k80_drm_ioctl.argtypes = [u64, u32, p8, size, ctypes.POINTER(u32), size, p8, size, u32]
    lib.k80_drm_store.argtypes = lib.k80_drm_load.argtypes = [u64, u64, u64, u64, p8, size, u32]
    lib.k80_drm_unmap.argtypes, lib.k80_drm_close.argtypes = [u64, u64, u32], [u64, u32]
    job = pickle.load(sys.stdin.buffer)
    global LIMIT_MS
    LIMIT_MS = job.get("limit", LIMIT_MS)
    out, cards, sets = [], {}, {}
    try:
        for die in range(1 + max(p["die"] for p in job["projections"])):
            cards[die] = File(lib, die)
        for p in job["projections"]:
            card = cards[p["die"]]
            key = p["die"], p["format"], p["rows"], p["inputs"], p["vectors"]
            s = sets.get(key) or Set(card, p, job["codes"])
            out.append(project(card, s, p, sys.argv[2], job))
            if job["resident"]:
                sets[key] = s
            else:
                s.drop()
        for s in sets.values():
            s.drop()
        for card in cards.values():
            card.close()
    except Failed as e:
        print(f"client: {e}", file=sys.stderr)
        return 3 if lib.k80_drm_quarantined() else 1
    sys.stdout.buffer.write(b"".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
