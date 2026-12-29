"""ctypes access to the two libraries under test: the interpreter alone (Code) and the fake libcuda.so.1 (Card).

Only for check.py. Never point Card at a real driver: it takes the path of a library, and box.sh has none of NVIDIA's.
"""
import ctypes as C
import struct

import jobs
import machine

LANES, BANK_WORDS, WHY = 32, 128, 192


# ---- The interpreter ----

class Form(C.Structure):
    _fields_ = [("name", C.c_char_p), ("base", C.c_uint64), ("operands", C.c_uint64), ("uses", C.c_uint32)]


class Program(C.Structure):
    _fields_ = [("code", C.c_void_p), ("words", C.c_uint), ("registers", C.c_uint)]


class Param(C.Structure):
    _fields_ = [("at", C.c_uint16), ("bytes", C.c_uint16)]


class Kernel(C.Structure):
    _fields_ = [("name", C.c_char * 64), ("sha256", C.c_char * 65), ("program", Program), ("params", C.c_uint), ("param_bytes", C.c_uint),
                ("param", Param * 16)]


class Bank(C.Structure):
    _fields_ = [("word", C.c_uint32 * BANK_WORDS), ("given", C.c_uint8 * BANK_WORDS)]


class Buffer(C.Structure):
    _fields_ = [("name", C.c_char_p), ("at", C.c_uint64), ("bytes", C.c_uint64), ("in_", C.c_char_p), ("out", C.POINTER(C.c_uint32)),
                ("seen", C.POINTER(C.c_uint8))]


class Warp(C.Structure):
    _fields_ = [("r", C.c_uint32 * LANES * 256), ("have", C.c_uint32 * 256), ("p", C.c_uint32 * 8), ("known", C.c_uint32 * 8),
                ("carry", C.c_uint32), ("carry_known", C.c_uint32), ("active", C.c_uint32)]


TRACE = C.CFUNCTYPE(None, C.c_uint, C.POINTER(Warp))


class Code:
    """sm37_cpu.c alone."""

    def __init__(self, path):
        self.lib = lib = C.CDLL(path)
        lib.sm37_image_bytes.restype = C.c_size_t
        lib.sm37_image_bytes.argtypes = [C.c_char_p, C.c_size_t]
        lib.sm37_read.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.POINTER(Kernel), C.c_char_p]
        lib.sm37_decode.argtypes = [C.c_char_p, C.c_size_t, C.c_uint, C.POINTER(Program), C.c_char_p]
        lib.sm37_run.restype = C.c_uint64
        lib.sm37_run.argtypes = [C.POINTER(Program), C.POINTER(Bank), C.c_uint, C.POINTER(Buffer), C.c_uint, C.c_uint64, TRACE, C.c_char_p]
        lib.sm37_sha256.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p]

    def forms(self):
        count = C.c_uint.in_dll(self.lib, "sm37_form_count").value
        return [(f.name.decode(), f.base, f.operands) for f in (Form * count).in_dll(self.lib, "sm37_forms")]

    def sha256(self, data):
        out = C.create_string_buffer(65)
        self.lib.sm37_sha256(data, len(data), out)
        return out.value.decode()

    def read(self, image, name):
        """(Kernel, None) or (None, why)."""
        kernel, why = Kernel(), C.create_string_buffer(WHY)
        bad = self.lib.sm37_read(image, len(image), name.encode(), kernel, why)
        return (None, why.value.decode()) if bad else (kernel, None)

    def decode(self, code, registers):
        program, why = Program(), C.create_string_buffer(WHY)
        bad = self.lib.sm37_decode(code, len(code), registers, program, why)
        return (None, why.value.decode()) if bad else (program, None)

    def run(self, program, words, blocks, buffers, limit, trace=None):
        """`words` is c[0x0] by offset and `buffers` [(name, address, bytes, writable)]. Gives (steps, why, {name: [word or None]})."""
        bank, why = Bank(), C.create_string_buffer(WHY)
        for at, word in words.items():
            bank.word[at // 4], bank.given[at // 4] = word, 1
        table, kept = (Buffer * len(buffers))(), {}
        for b, (name, at, data, writable) in zip(table, buffers):
            b.name, b.at, b.bytes = name.encode(), at, len(data)
            if writable:
                kept[name] = out, seen = (C.c_uint32 * (len(data) // 4))(), (C.c_uint8 * (len(data) // 4))()
                b.out, b.seen = out, seen
            else:
                b.in_ = data
        steps = self.lib.sm37_run(program, bank, blocks, table, len(buffers), limit, TRACE(trace) if trace else TRACE(), why)
        return steps, why.value.decode(), {name: [w if s else None for w, s in zip(out, seen)] for name, (out, seen) in kept.items()}


# ---- The fake driver ----

class Refused(Exception):
    pass


ROLES = ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "y", "scratch")
POISON = struct.pack("<I", jobs.FILL)


class Card:
    """Both dies behind one libcuda.so.1, with a context, a stream and an event each."""

    def __init__(self, path):
        self.cu = cu = C.CDLL(path)
        cu.cuMemAlloc_v2.argtypes = [C.c_void_p, C.c_size_t]
        cu.cuMemFree_v2.argtypes = [C.c_uint64]
        cu.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_char_p, C.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [C.c_char_p, C.c_uint64, C.c_size_t]
        for name in ("cuCtxSetCurrent", "cuCtxDestroy_v2", "cuModuleUnload", "cuStreamDestroy_v2", "cuEventDestroy_v2", "cuEventQuery"):
            getattr(cu, name).argtypes = [C.c_uint64]
        cu.cuModuleLoadData.argtypes = [C.c_void_p, C.c_char_p]
        cu.cuModuleGetFunction.argtypes = [C.c_void_p, C.c_uint64, C.c_char_p]
        cu.cuEventRecord.argtypes = [C.c_uint64, C.c_uint64]
        cu.cuLaunchKernel.argtypes = [C.c_uint64] + [C.c_uint] * 7 + [C.c_uint64, C.c_void_p, C.c_void_p]
        self.call("cuInit", 0)
        self.context, self.stream, self.event = [0, 0], [0, 0], [0, 0]
        for die in 0, 1:
            device = C.c_int()
            self.call("cuDeviceGet", C.byref(device), die)
            self.context[die] = self.made("cuCtxCreate_v2", 1, device)
            self.stream[die] = self.made("cuStreamCreate", 1)
            self.event[die] = self.made("cuEventCreate", 2)

    def call(self, name, *args):
        code = getattr(self.cu, name)(*args)
        if code:
            raise Refused(f"{name} {code}")

    def made(self, name, *args):
        handle = C.c_uint64()
        self.call(name, C.byref(handle), *args)
        return handle.value

    def on(self, die):
        self.call("cuCtxSetCurrent", self.context[die])

    def load(self, die, image):
        self.on(die)
        return self.made("cuModuleLoadData", image)

    def function(self, die, module, name):
        self.on(die)
        return self.made("cuModuleGetFunction", module, name.encode())

    def put(self, die, data, room=None):
        """Memory of just that size with these bytes, or with `room` bytes."""
        self.on(die)
        at = self.made("cuMemAlloc_v2", room or len(data))
        self.call("cuMemcpyHtoD_v2", at, data, len(data))
        return at

    def get(self, die, at, size):
        self.on(die)
        data = C.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", data, at, size)
        return data.raw

    def launch(self, die, function, grid, args, block=(32, 1, 1), shared=0, stream=None, extra=None):
        """What cuLaunchKernel returns. `args` has a None for a parameter that isn't there."""
        self.on(die)
        cells = [None if a is None else C.c_uint64(a) for a in args]
        params = (C.c_void_p * len(cells))(*(None if c is None else C.addressof(c) for c in cells))
        return self.cu.cuLaunchKernel(function, *grid, *block, shared, self.stream[die] if stream is None else stream, params, extra)

    def wait(self, die):
        self.on(die)
        self.call("cuEventRecord", self.event[die], self.stream[die])
        while (code := self.cu.cuEventQuery(self.event[die])) == 600:
            pass
        if code:
            raise Refused(f"cuEventQuery {code}")

    def close(self):
        for die in 1, 0:
            self.wait(die)
            self.call("cuEventDestroy_v2", self.event[die])
            self.call("cuStreamDestroy_v2", self.stream[die])
            self.call("cuCtxDestroy_v2", self.context[die])


def parts(job):
    """The tensors of a job as they lie in device memory."""
    return {"streams": jobs.pack(job.streams), "row_scales": jobs.pack(job.row_scales), "input_signs": jobs.pack(job.input_signs),
            "output_signs": jobs.pack(job.output_signs), "mask": job.mask or b"", "x": jobs.pack(job.x), "y": POISON * job.rows,
            "scratch": POISON * (job.inputs + 128)}


def arguments(at, job):
    return [at.get(role, 0) for role in ROLES] + [job.rows, job.inputs]
