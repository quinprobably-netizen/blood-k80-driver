"""Hands an image to the cubin linker inside the R470 driver's libnvidia-ptxjitcompiler.so.1. Needs no card and no driver.

  r470.py LIBRARY IMAGE [OUT]    prints one line of JSON, and writes the linked image to OUT

This is NVIDIA's own reader of this file format, but not the way that cuModuleLoadData takes: the linker wants relocatable
input, so byte 16 (the ELF type) becomes 1. It turns down every finished image without that, NVIDIA's own too.
"""
import ctypes
import json
import sys


def text(library, handle, kind):
    size = ctypes.c_size_t()
    getattr(library, f"nvLinkerGet{kind}LogSize")(handle, ctypes.byref(size))
    if not size.value:
        return ""
    log = ctypes.create_string_buffer(size.value + 1)
    getattr(library, f"nvLinkerGet{kind}Log")(handle, log)
    return log.value.decode("utf-8", "replace").strip()


def link(library, image):
    """({step: result}, log, linked image or None). 0 is success."""
    image = image[:16] + b"\1" + image[17:]
    handle, options = ctypes.c_void_p(), (ctypes.c_char_p * 1)(b"--arch=sm_37")
    did = {"create": library.nvLinkerCreate(ctypes.byref(handle), 1, options)}
    if did["create"]:
        return did, "", None
    held = ctypes.create_string_buffer(image, len(image))
    did["add"] = library.nvLinkerAddCubin(handle, held, ctypes.c_size_t(len(image)), b"image")
    out = None
    if not did["add"]:
        did["finish"] = library.nvLinkerFinish(handle)
        if not did["finish"]:
            size = ctypes.c_size_t()
            did["size"] = library.nvLinkerGetLinkedCubinSize(handle, ctypes.byref(size))
            linked = ctypes.create_string_buffer(size.value)
            did["get"] = library.nvLinkerGetLinkedCubin(handle, linked)
            out = linked.raw
    log = text(library, handle, "Error") + text(library, handle, "Info")
    library.nvLinkerDestroy(ctypes.byref(handle))
    return did, log, out


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    with open(sys.argv[2], "rb") as f:
        did_, log_, out_ = link(ctypes.CDLL(sys.argv[1]), f.read())
    if out_ is not None and len(sys.argv) == 4:
        with open(sys.argv[3], "wb") as f:
            f.write(out_)
    print(json.dumps({"steps": did_, "log": log_, "bytes": len(out_ or b"")}))
    raise SystemExit(any(did_.values()))
