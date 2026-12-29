"""Inside box.sh only. Build against the Debian 11 runtime with no GPU libraries."""
import importlib.util
import hashlib
import runpy
import sys
from pathlib import Path


def build(g):
    g.sh("bash", "sysroot.sh", "debs", g.ROOT)
    g.sh(*g.CC, "-c", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", "tmp/hooks.o", "runtime_symbols.c")
    cuda = g.names("abi.txt")
    g.stub("driver/cuda/link/libk80_cuda_link.so", "libcuda.so.1", cuda)
    binary = str(Path("out/k80").resolve())
    for action in ("check", "lint"):
        print(g.sh("blood", action, "probe", cwd="driver").strip(), flush=True)
    g.build("driver", "probe.main", binary)
    wanted = set(cuda) - {"cuCtxSynchronize", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2", "cuStreamWaitEvent"}
    errors, summary = g.problems(binary, "libcuda.so.1", wanted)
    print(summary, flush=True)
    if errors:
        raise ValueError(errors)
    return binary, cuda


if __name__ == "__main__":
    exact = "--exact" in sys.argv[1:]
    spec = importlib.util.spec_from_file_location("gate", "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    binary, cuda = build(gate)
    if exact:
        default_pin = Path("fitq37.sha256").read_text().split()[0]
        compat_image = hashlib.sha256(Path("out/qepler-compat.cubin").read_bytes()).hexdigest()
        gate.fake("driver/fake/fake_cuda.c", "libcuda.so.1", cuda, "fake-cuda",
                  "-O2", "-ffp-contract=off", f"-DK80_BLOOD_CUBIN={default_pin}",
                  f"-DK80_BLOOD_COMPAT_CUBIN={compat_image}", "driver/fake/sm37_cpu.c")
        runpy.run_path("test_probe.py")["exercise"](gate, binary, exact=True)
    else:
        image = hashlib.sha256(Path("out/qepler.cubin").read_bytes()).hexdigest()
        gate.fake("driver/fake/fake_cuda.c", "libcuda.so.1", cuda, "fake-cuda",
                  "-O2", f"-DK80_BLOOD_CUBIN={image}", "driver/fake/sm37_cpu.c")
        runpy.run_path("test_probe.py")["exercise"](gate, binary)
