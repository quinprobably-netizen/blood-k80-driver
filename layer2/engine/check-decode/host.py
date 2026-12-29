"""Two additional CPU controls for published.py --host. Neither may decide acceptance.

Start with the C++ engine that already uses the projection order of the kernels.
First match the explicit fused multiply-adds in decode and forbid implicit contraction.
Then also use the three Blood scalar functions. No decoder state crosses the FFI.
"""
import shutil
import subprocess

import reference


# destination, factor, vector element. The original loops all have the form dest += factor * element.
FUSED = {
    "nano.hpp": [
        ("delta[j]", "s[i*64+j]", "k[i]"),
        ("s[i*64+j]", "k[i]", "delta[j]"),
    ],
    "inference.hpp": [
        ("x[i]", "gain", "lane[j][i]"),
        ("y[i]", "query[r]", "s[64*r+i]"),
        ("d[a]", "s[j]", "r[a]"),
        ("sum[i]", "experts[j].first", "out[j+1][i]"),
    ],
}
FUNCTIONS = {"nano.hpp": {"exp": 3, "tanh": 1}, "inference.hpp": {"exp": 3, "log1p": 1}}


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"reference changed at {old!r}")
    return source.replace(old, new)


def build(ordered, out, *, blood_math):
    out.mkdir()
    for name in reference.SIZES:
        source = (ordered / name).read_text()
        for dest, a, b in FUSED.get(name, []):
            source = replace(source, f"{dest}+={a}*{b};", f"{dest}=std::fma({a},{b},{dest});")
        if blood_math:
            for fn, count in FUNCTIONS.get(name, {}).items():
                source = replace(source, f"std::{fn}(", f"checked_{fn}(", count)
        (out / name).write_text(source)

    main = (reference.HERE / "k80_engine.cc").read_text()
    libs = []
    if blood_math:
        shutil.copytree(reference.HERE / "hostmath", out / "hostmath")
        (out / "workspace.blood").write_text('Workspace { members: ["hostmath"] }\n')
        subprocess.run(["blood", "build", "hostmath", "--release", "--emit", "cdylib", "--emit-header", "hostmath.h",
                        "-o", "libhostmath.so"], cwd=out, check=True)
        libs = ["-L.", "-lhostmath", "-Wl,-rpath,$ORIGIN"]
        wrappers = '#include "hostmath.h"\n#include <cstdlib>\n'
        for fn in ("exp", "tanh", "log1p"):
            wrappers += f"""static float checked_{fn}(float x) {{
    float y = fitq_test_{fn}(x);
    if (blood_cdylib_last_trap()) std::abort();
    return y;
}}
"""
        main = wrappers + replace(main, "    Weights w", "    if (blood_thread_enter() != 0) return 3;\n    Weights w")
        main = replace(main, "    return std::fflush", "    blood_thread_leave();\n    return std::fflush")
    (out / "main.cc").write_text(main)
    subprocess.run(["/usr/bin/g++", *reference.FLAGS, "-DLAYERS=40", "-ffp-contract=off", "main.cc", "fitq_cpu.cpp",
                    *libs, "-o", "k80_engine"], cwd=out, check=True)
    return out / "k80_engine"
