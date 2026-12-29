"""Print the C signature of every matching function that LLVM IR files declare or define."""
import re
import sys


def signatures(text, prefix="cu", kind="both"):
    found = {}
    if kind == "declare":
        kw = "declare"
    elif kind == "define":
        kw = "define"
    else:
        kw = "(?:declare|define)"
    if prefix.endswith("_"):
        name_pat = rf"{re.escape(prefix)}\w+"
    else:
        name_pat = rf"{re.escape(prefix)}[A-Z]\w*"
    pat = re.compile(
        rf"{kw}\s+(?:[a-z_]+\s+)*?(i\d+|void|ptr|float|double)\s+@({name_pat})\((.*?)\)"
    )
    for line in re.findall(r"^(?:declare|define) .*$", text, re.M):
        match = pat.match(line)
        if match:
            result, name, args = match.groups()
            found[name] = [result] + [a.split()[0] for a in args.split(",") if a.strip()]
    return found


if __name__ == "__main__":
    prefix = "cu"
    kind = "both"
    paths = []
    for arg in sys.argv[1:]:
        if arg.startswith("--prefix="):
            prefix = arg.split("=", 1)[1]
        elif arg.startswith("--kind="):
            kind = arg.split("=", 1)[1]
        else:
            paths.append(arg)
    for path in paths:
        with open(path) as f:
            for name, types in signatures(f.read(), prefix=prefix, kind=kind).items():
                print(name, *types)
