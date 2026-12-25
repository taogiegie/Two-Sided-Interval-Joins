"""Re-run the actual Grid/Strip CUDA filters on periodic, exact-oracle cases.

Run without -O. Set NVRTC_DLL (Windows) or install nvcc (Linux).
Memory is released after each batch. Compilation uses no prebuilt kernels.
"""
import ctypes as ct
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import numpy as np
from bench.driver import Driver, transform, scan
from stimuli import exact, stimuli

ROOT = Path(__file__).resolve().parent
K = 2001
WIDTHS = (128, 148, 256, 296, 400, 592, 800)
EXTRA = (148, 296, 592)
MODES = (("Grid", 0), ("Strip", 7), ("Strip", 31))
FLAG = ("--std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
FIX = """   // 37 is prime. Use a permutation even when W is a multiple of 37.
   constexpr int stride = (W % 37 == 0) ? 1 : 37;
   int k = (i * stride) % W;"""


def counterexample(w):
    # The witness index is K-1. Rotate the periodic pair so mismatches
    # appear at offsets 0 and 37 in that window.
    x = np.resize(np.array([1., -1.]), w)
    y = x.copy()
    y[[0, 37]] *= -1
    return [("alias", np.roll(x, K-1), np.roll(y, K-1))]


def compiler(g):
    def prop(key):
        value = ct.c_int()
        g.call("cuDeviceGetAttribute", ct.byref(value), key, 0)
        return value.value
    arch = f"-arch=sm_{prop(75)}{prop(76)}"
    version = ct.c_int()
    g.call("cuDriverGetVersion", ct.byref(version))
    info = {"gpu": g.name, "arch": arch, "cuda_driver_api": version.value,
            "python": platform.python_version(), "numpy": np.__version__,
            "flags": list(FLAG)}
    if sys.platform != "win32":
        def compile_cuda(source, width):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                (path/"probe.cu").write_text(source)
                subprocess.run(["nvcc", "-O3", *FLAG, arch, f"-DW={width}", "-cubin",
                                str(path/"probe.cu"), "-o", str(path/"probe.cubin")], check=True)
                return (path/"probe.cubin").read_bytes()
        info["compiler"] = subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1]
        return compile_cuda, info
    dll = Path(os.environ["NVRTC_DLL"]).resolve()
    lib_dir = os.add_dll_directory(str(dll.parent))
    lib = ct.WinDLL(str(dll))
    major, minor = ct.c_int(), ct.c_int()
    assert not lib.nvrtcVersion(ct.byref(major), ct.byref(minor))
    info["compiler"] = f"NVRTC {major.value}.{minor.value}"
    builtins = dll.parent / f"nvrtc-builtins64_{major.value}{minor.value}.dll"
    dep = ct.WinDLL(str(builtins)) if builtins.exists() else None
    def compile_cuda(source, width, lib_dir=lib_dir, dep=dep):
        # NVRTC provides CUDA runtime builtins, so it needs no header search.
        data = source.replace("#include <cuda_runtime.h>", "").encode()
        args = [s.encode() for s in (f"-DW={width}", arch, *FLAG)]
        program = ct.c_void_p()
        assert not lib.nvrtcCreateProgram(ct.byref(program), data, b"probe.cu", 0, None, None)
        try:
            status = lib.nvrtcCompileProgram(program, len(args), (ct.c_char_p*len(args))(*args))
            n = ct.c_size_t()
            if status:
                lib.nvrtcGetProgramLogSize(program, ct.byref(n))
                log = ct.create_string_buffer(n.value)
                lib.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode())
            assert not lib.nvrtcGetCUBINSize(program, ct.byref(n))
            buf = ct.create_string_buffer(n.value)
            assert not lib.nvrtcGetCUBIN(program, buf)
            return buf.raw
        finally:
            lib.nvrtcDestroyProgram(ct.byref(program))
    return compile_cuda, info


def check_batch(g, w, tau, pairs):
    n, length = len(pairs), w+K-1
    # Each input is tiled from one period. Every length-W window along
    # the aligned diagonal has exactly the same score by cyclic symmetry.
    x, y = (np.repeat(np.array([np.resize(row[j], length) for row in pairs])[:, None, :],
                       2, axis=1) for j in (1, 2))
    try:
        xx, yy = transform(g, x, w), transform(g, y, w)
        cap = 2*n*n
        cnt, out = g.alloc(8), g.alloc(cap*16)
        counts = []
        for mode, budget in MODES:
            z = scan(g, mode, w, K, tau, xx, yy, n, n, length, length, cnt, out, cap, budget)
            assert np.all(z[:, 2:] == K-1)
            counts.append(np.bincount(z[z[:, 0] == z[:, 1], 0], minlength=n))
        rows = []
        for i, (label, a, b) in enumerate(pairs):
            good, tie, _ = exact(a, b, tau)
            rows.append([w, tau, label, int(good), int(tie), *[int(v[i]) for v in counts]])
        return rows
    finally:
        g.free()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["W","tau","case","oracle","tie","Grid","Strip7","Strip31"])
        c.writerows(rows)


def summarize(rows):
    return dict(tests=len(rows), positives=sum(r[3] for r in rows), ties=sum(r[4] for r in rows),
                positive_pairs_missing_any_edge=sum(r[3] and min(r[5:])<2 for r in rows),
                negative_survivors=[sum(r[j]>0 and not r[3] for r in rows) for j in (5,6,7)])


def main(output):
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    output.mkdir(parents=True, exist_ok=True)
    g = Driver()
    build, info = compiler(g)
    src = (ROOT/"bench/probe.cu").read_text()
    assert src.count(FIX) == 1
    legacy = src.replace(FIX, "   int k=i*37%W;")
    info["probe_sha256_lf"] = sha256(src.encode()).hexdigest()
    info["original_sha256_lf"] = sha256(legacy.encode()).hexdigest()
    info["K"] = K
    print(info, flush=True)
    archive, added, examples = [], [], []
    for w in WIDTHS:
        step = 1 if w % 37 == 0 else 37
        assert sorted(i*step % w for i in range(w)) == list(range(w))
        g.load(build(src, w), ["stats", "Grid", "Strip"])
        batch = []
        for tau in (90, 95, 99):
            batch.extend(check_batch(g, w, tau, list(stimuli(w, tau))))
        assert len(batch) == 471
        assert not summarize(batch)["positive_pairs_missing_any_edge"]
        (added if w in EXTRA else archive).extend(batch)
        if w in EXTRA:
            fixed = check_batch(g, w, 95, counterexample(w))[0]
            g.load(build(legacy, w), ["stats", "Grid", "Strip"])
            original = check_batch(g, w, 95, counterexample(w))[0]
            assert fixed[3:] == [1, 0, 2, 2, 2] and original[3:] == [1, 0, 0, 0, 0]
            fixed[2], original[2] = "patched", "original"
            examples.extend([original, fixed])
        print("W",w,summarize(batch),flush=True)
    info["original_widths"] = summarize(archive)
    info["additional_widths"] = summarize(added)
    info["all_widths"] = summarize(archive+added)
    info["alias_controls"] = {"widths": list(EXTRA), "tau": 95,
                              "original_missed": 3, "patched_missed": 0}
    write_csv(output/"gpu-boundary.csv", archive+added)
    write_csv(output/"alias-controls.csv", examples)
    (output/"summary.json").write_text(json.dumps(info, indent=2)+"\n")
    print("Passed",info["all_widths"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"rerun")
