"""Full-length A8 input, two single-edge MS-Index range probes, raw seeds out."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
_worker = None
_lock = threading.Lock()


def _classpath():
    paths = []
    for name, sha in json.loads((HERE/"runtime.json").read_text()).items():
        path = HERE/"runtime"/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"MS9 runtime integrity check failed for {name}")
        paths.append(str(path))
    return os.pathsep.join(paths)


class _Worker:
    def __init__(self, n):
        self.n = n
        self.owner = os.getpid()
        self.heap = os.environ.get("MS9_HEAP", "4g")
        cmd = ["java", "-XX:ActiveProcessorCount=1",
               "-Djava.util.concurrent.ForkJoinPool.common.parallelism=0",
               "-Xmx"+self.heap, "-cp", _classpath(), "io.github.algorithms.msindex.MS9"]
        self.tmp = tempfile.mkdtemp(prefix="ms9-")
        try:
            self.proc = subprocess.Popen(cmd, cwd=self.tmp, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE)
        except BaseException:
            shutil.rmtree(self.tmp)
            raise
        hello = self.proc.stdout.readline().decode("ascii").strip()
        if not hello.startswith("MS9 "):
            self.close()
            raise RuntimeError(f"JRE 17+ is required on PATH. Got {hello!r}")
        self.version = hello.split()[1]

    def close(self):
        proc = self.proc
        if self.owner != os.getpid():
            return
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        shutil.rmtree(self.tmp)

    def batch(self, x, y):
        t = perf_counter()
        if not all(np.isfinite(v[:, :2]).all() for v in (x, y)):
            raise ValueError("Non-finite values on a probe edge")
        proc = self.proc
        proc.stdin.write(struct.pack(">4i", len(x), len(y), x.shape[2], y.shape[2]))
        for v in (x, y):
            proc.stdin.write(memoryview(np.ascontiguousarray(v[:, :2], dtype="<f8")).cast("B"))
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"MS-Index process exited ({proc.poll()}). See Java stderr.")
        edges = json.loads(line)
        fields = ("build_s", "search_s", "source_positions", "edge_probes", "segments",
                  "positions", "passing", "zero_std", "fallback_windows", "fallback_seeds",
                  "constant_probes", "rescaled_probes", "split_guards")
        meta = {k: sum(e[k] for e in edges) for k in fields}
        count = meta["passing"]
        data = proc.stdout.read(16 * count)
        if len(data) != 16 * count:
            raise RuntimeError("Truncated MS-Index response")
        rows = np.frombuffer(data, dtype=">i4").reshape(count, 4).astype(np.int32)
        wall = perf_counter() - t
        meta.update(wall_s=wall, transfer_s=wall-meta["build_s"]-meta["search_s"],
                    java=self.version, heap=self.heap, edges=edges)
        return rows, meta


@atexit.register
def close():
    """Release the current JVM. Repeated ms() calls otherwise share one JVM."""
    global _worker
    if _worker is not None:
        _worker.close()
        _worker = None


def ms(X, Y):
    """Return int32 [q,f,t,u] rows and times for X archive and Y queries.

    Use wall_s (includes transfers) + shared verification for batch totals.
    build_s and search_s measure the two serial Java indexes combined.
    Rows may repeat between edges. Pass all of them to the shared verifier.
    """
    global _worker
    for v in (X, Y):
        if v.ndim != 3 or v.shape[1] != 6 or v.dtype != np.float64:
            raise ValueError("MS9 needs float64 arrays [records,6,samples]")
        if len(v) < 1 or v.shape[2] < 2400:
            raise ValueError("MS9 expects nonempty A8 sets with at least W+K-1 samples")
    with _lock:
        startup = 0.
        # ADHOC stores a static FourierTrail[N] keyed by the first archive size.
        if (_worker is None or _worker.n != len(X) or _worker.owner != os.getpid()
                or _worker.proc.poll() is not None):
            close()
            t = perf_counter()
            _worker = _Worker(len(X))
            startup = perf_counter() - t
        try:
            rows, meta = _worker.batch(X, Y)
        except BaseException:
            close()
            raise
        meta["startup_s"] = startup
        return rows, meta
