"""Check recorded traversal results using the Python standard library."""
import csv
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else root/"recorded"
if not __debug__:
    raise RuntimeError("Run without -O to enable checks.")
summary = json.loads((data/"summary.json").read_text())
target = (root/"bench/probe.cu").read_text()
assert sha256(target.encode()).hexdigest() == summary["probe_sha256_lf"]
for f in ["bench/filter10.cu", "bench/combined.cu", "cross_run/driver/filter10.cu", "cross_run/driver/split.cu"]:
    assert (root/f).read_text().split("template")[0] == target.split("template")[0]
for w in range(1, 801):
    step = 1 if w%37 == 0 else 37
    assert len({(i*step) % w for i in range(w)}) == w
with (data/"gpu-boundary.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
widths = (128,148,256,296,400,592,800)
assert Counter((int(r["W"]),int(r["tau"])) for r in rows) == {
    (w,t):157 for w in widths for t in (90,95,99)}
assert len(set((r["W"],r["tau"],r["case"]) for r in rows)) == 3297
for key, group in [("original_widths",[r for r in rows if int(r["W"])%37]),
                   ("additional_widths",[r for r in rows if int(r["W"])%37 == 0]),
                   ("all_widths",rows)]:
    methods = ("Grid","Strip7","Strip31")
    assert all(all(r[m]=="2" for m in methods) for r in group if r["oracle"]=="1")
    result = {"tests":len(group), "positives":sum(int(r["oracle"]) for r in group),
              "ties":sum(int(r["tie"]) for r in group),
              "positive_pairs_missing_any_edge":0,
              "negative_survivors":[sum(int(r[m])>0 and r["oracle"]=="0" for r in group)
                                    for m in methods]}
    assert result == summary[key]
    print(key, result)
with (data/"alias-controls.csv").open(newline="") as stream:
    controls = list(csv.DictReader(stream))
assert len(controls)==6
for w in [148,296,592]:
    # Both vectors have mean zero, squared norm w and two mismatches.
    x = [(-1)**i for i in range(w)]
    y = [-v if i in (0,37) else v for i,v in enumerate(x)]
    assert sum(x)==sum(y)==0
    rho = Fraction(sum(a*b for a,b in zip(x,y)),w)
    assert rho == 1 - Fraction(4,w) > Fraction(95,100)
    for tag,s in [("original",37),("patched",1)]:
        d = sum(Fraction((x[i*s%w]-y[i*s%w])**2,w) for i in range(w))
        assert d == Fraction(8*s, w)
        expected = 2 if d<=Fraction(106,1000) else 0
        row, = [r for r in controls if int(r["W"])==w and r["case"]==tag]
        assert row["tau"]=="95" and row["oracle"]=="1" and row["tie"]=="0"
        assert all(int(row[m])==expected for m in methods)
    print("Alias control passed",w,rho)
print("All checks passed.")
