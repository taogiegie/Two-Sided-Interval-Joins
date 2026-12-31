"""Offline checks for numerical bounds, screen regression and experimental tables."""
from pathlib import Path
from statistics import geometric_mean as gm, median
from collections import defaultdict
from math import isclose
from random import Random
from hashlib import sha256
import csv,json,subprocess,sys

if not __debug__:
    raise RuntimeError("Please enable assertions, run without -O.")
base=Path(__file__).resolve().parent
def rows(name):
    with (base/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
def same(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12),(x,y)
for line in (base/"SHA256SUMS").read_text().splitlines():
    h,path=line.split("  ",1)
    assert sha256((base/path).read_bytes()).hexdigest()==h,path
print("Archive checksums verified.",flush=True)
for rel in ["bounds/check_bounds.py","stride/check_bounds.py","stride/verify.py","cpu/verify.py","figures/check_results.py",
            "evidence/verify.py","correctness/verify.py","channels/verify_evidence.py",
            "transfer/evidence/verify.py"]:
    f=base/rel
    subprocess.run([sys.executable,"-B",f.name],cwd=f.parent,check=True)
old=rows("figures/tables/boundary.csv")
new=rows("stride/recorded/gpu-boundary.csv")
assert len(old)==1884 and len(new)==3297
assert sorted(map(str,old))==sorted(str(r) for r in new if int(r["W"]) in {128,256,400,800})
# The two screens and checkpoint verifier are independently timed.
bulk={(r["dataset"],int(r["n"]),r["scope"],r["method"]):r for r in rows("figures/tables/main.csv")}
paired={(r["dataset"],int(r["nx"]),r["method"]):r for r in rows("figures/tables/twin.csv")}
depth={(r["dataset"],int(r["uses"])):r for r in rows("figures/tables/depth.csv")}
fresh={(r["dataset"],r["method"]):r for r in rows("figures/tables/fresh.csv")}
digests=defaultdict(set)
for scope in ["cold","fixed","twin","depth","fresh","cross"]:
    files=sorted((base/"trials"/scope).glob("*.jsonl"))
    assert len(files)==dict(cold=6,fixed=6,twin=6,depth=2,fresh=3,cross=3)[scope]
    count=0
    for p in files:
        raw=load(p)
        count+=len(raw)
        for r in raw:
            if scope in {"cold","fixed","twin","depth"}:
                digests[(r["dataset"],r["nx"])].add((r["digest"],r["hits"]))
        data=[r for r in raw if r["rep"]>0]
        ds=data[0]["dataset"]
        n=data[0]["nx"]
        for m in sorted({r["method"] for r in data}):
            mm=[r for r in data if r["method"]==m]
            if scope in ["cold","fixed","twin"]:
                ref=paired[ds,n,m]["median_s"] if scope=="twin" else bulk[ds,n,scope,m]["total"]
                assert len(mm)==5
                same(median(r["total"] for r in mm),ref)
                if scope=="cold" and m in ("cuVSflat","cuVSrange"):
                    by_rep={r["rep"]:r["total"] for r in data if r["method"]=="Strip7"}
                    assert all(by_rep[r["rep"]]<r["total"] for r in mm)
            if scope=="depth":
                for i in range(1,13):
                    vv=[r["cumulative"] for r in mm if r["uses"]==i]
                    assert len(vv)==5
                    same(median(vv),depth[ds,i][m])
            if scope=="fresh":
                assert len(mm)==30
                same(median(sum(r["total"] for r in mm if r["rep"]==j) for j in range(1,6)),fresh[ds,m]["service"])
            if scope=="cross":
                assert len(mm)==3
    print(scope,count,"rows checked")
    if scope=="cross":assert count==84
assert len(digests)==6 and all(len(s)==1 for s in digests.values())
g=[r for r in rows("tables/resident.csv") if r["batch"]=="main7" and r["phase"]=="timed" and r["kernel"]=="team16"]
a,b=({r["method"]:r for r in g}[k] for k in ("few","branch"))
assert int(a["pre"])-int(b["pre"])==76729222746
assert int(b["post"])-int(a["post"])==73220
assert float(a["seconds"])>2*float(b["seconds"])
sw=[r for r in rows("tables/transfer.csv") if r["group"]=="sweep"]
assert len(sw)==192 and sum(float(r["Strip_total"])<float(r["GEMM_total"]) for r in sw)==191
assert round(gm(float(r["GEMM_total"])/float(r["Strip_total"]) for r in sw),3)==2.114
easier=[r for r in sw if int(r["tau"])==90]
assert len(easier)==64 and all(float(r["Strip_total"])<float(r["Grid_total"]) for r in easier)
print("Resident and transfer comparisons verified.")
data=rows("tables/clock-changes.csv")
sizes=[int(r["points"]) for r in data]
delta=[int(r["change_correct"]) for r in data]
assert sum(sizes)==9605820 and len(delta)==24 and sum(delta)==4967
assert delta.count(0)==7 and sum(d>0 for d in delta)==17
assert all((int(r["cuts"])>0)==(int(r["change_correct"])>0) for r in data)
rng=Random(7117)
draws=[[rng.randrange(24) for _ in data] for _ in range(5000)]
boot=sorted(100*sum(delta[j] for j in q)/sum(sizes[j] for j in q) for q in draws)
assert [round(boot[i],7) for i in [124,4874]]==[.0312409,.0760608]
a,b=rows("tables/clock.csv")[:2]
assert int(a["wrong"])==6225 and int(b["wrong"])==0 and int(b["missing"])-int(a["missing"])==1258
print("Participant bootstrap in percentage points",round(100*sum(delta)/sum(sizes),7),round(boot[124],7),round(boot[4874],7))
print("All selected offline checks passed.")

