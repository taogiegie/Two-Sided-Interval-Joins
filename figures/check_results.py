"""Check plotted values against the tables bundled with this archive (Python 3.9+)."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean as gm
import statistics
root = Path(__file__).resolve().parent
def read(path):
    with (root/path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
def match(x, y):
    assert isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12),(x,y)
M = {(r["dataset"],int(r["n"]),r["scope"],r["method"]): r for r in read("tables/main.csv")}
F = {(r["dataset"],r["method"]): r for r in read("tables/fresh.csv")}
D = {(r["dataset"],int(r["uses"])): r for r in read("tables/depth.csv")}
A = {int(r["C"]): r for r in read("tables/multichannel.csv") if r["case"]=="all"}
datasets={"Q4":("autumn",420), "EEG A":("eegcheck",96), "EEG B":("eegnext",96)}
names={"Flat":"cuVSflat", "Dense":"cuVSrange", "Flat+S":"cuVSflat+Sieve","Strip-7":"Strip7"}
lead=json.loads((root/"figure1/lead.json").read_text())
assert all(len(lead[key])==30 for key in ("Grid","Strip"))
for k,method in [("Grid","Grid"),("Strip","Strip7")]:
    match(sum(lead[k]),M["autumn",420,"cold",method]["candidates"])
for method in ["Grid","CP","Strip7","Strip0","cuVSflat"]:
    runs=sorted((a for a in lead["runs"] if a["method"]==method),key=lambda a:a["total"])
    assert len(runs)==5
    row=M["autumn",420,"cold",method]
    for r in runs:
        match(r["candidates"],row["candidates"])
        match(r["total"],r["candidate"]+r["verify"])
    for r,metric in zip([runs[0],runs[2],runs[-1]],["t_min","total","t_max"]):
        match(r["total"],row[metric])
print("Figure 1 verified. Witness totals",sum(lead["Grid"]),sum(lead["Strip"]))
latency=read("figure9/latency.csv")
reuse=read("figure9/reuse.csv")
channels=read("figure9/channels.csv")
assert (len(latency),len(reuse),len(channels))==(18,24,5)
for r in latency:
    d,n=datasets[r["dataset"]]
    m=names[r["method"]]
    x=M[d,n,"cold",m]["total"] if r["scope"]=="cold" else F[d,m]["service"]
    match(r["seconds"],x)
for r in reuse:
    d,n=datasets[r["dataset"]]
    row=D[d,int(r["executions"])]
    match(r["strip7_s"],row["Strip7"])
    match(r["packet_sieve_s"],row["PacketSieve"])
for r in channels:
    row=A[int(r["channels"])]
    for key in ["filter","total"]:
        match(r[key],row[key+"_speedup"])
print("Figure 9 verified. Matched 76 plotted values.")
inputs=sorted({(d,n) for d,n,scope,m in M if scope=="cold"})
assert len(inputs)==6
for method in ["cuVSflat","cuVSrange"]:
    group=[M[d,n,"cold",method] for d,n in inputs]
    ratio=gm(float(r["total"])/float(M[d,n,"cold","Strip7"]["total"]) for (d,n),r in zip(inputs,group))
    print("Build-inclusive",method,"/ Strip-7",round(ratio,6),"Strip-7 wins",sum(int(r["strip7_wins"]) for r in group),"/30")
    assert round(ratio,2)=={"cuVSflat":2.23,"cuVSrange":1.98}[method]
for d,n in inputs:
    assert len({r["hits"] for (dd,nn,s,m),r in M.items() if dd==d and nn==n and s=="cold"})==1
print("Service, Flat / Strip-7",round(gm(float(F[d,"cuVSflat"]["service"])/float(F[d,"Strip7"]["service"]) for d,n in datasets.values()),6))
print("Q4 service, Flat / Flat+S",round(float(F["autumn","cuVSflat"]["service"])/float(F["autumn","cuVSflat+Sieve"]["service"]),6))
twin={r["method"]:r for r in read("tables/twin.csv") if r["dataset"]=="autumn" and r["nx"]=="420"}
assert len({r["digest"] for r in twin.values()})==1
print("Matched-expansion Q4, CP / Strip-7",round(float(twin["Grid"]["median_s"])/float(twin["Strip7"]["median_s"]),6))
p={r["method"]:r for r in read("tables/probes.csv") if r["dataset"]=="autumn" and r["n"]=="420"}
for i,b in enumerate([0,1,3,7,15,31]):
    r=p["Strip:"+str(b)]
    bulk=M["autumn",420,"cold","Strip"+str(b)]
    assert r["candidates"]==bulk["candidates"]
    assert int(r["candidates"])==[10044,8497,7002,5563,4736,4262][i]
    assert round(float(r["ms"]),1)==[48.3,48.4,48.6,49.3,50.6,52.8][i]
    assert round(float(bulk["total"])*1000)==[359,345,332,297,300,273][i]
print("Table 6 verified. All six budgets match.")
for d in ["eegcheck","eegnext"]:
    switch=min(r for r in range(1,13) if float(D[d,r]["PacketSieve"])<float(D[d,r]["Strip7"]))
    assert switch==8
    print(d,"first measured crossover",switch)
assert len(D)==24 and sum(r["oracle"]==r["forecast"] for r in D.values())==22
print("Timing model / oracle",round(gm(float(r["ratio"]) for r in D.values()),6))
assert sum(int(r["cells"]) for r in A.values())==100
assert sum(int(r["candidates"]) for r in A.values())==115
assert sum(int(r["answers"]) for r in A.values())==189032
print("64 channels, filter and total ratios",round(float(A[64]["filter_speedup"]),4),round(float(A[64]["total_speedup"]),4))
b=read("tables/boundary.csv")
assert len(b)==1884 and sum(int(r["oracle"]) for r in b)==1083 and sum(int(r["tie"]) for r in b)==480
for field in ("Grid","Strip7","Strip31"):
    assert all(int(r[field])>=2 for r in b if int(r["oracle"]))
    assert sum(int(r[field])>0 and not int(r["oracle"]) for r in b)==585
print("Boundary tests verified. 1,083 positives including 480 ties.")

