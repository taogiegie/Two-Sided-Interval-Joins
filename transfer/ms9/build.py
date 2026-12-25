"""Build a portable JRE 17+ runtime with javac 17 and E's upstream inputs."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE
os.chdir(HERE)
TREE = json.loads(Path("tree.json").read_text())
if TREE["sha"] != "7608ff4e0894838ffbb795a5d1e9d065e2e024e4":
    raise ValueError("Unexpected upstream revision")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def change(s, before, after):
    if s.count(before)!=1:
        raise ValueError(f"Patch mismatch for {before!r}")
    return s.replace(before, after)

def patch(name,s):
    # Same single-current-query cache as E/ms/build.py.
    if name=="MinimumBoundingRectangle.java":
        s=change(s,"public Double[] distanceCache;", "public Double[] distanceCache;\n    int stamp = -1;")
        s=change(s,"new Double[nQueries]", "new Double[1]")
        s=change(s,"Double cached = distanceCache[currQueryId];",
                 "Double cached = stamp == currQueryId ? distanceCache[0] : null;\n        stamp = currQueryId;")
        s=s.replace("distanceCache[currQueryId]", "distanceCache[0]")
    if name=="CandidateSegment.java":
        s=change(s,"mbr.distanceCache[currQueryId]", "mbr.distanceCache[0]")
    if name=="RTree.java":
        # When variance is zero or all dimensions already have >1 slices,
        # the upstream while loop may never advance. Only intervene on stall.
        s=change(s,"private <T extends Serializable, S extends Geometry> int[] weightsToSplits",
                 "public static int stalledSplits;\n        private <T extends Serializable, S extends Geometry> int[] weightsToSplits")
        s=change(s,"while (expNodes < nodeCount) {", """while (expNodes < nodeCount) {
                if (expNodes == 0 || Arrays.stream(nSlices).min().getAsInt() > 1) {
                    stalledSplits++;
                    if (expNodes == 0) {
                        Arrays.fill(nSlices, 1);
                        expNodes = 1;
                    }
                    int dim = argsortedWeights[0];
                    int others = expNodes / nSlices[dim];
                    nSlices[dim] = (nodeCount + others - 1) / others;
                    break;
                }""")
    return s

runtime=Path("runtime")
runtime.mkdir(exist_ok=True)
jars=json.loads(Path("jars.json").read_text())
for jar,expected in jars.items():
    p=ROOT/"jars"/jar
    if digest(p)!=expected:
        raise ValueError("Dependency mismatch: "+str(p))
    if not jar.startswith("lombok-"):
        shutil.copyfile(p,runtime/jar)
with tempfile.TemporaryDirectory(dir=".") as tmp:
    tmp=Path(tmp)
    sources=[]
    for obj in TREE["tree"]:
        rel=obj["path"]
        if not rel.startswith("src/main/java/") or not rel.endswith(".java"):
            continue
        p=ROOT/"srcproj"/rel
        b=p.read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=obj["sha"]:
            raise ValueError("Source mismatch: "+str(p))
        dest=tmp/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_text(patch(p.name,b.decode("utf8")),encoding="utf8")
        sources.append(dest)
    # Keep E's RangeBench.probe / direct and single-edge training unchanged.
    # A constant training sample has no usable differences, use coefficient 1.
    rb=Path("RangeBench.java").read_text(encoding="utf8")
    rb=change(rb,"for(int h=0;h<weights.length;h++)weights[h]/=pairs;",
              "if(pairs==0) weights[1]=1; else for(int h=0;h<weights.length;h++)weights[h]/=pairs;")
    rb=change(rb,"eeg_e0","a8_e0")
    (tmp/"RangeBench.java").write_text(rb,encoding="utf8")
    sources.extend([tmp/"RangeBench.java",Path("MassRange.java"),Path("MS9.java")])
    args=tmp/"sources.txt"
    args.write_text("\n".join('"'+p.as_posix()+'"' for p in sources),encoding="utf8")
    classes=tmp/"classes"
    cp=os.pathsep.join(str(ROOT/"jars"/k) for k in sorted(jars))
    subprocess.run(["javac","-J-Xmx640m","--release","17","-encoding","UTF-8","-cp",cp,
                    "-d",str(classes),"@"+str(args)],check=True)
    with zipfile.ZipFile(runtime/"ms9.jar","w",compression=zipfile.ZIP_DEFLATED) as jar:
        for p in sorted(classes.rglob("*.class")):
            jar.writestr(zipfile.ZipInfo(p.relative_to(classes).as_posix()),p.read_bytes(),zipfile.ZIP_DEFLATED)
        jar.writestr(zipfile.ZipInfo("META-INF/LICENSE"),Path("UPSTREAM_LICENSE.txt").read_bytes(),zipfile.ZIP_DEFLATED)
manifest={k:v for k,v in jars.items() if not k.startswith("lombok-")}
manifest["ms9.jar"]=digest(runtime/"ms9.jar")
Path("runtime.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("Built",runtime/"ms9.jar",manifest["ms9.jar"])
