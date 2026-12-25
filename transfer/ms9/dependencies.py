from pathlib import Path
import subprocess,concurrent.futures
libs="""com.github.wendykierp JTransforms 3.1
com.github.davidmoten guava-mini 0.1.7
com.github.davidmoten rtree-multi 0.1
org.projectlombok lombok 1.18.24
commons-io commons-io 1.4
org.apache.commons commons-math 2.1
de.ruedigermoeller fst 1.58
commons-lang commons-lang 2.6
com.google.guava guava 18.0
com.fasterxml.jackson.core jackson-databind 2.16.1
com.fasterxml.jackson.core jackson-core 2.16.1
com.fasterxml.jackson.core jackson-annotations 2.16.1
pl.edu.icm JLargeArrays 1.5
org.apache.commons commons-math3 3.5"""
Path('jars').mkdir(exist_ok=True)
def get(line):
    grp,name,ver=line.split()
    pk=f'{grp.replace(".","/")}/{name}/{ver}/{name}-{ver}.jar'
    p=Path('jars')/Path(pk).name
    if p.exists():return
    for base in ('https://repo.maven.apache.org/maven2/','https://maven.aliyun.com/repository/central/'):
        r=subprocess.run(['curl','-fsSL','--max-time','50','-o',str(p),base+pk])
        if r.returncode==0:break
        p.unlink(missing_ok=True)
    print(p,p.exists(),flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as e:list(e.map(get,libs.splitlines()))

