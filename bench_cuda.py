#!/usr/bin/env python3
import argparse
import csv
import math
import os
import shlex
import struct
import subprocess
import time
from pathlib import Path
from array import array

def solution(path):
    with path.open("rb") as stream:
        m, n = struct.unpack("=ii",stream.read(8))
        values = array("d")
        values.fromfile(stream,(m+1)*(n+1))
    return (m,n),values

def fields(log,prefix):
    lines=[line for line in log.splitlines() if line.startswith(prefix+" ")]
    if len(lines)!=1:
        raise ValueError(f"expected one {prefix} line")
    return dict(word.split("=",1) for word in lines[0].split()[1:])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("M",type=int)
    p.add_argument("N",type=int)
    p.add_argument("--check",action="store_true")
    p.add_argument("--steps",type=int,default=0)
    p.add_argument("--cores",type=int,default=20)
    p.add_argument("--threads",type=int,default=8,help="threads per rank in MPI+OpenMP")
    p.add_argument("--gpus",type=int,choices=(1,2),default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--launcher",default="mpiexec")
    p.add_argument("--mpi-options",default="")
    p.add_argument("--out",default="cuda_results")
    a=p.parse_args()
    if min(a.M,a.N)<3 or min(a.cores,a.threads,a.repeats)<1 or a.steps<0:
        p.error("invalid sizes or counts")
    if a.check and (a.steps or (a.M+1)*(a.N+1)>4000000):
        p.error("--check requires a small grid and full convergence")
    target=Path(a.out)
    target.mkdir()
    launcher=shlex.split(a.launcher)+shlex.split(a.mpi_options)
    modes=[("seq",1,1),("cuda",1,1)]
    if a.gpus==2:
        modes.append(("cuda",2,1))
    if not a.check:
        modes += [("omp",1,a.cores),("mpi",a.cores,1),("hybrid",a.cores,a.threads)]
    table=[]
    reference=None
    for binary,ranks,threads in modes:
        for rep in range(1,(1 if a.check else a.repeats)+1):
            tag=f"{binary}_p{ranks}_t{threads}_r{rep}"
            cmd=[f"./{binary}",str(a.M),str(a.N)]
            if binary in ("mpi","hybrid","cuda"):
                cmd=launcher+["-n",str(ranks)]+cmd
            if binary in ("omp","hybrid"):
                cmd+=["-t",str(threads)]
            if a.steps:
                cmd+=["-k",str(a.steps)]
            dump=target/f"{tag}.bin"
            if a.check:
                cmd+=["-o",str(dump)]
            print(shlex.join(cmd),flush=True)
            env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC="FALSE")
            began=time.perf_counter()
            proc=subprocess.run(cmd,env=env,capture_output=True,text=True)
            elapsed=time.perf_counter()-began
            logpath=target/f"{tag}.log"
            logpath.write_text(shlex.join(cmd)+"\n"+proc.stdout+proc.stderr,encoding="utf-8")
            if proc.returncode:
                raise RuntimeError(f"{tag}: exit {proc.returncode}; see {logpath}")
            result,profile=fields(proc.stdout,"RESULT"),fields(proc.stdout,"PROFILE")
            actual=tuple(int(result[x]) for x in ("M","N","procs","threads"))
            if actual!=(a.M,a.N,ranks,threads):
                raise ValueError(f"{tag}: unexpected run configuration {actual}")
            row=dict(mode=binary,repeat=rep,process_wall_s=f"{elapsed:.9f}",**result,**profile)
            if a.check:
                grid,values=solution(dump)
                if not all(map(math.isfinite,values)):
                    raise ValueError(f"{tag}: non-finite solution")
                if reference is None:
                    reference=grid,values
                if grid!=reference[0]:
                    raise ValueError(f"{tag}: wrong dimensions")
                error=max(abs(x-y) for x,y in zip(values,reference[1]))
                row["max_abs_error"]=f"{error:.9e}"
                print(f"{tag}: max_abs_error={error:.3g}",flush=True)
                if error>1e-7:
                    raise ValueError(f"{tag}: solution differs beyond 1e-7")
            table.append(row)
    with (target/"times.csv").open("w",newline="",encoding="utf-8") as dst:
        writer=csv.DictWriter(dst,fieldnames=list(dict.fromkeys(key for row in table for key in row)))
        writer.writeheader()
        writer.writerows(table)
    if len({row["iters"] for row in table})==1:
        seq=min(float(row["solve"]) for row in table if row["mode"]=="seq")
        groups={}
        for row in table:
            key=(row["mode"],int(row["procs"]),int(row["threads"]))
            groups[key]=min(groups.get(key,math.inf),float(row["solve"]))
        with (target/"speedup.csv").open("w",newline="",encoding="utf-8") as dst:
            writer=csv.writer(dst)
            writer.writerow(["mode","ranks","threads","solve_s","speedup","efficiency","unit"])
            for (mode,ranks,threads),value in groups.items():
                units=ranks*threads
                writer.writerow([mode,ranks,threads,value,seq/value,seq/value/units,"GPU" if mode=="cuda" else "CPU_thread"])
        if not a.check:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
            except ImportError:
                print("Install python3-matplotlib to generate plots.")
            else:
                labels=[f"{mode}\n{r}×{t}" for mode,r,t in groups]
                gains=[seq/value for value in groups.values()]
                efficiency=[gain/(r*t) for gain,(_,r,t) in zip(gains,groups)]
                for name,series,ylabel in [("speedup",gains,"T_seq / T"),("efficiency",efficiency,"Speedup / number of units")]:
                    fig,ax=plt.subplots(figsize=(8,4))
                    ax.bar(labels,series)
                    ax.set_ylabel(ylabel)
                    fig.tight_layout()
                    fig.savefig(target/f"{name}.png",dpi=160)
                    plt.close(fig)
    else:
        print("Варианты выполнили разное число итераций. Ускорения не рассчитаны.")
    print(f"Results: {target.resolve()}")

if __name__=="__main__":
    main()
