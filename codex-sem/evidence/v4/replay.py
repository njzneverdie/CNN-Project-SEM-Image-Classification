"""Replay SEM-04 into a new directory, leaving all published artifacts read-only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run(script,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    print("Running",script,flush=True)
    subprocess.run([sys.executable,"-B",HERE/script,*args],check=True,env=env)


def same(a,b):
    if a.is_dir():
        if sorted(p.name for p in a.iterdir())!=sorted(p.name for p in b.iterdir()):
            raise ValueError(f"Directory differs: {b}")
        for child in a.iterdir():
            same(child,b/child.name)
    elif a.read_bytes()!=b.read_bytes():
        raise ValueError(f"Byte mismatch: {b}")


def replay(data,out,prior):
    if HERE in out.resolve().parents or out.resolve()==HERE:
        raise ValueError("Keep replay output outside the study directory")
    out.mkdir(parents=True,exist_ok=False)
    v4=out/"features.npz"
    if prior:
        v2,v3=prior
    else:
        v2,v3=out/"v2.npz",out/"v3.npz"
        run("../v2/encode.py",data,v2)
        run("../v3/features.py",v2,v3)
    run("texture.py",v2,v4)
    run("study.py",v4,out/"results")
    run("verify.py",out/"results","--self-test")
    run("check_scores.py",v4,out/"results")
    same(HERE/"results",out/"results")
    # Downstream historical lookups can now use the verified identical release.
    run("stress.py",v4,out/"stress")
    run("check_stress.py",v4,out/"stress")
    run("forward.py",v4,out/"forward")
    run("check_forward.py",v4,out/"forward")
    run("guard.py",v2,v4,out/"guard")
    run("check_guard.py",v2,v4,out/"guard")
    for name in ("stress","forward","guard"):
        same(HERE/name,out/name)
    run("cases.py",data,v2,v3,out/"cases.csv")
    run("shift.py",v3,out/"shift")
    run("errors.py",data,v4,out/"errors.csv")
    for name in ("cases.csv","errors.csv"):
        same(HERE/name,out/name)
    for name in ("shift_days.csv","shift_pairs.csv"):
        same(HERE/name,out/"shift"/name)
    run("figure.py",out,out/"comparison.png")
    print("All numerical exports match. Figure byte match:",
          (HERE/"comparison.png").read_bytes()==(out/"comparison.png").read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",type=Path)
    p.add_argument("new_output",type=Path)
    p.add_argument("--prior",type=Path,nargs=2,metavar=("V2_NPZ","V3_NPZ"))
    args=p.parse_args()
    replay(args.images,args.new_output,args.prior)
