"""Repeat SEM-06 using verified SEM-05 feature caches or rebuild them from JPEGs."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def run(script,*args):
    print("Running",script,flush=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-B",HERE/script,*args],check=True,env=env)


def compare(recorded,repeated):
    files = {p.name for p in recorded.iterdir()}
    if files != {p.name for p in repeated.iterdir()}:
        raise ValueError("Different output inventory")
    for name in files:
        if (recorded/name).read_bytes()!=(repeated/name).read_bytes():
            raise ValueError(f"Different file {repeated/name}")
    return len(files)


def main(a):
    out = a.new_output.resolve()
    if out.is_relative_to(HERE.parent) or (a.images and out.is_relative_to(a.images.resolve())):
        raise ValueError("Use a fresh output folder outside evidence and the images")
    out.mkdir(exist_ok=False,parents=True)
    run("test_methods.py")
    if a.cache:
        base,zoom = a.cache
    else:
        base,zoom = out/"features.npz",out/"zoom"
        run("../v2/encode.py",a.images,out/"v2.npz")
        run("../v4/texture.py",out/"v2.npz",base)
        run("../v5/zoom.py",a.images,base,zoom)
    n = 0
    for name,flags in (("results",[]),("tail",["--tail"])):
        dest = out/name
        run("compare.py",base,zoom,dest,*flags)
        run("verify.py",dest,*flags,"--self-test")
        if name=="results":
            run("check_features.py",base,zoom,dest)
        else:
            run("check_tail.py",base,dest)
        n += compare(HERE/name,dest)
    run("tables.py",out,out/"TABLES.md")
    if (out/"TABLES.md").read_bytes() != (HERE/"TABLES.md").read_bytes():
        raise ValueError("Different Markdown tables")
    print("Matched TABLES.md", flush=True)
    run("figure.py",out,out/"comparison.png")
    print("Matched",n,"numerical exports. Figure byte match",
          (out/"comparison.png").read_bytes()==(HERE/"comparison.png").read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_output",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--images",type=Path)
    group.add_argument("--cache",type=Path,nargs=2,metavar=("SEM04_NPZ","SEM05_ZOOM_DIR"))
    main(p.parse_args())
