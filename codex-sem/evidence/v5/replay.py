"""Regenerate SEM-05 into a new folder, with optional verified local caches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("Running", script, flush=True)
    subprocess.run([sys.executable, "-B", HERE / script, *args], env=env, check=True)


def compare(a, b):
    if a.is_dir():
        if not b.is_dir() or {p.name for p in a.iterdir()} != {p.name for p in b.iterdir()}:
            raise ValueError(f"Different files in {b}")
        return sum(compare(p, b / p.name) for p in a.iterdir())
    if a.read_bytes() != b.read_bytes():
        raise ValueError(f"Byte mismatch at {b}")
    return 1


def replay(args):
    images, out = args.images.resolve(), args.new_output.resolve()
    if out.is_relative_to(HERE.parent) or out.is_relative_to(images):
        raise ValueError("Keep outputs outside evidence and the source image tree")
    out.mkdir(exist_ok=False, parents=True)
    total = 0
    for script, name, pattern in (("saturation.py", "saturation", "saturation*.csv"),
                                   ("magnification.py", "scale", None),
                                   ("support.py", "support", "support_*.csv")):
        run(script, *([images] if name == "scale" else []), out / name)
        files = list(HERE.glob(pattern)) if pattern else [HERE/"magnification.csv", HERE/"scale_days.csv"]
        if {p.name for p in files} != {p.name for p in (out/name).iterdir()}:
            raise ValueError(f"Incomplete diagnostic output at {name}")
        total += sum(compare(p, out/name/p.name) for p in files)

    if args.prior:
        v2, base = args.prior
    else:
        v2, base = out/"v2.npz", out/"features.npz"
        run("../v2/encode.py", images, v2)
        run("../v4/texture.py", v2, base)
    contrast = out/"contrast.csv"
    run("contrast.py", v2, contrast)
    run("check_contrast.py", v2, contrast, images)
    total += compare(HERE/"contrast.csv", contrast)
    zoom = args.zoom or out/"zoom"
    if args.zoom is None:
        run("zoom.py", images, base, zoom)
    pyramid = zoom/"features.npz"
    results = out/"results"
    run("evaluate.py", base, contrast, results, "--pyramid", pyramid)
    run("verify.py", results, "--self-test")
    run("check_embeddings.py", base, results, "--zoom", zoom)
    total += compare(HERE/"results", results)
    for script in ("match.py", "check_match.py"):
        run(script, base, pyramid, out/"scale/magnification.csv", results, out/"match")
    for script in ("stream.py", "check_stream.py"):
        run(script, base, contrast, out/"stream", "--pyramid", pyramid)
    run("day_effects.py", base, pyramid, results, out/"days")
    run("check_days.py", base, pyramid, results, out/"days")
    for name in ("match", "stream", "days"):
        total += compare(HERE/name, out/name)
    run("cases.py", out, out/"cases.csv")
    total += compare(HERE/"cases.csv", out/"cases.csv")
    run("fields.py", images, out/"fields")
    run("detail.py", images, out/"fields", out/"detail.csv")
    total += compare(HERE/"fields", out/"fields")
    total += compare(HERE/"detail.csv", out/"detail.csv")
    run("figure.py", out, out/"comparison.png")
    print("Figure byte match on this platform", (out/"comparison.png").read_bytes() ==
          (HERE/"comparison.png").read_bytes(), flush=True)
    run("pixels.py", images, out/"pixels.csv")
    total += compare(HERE/"pixels.csv", out/"pixels.csv")
    run("range_score.py", images, out/"range")
    total += compare(HERE/"range", out/"range")
    if args.skip_stress:
        run("check_range.py", images, out/"range")
    else:
        cache = args.perturb or out/"perturb"
        if args.perturb is None:
            run("perturb.py", images, cache)
        run("check_views.py", images, "--cache", cache, "--require-complete")
        run("stability.py", base, pyramid, results, cache, out/"stability")
        run("check_stability.py", base, pyramid, results, cache, out/"stability", "--require-complete")
        run("audit_stress.py", out/"stability", "--self-test")
        total += compare(HERE/"stability", out/"stability")
        run("check_range.py", images, out/"range", "--stress", out/"stability")
        run("brightness.py", images, out/"stability", out/"brightness.csv")
        total += compare(HERE/"brightness.csv", out/"brightness.csv")
        run("stress_tables.py", out/"stability", out/"pixels.csv", out/"STRESS_TABLES.md")
        total += compare(HERE/"STRESS_TABLES.md", out/"STRESS_TABLES.md")
    print("Matched", total, "exports.", "Neural network stress passes omitted." if args.skip_stress else "Full run.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("new_output", type=Path)
    p.add_argument("--prior", type=Path, nargs=2, metavar=("V2_NPZ", "V4_NPZ"))
    p.add_argument("--zoom", type=Path, help="Existing complete zoom directory with all tiles")
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--perturb", type=Path, help="Existing complete stress directory")
    opt.add_argument("--skip-stress", action="store_true", help="Omit the 7 transformation passes")
    replay(p.parse_args())
