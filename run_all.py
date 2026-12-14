"""Run every simulation and write the outputs to ./results (created if missing).

Usage:  python run_all.py
Runtime: about 1 to 2 minutes on a laptop.
"""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

steps = [
    ("Simulation A: incremental vs full recomputation", [SRC / "sim_incremental.py", OUT]),
    ("Simulation A: break-even under three extra seeds", [SRC / "breakeven_seeds.py", SRC / "sim_incremental.py", OUT]),
    ("Simulation B: multi-tenant scheduling (seed 7)", [SRC / "sim_fairness.py", OUT]),
    ("Simulation B: five workload seeds", [SRC / "seed_sweep.py", SRC / "sim_fairness.py", OUT]),
]
for title, args in steps:
    print(f"== {title}", flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, stdout=subprocess.DEVNULL)
print(f"Done. Outputs are in {OUT}. Run 'python verify_outputs.py' to compare them with results_paper/.")
