"""Compare a fresh run in ./results with the outputs reported in the paper (./results_paper).

Exact checks (must match): every Simulation B output, the fault-injection table, and the
non-timing columns of Simulation A (audience sizes, records examined, mismatches).
Timing checks (machine-dependent): the incremental/full cost ratios are printed side by side
with the paper's values, together with the crossover and the reciprocal of the full-change
ratio from each run, so the calibration rule of the paper can be checked on any machine.
"""
import csv, filecmp, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent
NEW, OLD = ROOT / "results", ROOT / "results_paper"
ok = True

for name in ["simB_results.csv", "simB_seeds.csv", "simB_summary.csv", "simA_fault.csv"]:
    same = filecmp.cmp(NEW / name, OLD / name, shallow=False)
    ok &= same
    print(f"[{'PASS' if same else 'FAIL'}] {name} identical to the paper's output")

rd = lambda p: list(csv.DictReader(open(p, newline="")))
a, b = rd(NEW / "simA_cycles.csv"), rd(OLD / "simA_cycles.csv")
cols = ["fraction", "cycle", "examined_inc", "examined_full", "audience_size", "mismatches", "reconciled"]
same = len(a) == len(b) and all(x[k] == y[k] for x, y in zip(a, b) for k in cols)
ok &= same
print(f"[{'PASS' if same else 'FAIL'}] simA_cycles.csv non-timing columns identical ({len(a)} rows)")
zero = all(int(x["mismatches"]) == 0 for x in a) and all(r["mismatches"] == "0" for r in rd(NEW / "simA_breakeven_seeds.csv"))
ok &= zero
print(f"[{'PASS' if zero else 'FAIL'}] incremental audience equals full recomputation in every cycle")

def crossover(pairs):
    for (f0, r0), (f1, r1) in zip(pairs, pairs[1:]):
        if r0 < 1 <= r1:
            return f0 + (1 - r0) * (f1 - f0) / (r1 - r0)

print("\nTiming (machine-dependent): cost ratio incremental/full")
print(f"{'fraction':>9} {'this run':>9} {'paper':>9}")
for x, y in zip(rd(NEW / "simA_summary.csv"), rd(OLD / "simA_summary.csv")):
    print(f"{float(x['fraction']):>9.4f} {float(x['ratio_inc_over_full']):>9.3f} {float(y['ratio_inc_over_full']):>9.3f}")
for label, d in [("this run", NEW), ("paper", OLD)]:
    s = [(float(r["fraction"]), float(r["ratio_inc_over_full"])) for r in rd(d / "simA_summary.csv")]
    print(f"{label}: crossover {crossover(s):.3f}, 1/full-change ratio {1 / s[-1][1]:.3f}")

print("\nOVERALL:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
