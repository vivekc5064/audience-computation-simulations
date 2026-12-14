"""Re-measure the incremental/full cost ratio near the crossover under three seeds."""
import sys, csv, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("a", sys.argv[1]); a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
rows = []
for seed in (1, 2, 3):
    rng = np.random.default_rng(seed)
    for frac in (0.01, 0.10, 0.12, 0.14, 0.16, 0.18):
        r = a.run_fraction(frac, rng)
        rows.append(dict(seed=seed, fraction=frac,
                         ratio=float(np.median([x["inc_ms"] for x in r]) / np.median([x["full_ms"] for x in r])),
                         mismatches=sum(x["mismatches"] for x in r)))
with open(f"{sys.argv[2]}/simA_breakeven_seeds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for s in (1, 2, 3):
    rr = [r for r in rows if r["seed"] == s]
    be = None
    for x, y in zip(rr[1:], rr[2:]):
        if x["ratio"] < 1 <= y["ratio"]:
            be = x["fraction"] + (1 - x["ratio"]) * (y["fraction"] - x["fraction"]) / (y["ratio"] - x["ratio"])
    print(s, [(r["fraction"], round(r["ratio"], 3), r["mismatches"]) for r in rr], "break-even ~", None if be is None else round(be, 4))
