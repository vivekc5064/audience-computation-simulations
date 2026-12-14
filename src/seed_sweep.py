"""Repeat Simulation B over five workload seeds; report mean and std of key metrics."""
import sys, csv, json, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("f", sys.argv[1]); f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
out = sys.argv[2]; rows = []
for seed in (7, 11, 23, 42, 101):
    jobs = f.workload(np.random.default_rng(seed))
    for p in ("FIFO", "WFQ", "WFQ+CAP", "WFQ+CAP-WC"):
        r = f.simulate(jobs, p); r.pop("heavy_chunks_in_window", None); r["seed"] = seed; rows.append(r)
with open(f"{out}/simB_seeds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
keys = ["light_slowdown_p50", "light_slowdown_p95", "light_slowdown_p99", "heavy_mean_completion", "utilization", "jain_median"]
agg = []
for p in ("FIFO", "WFQ", "WFQ+CAP", "WFQ+CAP-WC"):
    rr = [r for r in rows if r["policy"] == p]; d = {"policy": p}
    for k in keys:
        v = np.array([r[k] for r in rr], float); d[k + "_mean"] = round(float(v.mean()), 3); d[k + "_std"] = round(float(v.std(ddof=1)), 3)
    agg.append(d)
with open(f"{out}/simB_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(agg[0].keys())); w.writeheader(); w.writerows(agg)
for d in agg: print(json.dumps(d))
