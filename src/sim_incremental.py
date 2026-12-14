"""Simulation A: incremental audience maintenance vs full recomputation.

Synthetic profile store (no real or employer data). Audience definition combines a
per-record predicate (region, consent), an aggregate threshold (cumulative spend),
and a sliding time window (purchase within the last W days), so the delta must cover
both data changes and time-triggered expiry.

For each change fraction f, the store is advanced one simulated day per cycle and a
delta touching f*N profiles is applied. Both strategies are timed; the incremental
result is checked against full recomputation every cycle (exact equality).
A fault-injection run drops a small share of delta records to show drift and its
detection by periodic reconciliation.
"""
import time, json, csv, sys, platform
import numpy as np

SEED = 20261208
N = 2_000_000          # profiles
REGIONS = 12
TARGET_REGIONS = np.array([0, 3, 7])
SPEND_T = 500.0        # aggregate threshold
WINDOW = 90            # days
CYCLES = 7             # measured cycles per change fraction
REPEATS = 3            # timing repeats, median taken
FRACTIONS = [0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.30, 0.50, 0.70, 1.00]


def make_store(rng):
    region = rng.integers(0, REGIONS, N, dtype=np.int16)
    consent = (rng.random(N) < 0.85)
    spend = rng.gamma(2.0, 150.0, N)                     # cumulative spend
    last_purchase = rng.integers(-200, 1, N).astype(np.int32)  # day index, today=0
    return region, consent, spend, last_purchase


def full_eval(region, consent, spend, last_purchase, today):
    return (np.isin(region, TARGET_REGIONS) & consent & (spend >= SPEND_T)
            & (last_purchase > today - WINDOW))


class Incremental:
    """Maintains membership from deltas plus an expiry index keyed by day."""
    def __init__(self, region, consent, spend, last_purchase, today):
        self.member = full_eval(region, consent, spend, last_purchase, today)
        self.today = today
        # expiry bucket: day on which a member's window lapses
        self.expiry_day = last_purchase + WINDOW

    def _reeval(self, ids, region, consent, spend, last_purchase):
        self.member[ids] = (np.isin(region[ids], TARGET_REGIONS) & consent[ids]
                            & (spend[ids] >= SPEND_T)
                            & (last_purchase[ids] > self.today - WINDOW))

    def advance_day(self, expiry_index):
        self.today += 1
        lapsing = expiry_index.pop(self.today, None)
        examined = 0
        if lapsing is not None and lapsing.size:
            examined = lapsing.size
            # only profiles whose stored expiry is still this day actually lapse
            still = lapsing[self.expiry_day[lapsing] == self.today]
            self.member[still] = False
        return examined

    def apply_delta(self, ids, region, consent, spend, last_purchase):
        self._reeval(ids, region, consent, spend, last_purchase)
        self.expiry_day[ids] = last_purchase[ids] + WINDOW
        return ids.size


def build_expiry_index(last_purchase):
    exp = last_purchase + WINDOW
    order = np.argsort(exp, kind="stable")
    days, starts = np.unique(exp[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    return {int(d): order[s:e] for d, s, e in zip(days, starts, ends)}


def add_to_index(index, ids, days):
    order = np.argsort(days, kind="stable")
    ud, st = np.unique(days[order], return_index=True)
    en = np.append(st[1:], order.size)
    for d, s, e in zip(ud, st, en):
        d = int(d)
        chunk = ids[order[s:e]]
        index[d] = chunk if d not in index else np.concatenate([index[d], chunk])


def make_delta(rng, f, today, region, consent, spend, last_purchase):
    k = max(1, int(round(f * N)))
    ids = rng.choice(N, size=k, replace=False) if f < 1.0 else rng.permutation(N)
    kind = rng.random(k)
    buy = kind < 0.70                      # new purchase
    flip = (kind >= 0.70) & (kind < 0.85)  # consent change
    move = kind >= 0.85                    # region change
    spend[ids[buy]] += rng.gamma(1.5, 60.0, buy.sum())
    last_purchase[ids[buy]] = today
    consent[ids[flip]] = ~consent[ids[flip]]
    region[ids[move]] = rng.integers(0, REGIONS, move.sum(), dtype=np.int16)
    return ids


def run_fraction(f, rng, drop_rate=0.0, reconcile_every=None):
    region, consent, spend, last_purchase = make_store(rng)
    today = 0
    inc = Incremental(region, consent, spend, last_purchase, today)
    index = build_expiry_index(last_purchase)
    rows = []
    for c in range(1, CYCLES + 1):
        # time passes, then data changes for the new day
        t_inc = []; t_full = []
        today += 1
        ids = make_delta(rng, f, today, region, consent, spend, last_purchase)
        applied = ids
        if drop_rate > 0:
            keep = rng.random(ids.size) >= drop_rate
            applied = ids[keep]
        # incremental (timed): expiry + delta
        snap_member = inc.member.copy(); snap_exp = inc.expiry_day.copy(); snap_today = inc.today
        snap_index_today = index.get(today)
        for r in range(REPEATS):
            inc.member[:] = snap_member; inc.expiry_day[:] = snap_exp; inc.today = snap_today
            if snap_index_today is not None:
                index[today] = snap_index_today
            t0 = time.perf_counter()
            ex_time = inc.advance_day(index)
            ex_delta = inc.apply_delta(applied, region, consent, spend, last_purchase)
            t_inc.append(time.perf_counter() - t0)
        add_to_index(index, applied, last_purchase[applied] + WINDOW)
        for r in range(REPEATS):
            t0 = time.perf_counter()
            truth = full_eval(region, consent, spend, last_purchase, today)
            t_full.append(time.perf_counter() - t0)
        mismatches = int(np.count_nonzero(truth != inc.member))
        reconciled = False
        if reconcile_every and c % reconcile_every == 0:
            inc.member[:] = truth; inc.expiry_day[:] = last_purchase + WINDOW
            index.clear(); index.update(build_expiry_index(last_purchase))
            reconciled = True
        rows.append(dict(fraction=f, cycle=c, inc_ms=1000*np.median(t_inc),
                         full_ms=1000*np.median(t_full), examined_inc=ex_time + ex_delta,
                         examined_full=N, audience_size=int(truth.sum()),
                         mismatches=mismatches, reconciled=reconciled))
    return rows


def main(out_dir):
    rng = np.random.default_rng(SEED)
    all_rows = []
    for f in FRACTIONS:
        all_rows += run_fraction(f, rng)
        print(f"f={f}: done", file=sys.stderr)
    with open(f"{out_dir}/simA_cycles.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    summary = []
    for f in FRACTIONS:
        r = [x for x in all_rows if x["fraction"] == f]
        summary.append(dict(fraction=f,
            inc_ms_median=float(np.median([x["inc_ms"] for x in r])),
            full_ms_median=float(np.median([x["full_ms"] for x in r])),
            examined_inc_mean=float(np.mean([x["examined_inc"] for x in r])),
            total_mismatches=int(sum(x["mismatches"] for x in r))))
    for s in summary:
        s["ratio_inc_over_full"] = s["inc_ms_median"] / s["full_ms_median"]
    with open(f"{out_dir}/simA_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    # fault injection: 0.5% of delta records silently dropped, f = 2%
    global CYCLES
    CYCLES = 14
    rng2 = np.random.default_rng(SEED + 1)
    nofix = run_fraction(0.02, rng2, drop_rate=0.005, reconcile_every=None)
    rng3 = np.random.default_rng(SEED + 1)
    fix = run_fraction(0.02, rng3, drop_rate=0.005, reconcile_every=7)
    with open(f"{out_dir}/simA_fault.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["cycle", "mismatches_no_reconcile", "mismatches_reconcile_every_7"])
        for a, b in zip(nofix, fix):
            w.writerow([a["cycle"], a["mismatches"], b["mismatches"]])
    env = dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
               processor=platform.processor(), N=N, seed=SEED, window=WINDOW, threshold=SPEND_T,
               regions=REGIONS, target_regions=TARGET_REGIONS.tolist(), cycles=7, repeats=REPEATS)
    json.dump(env, open(f"{out_dir}/simA_env.json", "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
