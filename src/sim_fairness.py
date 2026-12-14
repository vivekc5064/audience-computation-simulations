"""Simulation B: multi-tenant scheduling of audience refresh jobs.

Discrete-time simulation of a shared worker pool (W slots). Each tenant submits
refresh jobs; a job is divided into unit-size chunks (one chunk occupies one slot
for one time step). Tenants are synthetic: a few heavy tenants submit very large
jobs, many light tenants submit small, latency-sensitive jobs.

Policies compared
  FIFO   : chunks dispatched in job-arrival order (a large job's chunks run first)
  WFQ    : per-tenant queues; each free slot goes to the backlogged tenant with the
           least weighted service received so far (start-time fair queueing on chunks)
  WFQ+CAP: WFQ plus a strict per-tenant concurrency cap (rate-limit isolation)
  WFQ+CAP-WC: cap applies only while another tenant is waiting (work-conserving)

Metrics: light-tenant job slowdown (response steps / ceil(size / W), the unloaded run time), p50/p95/p99,
heavy-tenant throughput (chunks completed), pool utilization, and Jain's fairness
index over per-tenant normalized service during congested steps.
"""
import sys, json, csv, heapq
import numpy as np

SEED = 7
W = 32                 # worker slots
T = 30_000             # simulated steps
HEAVY = 3
LIGHT = 37
TENANTS = HEAVY + LIGHT
CAP = 8                # per-tenant concurrency cap for WFQ+CAP


def workload(rng):
    jobs = []  # (arrival, tenant, size)
    # heavy tenants: large jobs, bursty
    for t in range(HEAVY):
        n_arr = rng.poisson(T / 1000)
        for a in np.sort(rng.integers(0, T, n_arr)):
            jobs.append((int(a), t, int(rng.integers(2_000, 12_000))))
    # light tenants: small jobs
    for t in range(HEAVY, TENANTS):
        n_arr = rng.poisson(T / 120)
        for a in np.sort(rng.integers(0, T, n_arr)):
            jobs.append((int(a), t, int(max(1, rng.lognormal(2.0, 0.8)))))
    jobs.sort()
    return jobs


def simulate(jobs, policy):
    # job state
    J = len(jobs)
    arrival = np.array([j[0] for j in jobs]); tenant = np.array([j[1] for j in jobs])
    size = np.array([j[2] for j in jobs])
    remaining = size.copy(); in_flight = np.zeros(J, int)
    done_at = np.full(J, -1)
    started_chunks = np.zeros(J, int)
    queues = {t: [] for t in range(TENANTS)}   # job ids per tenant (FIFO inside tenant)
    fifo = []                                     # global job order
    served = np.zeros(TENANTS)                    # chunks dispatched per tenant
    running = []                                  # (finish_step, job)
    ptr = 0; busy_steps = 0
    tenant_running = np.zeros(TENANTS, int)
    vtime = 0.0
    jain_vals = []
    for step in range(T + 200_000):
        while ptr < J and arrival[ptr] == step:
            t_new = tenant[ptr]
            q = queues[t_new]
            while q and started_chunks[q[0]] >= size[q[0]]:
                q.pop(0)
            if not q:
                # start-time fair queueing: a newly backlogged tenant restarts at the
                # current virtual time and cannot claim credit for its idle period
                served[t_new] = max(served[t_new], vtime)
            q.append(ptr); fifo.append(ptr); ptr += 1
        # complete chunks finishing now
        while running and running[0][0] <= step:
            _, j = heapq.heappop(running)
            in_flight[j] -= 1; remaining[j] -= 1; tenant_running[tenant[j]] -= 1
            if remaining[j] == 0:
                done_at[j] = step
        free = W - len(running)
        dispatched_this = np.zeros(TENANTS)
        while free > 0:
            j = -1
            if policy == "FIFO":
                while fifo and started_chunks[fifo[0]] >= size[fifo[0]]:
                    fifo.pop(0)
                if fifo:
                    j = fifo[0]
            else:
                best = None; capped = []
                for t in range(TENANTS):
                    q = queues[t]
                    while q and started_chunks[q[0]] >= size[q[0]]:
                        q.pop(0)
                    if not q:
                        continue
                    if policy.startswith("WFQ+CAP") and tenant_running[t] >= CAP:
                        capped.append((served[t], t))
                        continue
                    key = served[t]
                    if best is None or key < best[0]:
                        best = (key, t)
                if best is None and policy == "WFQ+CAP-WC" and capped:
                    best = min(capped)   # work-conserving: cap binds only while others wait
                if best is not None:
                    vtime = float(best[0])
                    j = queues[best[1]][0]
            if j < 0:
                break
            started_chunks[j] += 1; in_flight[j] += 1
            served[tenant[j]] += 1; tenant_running[tenant[j]] += 1
            dispatched_this[tenant[j]] += 1
            heapq.heappush(running, (step + 1, j)); free -= 1
        # Jain's index over backlogged tenants when the pool is congested
        backlog = [t for t in range(TENANTS) if any(started_chunks[q] < size[q] for q in queues[t][:1])]
        if len(running) == W and len(backlog) > 1:
            x = dispatched_this[backlog]
            if x.sum() > 0:
                jain_vals.append(float(x.sum() ** 2 / (len(x) * (x ** 2).sum())))
        busy_steps += len(running)
        if step >= T and ptr >= J and not running and all(started_chunks[q] >= size[q] for q in range(J)):
            break
    end = step
    # resync served counters for reporting new arrivals (unused for WFQ fairness of late arrivals)
    res = dict(policy=policy)
    light = (tenant >= HEAVY) & (done_at >= 0)
    resp = done_at[light] - arrival[light]
    slow = resp / np.ceil(size[light] / W)
    res.update(light_jobs=int(light.sum()),
               light_slowdown_p50=float(np.percentile(slow, 50)),
               light_slowdown_p95=float(np.percentile(slow, 95)),
               light_slowdown_p99=float(np.percentile(slow, 99)),
               light_response_p95=float(np.percentile(resp, 95)),
               heavy_chunks_in_window=int(sum(min(size[j], 0) for j in range(J))),
               heavy_mean_completion=float(np.mean((done_at - arrival)[(tenant < HEAVY) & (done_at >= 0)])),
               makespan=int(end), utilization=float(busy_steps / (W * end)),
               jain_median=float(np.median(jain_vals)) if jain_vals else None,
               all_done=bool((done_at >= 0).all()))
    return res


def main(out):
    rng = np.random.default_rng(SEED)
    jobs = workload(rng)
    total = sum(j[2] for j in jobs)
    heavy = sum(j[2] for j in jobs if j[1] < HEAVY)
    meta = dict(jobs=len(jobs), total_chunks=total, heavy_share=heavy / total,
                offered_load=total / (W * T), W=W, T=T, heavy=HEAVY, light=LIGHT, cap=CAP, seed=SEED)
    rows = [simulate(jobs, p) for p in ("FIFO", "WFQ", "WFQ+CAP", "WFQ+CAP-WC")]
    for r in rows:
        r.pop("heavy_chunks_in_window")
    with open(f"{out}/simB_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(meta, open(f"{out}/simB_env.json", "w"), indent=2)
    print(json.dumps(meta, indent=1)); print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
