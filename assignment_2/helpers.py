
import time
from pathlib import Path

import numpy as np

DATA = Path.home() / "pa2_mine_data"


def recall_at_k(found_ids, true_ids, k):
    """k-recall@k: for each query |found top-k AND true top-k| / k, averaged over all queries."""
    total = 0.0
    for i in range(len(true_ids)):
        true_set = set(true_ids[i, :k].tolist())
        found_set = set(found_ids[i, :k].tolist())
        overlap = len(true_set & found_set)         
        total += overlap / k
    return total / len(true_ids)


def load_dataset(name):
    """Return (base, query, gt) for 'sift1m', 'sift100k', 'quora' or 'nq' (files written by 01_data.ipynb)."""
    base = np.load(DATA / f"{name}_base.npy")
    query = np.load(DATA / f"{name}_query.npy")
    gt = np.load(DATA / f"{name}_gt.npy")
    return base, query, gt

def timing_subset(n_queries, size=1000, seed=2026):
    """The fixed random set of query numbers used for TIMING (the same for every method)."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_queries, size=min(size, n_queries), replace=False)
    return np.sort(chosen)


def one_by_one(query, ids):
    """A list of single queries. query[i:i+1] keeps the 2-D shape (1, d) that FAISS expects."""
    singles = []
    for i in ids:
        singles.append(query[i:i + 1])
    return singles


def time_queries(search_one, singles, warmup=100, repeats=3):
    """Time search_one(q) for each single query, one after another.
    Warm-up first (not timed); then `repeats` timed runs over all queries."""
    for i in range(warmup):                                 
        search_one(singles[i % len(singles)])

    run_means = []                                         
    all_times = []
    for r in range(repeats):
        times_ms = []
        for q in singles:
            start = time.perf_counter()
            search_one(q)
            times_ms.append((time.perf_counter() - start) * 1000)
        run_means.append(np.mean(times_ms))
        all_times.extend(times_ms)

    mean_ms = float(np.median(run_means))                   
    return {
        "mean_latency_ms": mean_ms,
        "p50_ms": float(np.percentile(all_times, 50)),
        "p95_ms": float(np.percentile(all_times, 95)),
        "qps": 1000.0 / mean_ms,
        "spread": float((max(run_means) - min(run_means)) / mean_ms),
    }