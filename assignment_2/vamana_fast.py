
import numpy as np
from numba import njit, prange
import numba


@njit(fastmath=True)
def l2sq(a, b):
    """Squared L2 distance between two float32 vectors."""
    total = np.float32(0.0)
    for j in range(a.shape[0]):
        diff = a[j] - b[j]
        total += diff * diff
    return total


@njit(fastmath=True)
def greedy_search_fast(X, nbrs, deg, start, q, L, seen, stamp):
    """GreedySearch with arrays. The candidate list C is kept sorted by (distance, id), at most L long.
    seen[v] == stamp means: v's distance was already computed in THIS search.
    Returns (candidate ids sorted closest first, visited ids in expansion order, number of distance evaluations)."""
    cand_id = np.empty(L + 1, np.int64)
    cand_dist = np.empty(L + 1, np.float32)
    cand_done = np.zeros(L + 1, np.bool_)        
    visited = np.empty(2 * L + 16, np.int64)
    n_visited = 0

    seen[start] = stamp                         
    cand_id[0] = start
    cand_dist[0] = l2sq(X[start], q)
    count = 1
    n_dist = 1

    while True:
        pos = -1                             
        for i in range(count):
            if not cand_done[i]:
                pos = i
                break
        if pos == -1:                            
            break
        cand_done[pos] = True
        p = cand_id[pos]

        if n_visited == visited.shape[0]:         
            bigger = np.empty(2 * visited.shape[0], np.int64)
            bigger[:n_visited] = visited[:n_visited]
            visited = bigger
        visited[n_visited] = p
        n_visited += 1

        for e in range(deg[p]):                   
            v = nbrs[p, e]
            if seen[v] == stamp:
                continue
            seen[v] = stamp
            dv = l2sq(X[v], q)
            n_dist += 1
            last = count - 1
            if count == L and (dv > cand_dist[last] or (dv == cand_dist[last] and v > cand_id[last])):
                continue                         
            place = count                        
            while place > 0 and (cand_dist[place - 1] > dv or (cand_dist[place - 1] == dv and cand_id[place - 1] > v)):
                cand_id[place] = cand_id[place - 1]
                cand_dist[place] = cand_dist[place - 1]
                cand_done[place] = cand_done[place - 1]
                place -= 1
            cand_id[place] = v
            cand_dist[place] = dv
            cand_done[place] = False
            if count < L:
                count += 1
    return cand_id[:count].copy(), visited[:n_visited].copy(), n_dist


@njit(fastmath=True)
def robust_prune_fast(X, p, pool, alpha, R, out):
    """RobustPrune with arrays. pool = candidate ids (duplicates and p itself allowed; it must already contain
    p's current out-neighbours). Writes the chosen out-neighbours into out[0:count] and returns count."""
    unique_ids = np.unique(pool)                  
    ids = np.empty(unique_ids.shape[0], np.int64)
    m = 0
    for i in range(unique_ids.shape[0]):           
        if unique_ids[i] != p:
            ids[m] = unique_ids[i]
            m += 1
    dist_p = np.empty(m, np.float32)
    for i in range(m):
        dist_p[i] = l2sq(X[ids[i]], X[p])
    order = np.argsort(dist_p[:m], kind="mergesort")  
    removed = np.zeros(m, np.bool_)
    alpha2 = alpha * alpha
    count = 0
    for a in range(m):
        i = order[a]
        if removed[i]:
            continue
        star = ids[i]                         
        out[count] = star
        count += 1
        if count == R:
            break
        for b in range(a + 1, m):               
            j = order[b]
            if not removed[j] and alpha2 * l2sq(X[star], X[ids[j]]) <= dist_p[j]:
                removed[j] = True
    return count


@njit
def random_graph_fast(n, R, seed):
    """Random R-regular directed graph (as an array): min(R, n-1) different random out-neighbours, never itself."""
    np.random.seed(seed)
    width = min(R, n - 1)
    nbrs = np.full((n, R), -1, np.int32)
    for v in range(n):
        filled = 0
        while filled < width:
            c = np.random.randint(0, n - 1)       
            if c >= v:
                c += 1                          
            duplicate = False
            for e in range(filled):
                if nbrs[v, e] == c:
                    duplicate = True
                    break
            if not duplicate:
                nbrs[v, filled] = c
                filled += 1
    return nbrs


def insert_batch_code(X, nbrs, deg, start, batch, L, alpha, R, seen, stamps):
    """Insert one batch of points (the body of BuildVamana's loop, for many points at once)."""
    B = batch.shape[0]
    T = seen.shape[0]
    new_nbrs = np.empty((B, R), np.int32)
    new_deg = np.zeros(B, np.int64)
    chunk = (B + T - 1) // T
    for t in prange(T):
        for b in range(t * chunk, min(B, (t + 1) * chunk)):
            p = batch[b]
            stamps[t] += 1
            cands, visited, nd = greedy_search_fast(X, nbrs, deg, start, X[p], L, seen[t], stamps[t])
            pool = np.empty(visited.shape[0] + deg[p], np.int64)
            pool[:visited.shape[0]] = visited
            for e in range(deg[p]):
                pool[visited.shape[0] + e] = nbrs[p, e]
            new_deg[b] = robust_prune_fast(X, p, pool, alpha, R, new_nbrs[b])

    for b in range(B):
        p = batch[b]
        for e in range(new_deg[b]):
            nbrs[p, e] = new_nbrs[b, e]
        deg[p] = new_deg[b]

    total = 0
    for b in range(B):
        total += new_deg[b]
    targets = np.empty(total, np.int64)
    sources = np.empty(total, np.int64)
    k = 0
    for b in range(B):
        for e in range(new_deg[b]):
            targets[k] = new_nbrs[b, e]
            sources[k] = batch[b]
            k += 1
    order = np.argsort(targets, kind="mergesort")
    group_start = np.empty(total + 1, np.int64)
    n_groups = 0
    for i in range(total):
        if i == 0 or targets[order[i]] != targets[order[i - 1]]:
            group_start[n_groups] = i
            n_groups += 1
    group_start[n_groups] = total

    for g in prange(n_groups):
        j = targets[order[group_start[g]]]
        pool = np.empty(deg[j] + group_start[g + 1] - group_start[g], np.int64)
        m = 0
        for e in range(deg[j]):                   
            pool[m] = nbrs[j, e]
            m += 1
        for i in range(group_start[g], group_start[g + 1]):
            src = sources[order[i]]
            already = False
            for e in range(m):
                if pool[e] == src:
                    already = True
                    break
            if not already:
                pool[m] = src
                m += 1
        if m > R:
            deg[j] = robust_prune_fast(X, j, pool[:m], alpha, R, nbrs[j])
        else:
            for e in range(m):
                nbrs[j, e] = pool[e]
            deg[j] = m


insert_batch = njit(parallel=True, nogil=True)(insert_batch_code)
insert_batch_one_thread = njit(nogil=True)(insert_batch_code)


@njit
def count_reachable(nbrs, deg, start):
    """How many vertices can be reached from start by following out-edges (breadth-first search)?"""
    n = nbrs.shape[0]
    reached = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    reached[start] = True
    queue[0] = start
    head = 0
    tail = 1
    while head < tail:
        v = queue[head]
        head += 1
        for e in range(deg[v]):
            w = nbrs[v, e]
            if not reached[w]:
                reached[w] = True
                queue[tail] = w
                tail += 1
    return tail


def point_nearest_mean(X):
    """The entry point s: the database point closest to the mean of all points."""
    mean = X.mean(axis=0)
    dists = ((X - mean) ** 2).sum(axis=1)
    return int(np.argmin(dists))


def batch_sizes(n, max_batch):
    """1, 2, 4, 8, ... points per batch, never more than max_batch, until all n points are inserted."""
    sizes = []
    done = 0
    size = 1
    while done < n:
        s = min(size, max_batch, n - done)
        sizes.append(s)
        done += s
        size = size * 2
    return sizes


def build_vamana_fast(X, R, L, alpha, seed=42, max_batch_fraction=0.02, init_graph=None):
    """BuildVamana with batches of points inserted in parallel. max_batch_fraction=0 gives batches of 1 point,
    which is exactly the PDF's sequential loop. Returns (nbrs, deg, s)."""
    n = X.shape[0]
    threads = numba.get_num_threads()
    if init_graph is None:
        nbrs = random_graph_fast(n, R, seed)
    else:
        nbrs = np.full((n, R), -1, np.int32)
        nbrs[:, :init_graph.shape[1]] = init_graph
    deg = np.full(n, min(R, n - 1), np.int64)
    s = point_nearest_mean(X)
    rng = np.random.default_rng(seed + 1)
    max_batch = max(1, int(max_batch_fraction * n))
    seen = np.zeros((threads, n), np.int32)
    stamps = np.zeros(threads, np.int64)
    for alpha_pass in [1.0, alpha]:
        order = rng.permutation(n)
        done = 0
        for size in batch_sizes(n, max_batch):
            batch = order[done:done + size]
            if size < 256:
                insert_batch_one_thread(X, nbrs, deg, s, batch, L, alpha_pass, R, seen, stamps)
            else:
                insert_batch(X, nbrs, deg, s, batch, L, alpha_pass, R, seen, stamps)
            done += size
    return nbrs, deg, s


@njit(parallel=True)
def search_batch_fast(X, nbrs, deg, start, Q, k, L, seen, stamps):
    """Search many queries in parallel (for recall). Returns (ids, expanded per query, distance evals per query)."""
    nq = Q.shape[0]
    T = seen.shape[0]
    found = np.full((nq, k), -1, np.int64)
    expanded = np.zeros(nq, np.int64)
    dist_evals = np.zeros(nq, np.int64)
    chunk = (nq + T - 1) // T
    for t in prange(T):
        for i in range(t * chunk, min(nq, (t + 1) * chunk)):
            stamps[t] += 1
            cands, visited, nd = greedy_search_fast(X, nbrs, deg, start, Q[i], L, seen[t], stamps[t])
            for r in range(min(k, cands.shape[0])):
                found[i, r] = cands[r]
            expanded[i] = visited.shape[0]
            dist_evals[i] = nd
    return found, expanded, dist_evals


@njit
def search_one_fast(X, nbrs, deg, start, q, k, L, seen, stamps):
    """Search ONE query on one thread (for timing). Returns the ids of the k closest found."""
    stamps[0] += 1
    cands, visited, nd = greedy_search_fast(X, nbrs, deg, start, q, L, seen[0], stamps[0])
    return cands[:k]


def new_workspace(n, threads):
    """The seen stamps used by searches: one row of n numbers per thread."""
    return np.zeros((threads, n), np.int32), np.zeros(threads, np.int64)
