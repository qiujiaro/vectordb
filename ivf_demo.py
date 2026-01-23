import numpy as np

# -----------------------------
# 1) Simple K-means (L2)
# -----------------------------
def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0):
    """
    x: (N, d) float32
    return centroids: (k, d) float32
    """
    rng = np.random.default_rng(seed)
    N, d = x.shape

    # init by random points
    centroids = x[rng.choice(N, size=k, replace=False)].copy()

    for _ in range(iters):
        # assign
        # dist^2 = ||x||^2 + ||c||^2 - 2 x·c
        x2 = np.sum(x * x, axis=1, keepdims=True)        # (N, 1)
        c2 = np.sum(centroids * centroids, axis=1)       # (k,)
        dist2 = x2 + c2[None, :] - 2.0 * (x @ centroids.T)  # (N, k)
        assign = np.argmin(dist2, axis=1)                # (N,)

        # update
        new_centroids = np.zeros_like(centroids)
        counts = np.bincount(assign, minlength=k)

        for j in range(k):
            if counts[j] > 0:
                new_centroids[j] = x[assign == j].mean(axis=0)
            else:
                # empty cluster -> re-seed randomly
                new_centroids[j] = x[rng.integers(0, N)]

        # early stop if stable
        if np.allclose(new_centroids, centroids, atol=1e-6):
            centroids = new_centroids
            break
        centroids = new_centroids

    return centroids.astype(np.float32)


# -----------------------------
# 2) Build IVF index
# -----------------------------
def build_ivf(xb: np.ndarray, nlist: int, kmeans_iters: int = 25, seed: int = 0):
    """
    xb: (N, d) float32 database vectors
    return:
      centroids: (nlist, d)
      lists: python list of arrays, each contains indices in that list
    """
    centroids = kmeans(xb, k=nlist, iters=kmeans_iters, seed=seed)

    # assign each vector to closest centroid
    x2 = np.sum(xb * xb, axis=1, keepdims=True)
    c2 = np.sum(centroids * centroids, axis=1)
    dist2 = x2 + c2[None, :] - 2.0 * (xb @ centroids.T)
    assign = np.argmin(dist2, axis=1)

    lists = []
    for j in range(nlist):
        idx = np.where(assign == j)[0]
        lists.append(idx)

    return centroids, lists


# -----------------------------
# 3) IVF search
# -----------------------------
def ivf_search(xb: np.ndarray, centroids: np.ndarray, lists, q: np.ndarray,
               nprobe: int = 4, topk: int = 5):
    """
    Return (indices, distances) of topk nearest by L2
    q: (d,) float32
    """
    # find nprobe closest centroids
    # dist^2(q, c) = ||q||^2 + ||c||^2 - 2 q·c
    q2 = float(np.dot(q, q))
    c2 = np.sum(centroids * centroids, axis=1)
    dist2_c = q2 + c2 - 2.0 * (centroids @ q)
    probe_ids = np.argsort(dist2_c)[:nprobe]

    # gather candidates from these lists
    cand = np.concatenate([lists[j] for j in probe_ids if len(lists[j]) > 0], axis=0)
    if cand.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

    # compute exact distances within candidates
    X = xb[cand]  # (M, d)
    # L2^2
    d2 = np.sum((X - q[None, :]) ** 2, axis=1)

    # pick topk
    k = min(topk, cand.size)
    best_pos = np.argpartition(d2, kth=k-1)[:k]
    best_pos = best_pos[np.argsort(d2[best_pos])]
    return cand[best_pos], d2[best_pos].astype(np.float32)


# -----------------------------
# 4) Baseline exact search (for sanity)
# -----------------------------
def exact_search(xb: np.ndarray, q: np.ndarray, topk: int = 5):
    d2 = np.sum((xb - q[None, :]) ** 2, axis=1)
    k = min(topk, xb.shape[0])
    idx = np.argpartition(d2, kth=k-1)[:k]
    idx = idx[np.argsort(d2[idx])]
    return idx, d2[idx].astype(np.float32)


# -----------------------------
# 5) Demo: run end-to-end
# -----------------------------
def main():
    rng = np.random.default_rng(42)
    N, d = 20000, 64
    nq = 5
    xb = rng.standard_normal((N, d), dtype=np.float32)
    xq = rng.standard_normal((nq, d), dtype=np.float32)

    nlist = 256
    nprobe = 8
    topk = 10

    print(f"Build IVF: N={N}, d={d}, nlist={nlist}")
    centroids, lists = build_ivf(xb, nlist=nlist, kmeans_iters=20, seed=0)

    # show average list size
    sizes = np.array([len(lst) for lst in lists])
    print(f"Avg list size: {sizes.mean():.1f}, max: {sizes.max()}, min: {sizes.min()}")

    # query & compare with exact
    for i in range(nq):
        q = xq[i]
        ivf_idx, ivf_d2 = ivf_search(xb, centroids, lists, q, nprobe=nprobe, topk=topk)
        ex_idx, ex_d2 = exact_search(xb, q, topk=topk)

        # recall@topk: how many overlap with exact topk
        overlap = len(set(ivf_idx.tolist()) & set(ex_idx.tolist()))
        recall = overlap / topk

        print("\nQuery", i)
        print("IVF top idx:", ivf_idx[:5], "d2:", np.round(ivf_d2[:5], 4))
        print("EXA top idx:", ex_idx[:5], "d2:", np.round(ex_d2[:5], 4))
        print(f"recall@{topk} = {recall:.2f}  (nprobe={nprobe})")

if __name__ == "__main__":
    main()
