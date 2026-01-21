import json
import time
import csv
import numpy as np

def percentile(xs, p):
    xs = np.sort(np.array(xs, dtype=np.float64))
    if len(xs) == 0:
        return float("nan")
    idx = int(np.ceil(p / 100.0 * len(xs))) - 1
    idx = max(0, min(idx, len(xs) - 1))
    return float(xs[idx])

def make_data(seed: int, nb: int, nq: int, d: int):
    rng = np.random.default_rng(seed)
    xb = rng.standard_normal((nb, d), dtype=np.float32)
    xq = rng.standard_normal((nq, d), dtype=np.float32)

    # 常用：做 L2 normalize，适配 cosine/IP 检索
    def l2norm(x):
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return (x / n).astype(np.float32)

    xb = l2norm(xb)
    xq = l2norm(xq)
    return xb, xq

def exact_ground_truth_ip(xb, xq, k):
    # 精确：用矩阵乘得到相似度，再取 top-k
    # 适合 nb 不太大（你 sample 场景完全 OK）
    sims = xq @ xb.T  # (nq, nb)
    I = np.argpartition(-sims, kth=k-1, axis=1)[:, :k]
    # 排序一下 top-k
    row = np.arange(xq.shape[0])[:, None]
    topk_sims = sims[row, I]
    order = np.argsort(-topk_sims, axis=1)
    I = I[row, order]
    return I.astype(np.int64)

def recall_at_k(I_pred, I_gt, k):
    # I_pred/I_gt shape: (nq, k)
    nq = I_pred.shape[0]
    hit = 0
    for i in range(nq):
        hit += len(set(I_pred[i, :k].tolist()) & set(I_gt[i, :k].tolist())) > 0
    return hit / nq

def build_faiss_index(cfg, xb):
    import faiss

    d = cfg["d"]
    metric = cfg.get("metric", "IP").upper()
    if metric == "IP":
        faiss_metric = faiss.METRIC_INNER_PRODUCT
    elif metric == "L2":
        faiss_metric = faiss.METRIC_L2
    else:
        raise ValueError("metric must be IP or L2")

    index_type = cfg["index_type"].upper()
    nlist = int(cfg["nlist"])

    # coarse quantizer
    if faiss_metric == faiss.METRIC_L2:
        quantizer = faiss.IndexFlatL2(d)
    else:
        quantizer = faiss.IndexFlatIP(d)

    if index_type == "IVFFLAT":
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss_metric)
    elif index_type == "IVFPQ":
        m = int(cfg["pq_m"])
        nbits = int(cfg["pq_nbits"])
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss_metric)
    else:
        raise ValueError("index_type must be IVFFLAT or IVFPQ")

    # train
    train_size = int(cfg.get("train_size", min(50000, xb.shape[0])))
    xt = xb[:train_size].copy()
    t0 = time.perf_counter()
    index.train(xt)
    t_train = time.perf_counter() - t0

    # add
    t1 = time.perf_counter()
    index.add(xb)
    t_add = time.perf_counter() - t1

    return index, t_train, t_add

def to_gpu_if_needed(cfg, index):
    import faiss
    if not cfg.get("use_gpu", True):
        return index, None

    gpu_id = int(cfg.get("gpu_id", 0))
    res = faiss.StandardGpuResources()
    # 让结果更可比：固定一些默认行为（可按需调整）
    # res.setTempMemory(512 * 1024 * 1024)  # 可选：给临时显存
    index_gpu = faiss.index_cpu_to_gpu(res, gpu_id, index)
    return index_gpu, res

def run_search(cfg, index, xq):
    k = int(cfg["k"])
    nprobe = int(cfg["nprobe"])
    warmup_runs = int(cfg["warmup_runs"])
    timed_runs = int(cfg["timed_runs"])
    batch_size = int(cfg.get("batch_size", 1))

    # IVF 参数
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe

    # warmup（不要计入）
    for _ in range(warmup_runs):
        _D, _I = index.search(xq[:batch_size], k)

    # timed runs：用固定 batch 切片（避免随机性）
    lat_ms = []
    total_q = 0
    for i in range(timed_runs):
        start = (i * batch_size) % xq.shape[0]
        q = xq[start:start + batch_size]
        t0 = time.perf_counter()
        D, I = index.search(q, k)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
        total_q += q.shape[0]

    avg_ms = float(np.mean(lat_ms))
    qps = total_q / (np.sum(lat_ms) / 1000.0)
    return lat_ms, avg_ms, qps

def try_get_gpu_name():
    # 尽量不依赖额外库
    try:
        import subprocess, shlex
        out = subprocess.check_output(shlex.split("nvidia-smi --query-gpu=name --format=csv,noheader"), text=True)
        return out.strip().splitlines()[0] if out.strip() else ""
    except Exception:
        return ""

def main(config_path: str):
    with open(config_path, "r") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    d = int(cfg["d"])
    nb = int(cfg["nb"])
    nq = int(cfg["nq"])
    k = int(cfg["k"])

    xb, xq = make_data(seed, nb, nq, d)

    # ground truth（精确 top-k）
    t0 = time.perf_counter()
    I_gt = exact_ground_truth_ip(xb, xq, k)
    t_gt = time.perf_counter() - t0

    # build index (CPU)
    index_cpu, t_train, t_add = build_faiss_index(cfg, xb)

    # move to GPU (optional)
    index, _res = to_gpu_if_needed(cfg, index_cpu)

    # search benchmark
    lat_ms, avg_ms, qps = run_search(cfg, index, xq)

    # one full search to compute recall (用全部 nq)
    import faiss
    if hasattr(index, "nprobe"):
        index.nprobe = int(cfg["nprobe"])
    D_pred, I_pred = index.search(xq, k)

    rec1 = recall_at_k(I_pred, I_gt, k=1)
    reck = recall_at_k(I_pred, I_gt, k=k)

    row = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "d": d,
        "nb": nb,
        "nq": nq,
        "k": k,
        "index_type": cfg["index_type"],
        "metric": cfg.get("metric", "IP"),
        "nlist": int(cfg["nlist"]),
        "nprobe": int(cfg["nprobe"]),
        "pq_m": int(cfg.get("pq_m", 0)),
        "pq_nbits": int(cfg.get("pq_nbits", 0)),
        "train_size": int(cfg.get("train_size", 0)),
        "use_gpu": bool(cfg.get("use_gpu", True)),
        "gpu_name": try_get_gpu_name(),
        "t_gt_s": round(t_gt, 4),
        "t_train_s": round(t_train, 4),
        "t_add_s": round(t_add, 4),
        "avg_ms": round(avg_ms, 4),
        "p50_ms": round(percentile(lat_ms, 50), 4),
        "p95_ms": round(percentile(lat_ms, 95), 4),
        "p99_ms": round(percentile(lat_ms, 99), 4),
        "qps": round(qps, 2),
        "recall@1": round(rec1, 4),
        f"recall@{k}": round(reck, 4),
        "warmup_runs": int(cfg["warmup_runs"]),
        "timed_runs": int(cfg["timed_runs"]),
        "batch_size": int(cfg.get("batch_size", 1)),
    }

    out_csv = cfg.get("output_csv", "results.csv")
    headers = list(row.keys())
    write_header = True
    try:
        with open(out_csv, "r"):
            write_header = False
    except FileNotFoundError:
        write_header = True

    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        if write_header:
            w.writeheader()
        w.writerow(row)

    print("Wrote:", out_csv)
    print(row)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
