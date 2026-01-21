
# Daily log
### Jan 20
cpu env
```
pip install faiss-cpu
//in bench/configs/demo_ivfpq.json
"use_gpu": false
```

first time benchmark run
```
python bench/bench_faiss.py --config bench/configs/demo_ivfpq.json
```

about vector db benchmark: what are the frequently-used benchmarks?
usually write their own benchmark for big company(customize)
ANN-Benchmarks(generally standard)

write my own benchmark
##### Benchmark Inputs
1. Data Scale, Shape, Type & Volume

2. Index Structure Parameters: nlist, nprobe, pq_m, pq_nbits
 
3. Query Pattern

4. System & Hardware Environment

5. Benchmark Control Parameters

##### Benchmark Outputs
1. Performance Metrics

2. Quality Metrics


3. Resource & Cost Metrics



4. Build & Maintenance Metrics


5. Stability Metrics (Advanced)

we can write benchmark using testcase


##### Profiling: find bottleneck, use tools
of course we can use experience to feel:
High vector dimensionality/ PQ code access is scatter/Uneven list lengths
1. nsys: when
   ```
    nsys profile -o prof \
    python bench/bench_faiss_gpu.py --config demo_ivfpq.json
    ```


2. ncu: see one kernel
   ```
   ncu --set full \
    --kernel-name regex:.*topk.* \
    python bench/bench_faiss_gpu.py --config demo_ivfpq.json

   ```

3. perf: see cpu
   ```
   perf record -g python bench/bench_faiss_gpu.py --config demo.json
   perf report

   ```
memory-bound / compute-bound ? usually memory one