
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


### Jan 20

##### vector db 101
* HNSW: more cpu friendly
* IVF： seperated into several parts, gpu friendly, Train->assign->search
  * L2(k-mean)
  * k-centroid
  * consine
  
  
Target
* Dataset
  $
  X = {x_i \in \mathbb{R}^d}_{i=1}^{N}
  $

* Querying data
  $
  q \in \mathbb{R}^d
  $

* param：

  * (nlist): Number of clusters (number of inverted lists)
  * (nprobe): Number of clusters accessed during querying

change the params to get querying better(distance dec / cmp to exact result)



1. target
K-means for example (Coarse Quantizer）
$
\min_{{c_k}*{k=1}^{nlist}}
\sum*{i=1}^{N}
\min_{k}
\left| x_i - c_k \right|_2^2
$
what are the centroids c1​,…,cnlist, making the sum smallest

1. Assignment Step
$
a(i) = \arg\min_{k \in [1, nlist]}
\left| x_i - c_k \right|_2^2
$
what does ck belong to?

1. Update Step
$
c_k =
\frac{1}{|S_k|}
\sum_{x_i \in S_k} x_i
$
when
$
S_k = {x_i \mid a(i) = k}
$
The centroid of the k-th cluster is equal to the average of all the vectors assigned to that cluster.

1. Inverted Lists(cluster)
$
\text{list}(x_i)=
\arg\min_{k}
\left| x_i - c_k \right|_2^2
$
find the nearest cluster

1. Coarse Searc
$
\mathcal{K}(q)
\operatorname{Top}_{nprobe}
\left(
\left| q - c_k \right|_2^2
\right)
$
1. Refine Search
$
x^*
\arg\min_{x \in \mathcal{C}(q)}
\left| q - x \right|_2^2
$


7. acceleration
pre-save (|x|^2)、(|c|^2) 
$ \left| x - c \right|_2^2 = |x|_2^2+
|c|_2^2+2 x^\top c$
8. Residual (for PQ, SQ)
$
r_i = x_i - c_{a(i)}
$
and:
$
a(i) = \arg\min_k |x_i - c_k|_2^2
$
using offset rather than original data, only for kmean like:
* Product Quantization (PQ)
* Scalar Quantization (SQ)
9. Cosine / Inner Product（Spherical K-means）
if
$
|x|_2 = 1, \quad |c|_2 = 1
$
then
$
\arg\min_k |x - c_k|_2^2
;\Longleftrightarrow;
\arg\max_k x^\top c_k
$
imaging a sphere
10. centroid update for spherical k-means
$
c_k =
\frac{\sum_{x_i \in S_k} x_i}
{\left|\sum_{x_i \in S_k} x_i\right|_2}
$
make sure on sphere again


## Jan 22

##### azure deployment & GitHub Actions

