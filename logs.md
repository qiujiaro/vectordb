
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

1. azure config: NCas T4 v3 / NVads A10 v5
2. on vm:
   ```
    which conda
    conda --version
    nvidia-smi

   ```
3. on my device:
    ```
    ssh-keygen -t ed25519 -C "github-actions-azure-vm" -f ./gh_azure_vm_key
    ```
    pub key -> vm, private key -> github

4.  github repo / setting / secrets and variables / actions / new repository secret
    ```
    AZURE_VM_HOST = VM public IP
    AZURE_VM_USER =  azureuser
    AZURE_VM_SSH_KEY = gh_azure_vm_key (private)
    (optional)AZURE_VM_PORT = 22
    ```
5. in repo:
   
   ```
   #in scripts/setup_vm.sh
    #!/usr/bin/env bash
    set -euo pipefail

    # pip install conda
    source ~/.bashrc || true

    ENV=vdb
    conda env list | grep -q "^$ENV " || conda create -n $ENV python=3.10 -y
    conda activate $ENV

    # faiss-gpu
    conda install -c pytorch -c nvidia faiss-gpu -y
    pip install -U pip
    pip install numpy

    echo "Conda setup done."
    python -c "import faiss; print('faiss version ok')"
    nvidia-smi || true


   ```
   ```
   # in scripts/run_bench.sh
   #!/usr/bin/env bash
    set -euo pipefail

    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    else
    echo "ERROR: conda.sh not found"
    exit 1
    fi

 
    ENV_NAME="vdb"
    conda activate "$ENV_NAME"

    echo "Python:" $(which python)
    python - <<'PY'
    import faiss
    import numpy as np
    print("faiss version:", faiss.__version__)
    print("FAISS has GPU:", hasattr(faiss, "StandardGpuResources"))
    PY

    nvidia-smi || true

    python bench/sweep_nprobe.py

    # python bench/bench_faiss_gpu.py --config bench/configs/demo_ivfpq.json

    echo "Bench done."
    ls -lah *.csv || true



   ```
   ```
   chmod +x scripts/setup_vm.sh scripts/run_bench.sh
   ```
4. workflow
   ```
   .github/workflows/deploy_to_azure_vm.yml
   name: Deploy & Run on Azure GPU VM

    on:
    workflow_dispatch: {}  
    push:
        branches: [ "main" ] 

    jobs:
    deploy-run:
        runs-on: ubuntu-latest

        steps:
        - name: Checkout
            uses: actions/checkout@v4

        - name: Prepare SSH key
            run: |
            mkdir -p ~/.ssh
            echo "${{ secrets.AZURE_VM_SSH_KEY }}" > ~/.ssh/id_ed25519
            chmod 600 ~/.ssh/id_ed25519
            ssh-keyscan -H "${{ secrets.AZURE_VM_HOST }}" >> ~/.ssh/known_hosts

        - name: Sync code to VM (rsync)
            run: |
            rsync -az --delete \
                --exclude ".git" \
                --exclude ".venv" \
                -e "ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=yes" \
                ./ "${{ secrets.AZURE_VM_USER }}@${{ secrets.AZURE_VM_HOST }}:~/gpu-vdb-bench/"

        - name: Run setup + benchmark on VM
            run: |
            ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=yes \
                "${{ secrets.AZURE_VM_USER }}@${{ secrets.AZURE_VM_HOST }}" \
                "cd ~/gpu-vdb-bench && bash scripts/setup_vm.sh && bash scripts/run_bench.sh"

        - name: Fetch CSV results back
            run: |
            mkdir -p results
            scp -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=yes \
                "${{ secrets.AZURE_VM_USER }}@${{ secrets.AZURE_VM_HOST }}:~/gpu-vdb-bench/*.csv" \
                results/ || true

        - name: Upload results as artifact
            uses: actions/upload-artifact@v4
            with:
            name: benchmark-results
            path: results/

   ```
