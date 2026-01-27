    set -euo pipefail

    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    else
    echo "ERROR: conda.sh not found"
    exit 1
    fi

 
    ENV_NAME="gpu"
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

    # python bench/bench_faiss.py --config bench/configs/demo_ivfpq.json

    echo "Bench done."
    ls -lah *.csv || true