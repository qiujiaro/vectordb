   #in scripts/setup_vm.sh
    #!/usr/bin/env bash
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "conda.sh not found"
  exit 1
fi

    set -euo pipefail

    # pip install conda
    # source ~/.bashrc || true

    ENV=gpu
    conda env list | grep -q "^$ENV " || conda create -n $ENV python=3.10 -y
    conda activate $ENV

    # faiss-gpu
    conda install -c pytorch -c nvidia faiss-gpu -y
    pip install -U pip
    pip install numpy

    echo "Conda setup done."
    python -c "import faiss; print('faiss version ok')"
    nvidia-smi || true