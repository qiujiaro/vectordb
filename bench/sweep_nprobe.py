import json
import subprocess
from pathlib import Path

NPROBES = [1, 2, 4, 8, 16, 32, 64]

def main():
    bench_py = "bench/bench_faiss.py"          # 你的原脚本路径（按实际改）
    base_cfg_path = Path("bench/configs/demo_ivfpq.json")  # base config 路径（按实际改）

    with base_cfg_path.open("r") as f:
        base_cfg = json.load(f)

    # 统一输出到同一个 CSV（方便画曲线）
    out_csv = base_cfg.get("output_csv", "results_sweep.csv")

    for nprobe in NPROBES:
        cfg = dict(base_cfg)
        cfg["nprobe"] = nprobe
        cfg["output_csv"] = out_csv

        tmp_cfg = base_cfg_path.parent / f"_tmp_nprobe_{nprobe}.json"
        with tmp_cfg.open("w") as f:
            json.dump(cfg, f, indent=2)

        print(f"\n=== Running nprobe={nprobe} ===")
        subprocess.run(
            ["python", bench_py, "--config", str(tmp_cfg)],
            check=True
        )

    print(f"\nDone. Results appended to: {out_csv}")

if __name__ == "__main__":
    main()
