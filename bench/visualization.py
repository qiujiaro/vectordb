import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results_demo.csv")

plt.plot(df["recall@10"], df["p95_ms"], marker="o")
plt.xlabel("Recall@10")
plt.ylabel("P95 Latency (ms)")
plt.title("Speed–Accuracy Tradeoff (IVF-PQ)")
plt.grid(True)
plt.show()
plt.savefig("speed_accuracy_tradeoff_ivf_pq.png")