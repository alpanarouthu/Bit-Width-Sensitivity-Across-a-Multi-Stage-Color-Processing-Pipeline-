import pandas as pd
import matplotlib.pyplot as plt

s = pd.read_csv("results/summary_metrics.csv")

formats = [
    "ALL_FIXED8",
    "ALL_FIXED10",
    "ALL_FIXED12",
    "ALL_FP16",
    "ALL_FIXED16"
]

d = (
    s[s["Experiment"].isin(formats)]
    .groupby("Experiment")[["PSNR", "SSIM", "CIEDE2000"]]
    .mean()
    .reindex(formats)
)

labels = ["FIXED8", "FIXED10", "FIXED12", "FP16", "FIXED16"]

# Graph 1: PSNR
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, d["PSNR"])
ax.set_title("Average PSNR Across Precision Formats")
ax.set_xlabel("Precision Format")
ax.set_ylabel("PSNR (dB)")
ax.bar_label(bars, fmt="%.2f")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("results/average_psnr.png", dpi=300, bbox_inches="tight")
plt.show()

# Graph 2: SSIM
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, d["SSIM"])
ax.set_title("Average SSIM Across Precision Formats")
ax.set_xlabel("Precision Format")
ax.set_ylabel("SSIM")
ax.set_ylim(0.95, 1.005)
ax.bar_label(bars, fmt="%.5f", padding=3, fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("results/average_ssim.png", dpi=300, bbox_inches="tight")
plt.show()

# Graph 3: CIEDE2000
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, d["CIEDE2000"])
ax.set_title("Average CIEDE2000 Across Precision Formats")
ax.set_xlabel("Precision Format")
ax.set_ylabel("CIEDE2000 (lower is better)")
ax.bar_label(bars, fmt="%.4f")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("results/average_ciede2000.png", dpi=300, bbox_inches="tight")
plt.show()

print("All three graphs saved successfully in results/")
