import json
import matplotlib.pyplot as plt
import numpy as np

# ── Load results ──────────────────────────────────────────────────────────────
with open("results_windows.json") as f:
    pc_data = json.load(f)

with open("results_linux.json") as f:
    pi_data = json.load(f)

pc_summary = pc_data["summary"]
pi_summary = pi_data["summary"]

pc_times = [img["inference_ms"] for img in pc_data["per_image_results"]]
pi_times = [img["inference_ms"] for img in pi_data["per_image_results"]]

# ── Graph 1: Average Inference Time Bar Chart ─────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
devices = ["PC (Windows)\nAMD64 / 8 Cores", "Raspberry Pi 5\nARM / 4 Cores"]
avg_times = [pc_summary["avg_inference_ms"], pi_summary["avg_inference_ms"]]
colors = ["#2196F3", "#FF5722"]
bars = ax.bar(devices, avg_times, color=colors, width=0.4)
ax.bar_label(bars, fmt="%.2f ms", padding=5, fontsize=12)
ax.set_title("Average Inference Time: PC vs Raspberry Pi 5", fontsize=14, fontweight="bold")
ax.set_ylabel("Inference Time (ms)")
ax.set_ylim(0, max(avg_times) * 1.3)
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("graph_avg_inference.png", dpi=150)
plt.close()
print("Saved: graph_avg_inference.png")

# ── Graph 2: Inference Time Per Image (Line Chart) ────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(pc_times, color="#2196F3", marker="o", markersize=3, label="PC (Windows)")
ax.plot(pi_times, color="#FF5722", marker="o", markersize=3, label="Raspberry Pi 5")
ax.set_title("Inference Time per Image: PC vs Raspberry Pi 5", fontsize=14, fontweight="bold")
ax.set_xlabel("Image Index")
ax.set_ylabel("Inference Time (ms)")
ax.legend()
ax.grid(linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("graph_inference_per_image.png", dpi=150)
plt.close()
print("Saved: graph_inference_per_image.png")

# ── Graph 3: CPU and RAM Usage Bar Chart ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# CPU
cpu_vals = [pc_summary["avg_cpu_percent"], pi_summary["avg_cpu_percent"]]
bars = axes[0].bar(devices, cpu_vals, color=colors, width=0.4)
axes[0].bar_label(bars, fmt="%.2f%%", padding=5, fontsize=12)
axes[0].set_title("Average CPU Usage", fontsize=13, fontweight="bold")
axes[0].set_ylabel("CPU Usage (%)")
axes[0].set_ylim(0, 120)
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

# RAM
ram_vals = [pc_summary["avg_ram_mb"], pi_summary["avg_ram_mb"]]
bars = axes[1].bar(devices, ram_vals, color=colors, width=0.4)
axes[1].bar_label(bars, fmt="%.2f MB", padding=5, fontsize=12)
axes[1].set_title("Average RAM Usage", fontsize=13, fontweight="bold")
axes[1].set_ylabel("RAM Usage (MB)")
axes[1].set_ylim(0, max(ram_vals) * 1.3)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)

plt.suptitle("Resource Utilization: PC vs Raspberry Pi 5", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("graph_resources.png", dpi=150)
plt.close()
print("Saved: graph_resources.png")

# ── Graph 4: Summary Stats Table ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")
table_data = [
    ["Metric", "PC (Windows)", "Raspberry Pi 5"],
    ["Avg Inference Time", f"{pc_summary['avg_inference_ms']} ms", f"{pi_summary['avg_inference_ms']} ms"],
    ["Min Inference Time", f"{pc_summary['min_inference_ms']} ms", f"{pi_summary['min_inference_ms']} ms"],
    ["Max Inference Time", f"{pc_summary['max_inference_ms']} ms", f"{pi_summary['max_inference_ms']} ms"],
    ["Avg CPU Usage",      f"{pc_summary['avg_cpu_percent']} %",  f"{pi_summary['avg_cpu_percent']} %"],
    ["Avg RAM Usage",      f"{pc_summary['avg_ram_mb']} MB",      f"{pi_summary['avg_ram_mb']} MB"],
]
table = ax.table(cellText=table_data, loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2)
for j in range(3):
    table[0, j].set_facecolor("#37474F")
    table[0, j].set_text_props(color="white", fontweight="bold")
plt.title("Benchmark Results Summary: SSD MobileNet V2 on COCO Dataset",
          fontsize=13, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig("graph_summary_table.png", dpi=150)
plt.close()
print("Saved: graph_summary_table.png")

print("\nAll graphs generated successfully!")
