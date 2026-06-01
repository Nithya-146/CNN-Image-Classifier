import os, sys
os.environ["PYTHONIOENCODING"] = "utf-8"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

"""
compare_models.py
=================
Loads saved metrics for both models and generates a side-by-side comparison
chart (accuracy bars + training curve overlay).  Run AFTER both training scripts.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SAVE_DIR = "models"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ─── Load metrics ─────────────────────────────────────────────────────────────
def load_metrics(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

cnn_m  = load_metrics(os.path.join(SAVE_DIR, "cnn_metrics.json"))
mob_m  = load_metrics(os.path.join(SAVE_DIR, "mobilenet_metrics.json"))

if cnn_m is None or mob_m is None:
    print("❌  Missing metrics files. Run train_cnn.py and train_mobilenet.py first.")
    exit(1)

cnn_acc = cnn_m["cnn_test_accuracy"]
mob_acc = mob_m["mobilenet_test_accuracy"]

print(f"🔵 Custom CNN     — Test Accuracy: {cnn_acc*100:.2f}%")
print(f"🟢 MobileNetV2   — Test Accuracy: {mob_acc*100:.2f}%")
print(f"📈 Improvement   : +{(mob_acc - cnn_acc)*100:.2f}%")

# ─── Figure layout ────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor("#0d1117")

DARK = "#161b22"
GRID = "#30363d"
WHITE = "white"

def styled_ax(ax):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=WHITE)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

# ── 1. Bar chart comparison ────────────────────────────────────────────────────
ax1 = fig.add_subplot(2, 3, (1, 2))
styled_ax(ax1)

models = ["Custom CNN\n(from scratch)", "MobileNetV2\n(Transfer Learning)"]
accs   = [cnn_acc * 100, mob_acc * 100]
colors = ["#58a6ff", "#3fb950"]
bars   = ax1.bar(models, accs, color=colors, width=0.4,
                  edgecolor=GRID, linewidth=1.5)

for bar, val in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.4,
             f"{val:.2f}%", ha="center", va="bottom",
             color=WHITE, fontsize=14, fontweight="bold")

ax1.set_ylim(0, 105)
ax1.set_ylabel("Test Accuracy (%)", fontsize=12)
ax1.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
ax1.grid(axis="y", color=GRID, alpha=0.6)

diff_text = f"Transfer Learning\nimprovement:\n+{(mob_acc - cnn_acc)*100:.2f}%"
ax1.annotate(diff_text,
             xy=(1, mob_acc*100), xytext=(1.35, mob_acc*100 - 8),
             fontsize=10, color="#f8d33a", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#f8d33a"))

# ── 2. CNN val accuracy curve ──────────────────────────────────────────────────
ax2 = fig.add_subplot(2, 3, 3)
styled_ax(ax2)

cnn_hist = cnn_m["history"]
ax2.plot(cnn_hist["accuracy"],     color="#58a6ff", lw=2, label="Train")
ax2.plot(cnn_hist["val_accuracy"], color="#58a6ff", lw=2, linestyle="--",
         alpha=0.7, label="Val")
ax2.set_title("CNN – Accuracy Curve",  fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
ax2.legend(facecolor="#21262d", labelcolor=WHITE, fontsize=9)
ax2.grid(True, color=GRID, alpha=0.6)

# ── 3. MobileNet val accuracy curve ───────────────────────────────────────────
ax3 = fig.add_subplot(2, 3, 4)
styled_ax(ax3)

mob_hist = mob_m["history"]
ep = list(range(1, len(mob_hist["accuracy"]) + 1))
ax3.plot(ep, mob_hist["accuracy"],     color="#3fb950", lw=2, label="Train")
ax3.plot(ep, mob_hist["val_accuracy"], color="#3fb950", lw=2, linestyle="--",
         alpha=0.7, label="Val")
ax3.axvline(10.5, color="#f8d33a", lw=1.5, linestyle=":", label="Fine-tune")
ax3.set_title("MobileNetV2 – Accuracy Curve", fontsize=12, fontweight="bold")
ax3.set_xlabel("Epoch"); ax3.set_ylabel("Accuracy")
ax3.legend(facecolor="#21262d", labelcolor=WHITE, fontsize=9)
ax3.grid(True, color=GRID, alpha=0.6)

# ── 4. Overlay val accuracy ────────────────────────────────────────────────────
ax4 = fig.add_subplot(2, 3, 5)
styled_ax(ax4)

cnn_val  = cnn_hist["val_accuracy"]
mob_val  = mob_hist["val_accuracy"]
max_ep   = max(len(cnn_val), len(mob_val))
cnn_ep   = range(1, len(cnn_val) + 1)
mob_ep   = range(1, len(mob_val) + 1)

ax4.plot(cnn_ep, cnn_val, color="#58a6ff", lw=2, label=f"CNN ({cnn_acc*100:.1f}%)")
ax4.plot(mob_ep, mob_val, color="#3fb950", lw=2, label=f"MobileNetV2 ({mob_acc*100:.1f}%)")
ax4.set_title("Validation Accuracy Overlay", fontsize=12, fontweight="bold")
ax4.set_xlabel("Epoch"); ax4.set_ylabel("Val Accuracy")
ax4.legend(facecolor="#21262d", labelcolor=WHITE, fontsize=9)
ax4.grid(True, color=GRID, alpha=0.6)

# ── 5. Stats summary ──────────────────────────────────────────────────────────
ax5 = fig.add_subplot(2, 3, 6)
ax5.set_facecolor(DARK)
ax5.axis("off")

summary = (
    f"{'Metric':<25} {'CNN':>10} {'MobileNetV2':>14}\n"
    f"{'─'*50}\n"
    f"{'Test Accuracy':<25} {cnn_acc*100:>9.2f}% {mob_acc*100:>13.2f}%\n"
    f"{'Test Loss':<25} {cnn_m['cnn_test_loss']:>10.4f} {mob_m['mobilenet_test_loss']:>13.4f}\n"
    f"{'Training Epochs':<25} {len(cnn_hist['accuracy']):>10} {len(mob_hist['accuracy']):>14}\n"
    f"{'Input Resolution':<25} {'32×32':>10} {'96×96':>14}\n"
    f"{'Base Weights':<25} {'Random':>10} {'ImageNet':>14}\n"
)

ax5.text(0.05, 0.55, summary,
         transform=ax5.transAxes,
         fontsize=10, color=WHITE,
         fontfamily="monospace",
         verticalalignment="center",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#21262d",
                   edgecolor=GRID, linewidth=1.5))

improvement = (mob_acc - cnn_acc) * 100
verdict = (f"🏆 MobileNetV2 wins by +{improvement:.2f}%\n"
           f"   Transfer Learning crushes\n   the baseline CNN!")
ax5.text(0.5, 0.12, verdict,
         transform=ax5.transAxes,
         fontsize=11, color="#f8d33a",
         fontweight="bold", ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#21262d",
                   edgecolor="#f8d33a", linewidth=1.5))

ax5.set_title("Summary Statistics", fontsize=12, fontweight="bold", color=WHITE)

# ─── Save ─────────────────────────────────────────────────────────────────────
plt.suptitle("CIFAR-10 Image Classifier — Model Comparison",
             fontsize=16, fontweight="bold", color=WHITE, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "model_comparison.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print(f"\n✅  Comparison chart saved → {PLOT_DIR}/model_comparison.png")
