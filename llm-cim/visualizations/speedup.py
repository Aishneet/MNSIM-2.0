#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Style
# ============================================================
plt.rcParams["font.sans-serif"] = ["Liberation Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"

# ============================================================
# Inputs
# ============================================================
INPUT_CSV = Path("speedup.csv")
OUT_PNG = "speedup_vs_sequence_length.png"
OUT_PDF = "speedup_vs_sequence_length.pdf"

display_labels = {
    "gpt_small": "GPT2-S",
    "gpt_medium": "GPT2-M",
    "gpt_large": "GPT2-L",
    "gpt_xlarge": "GPT2-XL",
    "phi1": "Phi-1",
    "phi2": "Phi-2",
}

colors = {
    "gpt_small": "#457B9D",
    "gpt_medium": "#E76F51",
    "gpt_large": "#2A9D8F",
    "gpt_xlarge": "#F4A261",
    "phi1": "#6D597A",
    "phi2": "#1D3557",
}

# ============================================================
# Load data
# ============================================================
df = pd.read_csv(INPUT_CSV)

required = {"model", "seq_len", "cpu_only", "hybrid"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in CSV: {sorted(missing)}")

df["speedup"] = df["cpu_only"] / df["hybrid"]
df["label"] = df["model"].map(display_labels).fillna(df["model"])

# Sort nicely
df = df.sort_values(["model", "seq_len"]).reset_index(drop=True)

# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(10.5, 6), dpi=300)

for model, sub in df.groupby("model", sort=False):
    label = display_labels.get(model, model)
    color = colors.get(model, None)

    ax.plot(
        sub["seq_len"],
        sub["speedup"],
        marker="o",
        linewidth=2.2,
        markersize=6,
        label=label,
        color=color,
    )

# Axes styling
ax.set_xlabel("Sequence Length", fontsize=13, fontweight="bold")
ax.set_ylabel("Speedup (CPU-only / Hybrid)", fontsize=13, fontweight="bold")
ax.tick_params(axis="both", labelsize=11)
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

# Optional: use log scale on x if your sequence lengths span a lot
# ax.set_xscale("log", base=2)

# Optional: y-axis minimum at 1
ax.set_ylim(bottom=0)

ax.legend(
    frameon=False,
    fontsize=10,
    loc="upper left",
    bbox_to_anchor=(1.02, 1.0),
)

plt.tight_layout()
plt.savefig(OUT_PNG, bbox_inches="tight")
plt.savefig(OUT_PDF, bbox_inches="tight")
plt.show()

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")