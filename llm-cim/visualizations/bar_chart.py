#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.patches import Patch

# ============================================================
# Style
# ============================================================
plt.rcParams["font.sans-serif"] = ["Liberation Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"

# ============================================================
# User inputs
# ============================================================

model_order = [
    "gpt_small",
    "gpt_medium",
    "gpt_large",
    "gpt_xlarge",
    "phi1",
    "phi2",
]

display_labels = {
    "gpt_small": "GPT2-S",
    "gpt_medium": "GPT2-M",
    "gpt_large": "GPT2-L",
    "gpt_xlarge": "GPT2-XL",
    "phi1": "Phi-1",
    "phi2": "Phi-2",
}

cpu_only_s = np.array([20.333, 78.006, 185.278, 406.759, 346.593, 751.096], dtype=float)

cpu_non_gemv_s = np.array([2.875, 6.282, 10.335, 15.020, 10.021, 20.363], dtype=float)

num_decoder_blocks = {
    "gpt_small": 12,
    "gpt_medium": 24,
    "gpt_large": 36,
    "gpt_xlarge": 48,
    "phi1": 24,
    "phi2": 32,
}

base_dir = Path("../visualizations/latency_csvs")

out_png = "end_to_end_latency_breakdown.png"
out_pdf = "end_to_end_latency_breakdown.pdf"

# ============================================================
# Helpers
# ============================================================

def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)

def find_model_file(subfolder: str, model: str) -> Path:
    folder = base_dir
    candidates = [
        folder / f"{subfolder}_{model}_layer_latencies.csv",
        folder / f"{subfolder}_{model}_layer_latencies.xlsx",
        folder / f"{subfolder}_{model}_layer_latencies.xls",
    ]
    for p in candidates:
        if p.exists():
            return p

    matches = sorted(folder.glob(f"*{model}*"))
    matches = [m for m in matches if m.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not find file for subfolder='{subfolder}', model='{model}'")

def aggregate_block_latency(df: pd.DataFrame) -> dict:
    df = df.copy()
    if "layer" in df.columns:
        df = df[df["layer"] != 0]

    cols = [
        "buffer_latency_ns",
        "computing_latency_ns",
        "digital_latency_ns",
        "intra_tile_latency_ns",
        "inter_tile_latency_ns",
    ]
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"Missing expected column: {c}")

    return {
        "buffer_ns": float(df["buffer_latency_ns"].fillna(0).sum()),
        "compute_ns": float(df["computing_latency_ns"].fillna(0).sum()),
        "digital_ns": float(df["digital_latency_ns"].fillna(0).sum()),
        "comm_ns": float((df["intra_tile_latency_ns"].fillna(0) + df["inter_tile_latency_ns"].fillna(0)).sum()),
    }

# ============================================================
# Load and compute model totals
# ============================================================

ns_to_s = 1e-9
rows = []

for i, model in enumerate(model_order):
    n_blocks = num_decoder_blocks[model]

    dxd_path = find_model_file("dxd", model)
    ffn_path = find_model_file("ffn", model)

    dxd_df = read_table(dxd_path)
    ffn_df = read_table(ffn_path)

    dxd = aggregate_block_latency(dxd_df)
    ffn = aggregate_block_latency(ffn_df)

    buffer_s = n_blocks * (2.0 * dxd["buffer_ns"] + ffn["buffer_ns"]) * ns_to_s
    compute_s = n_blocks * (2.0 * dxd["compute_ns"] + ffn["compute_ns"]) * ns_to_s
    digital_s = n_blocks * (2.0 * dxd["digital_ns"] + ffn["digital_ns"]) * ns_to_s
    comm_s = n_blocks * (2.0 * dxd["comm_ns"] + ffn["comm_ns"]) * ns_to_s

    cim_total_s = buffer_s + compute_s + digital_s + comm_s
    hybrid_total_s = cpu_non_gemv_s[i] + cim_total_s

    rows.append({
        "model": model,
        "label": display_labels.get(model, model),
        "n_blocks": n_blocks,
        "cpu_only_s": cpu_only_s[i],
        "cpu_non_gemv_s": cpu_non_gemv_s[i],
        "buffer_s": buffer_s,
        "compute_s": compute_s,
        "digital_s": digital_s,
        "comm_s": comm_s,
        "cim_total_s": cim_total_s,
        "hybrid_total_s": hybrid_total_s,
    })

plot_df = pd.DataFrame(rows)
print(plot_df)

# ============================================================
# Plot
# ============================================================

x = np.arange(len(plot_df))
w = 0.34

# Better layout: main chart on the left, legend + zoom on the right
fig = plt.figure(figsize=(16.5, 7.2), dpi=300)
gs = fig.add_gridspec(
    nrows=2,
    ncols=2,
    width_ratios=[4.9, 1.7],
    height_ratios=[1.0, 1.0],
    wspace=0.12,
    hspace=0.18,
)

ax = fig.add_subplot(gs[:, 0])
ax_leg = fig.add_subplot(gs[0, 1])
ax_zoom = fig.add_subplot(gs[1, 1])

# Pleasant, distinct colors
cpu_only_color = "#457B9D"      # steel blue
cpu_non_gemv_color = "#6D597A"  # muted plum

colors = {
    "buffer_s":  "#1D3557",  # deep navy
    "compute_s": "#F4A261",  # sandy orange
    "digital_s": "#2A9D8F",  # teal
    "comm_s":    "#E9C46A",  # sunflower
}

# CPU-only solid bar
ax.bar(
    x - w / 2,
    plot_df["cpu_only_s"].values,
    width=w,
    color=cpu_only_color,
    edgecolor="black",
    linewidth=0.8,
    label="CPU-only (with GEMV)",
)

# Hybrid stacked bar
bottom = np.zeros(len(plot_df), dtype=float)
stack_order = ["buffer_s", "compute_s", "digital_s", "comm_s", "cpu_non_gemv_s"]

for key in stack_order:
    vals = plot_df[key].values
    color = cpu_non_gemv_color if key == "cpu_non_gemv_s" else colors[key]

    ax.bar(
        x + w / 2,
        vals,
        width=w,
        bottom=bottom,
        color=color,
        edgecolor="black",
        linewidth=0.6,
    )
    bottom += vals

# Main axis styling
ax.set_ylabel("Latency (s)", fontsize=25, fontweight="bold")
ax.set_xlabel("Models", fontsize=25, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(plot_df["label"].tolist(), rotation=0, ha="center", fontsize=23)
ax.tick_params(axis='y', labelsize=23)
ax.set_yscale("log")
ax.grid(True, axis="y", linestyle="--", alpha=0.28)
ax.set_axisbelow(True)

ymax = max(plot_df["cpu_only_s"].max(), plot_df["hybrid_total_s"].max())
ax.set_ylim(1e-3, ymax * 1.25)

# Clean total annotations
# for i, val in enumerate(plot_df["cpu_only_s"].values):
#     ax.text(
#         x[i] - w / 2,
#         val * 1.06,
#         f"{val:.1f}s",
#         ha="center",
#         va="bottom",
#         fontsize=10,
#         fontweight="bold",
#         color="white",
#     )

# for i, val in enumerate(plot_df["hybrid_total_s"].values):
#     ax.text(
#         x[i] + w / 2,
#         val * 1.06,
#         f"{val:.1f}s",
#         ha="center",
#         va="bottom",
#         fontsize=10,
#         fontweight="bold",
#         color="white",
#     )

# Make the main axis spines a bit lighter
for spine in ax.spines.values():
    spine.set_color("#BDBDBD")
    spine.set_linewidth(0.9)

# ------------------------------------------------------------
# Right-side legend panel
# ------------------------------------------------------------
ax_leg.axis("off")

legend_handles = [
    Patch(facecolor=cpu_only_color, edgecolor="black", label="CPU-only baseline"),
    Patch(facecolor=cpu_non_gemv_color, edgecolor="black", label="CPU attn+other"),
    Patch(facecolor=colors["comm_s"], edgecolor="black", label="CiM communication"),
    Patch(facecolor=colors["buffer_s"], edgecolor="black", label="CiM buffer"),
    Patch(facecolor=colors["digital_s"], edgecolor="black", label="CiM digital circuitry"),
    Patch(facecolor=colors["compute_s"], edgecolor="black", label="CiM compute (Xbar + DAC + ADC)"),
]

ax_leg.legend(
    handles=legend_handles,
    loc="upper left",
    frameon=False,
    fontsize=18,
    handlelength=2.8,
    handleheight=1.0,
    borderpad=0.2,
    labelspacing=0.7,
)

# ------------------------------------------------------------
# Zoom panel: show only CiM breakdown
# This is the clean part that mirrors the sample figure.
# ------------------------------------------------------------
ax_zoom.set_title("Zoom: CiM only", fontsize=18, fontweight="bold", pad=4)

bottom = np.zeros(len(plot_df), dtype=float)
zoom_order = ["buffer_s", "compute_s", "digital_s", "comm_s"]

for key in zoom_order:
    vals = plot_df[key].values
    ax_zoom.bar(
        x,
        vals,
        width=0.55,
        bottom=bottom,
        color=colors[key],
        edgecolor="black",
        linewidth=0.5,
    )
    bottom += vals

ax_zoom.set_xlim(-0.6, len(plot_df) - 0.4)
ax_zoom.set_ylim(0, min(5.0, plot_df["cim_total_s"].max() * 1.2))
ax_zoom.set_xticks([])
ax_zoom.set_yticks([])
ax_zoom.grid(True, axis="y", linestyle="--", alpha=0.20)

for spine in ax_zoom.spines.values():
    spine.set_color("#C7C7C7")
    spine.set_linewidth(0.9)

ax_zoom.set_facecolor("white")

plt.savefig(out_png, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
plt.show()