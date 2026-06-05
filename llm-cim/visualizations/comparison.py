import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

models = ['gpt2small', 'gpt2medium', 'gpt2large', 'gpt2xlarge', 'phi1', 'phi1_5', 'phi2']
# baseline = [1525.01, 3113.75, 5013.12, 8312.31, 14293.36, 257.21, 251.78]
baseline = [1694.46, 3250.28, 5146.61, 8474.14, 14441.41, 14440.59, 23471.76]
# no_gemv_host = [78.71, 155.02, 157.02, 156.89, 259.79, 251.28, 249.69]
no_gemv_host = [239.64, 261.78, 287.09, 312.93, 417.56, 417.46, 636.36]
pim_latency = [0.0665, 0.0738, 0.0800, 0.09419, 0.1112, 0.1112, 0.1370]

x = np.arange(len(models))
width = 0.4

fig, ax = plt.subplots(figsize=(14, 8))

# 1. Baseline Bar
ax.bar(x - width/2, baseline, width, label='Baseline (With GEMV)', color='#d63031', edgecolor='black')

# 2. Hybrid Bar (Stacked)
# To make PIM visible, we use a "Log-Stack" or simply label it clearly
ax.bar(x + width/2, pim_latency, width, label='Hybrid: Host Part (No GEMV)', color='#2ecc71', edgecolor='black', hatch='//')

# We draw the PIM bar, but because it's tiny, we add a "hatch" and a text callout
pim_bars = ax.bar(x + width/2, no_gemv_host, width, bottom=pim_latency, 
                  label='Hybrid: PIM Part (Accelerated)', color='#0984e3', edgecolor='black')

# 3. Add Callouts for the "Invisible" PIM
for i, p in enumerate(pim_bars):
    total = no_gemv_host[i] + pim_latency[i]
    # Add a small green arrow or text pointing to the top of the bar
    ax.annotate(f'PIM: {pim_latency[i]:.3f}ms', 
                xy=(p.get_x() + p.get_width() / 2, total),
                xytext=(20, 10), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#27ae60"),
                fontsize=9, color='#27ae60', fontweight='bold')

ax.set_yscale('log')
ax.set_ylabel('Latency (ms) - Log Scale')
ax.set_title('PIM-Hybrid Latency: GEMV Offloading Results', fontsize=15)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15)
ax.legend(loc='upper left')

plt.tight_layout()
plt.show()