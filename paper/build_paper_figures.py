"""Generate all paper figures from real CSVs and COIL-100 images."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms as T

RESULTS  = Path("/home/rohan/perspective/results")
COIL_DIR = Path("/home/rohan/perspective/coil-100/coil-100")
PAPER    = Path(__file__).parent
FIG_OUT  = PAPER / "figures"
FIG_OUT.mkdir(exist_ok=True)

# Colorblind-safe palette (Wong 2011)
C_BLUE   = "#0072B2"
C_RED    = "#D55E00"
C_GREEN  = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_LBLUE  = "#56B4E9"
GREY     = "#666666"

def save(name: str, dpi: int = 200):
    p = FIG_OUT / name
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {p}")

# ─── Figure 1: Complexity examples (4 quartile rows × 4 angles) ──────────────
print("Generating Fig 1: complexity examples ...")

OBJECTS = [
    ("Q1", 95,  0.021),
    ("Q2", 36,  0.289),
    ("Q3", 54,  0.434),
    ("Q4", 21,  0.629),
]
ANGLES = [0, 90, 180, 270]
tfm = T.Compose([T.Resize((80, 80))])

fig, axes = plt.subplots(4, 4, figsize=(6.0, 6.2),
                          gridspec_kw={"wspace": 0.04, "hspace": 0.06})
fig.patch.set_facecolor("white")

for r, (qlabel, obj_id, score) in enumerate(OBJECTS):
    for c, ang in enumerate(ANGLES):
        ax = axes[r, c]
        p  = COIL_DIR / f"obj{obj_id}__{ang}.png"
        img = np.array(tfm(Image.open(p).convert("RGB")))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4); sp.set_edgecolor("#ccc")
    axes[r, 0].set_ylabel(
        f"$\\mathbf{{{qlabel}}}$\n$C={score:.3f}$",
        fontsize=9, rotation=0, ha="right", va="center", labelpad=6
    )

for c, ang in enumerate(ANGLES):
    axes[0, c].set_title(f"$\\theta={ang}^\\circ$", fontsize=9, pad=3)

fig.text(0.01, 0.5, "View-change quartile", va="center", rotation=90,
         fontsize=9, color=GREY)
fig.text(0.5, 1.01, "COIL-100 objects at four azimuths",
         ha="center", fontsize=9.5, fontweight="bold")
save("fig1_complexity_examples.png")

# ─── Figure 2: Baseline regime crossover ─────────────────────────────────────
print("Generating Fig 2: baseline crossover ...")

exp1 = pd.read_csv(RESULTS / "exp1_summary_real.csv")
quartiles = ["Q1", "Q2", "Q3", "Q4"]
x = np.arange(4)
w = 0.35

cs_means = [exp1[exp1["quartile"]==q]["copy_src_perc_mean"].values[0] for q in quartiles]
cs_stds  = [exp1[exp1["quartile"]==q]["copy_src_perc_std"].values[0]  for q in quartiles]
nn_means = [exp1[exp1["quartile"]==q]["nn_perc_mean"].values[0]       for q in quartiles]

fig, ax = plt.subplots(figsize=(5.5, 3.5))

bars_cs = ax.bar(x - w/2, cs_means, w, label="Copy-source",
                 color=C_BLUE, alpha=0.88, yerr=cs_stds,
                 capsize=3, error_kw={"lw": 1.0})
bars_nn = ax.bar(x + w/2, nn_means, w, label="NN retrieval",
                 color=C_RED, alpha=0.88)

# Annotation: crossover arrow between Q2 and Q3
mid = (cs_means[1] + nn_means[1]) / 2
ax.annotate("", xy=(2 - w/2, cs_means[2] - 0.01),
            xytext=(1 + w/2, nn_means[1] + 0.01),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, mutation_scale=8))
ax.text(1.52, (cs_means[2] + nn_means[1])/2 + 0.005, "crossover",
        fontsize=7.5, color=GREY, ha="center")

ax.yaxis.grid(True, color="#EEEEEE", zorder=0)
ax.set_axisbelow(True)
ax.set_xticks(x)
ax.set_xticklabels([f"Q{i+1}\n(C={exp1.iloc[i]['complexity_mean']:.2f})"
                    for i in range(4)], fontsize=8.5)
ax.set_ylabel("VGG cosine distance $\\downarrow$", fontsize=9)
ax.set_xlabel("View-change complexity quartile", fontsize=9)
ax.set_title("Copy-source vs. NN retrieval across view-change quartiles\n"
             "($\\Delta\\theta=90^\\circ$, COIL-100, $N_{\\rm test}=20$ objects)",
             fontsize=9)
ax.legend(fontsize=8.5, framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(0, 0.60)
save("fig2_baseline_crossover.png")

# ─── Figure 3: Training dynamics + angle utilization (2-panel) ───────────────
print("Generating Fig 3: training dynamics ...")

exp3    = pd.read_csv(RESULTS / "exp3_grokking_real.csv")
exp3_s7 = pd.read_csv(RESULTS / "exp3_seed7_real.csv")
exp3_s123 = pd.read_csv(RESULTS / "exp3_seed123_real.csv")
exp5    = pd.read_csv(RESULTS / "exp5_ablation_real.csv")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5),
                          gridspec_kw={"wspace": 0.32})

# Left panel: multi-seed training dynamics
ax = axes[0]
seed_data = [(42, exp3, C_BLUE), (7, exp3_s7, C_RED), (123, exp3_s123, C_GREEN)]
for seed, df, color in seed_data:
    steps = df["step"] / 1000
    lbl = f"seed {seed}"
    ax.plot(steps, df["lpips_q1"], color=color, lw=1.5, ls="-",
            label=f"Q1, {lbl}", alpha=0.85)
    ax.plot(steps, df["lpips_q4"], color=color, lw=1.5, ls="--",
            label=f"Q4, {lbl}", alpha=0.85)

# Legend proxies
q1_patch = mpatches.Patch(color=GREY, label="Q1 (solid)")
q4_patch = mpatches.Patch(color=GREY, label="Q4 (dashed)", linestyle="--")
from matplotlib.lines import Line2D
handles = [
    Line2D([0],[0], color=C_BLUE,  lw=1.5, label="seed 42"),
    Line2D([0],[0], color=C_RED,   lw=1.5, label="seed 7"),
    Line2D([0],[0], color=C_GREEN, lw=1.5, label="seed 123"),
    Line2D([0],[0], color=GREY, lw=1.5, ls="-",  label="Q1"),
    Line2D([0],[0], color=GREY, lw=1.5, ls="--", label="Q4"),
]
ax.legend(handles=handles, fontsize=7, ncol=2, framealpha=0.9)
ax.set_xlabel("Training steps (×10³)", fontsize=9)
ax.set_ylabel("VGG cosine distance $\\downarrow$", fontsize=9)
ax.set_title("DDPM: training dynamics\n($N=40$, $\\Delta\\theta=90^\\circ$, 3 seeds)",
             fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.yaxis.grid(True, color="#EEEEEE")
ax.set_axisbelow(True)
ax.set_ylim(0.25, 0.60)

# Right panel: angle utilization at 15k steps
ax = axes[1]
norm = exp5[exp5["condition"] == "normal"].iloc[0]
shuf = exp5[exp5["condition"] == "shuffled"].iloc[0]

qs = ["Q1", "Q4"]
nv = [norm["lpips_q1"], norm["lpips_q4"]]
sv = [shuf["lpips_q1"], shuf["lpips_q4"]]
x = np.arange(2)
w = 0.32

ax.bar(x - w/2, nv, w, label="Correct $\\Delta\\theta$", color=C_BLUE, alpha=0.88)
ax.bar(x + w/2, sv, w, label="Shuffled $\\Delta\\theta$", color=C_ORANGE, alpha=0.88)
ax.yaxis.grid(True, color="#EEEEEE", zorder=0)
ax.set_axisbelow(True)
ax.set_xticks(x)
ax.set_xticklabels(qs, fontsize=10)
ax.set_ylabel("VGG cosine distance $\\downarrow$", fontsize=9)
ax.set_title("Angle utilization ablation\n($N=40$, 15k steps, $\\Delta\\theta=90^\\circ$)",
             fontsize=9)
ax.legend(fontsize=8.5, framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(0.0, 0.58)
ax.text(0.97, 0.97,
        "No clear benefit\nfrom correct angle",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=7, color=GREY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ccc", alpha=0.9))

save("fig3_training_dynamics.png")

# ─── Figure 4: Data scale ─────────────────────────────────────────────────────
print("Generating Fig 4: data scale ...")

exp2 = pd.read_csv(RESULTS / "exp2_data_scale_real.csv")
Ns = sorted(exp2["N"].unique())
grp = exp2.groupby("N")

fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.yaxis.grid(True, color="#EEEEEE")
ax.set_axisbelow(True)

for col, label, color, marker in [
    ("lpips_simple",  "Q1 (simple, low $C$)",   C_BLUE, "o"),
    ("lpips_complex", "Q4 (complex, high $C$)", C_RED,  "s"),
]:
    m = grp[col].mean()
    s = grp[col].std().fillna(0)
    ax.fill_between(m.index, m - s, m + s, alpha=0.13, color=color)
    ax.plot(m.index, m, f"{marker}-", color=color, lw=2.0, ms=6, label=label)

ax.set_xticks(Ns)
ax.set_xlabel("Training objects ($N$)", fontsize=9)
ax.set_ylabel("VGG cosine distance $\\downarrow$", fontsize=9)
ax.set_title("Effect of training scale by quartile\n"
             "(DDPM, $\\Delta\\theta=90^\\circ$, 3 seeds, mean±1 s.d.)",
             fontsize=9)
ax.legend(fontsize=8.5, framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(0.25, 0.58)

save("fig4_data_scale.png")

print("\nAll figures generated.")
