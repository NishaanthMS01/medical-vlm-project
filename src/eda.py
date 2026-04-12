"""
Exploratory Data Analysis for Clinical Claim Verification project.
Generates all figures needed for the report Update 2.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image

# ─── Paths ────────────────────────────────────────────────
RAW_CSV    = "/home/guts/project_root/data/chexpert/chexpert_train.csv"
CLAIMS_CSV = "/home/guts/project_root/data/chexpert/claims_all.csv"
OUTPUT_DIR = "/home/guts/project_root/outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FINDINGS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices"
]

plt.rcParams.update({
    "font.size"       : 13,
    "axes.titlesize"  : 14,
    "axes.labelsize"  : 13,
    "xtick.labelsize" : 12,
    "ytick.labelsize" : 13,
    "legend.fontsize" : 11,
})

print("Loading data...")
raw_df    = pd.read_csv(RAW_CSV)
claims_df = pd.read_csv(CLAIMS_CSV)

# ─── Fig 1: Label Distribution in claims_all.csv ──────────
print("[1/6] Label distribution...")
fig, axes = plt.subplots(2, 1, figsize=(7, 12))
fig.subplots_adjust(hspace=0.5)

label_counts = claims_df["label"].value_counts()
colors = ["#4C72B0", "#DD8452", "#55A868"]
axes[0].bar(label_counts.index, label_counts.values, color=colors,
            edgecolor="white", width=0.5)
axes[0].set_title("Label Distribution (All Triples)", fontsize=14)
axes[0].set_ylabel("Count")
for i, (k, v) in enumerate(label_counts.items()):
    axes[0].text(i, v + 3000, f"{v:,}\n({v/len(claims_df)*100:.1f}%)",
                 ha="center", fontsize=10)

finding_labels = []
for finding in FINDINGS:
    col = raw_df[finding]
    finding_labels.append({
        "Finding": finding,
        "Supported": (col == 1.0).sum(),
        "Refuted":   (col == 0.0).sum(),
        "Uncertain": (col == -1.0).sum(),
        "Missing":   col.isna().sum()
    })
fl_df = pd.DataFrame(finding_labels).set_index("Finding")
fl_df[["Supported", "Refuted", "Uncertain"]].plot(
    kind="barh", ax=axes[1], color=colors,
    edgecolor="white", width=0.75
)
axes[1].set_title("Per-Finding Label Counts (Raw)", fontsize=14)
axes[1].set_xlabel("Count")
axes[1].tick_params(axis='y', labelsize=12)
axes[1].legend(loc="lower right", fontsize=10)
plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, "fig1_label_distribution.png"), dpi=200, bbox_inches="tight")
plt.close()
print("fig1_label_distribution.png")

# ─── Fig 2: Missingness heatmap ───────────────────────────
print("[2/6] Missingness heatmap...")
miss_df = raw_df[FINDINGS].isna().mean() * 100
miss_matrix = raw_df[FINDINGS].apply(
    lambda col: col.map({1.0: "Supported", 0.0: "Refuted",
                         -1.0: "Uncertain", np.nan: "Missing"})
)
miss_pct = miss_matrix.apply(lambda col: col.value_counts(normalize=True) * 100).T.fillna(0)

fig, ax = plt.subplots(figsize=(7, 8))
miss_pct[["Supported", "Refuted", "Uncertain", "Missing"]].plot(
    kind="barh", stacked=True, ax=ax,
    color=["#55A868", "#4C72B0", "#DD8452", "#C0C0C0"],
    edgecolor="white", width=0.75
)
ax.set_title("Label Composition per Finding (%)", fontsize=14)
ax.set_xlabel("Percentage (%)", fontsize=13)
ax.tick_params(axis='y', labelsize=12)
ax.tick_params(axis='x', labelsize=11)
ax.legend(loc="lower right", fontsize=10,
          bbox_to_anchor=(1.0, 0.0))
plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, "fig2_missingness.png"), dpi=200, bbox_inches="tight")
plt.close()
print("fig2_missingness.png")

# ─── Fig 3: Patient demographics ──────────────────────────
print("[3/6] Demographics...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Sex distribution
sex = raw_df["Sex"].value_counts()
axes[0].pie(sex.values, labels=sex.index, autopct="%1.1f%%",
            colors=["#4C72B0", "#DD8452", "#C0C0C0"],
            startangle=90, textprops={"fontsize": 10})
axes[0].set_title("Sex Distribution")

# Age distribution
raw_df["Age"].hist(bins=20, ax=axes[1], color="#4C72B0",
                   edgecolor="white")
axes[1].set_title("Age Distribution")
axes[1].set_xlabel("Age (years)")
axes[1].set_ylabel("Count")
axes[1].axvline(raw_df["Age"].median(), color="red",
                linestyle="--", label=f"Median: {raw_df['Age'].median():.0f}")
axes[1].legend()

# Frontal vs Lateral
view = raw_df["Frontal/Lateral"].value_counts()
axes[2].bar(view.index, view.values, color=["#55A868", "#C44E52"],
            edgecolor="white", width=0.4)
axes[2].set_title("View Type Distribution")
axes[2].set_ylabel("Count")
for i, (k, v) in enumerate(view.items()):
    axes[2].text(i, v + 100, f"{v:,}", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig3_demographics.png"), dpi=150)
plt.close()
print("fig3_demographics.png")

# ─── Fig 4: Sample X-ray images ───────────────────────────
print("[4/6] Sample images...")
samples = claims_df.groupby("label").head(3).reset_index(drop=True)
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
label_order = ["Supported", "Refuted", "Uncertain"]
for col_i, lbl in enumerate(label_order):
    subset = claims_df[claims_df["label"] == lbl].head(3)
    for row_i, (_, row) in enumerate(subset.iterrows()):
        ax = axes[row_i][col_i]
        try:
            img = Image.open(row["image_path"]).convert("RGB")
            ax.imshow(img, cmap="gray")
        except Exception:
            ax.text(0.5, 0.5, "Image\nnot found",
                    ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        if row_i == 0:
            ax.set_title(lbl, fontsize=13, fontweight="bold",
                         color=colors[label_order.index(lbl)])
        ax.set_xlabel(row["claim"][:40] + "...", fontsize=7)
plt.suptitle("Sample Chest X-rays by Label", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig4_sample_images.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("fig4_sample_images.png")

# ─── Fig 5: Co-occurrence heatmap ─────────────────────────
print("[5/6] Co-occurrence matrix...")
binary = (raw_df[FINDINGS] == 1.0).astype(int)
cooccur = binary.T.dot(binary)
short = [f.replace(" ", "\n") for f in FINDINGS]

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.eye(len(FINDINGS), dtype=bool)
sns.heatmap(cooccur, mask=mask, annot=True, fmt="d", cmap="Blues",
            xticklabels=short, yticklabels=short,
            ax=ax, cbar_kws={"shrink": 0.7})
ax.set_title("Finding Co-occurrence Matrix (Positive Labels)", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig5_cooccurrence.png"), dpi=150)
plt.close()
print("fig5_cooccurrence.png")

# ─── Table 1: Dataset statistics ──────────────────────────
print("[6/6] Summary table...")
stats = {
    "Total patients"    : raw_df["Path"].apply(lambda x: x.split("/")[2]).nunique(),
    "Total studies"     : raw_df["Path"].apply(lambda x: "/".join(x.split("/")[2:4])).nunique(),
    "Total images"      : len(raw_df),
    "Total triples"     : len(claims_df),
    "Unique findings"   : 14,
    "Unique claims"     : claims_df["claim"].nunique(),
    "Supported triples" : (claims_df["label"] == "Supported").sum(),
    "Refuted triples"   : (claims_df["label"] == "Refuted").sum(),
    "Uncertain triples" : (claims_df["label"] == "Uncertain").sum(),
    "Frontal views"     : (raw_df["Frontal/Lateral"] == "Frontal").sum(),
    "Lateral views"     : (raw_df["Frontal/Lateral"] == "Lateral").sum(),
    "Mean patient age"  : f"{raw_df['Age'].mean():.1f} ± {raw_df['Age'].std():.1f}",
}
stats_df = pd.DataFrame(stats.items(), columns=["Statistic", "Value"])
stats_df.to_csv(os.path.join(OUTPUT_DIR, "table1_stats.csv"), index=False)
print(stats_df.to_string(index=False))
print("\ntable1_stats.csv")

print(f"\n{'='*50}")
print(f"All EDA outputs saved to {OUTPUT_DIR}")
print(f"{'='*50}")
