"""Publication-grade matplotlib charts for the MLRan evaluation report."""

from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

PALETTE = {
    "primary": "#2563eb",
    "danger": "#dc2626",
    "success": "#16a34a",
    "warning": "#d97706",
    "purple": "#7c3aed",
    "slate": "#475569",
    "teal": "#0d9488",
}


def plot_dataset_overview(
    type_counts: Mapping[str, int],
    category_counts: Mapping[str, int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    labels = list(type_counts.keys())
    vals = list(type_counts.values())
    colors = [PALETTE["success"] if lbl == "goodware" else PALETTE["danger"] for lbl in labels]
    bars = axes[0].bar(labels, vals, color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title("MLRan Sample Distribution by Type (n=4,880)", fontweight="bold")
    axes[0].set_ylabel("Samples")
    axes[0].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,}", ha="center", fontsize=9)

    cat_items = sorted(category_counts.items(), key=lambda x: x[1])
    cat_labels, cat_vals = zip(*cat_items)
    bars2 = axes[1].barh(cat_labels, cat_vals, color=PALETTE["primary"], edgecolor="white")
    axes[1].set_title("483 RFE-Selected Features by Category", fontweight="bold")
    axes[1].set_xlabel("Feature Count")
    for bar, val in zip(bars2, cat_vals):
        axes[1].text(val + 3, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: Sequence[Mapping], out_path: Path) -> None:
    names = [r["model"] for r in results]
    metrics = [
        ("test_f1", "F1-Score", PALETTE["primary"]),
        ("test_roc_auc", "ROC-AUC", PALETTE["teal"]),
        ("test_recall", "Recall (TPR)", PALETTE["purple"]),
        ("test_precision", "Precision", PALETTE["warning"]),
    ]
    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, (key, label, color) in enumerate(metrics):
        vals = [r[key] for r in results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, edgecolor="white")
        for bar, v in zip(bars, vals):
            if v >= 0.85:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=7, rotation=90)

    ax.set_ylim(0.85, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Performance Across Classifiers (All 483 Features)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True, ncol=4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(
    all_feat_results: Sequence[Mapping],
    behav_results: Sequence[Mapping],
    out_path: Path,
) -> None:
    behav_by_name = {r["model"]: r for r in behav_results}
    names = [r["model"] for r in all_feat_results]
    all_f1 = [r["test_f1"] for r in all_feat_results]
    behav_f1 = [behav_by_name[n]["test_f1"] for n in names]
    all_fpr = [r["test_fpr"] * 100 for r in all_feat_results]
    behav_fpr = [behav_by_name[n]["test_fpr"] * 100 for n in names]

    x = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    b1 = axes[0].bar(x - w / 2, all_f1, w, label="All 483 Features", color=PALETTE["primary"])
    b2 = axes[0].bar(x + w / 2, behav_f1, w, label="Behavioral Only (260, no STRING)", color=PALETTE["teal"])
    axes[0].set_ylim(0.88, 1.035)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("F1-Score")
    axes[0].set_title("Ablation: F1-Score", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=7.5)

    b3 = axes[1].bar(x - w / 2, all_fpr, w, label="All 483 Features", color=PALETTE["warning"])
    b4 = axes[1].bar(x + w / 2, behav_fpr, w, label="Behavioral Only (260, no STRING)", color=PALETTE["danger"])
    max_fpr = max(all_fpr + behav_fpr) if (all_fpr or behav_fpr) else 5.0
    axes[1].set_ylim(0, max_fpr * 1.25)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].set_title("Ablation: False Positive Rate (%)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True)
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center", fontsize=7.5)

    fig.suptitle("Impact of Removing STRING Features (Overfitting/Artifact Check)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(curves: Mapping[str, Dict[str, List[float]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    colors = list(PALETTE.values())

    for idx, (name, data) in enumerate(curves.items()):
        c = colors[idx % len(colors)]
        axes[0].plot(data["fpr"], data["tpr"], lw=2, color=c, label=f"{name} (AUC={data['roc_auc']:.4f})")
        axes[1].plot(data["recall"], data["precision"], lw=2, color=c, label=f"{name} (AP={data['pr_auc']:.4f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves (Test Set)", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    out_path: Path,
    cmap: str = "Blues",
) -> None:
    fig, ax = plt.subplots(figsize=(5.8 if len(class_names) == 2 else 7.0, 4.8 if len(class_names) == 2 else 5.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    top_features: Sequence[Mapping],
    category_shares: Mapping[str, float],
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.8, 1.0]})

    items = list(reversed(top_features[:20]))
    names = [
        (item["name"][:52] + "…" if len(item["name"]) > 53 else item["name"])
        for item in items
    ]
    vals = [item["importance"] for item in items]
    cats = [item["category"] for item in items]
    cat_color_map = {
        "API": PALETTE["primary"],
        "REG": PALETTE["warning"],
        "SIGNATURE": PALETTE["danger"],
        "FILE": PALETTE["teal"],
        "DIRECTORY": PALETTE["purple"],
        "DROP": "#ec4899",
        "SYSTEM": "#0284c7",
        "STRING": PALETTE["slate"],
    }
    colors = [cat_color_map.get(c, PALETTE["slate"]) for c in cats]

    axes[0].barh(names, vals, color=colors, edgecolor="white")
    axes[0].set_xlabel("Importance")
    axes[0].set_title(title, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=8)

    c_items = sorted(category_shares.items(), key=lambda x: x[1])
    c_labels, c_vals = zip(*c_items)
    c_colors = [cat_color_map.get(c, PALETTE["slate"]) for c in c_labels]
    bars = axes[1].barh(c_labels, [v * 100 for v in c_vals], color=c_colors, edgecolor="white")
    axes[1].set_xlabel("Total Importance Share (%)")
    axes[1].set_title("Importance by Feature Category", fontweight="bold")
    for bar, v in zip(bars, c_vals):
        axes[1].text(v * 100 + 0.4, bar.get_y() + bar.get_height() / 2, f"{v*100:.1f}%", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_operating_points(points: Sequence[Mapping], out_path: Path) -> None:
    thresholds = [p["threshold"] for p in points]
    tprs = [p["tpr"] for p in points]
    fprs = [p["fpr"] for p in points]
    f1s = [p["f1"] for p in points]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(thresholds, tprs, marker="o", lw=2, color=PALETTE["primary"], label="Recall / TPR")
    ax.plot(thresholds, f1s, marker="s", lw=2, color=PALETTE["success"], label="F1-Score")
    ax.plot(thresholds, fprs, marker="^", lw=2, color=PALETTE["danger"], label="False Positive Rate (FPR)")
    ax.axvline(0.55, linestyle="--", color=PALETTE["warning"], lw=1.2, label="Suspend threshold (0.55)")
    ax.axvline(0.75, linestyle="--", color=PALETTE["danger"], lw=1.2, label="Kill/Isolate threshold (0.75)")
    ax.set_xlabel("Risk Probability Threshold")
    ax.set_ylabel("Rate / Score")
    ax.set_title("Operating-Point Analysis for Graduated Auto-Containment", fontweight="bold")
    ax.legend(loc="center left", fontsize=8.5, frameon=True)
    ax.set_ylim(-0.02, 1.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
