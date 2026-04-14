"""
evaluate.py
───────────
Evaluation metrics and visualizations for clustering experiments.

Metrics:
    - Silhouette Score  (Rousseeuw, 1987)
    - Cluster Purity
    - t-SNE visualization (Van der Maaten & Hinton, 2008)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import silhouette_score, confusion_matrix
from sklearn.manifold import TSNE


CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
COLORS = ["#e63946", "#2a9d8f", "#e9c46a", "#457b9d"]
MARKERS = ["o", "s", "^", "D"]


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute cluster purity.

    Purity = (1/N) * sum_k( max_j |C_k ∩ G_j| )

    Args:
        y_true: Ground-truth labels (0-indexed).
        y_pred: Predicted cluster assignments.

    Returns:
        Purity score in [0, 1].
    """
    cm = confusion_matrix(y_true, y_pred)
    # Each cluster is assigned to its majority class
    return cm.max(axis=0).sum() / cm.sum()


def compute_metrics(
    X: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
    sample_size: int = 5000,
) -> dict:
    """
    Compute all quantitative evaluation metrics.

    Args:
        X: Feature/embedding matrix.
        predictions: Cluster assignments from K-Means.
        labels: Ground-truth labels (held out, not used for clustering).
        metric: Distance metric for silhouette ('euclidean' or 'cosine').
        sample_size: Max samples for silhouette (speeds up computation).

    Returns:
        dict with keys: silhouette, purity
    """
    # Sub-sample for silhouette if needed (O(n^2) computation)
    if len(X) > sample_size:
        idx = np.random.choice(len(X), size=sample_size, replace=False)
        sil = silhouette_score(X[idx], predictions[idx], metric=metric)
    else:
        sil = silhouette_score(X, predictions, metric=metric)

    purity = cluster_purity(labels, predictions)

    return {
        "silhouette": sil,
        "purity": purity,
    }


def plot_tsne(
    embeddings: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    title: str = "t-SNE Visualization",
    save_path: str = "results/figures/tsne.png",
    perplexity: int = 30,
    n_iter: int = 1000,
    sample_size: int = 3000,
) -> None:
    """
    Generate t-SNE 2D projection of embeddings.

    Points are colored by predicted cluster; marker shape indicates
    ground-truth label — allowing visual inspection of both cluster
    compactness and alignment with true topics.

    Args:
        embeddings: High-dimensional embedding matrix.
        predictions: Cluster assignments (colors).
        labels: Ground-truth class labels (marker shapes).
        title: Plot title.
        save_path: File path for saved figure.
        perplexity: t-SNE perplexity parameter.
        n_iter: t-SNE iterations.
        sample_size: Subsample for faster t-SNE.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Subsample for t-SNE speed
    if len(embeddings) > sample_size:
        idx = np.random.choice(len(embeddings), size=sample_size, replace=False)
        emb = embeddings[idx]
        pred = predictions[idx]
        lab = labels[idx]
    else:
        emb, pred, lab = embeddings, predictions, labels

    print(f"Running t-SNE on {len(emb)} samples (perplexity={perplexity})...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    proj = tsne.fit_transform(emb)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    # LEFT: Colored by predicted cluster
    ax = axes[0]
    for k in range(4):
        mask = pred == k
        ax.scatter(
            proj[mask, 0], proj[mask, 1],
            s=12, alpha=0.6,
            color=COLORS[k],
            label=f"Cluster {k}",
        )
    ax.set_title("Predicted Clusters", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.grid(True, alpha=0.2)

    # RIGHT: Colored by ground-truth label
    ax = axes[1]
    for j in range(4):
        mask = lab == j
        ax.scatter(
            proj[mask, 0], proj[mask, 1],
            s=12, alpha=0.6,
            color=COLORS[j],
            marker=MARKERS[j],
            label=CLASS_NAMES[j],
        )
    ax.set_title("Ground-Truth Classes", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"t-SNE plot saved to {save_path}")
    plt.close()


def print_results_table(all_results: list[dict]) -> None:
    """
    Print a formatted comparison table of results.

    Args:
        all_results: List of metric dicts (each with 'method' key).
    """
    print("\n" + "=" * 65)
    print(f"{'Method':<35} {'Silhouette':>12} {'Purity':>10}")
    print("=" * 65)
    for r in all_results:
        print(f"{r['method']:<35} {r['silhouette']:>12.4f} {r['purity']:>10.4f}")
    print("=" * 65)


def plot_metric_comparison(all_results: list[dict], save_path: str = "results/figures/comparison.png") -> None:
    """
    Bar chart comparing all methods on both metrics.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    methods = [r["method"].replace(" + ", "\n+ ") for r in all_results]
    silhouettes = [r["silhouette"] for r in all_results]
    purities = [r["purity"] for r in all_results]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, silhouettes, width, label="Silhouette Score", color="#457b9d")
    bars2 = ax.bar(x + width/2, purities, width, label="Cluster Purity", color="#2a9d8f")

    ax.set_xlabel("Method")
    ax.set_ylabel("Score")
    ax.set_title("Clustering Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 1.05)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Comparison chart saved to {save_path}")
    plt.close()
