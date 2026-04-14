"""
ablation.py
───────────
Ablation study experiments for the semantic news clustering project.

Experiments:
    1. Effect of number of clusters K (K ∈ {2,3,4,5,6,8})
    2. Effect of dimensionality reduction strategy (None, PCA, UMAP)
    3. Effect of SBERT model size (3 model variants)

Usage:
    python src/ablation.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from preprocess import load_agnews
from evaluate import cluster_purity, plot_tsne


os.makedirs("results/figures", exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION 1: Effect of K
# ─────────────────────────────────────────────────────────────────────────────

def ablation_k_clusters(
    X_tfidf: np.ndarray,
    X_sbert: np.ndarray,
    labels: np.ndarray,
    k_values: list[int] = [2, 3, 4, 5, 6, 8],
) -> pd.DataFrame:
    """
    Vary the number of clusters K and measure Silhouette Score.

    Args:
        X_tfidf: TF-IDF LSA embeddings.
        X_sbert: SBERT embeddings.
        labels: Ground-truth labels.
        k_values: List of K values to test.

    Returns:
        DataFrame with columns [K, tfidf_silhouette, sbert_silhouette].
    """
    print("\n" + "=" * 55)
    print("ABLATION 1: Effect of Number of Clusters K")
    print("=" * 55)

    results = []
    for k in k_values:
        print(f"Testing K={k}...", end=" ")

        km_tfidf = KMeans(n_clusters=k, n_init=10, random_state=42)
        pred_tfidf = km_tfidf.fit_predict(X_tfidf)
        sil_tfidf = silhouette_score(X_tfidf, pred_tfidf)

        km_sbert = KMeans(n_clusters=k, n_init=10, random_state=42)
        pred_sbert = km_sbert.fit_predict(X_sbert)
        sil_sbert = silhouette_score(X_sbert, pred_sbert, metric="cosine")

        results.append({
            "K": k,
            "TF-IDF Silhouette": round(sil_tfidf, 4),
            "SBERT Silhouette": round(sil_sbert, 4),
        })
        print(f"TF-IDF={sil_tfidf:.4f}  SBERT={sil_sbert:.4f}")

    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["K"], df["TF-IDF Silhouette"], "o--", color="#e63946", label="TF-IDF + LSA")
    ax.plot(df["K"], df["SBERT Silhouette"], "s-", color="#457b9d", label="SBERT", linewidth=2)
    ax.axvline(x=4, color="grey", linestyle=":", alpha=0.7, label="True K=4")
    ax.set_xlabel("Number of Clusters (K)", fontsize=11)
    ax.set_ylabel("Silhouette Score", fontsize=11)
    ax.set_title("Ablation 1: Silhouette Score vs. K", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(k_values)
    plt.tight_layout()
    plt.savefig("results/figures/ablation_k.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/ablation_k.png")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION 2: Dimensionality Reduction for SBERT
# ─────────────────────────────────────────────────────────────────────────────

def ablation_dim_reduction(
    X_sbert: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    Compare dimensionality reduction strategies for SBERT embeddings.

    Strategies: None (384d), PCA (50d), UMAP (15d)

    Args:
        X_sbert: Raw SBERT embedding matrix (384d).
        labels: Ground-truth labels.

    Returns:
        DataFrame with reduction strategy results.
    """
    print("\n" + "=" * 55)
    print("ABLATION 2: Dimensionality Reduction Strategy")
    print("=" * 55)

    strategies = {}

    # No reduction
    strategies["None (384d)"] = X_sbert

    # PCA
    print("Fitting PCA (50d)...")
    pca = PCA(n_components=50, random_state=42)
    X_pca = pca.fit_transform(X_sbert)
    strategies["PCA (50d)"] = X_pca
    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")

    # UMAP (optional)
    try:
        import umap
        print("Fitting UMAP (15d)...")
        reducer = umap.UMAP(
            n_components=15, n_neighbors=15, min_dist=0.0,
            metric="cosine", random_state=42
        )
        X_umap = reducer.fit_transform(X_sbert)
        strategies["UMAP (15d)"] = X_umap
    except ImportError:
        print("umap-learn not available — skipping UMAP ablation")

    results = []
    for name, X_red in strategies.items():
        metric = "cosine" if name == "None (384d)" else "euclidean"
        km = KMeans(n_clusters=4, n_init=20, random_state=42)
        pred = km.fit_predict(X_red)
        sil = silhouette_score(X_red, pred, metric=metric)
        pur = cluster_purity(labels, pred)
        results.append({
            "Reduction": name,
            "Dimensions": X_red.shape[1],
            "Silhouette": round(sil, 4),
            "Purity": round(pur, 4),
        })
        print(f"  {name}: Silhouette={sil:.4f}  Purity={pur:.4f}")

    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["Silhouette"], 0.35, label="Silhouette", color="#457b9d")
    ax.bar([i + 0.2 for i in x], df["Purity"], 0.35, label="Purity", color="#2a9d8f")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Reduction"])
    ax.set_ylabel("Score")
    ax.set_title("Ablation 2: Dimensionality Reduction Strategy (SBERT)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/ablation_reduction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/ablation_reduction.png")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION 3: SBERT Model Variant
# ─────────────────────────────────────────────────────────────────────────────

def ablation_model_variant(
    texts: list[str],
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    Compare different SBERT model variants.

    Models tested:
        - all-MiniLM-L6-v2    (22M params, 384d) — fast
        - all-mpnet-base-v2   (109M params, 768d) — best quality
        - paraphrase-MiniLM-L12-v2 (33M params, 384d)

    Args:
        texts: List of article texts.
        labels: Ground-truth labels.

    Returns:
        DataFrame with per-model results.
    """
    print("\n" + "=" * 55)
    print("ABLATION 3: SBERT Model Variant")
    print("=" * 55)

    from sentence_transformers import SentenceTransformer
    import time

    models = [
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "paraphrase-MiniLM-L12-v2",
    ]

    results = []
    for model_name in models:
        cache = f"models/sbert_{model_name.replace('/', '_')}.npy"
        print(f"\nEncoding with {model_name}...")
        t0 = time.time()

        if os.path.exists(cache):
            emb = np.load(cache)
        else:
            model = SentenceTransformer(model_name)
            emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                               normalize_embeddings=True, convert_to_numpy=True)
            np.save(cache, emb)

        elapsed = time.time() - t0
        km = KMeans(n_clusters=4, n_init=20, random_state=42)
        pred = km.fit_predict(emb)
        sil = silhouette_score(emb, pred, metric="cosine")
        pur = cluster_purity(labels, pred)

        results.append({
            "Model": model_name,
            "Dim.": emb.shape[1],
            "Silhouette": round(sil, 4),
            "Purity": round(pur, 4),
            "Time (s)": round(elapsed, 1),
        })
        print(f"  Silhouette={sil:.4f}  Purity={pur:.4f}  Time={elapsed:.1f}s")

    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data and embeddings...")
    df, labels = load_agnews()

    # Load pre-computed embeddings (run main.py first)
    try:
        X_tfidf = np.load("models/tfidf_lsa_embeddings.npy")
        X_sbert = np.load("models/sbert_embeddings.npy")
    except FileNotFoundError:
        print("ERROR: Run main.py first to generate embeddings.")
        raise

    # Ablation 1: K clusters
    ablation_k_clusters(X_tfidf, X_sbert, labels)

    # Ablation 2: Dimensionality reduction
    ablation_dim_reduction(X_sbert, labels)

    # Ablation 3: Model variants (downloads models — takes time)
    # ablation_model_variant(df["text_clean"].tolist(), labels)
    print("\nNote: Ablation 3 (model variants) is commented out by default.")
    print("Uncomment the last line in ablation.py to run it.")
