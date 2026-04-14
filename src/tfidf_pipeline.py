"""
tfidf_pipeline.py
─────────────────
Baseline pipeline: TF-IDF → Truncated SVD (LSA) → K-Means clustering.

Usage:
    python src/tfidf_pipeline.py
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline

from preprocess import load_agnews
from evaluate import compute_metrics, plot_tsne


def build_tfidf_features(
    texts: list[str],
    max_features: int = 10_000,
    n_components: int = 100,
    sublinear_tf: bool = True,
    min_df: int = 2,
) -> tuple[np.ndarray, object]:
    """
    Build TF-IDF → LSA feature matrix.

    Args:
        texts: List of cleaned article texts (with stopwords removed).
        max_features: Vocabulary size cap.
        n_components: SVD output dimensions (LSA).
        sublinear_tf: Apply log(1 + tf) scaling.
        min_df: Minimum document frequency for vocabulary inclusion.

    Returns:
        X_lsa: (n_samples, n_components) feature matrix.
        pipeline: Fitted sklearn pipeline for later use.
    """
    print(f"Building TF-IDF features (max_features={max_features})...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        ngram_range=(1, 2),   # unigrams + bigrams
    )
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    normalizer = Normalizer(copy=False)

    pipeline = make_pipeline(vectorizer, svd, normalizer)
    X_lsa = pipeline.fit_transform(texts)

    explained_var = svd.explained_variance_ratio_.sum()
    print(f"LSA: {n_components} components explain {explained_var:.2%} variance")
    print(f"Feature matrix shape: {X_lsa.shape}")
    return X_lsa, pipeline


def run_kmeans(
    X: np.ndarray,
    n_clusters: int = 4,
    n_init: int = 20,
    random_state: int = 42,
) -> tuple[np.ndarray, KMeans]:
    """
    Fit K-Means and return cluster assignments.

    Args:
        X: Feature matrix.
        n_clusters: Number of clusters K.
        n_init: Number of random initialisations.
        random_state: Seed.

    Returns:
        predictions: Cluster label array.
        kmeans: Fitted KMeans object.
    """
    print(f"\nRunning K-Means (K={n_clusters}, n_init={n_init})...")
    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
        max_iter=300,
    )
    predictions = kmeans.fit_predict(X)
    print(f"Inertia: {kmeans.inertia_:.2f}")
    return predictions, kmeans


def run_tfidf_pipeline(
    df: pd.DataFrame,
    labels: np.ndarray,
    n_clusters: int = 4,
    save_embeddings: bool = True,
) -> dict:
    """
    Full TF-IDF baseline pipeline.

    Args:
        df: DataFrame with 'text_clean_nostop' column.
        labels: Ground-truth integer labels (for evaluation only).
        n_clusters: K for K-Means.
        save_embeddings: Save LSA embeddings to disk.

    Returns:
        results: Dict with metrics and predictions.
    """
    print("=" * 60)
    print("BASELINE PIPELINE: TF-IDF + LSA + K-Means")
    print("=" * 60)

    texts = df["text_clean_nostop"].tolist()
    X_lsa, pipeline = build_tfidf_features(texts)

    predictions, kmeans = run_kmeans(X_lsa, n_clusters=n_clusters)

    if save_embeddings:
        np.save("models/tfidf_lsa_embeddings.npy", X_lsa)
        np.save("models/tfidf_predictions.npy", predictions)
        print("Embeddings saved to models/")

    print("\nComputing evaluation metrics...")
    metrics = compute_metrics(X_lsa, predictions, labels, metric="euclidean")
    metrics["method"] = "TF-IDF + LSA + K-Means"
    metrics["predictions"] = predictions
    metrics["embeddings"] = X_lsa

    print(f"\nResults:")
    print(f"  Silhouette Score : {metrics['silhouette']:.4f}")
    print(f"  Cluster Purity   : {metrics['purity']:.4f}")

    print("\nGenerating t-SNE visualization...")
    plot_tsne(
        X_lsa, predictions, labels,
        title="TF-IDF + LSA: t-SNE Visualization",
        save_path="results/figures/tfidf_tsne.png",
    )

    return metrics


if __name__ == "__main__":
    df, labels = load_agnews()
    results = run_tfidf_pipeline(df, labels)
