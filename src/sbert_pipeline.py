"""
sbert_pipeline.py
─────────────────
Advanced pipeline: Sentence-BERT embeddings → (optional UMAP) → K-Means.

Reference:
    Reimers & Gurevych (2019). Sentence-BERT: Sentence Embeddings using
    Siamese BERT-Networks. EMNLP 2019.
    https://arxiv.org/pdf/1908.10084.pdf

Usage:
    python src/sbert_pipeline.py
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from preprocess import load_agnews
from evaluate import compute_metrics, plot_tsne


SBERT_MODEL = "all-MiniLM-L6-v2"   # Fast, 384-dim, good quality
EMBEDDING_CACHE = "models/sbert_embeddings.npy"


def encode_with_sbert(
    texts: list[str],
    model_name: str = SBERT_MODEL,
    batch_size: int = 64,
    cache_path: str = EMBEDDING_CACHE,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Encode articles using Sentence-BERT.

    Args:
        texts: List of raw or lightly cleaned article texts.
               SBERT handles punctuation/casing natively — do NOT use
               heavily stripped stopword text here.
        model_name: HuggingFace SBERT model identifier.
        batch_size: Encoding batch size.
        cache_path: Path to cache embeddings (avoid re-encoding).
        use_cache: Load from cache if it exists.

    Returns:
        embeddings: (n_samples, embedding_dim) float32 array.
    """
    if use_cache and os.path.exists(cache_path):
        print(f"Loading cached SBERT embeddings from {cache_path}")
        return np.load(cache_path)

    print(f"Loading SBERT model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(texts)} articles (batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2 normalize for cosine similarity
    )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, embeddings)
    print(f"Embeddings saved to {cache_path}")
    print(f"Embedding shape: {embeddings.shape}")
    return embeddings


def reduce_with_umap(
    embeddings: np.ndarray,
    n_components: int = 15,
    n_neighbors: int = 15,
    min_dist: float = 0.0,
    random_state: int = 42,
) -> np.ndarray:
    """
    Reduce SBERT embeddings with UMAP for improved K-Means performance.

    UMAP (min_dist=0.0) creates tight, well-separated clusters ideal
    for K-Means assignment.

    Args:
        embeddings: SBERT embedding matrix.
        n_components: Output dimensionality.
        n_neighbors: UMAP neighbourhood parameter.
        min_dist: Minimum distance between points in low-dim space.
        random_state: Seed.

    Returns:
        reduced: (n_samples, n_components) array.
    """
    try:
        import umap
        print(f"Applying UMAP: {embeddings.shape[1]}d → {n_components}d")
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric="cosine",
            random_state=random_state,
        )
        reduced = reducer.fit_transform(embeddings)
        print(f"UMAP complete. Shape: {reduced.shape}")
        return reduced
    except ImportError:
        print("umap-learn not installed. Skipping UMAP reduction.")
        return embeddings


def run_sbert_pipeline(
    df: pd.DataFrame,
    labels: np.ndarray,
    n_clusters: int = 4,
    use_umap: bool = False,
    model_name: str = SBERT_MODEL,
) -> dict:
    """
    Full SBERT clustering pipeline.

    Args:
        df: DataFrame with 'text_clean' column (lightly cleaned, no stopword removal).
        labels: Ground-truth integer labels (held out, evaluation only).
        n_clusters: K for K-Means.
        use_umap: Whether to apply UMAP before K-Means.
        model_name: SBERT model to use.

    Returns:
        results: Dict with metrics, predictions, and embeddings.
    """
    tag = "SBERT + UMAP + K-Means" if use_umap else "SBERT + K-Means"
    print("=" * 60)
    print(f"ADVANCED PIPELINE: {tag}")
    print("=" * 60)

    # Use lightly cleaned text (SBERT is case/punct-aware)
    texts = df["text_clean"].tolist()

    # Step 1: Encode
    embeddings = encode_with_sbert(texts, model_name=model_name)

    # Step 2: Optional UMAP
    cluster_input = reduce_with_umap(embeddings) if use_umap else embeddings

    # Step 3: K-Means
    print(f"\nRunning K-Means (K={n_clusters}, n_init=20)...")
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42, max_iter=300)
    predictions = kmeans.fit_predict(cluster_input)
    print(f"Inertia: {kmeans.inertia_:.2f}")

    np.save("models/sbert_predictions.npy", predictions)

    # Step 4: Evaluate
    print("\nComputing evaluation metrics...")
    distance_metric = "euclidean" if use_umap else "cosine"
    metrics = compute_metrics(cluster_input, predictions, labels, metric=distance_metric)
    metrics["method"] = tag
    metrics["predictions"] = predictions
    metrics["embeddings"] = embeddings   # always store original SBERT embeddings for viz

    print(f"\nResults:")
    print(f"  Silhouette Score : {metrics['silhouette']:.4f}")
    print(f"  Cluster Purity   : {metrics['purity']:.4f}")

    # Step 5: t-SNE visualization (always on original SBERT embeddings)
    suffix = "_umap" if use_umap else ""
    print("\nGenerating t-SNE visualization...")
    plot_tsne(
        embeddings, predictions, labels,
        title=f"{tag}: t-SNE Visualization",
        save_path=f"results/figures/sbert{suffix}_tsne.png",
    )

    return metrics


if __name__ == "__main__":
    df, labels = load_agnews()

    # Run without UMAP
    results_base = run_sbert_pipeline(df, labels, use_umap=False)

    # Run with UMAP
    results_umap = run_sbert_pipeline(df, labels, use_umap=True)
