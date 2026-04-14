"""
main.py
───────
Full experiment runner for Semantic News Clustering project.

Runs:
    1. Data loading and preprocessing
    2. Baseline: TF-IDF + LSA + K-Means
    3. Advanced: SBERT + K-Means
    4. Advanced: SBERT + UMAP + K-Means
    5. Print comparison table and save comparison chart

Usage:
    python main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.preprocess import load_agnews
from src.tfidf_pipeline import run_tfidf_pipeline
from src.sbert_pipeline import run_sbert_pipeline
from src.evaluate import print_results_table, plot_metric_comparison


def main():
    print("\n" + "🗞️  " * 15)
    print("  SEMANTIC NEWS CLUSTERING — Full Experiment")
    print("🗞️  " * 15 + "\n")

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    print("STEP 1: Loading and preprocessing AG News dataset...")
    df, labels = load_agnews(n_samples=8000, random_state=42)

    # ── 2. Baseline ───────────────────────────────────────────────────────────
    print("\nSTEP 2: Running TF-IDF baseline pipeline...")
    results_tfidf = run_tfidf_pipeline(df, labels, n_clusters=4)

    # ── 3. SBERT ──────────────────────────────────────────────────────────────
    print("\nSTEP 3: Running SBERT pipeline...")
    results_sbert = run_sbert_pipeline(df, labels, n_clusters=4, use_umap=False)

    # ── 4. SBERT + UMAP ───────────────────────────────────────────────────────
    print("\nSTEP 4: Running SBERT + UMAP pipeline...")
    results_umap = run_sbert_pipeline(df, labels, n_clusters=4, use_umap=True)

    # ── 5. Summary ────────────────────────────────────────────────────────────
    all_results = [results_tfidf, results_sbert, results_umap]
    print_results_table(all_results)
    plot_metric_comparison(all_results)

    print("\n✅ Experiment complete. Results saved in results/figures/")


if __name__ == "__main__":
    main()
