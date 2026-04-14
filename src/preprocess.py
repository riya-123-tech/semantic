"""
preprocess.py
─────────────
Data loading and preprocessing for the AG News clustering experiment.

Usage:
    from src.preprocess import load_agnews
    df, labels = load_agnews(n_samples=8000, random_state=42)
"""

import re
import string
import pandas as pd
import numpy as np
from datasets import load_dataset


CLASS_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """
    Basic text cleaning: lowercase, punctuation removal, extra whitespace.

    Args:
        text: Raw article text.
        remove_stopwords: If True, removes common English stopwords.
                         Set True for TF-IDF, False for SBERT.

    Returns:
        Cleaned text string.
    """
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords:
        stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "was", "are", "were",
            "be", "been", "has", "have", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "this", "that", "it",
            "he", "she", "they", "we", "its", "his", "her", "their", "as",
        }
        text = " ".join(w for w in text.split() if w not in stopwords)

    return text


def load_agnews(
    n_samples: int = 8000,
    samples_per_class: int = None,
    random_state: int = 42,
    save_csv: bool = True,
    csv_path: str = "data/sample_agnews.csv",
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Load and sample the AG News dataset from HuggingFace.

    Args:
        n_samples: Total number of articles to sample.
        samples_per_class: If set, overrides n_samples for balanced sampling.
        random_state: Random seed for reproducibility.
        save_csv: Whether to save the sampled data as CSV.
        csv_path: Path to save CSV file.

    Returns:
        df: DataFrame with columns [text, text_clean, text_clean_nostop, label, class_name]
        labels: numpy array of integer labels (0-3)
    """
    print("Loading AG News dataset from HuggingFace...")
    dataset = load_dataset("ag_news", split="train")
    df_full = pd.DataFrame(dataset)
    df_full.columns = ["text", "label"]  # text = title + " " + description in HF version

    # Balanced sampling
    if samples_per_class is not None:
        n_per_class = samples_per_class
    else:
        n_per_class = n_samples // 4

    print(f"Sampling {n_per_class} articles per class ({n_per_class * 4} total)...")
    sampled_dfs = []
    for label in range(4):
        class_df = df_full[df_full["label"] == label].sample(
            n=n_per_class, random_state=random_state
        )
        sampled_dfs.append(class_df)

    df = pd.concat(sampled_dfs, ignore_index=True).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    # Add class names
    df["class_name"] = df["label"].map(CLASS_NAMES)

    # Text cleaning variants
    print("Cleaning text...")
    df["text_clean"] = df["text"].apply(lambda x: clean_text(x, remove_stopwords=False))
    df["text_clean_nostop"] = df["text"].apply(
        lambda x: clean_text(x, remove_stopwords=True)
    )

    if save_csv:
        df.to_csv(csv_path, index=False)
        print(f"Saved sampled dataset to {csv_path}")

    labels = df["label"].values
    print(f"\nDataset loaded: {len(df)} articles")
    print(df["class_name"].value_counts().to_string())
    return df, labels


if __name__ == "__main__":
    df, labels = load_agnews()
    print("\nSample article:")
    print(df["text_clean"].iloc[0][:200])
