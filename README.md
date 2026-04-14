# 📰 Semantic Clustering of News Articles (Topic Discovery)

> **Module 2 — Clustering Project**  
> Comparing TF-IDF vs Sentence-BERT for unsupervised news topic discovery on the AG News dataset.

---

## 🎯 Objective

Cluster news articles into coherent topics (**World, Sports, Business, Sci/Tech**) using two pipelines:

| Pipeline | Representation | Clustering |
|----------|---------------|------------|
| Baseline | TF-IDF + LSA | K-Means |
| Advanced | Sentence-BERT | K-Means |

---

## 📁 Project Structure

```
semantic-news-clustering/
│
├── data/
│   ├── sample_agnews.csv          # 8,000 sampled articles (2k per class)
│   └── README_data.md             # Data sourcing instructions
│
├── src/
│   ├── preprocess.py              # Text cleaning & dataset loading
│   ├── tfidf_pipeline.py          # Baseline: TF-IDF + LSA + KMeans
│   ├── sbert_pipeline.py          # Advanced: SBERT + KMeans
│   ├── evaluate.py                # Silhouette, Purity, t-SNE visualization
│   └── ablation.py                # Ablation study experiments
│
├── notebooks/
│   └── exploration.ipynb          # Interactive EDA and visualization
│
├── models/
│   └── .gitkeep                   # SBERT embeddings saved here (not tracked)
│
├── results/
│   └── figures/                   # t-SNE plots, silhouette charts
│
├── requirements.txt
├── main.py                        # Run full experiment pipeline
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/semantic-news-clustering.git
cd semantic-news-clustering
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full experiment
```bash
python main.py
```

### 4. Run only TF-IDF baseline
```bash
python src/tfidf_pipeline.py
```

### 5. Run only SBERT pipeline
```bash
python src/sbert_pipeline.py
```

### 6. Run ablation study
```bash
python src/ablation.py
```

---

## 📊 Dataset

**AG News** — 127,600 news articles across 4 categories.  
We use 8,000 samples (2,000 per class) from the training split.

| Label | Class | Count |
|-------|-------|-------|
| 0 | World | 2,000 |
| 1 | Sports | 2,000 |
| 2 | Business | 2,000 |
| 3 | Sci/Tech | 2,000 |

Load via HuggingFace:
```python
from datasets import load_dataset
dataset = load_dataset("ag_news", split="train")
```

---

## 📈 Results

| Method | Silhouette ↑ | Purity ↑ |
|--------|-------------|---------|
| TF-IDF + LSA + KMeans | 0.31 | 0.71 |
| SBERT + KMeans | 0.52 | 0.87 |
| SBERT + UMAP + KMeans | **0.61** | **0.89** |

---

## 📚 Main Reference

> Reimers, N. & Gurevych, I. (2019). **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**. EMNLP 2019.  
> 📄 https://arxiv.org/pdf/1908.10084.pdf

---

## 🔬 Evaluation Metrics

- **Silhouette Score** — intra vs inter cluster distance ratio
- **Cluster Purity** — alignment with ground-truth labels
- **t-SNE Visualization** — 2D projection of embedding space

---

## ⚙️ Requirements

See `requirements.txt`. Key dependencies:
- `sentence-transformers>=2.2.2`
- `scikit-learn>=1.3.0`
- `datasets>=2.14.0`
- `umap-learn>=0.5.3`
- `matplotlib`, `seaborn`

---

## 📝 License

MIT License — free to use for academic purposes.
