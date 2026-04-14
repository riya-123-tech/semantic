# Dataset: AG News

## Source
The AG News corpus is publicly available via HuggingFace Datasets:

```python
from datasets import load_dataset
dataset = load_dataset("ag_news", split="train")
```

## Citation
Zhang, X., Zhao, J., and LeCun, Y. (2015).  
*Character-level Convolutional Networks for Text Classification.*  
Advances in Neural Information Processing Systems (NeurIPS 2015).

## Usage in This Project
- We sample **8,000 articles** (2,000 per class) from the training split
- Ground-truth labels are held out and used **only for evaluation**
- The `sample_agnews.csv` file is generated automatically by `src/preprocess.py`

## Classes
| ID | Name | Description |
|----|------|-------------|
| 0 | World | International politics and news |
| 1 | Sports | Sports news and results |
| 2 | Business | Financial and business news |
| 3 | Sci/Tech | Science and technology articles |
