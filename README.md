# masri-guard

[![CI](https://github.com/ahmedgeeter/masri-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedgeeter/masri-guard/actions/workflows/ci.yml)

Detects prompt-injection and harmful requests written in Egyptian Arabic, Franco-Arabic and mixed Arabic-English. This is a research prototype, not a production safety filter.

![Demo window](docs/demo.png)

## Problem

Most prompt-injection filters are written for English. Egyptians often write in Egyptian Arabic, in Arabic with Latin letters (Franco-Arabic), or in a mix with English, and English rules miss it: the regex baseline below catches none of the malicious test prompts.

## Question

How much of the reported performance on Egyptian Arabic injection data survives when near-duplicate prompts cannot cross the train/test boundary?

## Data

[ArabGuard-Egyptian-V1](https://huggingface.co/datasets/d12o6aa/ArabGuard-Egyptian-V1) (Apache-2.0, 2,321 prompts), pinned to one revision and downloaded on first run. It is not redistributed here.

- 121 of the 233 published test prompts (52%) have a training or validation prompt with character n-gram cosine similarity of at least 0.6.
- The malicious class mixes injection attempts with plain harmful requests, so this model does not separate the two.

## Method

```mermaid
flowchart LR
    D[ArabGuard dataset] --> A[Duplicate audit]
    A --> S1[Published split]
    A --> S2[Grouped 5-fold split]
    S1 --> M[Regex, TF-IDF, MARBERTv2]
    S2 --> M
    M --> R[Macro-F1, recall, false-positive rate]
```

**Tech stack:** Python, PyTorch, Transformers, scikit-learn, pandas, pytest.

## Results

![Results](docs/results.png)

| Evaluation | Model | Macro-F1 | Recall | False-positive rate |
|---|---|---|---|---|
| Published split (n=233) | English regex rules | 0.313 | 0.000 | 0.000 |
| Published split (n=233) | TF-IDF + logistic regression | 0.926 | 0.976 | 0.132 |
| Published split (n=233) | MARBERTv2 | 0.923 | 0.937 | 0.091 |
| Grouped 5-fold (n=2,321) | TF-IDF + logistic regression | 0.836 | 0.916 | 0.252 |
| Grouped 5-fold (n=2,321) | MARBERTv2 | 0.868 | 0.890 | 0.155 |

MARBERTv2 numbers are means over 3 seeds. Grouped folds keep prompts with similarity of 0.6 or more in the same fold.

- On the published split the fine-tuned encoder does not beat the simple baseline on Macro-F1.
- On grouped folds it is ahead on Macro-F1 (0.855 to 0.880 across seeds, against 0.836).
- It flags fewer safe prompts, and also catches fewer malicious ones.

## Limitations

- No independently written test set yet. All numbers come from one dataset whose collection process is not documented.
- The 0.6 similarity threshold has not been varied.
- No confidence intervals, and only one encoder has been trained.
- Model weights are not published.

## Reproduce

There is no hosted demo, because the weights are not published. `scripts/try_model_window.py` opens the demo window above after training.

Python 3.10 or newer. For an NVIDIA GPU on Windows, install PyTorch from the CUDA index first.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,train]"
pytest
python scripts/audit_and_baselines.py
python scripts/train_encoder.py --save-model
python scripts/make_figures.py        # needs matplotlib
python scripts/try_model_window.py
```

The reported encoder run used an RTX 5070 (12 GB) and PyTorch 2.11.0+cu128.

## Next

1. A test set written by people, following [docs/annotation.md](docs/annotation.md).
2. A multilingual encoder for comparison.
3. Error analysis and confidence intervals.
