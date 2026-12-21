"""Dataset download and near-duplicate-aware splitting."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalize, script_of

REVISION = "aa7fd0d51890cece003862a992c37d9b9ae102c3"
BASE = f"https://huggingface.co/datasets/d12o6aa/ArabGuard-Egyptian-V1/resolve/{REVISION}"
SPLITS = ("train", "val", "test")


def load(raw_dir: Path) -> pd.DataFrame:
    """Load the published splits, downloading them on first use."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for split in SPLITS:
        path = raw_dir / f"{split}.csv"
        if not path.exists():
            urlretrieve(f"{BASE}/{split}.csv", path)
        # The train file uses different metadata columns, so keep the shared ones.
        frame = pd.read_csv(path)[["text", "label"]].dropna()
        frames.append(frame.assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].astype(int)
    df["norm"] = df["text"].map(normalize)
    df["script"] = df["text"].map(script_of)
    return df


def similarity(texts):
    """Cosine similarity of character 3-5-grams, as a sparse matrix."""
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    return (x @ x.T).tocsr()


def duplicate_groups(texts, threshold: float = 0.6) -> np.ndarray:
    """Label connected components of prompts more similar than `threshold`."""
    from scipy.sparse.csgraph import connected_components

    sim = similarity(texts)
    sim.data = np.where(sim.data >= threshold, 1.0, 0.0)
    sim.eliminate_zeros()
    return connected_components(sim, directed=False)[1]
