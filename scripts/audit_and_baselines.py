"""Audit the dataset and score the non-neural baselines. Writes results/baselines.json."""
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from masri_guard import regex_baseline
from masri_guard.data import duplicate_groups, load, similarity
from masri_guard.metrics import score

ROOT = Path(__file__).resolve().parents[1]
SEED = 13


def tfidf():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    )


def main():
    df = load(ROOT / "data" / "raw")
    y = df["label"].to_numpy()
    test = (df["split"] == "test").to_numpy()
    train = ~test

    sim = similarity(df["norm"])
    nearest = sim[np.flatnonzero(test)][:, np.flatnonzero(train)].max(axis=1).toarray().ravel()
    conflicts = df.groupby("norm")["label"].nunique().gt(1).sum()
    audit = {
        "rows": len(df),
        "by_split_label": {f"{s}/{l}": int(n) for (s, l), n in df.groupby(["split", "label"]).size().items()},
        "by_script": df["script"].value_counts().to_dict(),
        "normalized_duplicates": int(df["norm"].duplicated().sum()),
        "conflicting_labels": int(conflicts),
        "test_rows_with_near_duplicate_in_train": {
            str(t): int((nearest >= t).sum()) for t in (0.6, 0.8, 0.95)
        },
    }

    published = {"regex": score(y[test], regex_baseline.predict(df["text"][test]))}
    published["majority"] = score(
        y[test], DummyClassifier().fit(df[["label"]][train], y[train]).predict(df[["label"]][test])
    )
    pred = tfidf().fit(df["norm"][train], y[train]).predict(df["norm"][test])
    published["tfidf_lr"] = score(y[test], pred)
    far = nearest < 0.6
    published["tfidf_lr_without_near_duplicates"] = score(y[test][far], pred[far])

    groups = duplicate_groups(df["norm"])
    oof = np.zeros(len(df), dtype=int)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for tr, te in folds.split(df["norm"], y, groups):
        oof[te] = tfidf().fit(df["norm"].iloc[tr], y[tr]).predict(df["norm"].iloc[te])
    grouped = {"groups": int(groups.max() + 1), "tfidf_lr": score(y, oof),
               "regex": score(y, regex_baseline.predict(df["text"]))}
    for script, idx in df.groupby("script").indices.items():
        grouped[f"tfidf_lr/{script}"] = score(y[idx], oof[idx])

    out = {"audit": audit, "published_test_split": published, "grouped_5fold": grouped}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baselines.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
