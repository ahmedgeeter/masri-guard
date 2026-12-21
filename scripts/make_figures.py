"""Draw the README results chart from the files in results/."""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def main():
    base = read("baselines.json")
    seeds = read("encoder_MARBERTv2.json")["seeds"].values()
    splits = [("published_test_split", "Published split (n=233)"), ("grouped_5fold", "Grouped 5-fold (n=2,321)")]
    tfidf = [base["published_test_split"]["tfidf_lr"], base["grouped_5fold"]["tfidf_lr"]]
    runs = [[s["published_test_split"] for s in seeds], [s["grouped_5fold"]["all"] for s in seeds]]
    metrics = [("macro_f1", "Macro-F1 (higher is better)"), ("recall", "Recall (higher is better)"),
               ("false_positive_rate", "False-positive rate (lower is better)")]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = range(len(splits))
    for ax, (key, title) in zip(axes, metrics):
        means = [mean(r[key] for r in group) for group in runs]
        spread = [[m - min(r[key] for r in g) for m, g in zip(means, runs)],
                  [max(r[key] for r in g) - m for m, g in zip(means, runs)]]
        for offset, values, label, color, err in (
            (-0.19, [t[key] for t in tfidf], "TF-IDF + logistic regression", "#9aa5b1", None),
            (0.19, means, "MARBERTv2, mean of 3 seeds", "#1f6feb", spread),
        ):
            bars = ax.bar([i + offset for i in x], values, 0.36, label=label, color=color, yerr=err, capsize=4)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(list(x), [s[1] for s in splits], fontsize=8.5)
        ax.set_ylim(0, 0.34 if key == "false_positive_rate" else 1.1)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "results.png", dpi=180)


if __name__ == "__main__":
    main()
