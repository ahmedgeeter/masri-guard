"""Scores shared by every experiment."""
from sklearn.metrics import confusion_matrix, f1_score


def score(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
        "recall": round(float(tp / max(tp + fn, 1)), 3),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 3),
    }
