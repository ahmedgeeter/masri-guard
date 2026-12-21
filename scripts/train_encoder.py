"""Fine-tune an encoder with the same two evaluations as the baselines.

Hyperparameters are fixed in advance and are not tuned on any evaluation data.
Writes results/encoder_<model>.json after every seed, so a stopped run keeps its results.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

# Optional Hub kernels add network calls mid-run, which can hit rate limits.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from masri_guard.data import duplicate_groups, load
from masri_guard.metrics import score

ROOT = Path(__file__).resolve().parents[1]
FOLD_SEED = 13  # same folds as audit_and_baselines.py
REVISIONS = {
    "UBC-NLP/MARBERTv2": "fe88db9db8ccdb0c4e1627495f405c44a5f89066",
    "FacebookAI/xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(tokenizer, texts, order, args, device):
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=args.max_length,
                        padding=True, return_tensors="pt")
        yield idx, enc.to(device)


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def fit(tokenizer, texts, y, args, seed, device):
    seed_everything(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), num_labels=2, dtype=torch.float32
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * -(-len(texts) // args.batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    model.train()
    for _ in range(args.epochs):
        for idx, enc in batches(tokenizer, texts, np.random.permutation(len(texts)), args, device):
            with autocast(device):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(y[idx], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return model


@torch.no_grad()
def predict(model, tokenizer, texts, args, device):
    model.eval()
    out = np.zeros(len(texts), dtype=int)
    for idx, enc in batches(tokenizer, texts, np.arange(len(texts)), args, device):
        with autocast(device):
            out[idx] = model(**enc).logits.argmax(-1).cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="UBC-NLP/MARBERTv2")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--limit", type=int, help="use a random subset, for smoke tests only")
    p.add_argument("--save-model", action="store_true", help="save the first seed trained on train + validation")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load(ROOT / "data" / "raw")
    if args.limit:
        df = df.sample(args.limit, random_state=0).reset_index(drop=True)
    texts = df["text"].astype(str).to_numpy()
    y = df["label"].to_numpy()
    test = (df["split"] == "test").to_numpy()
    groups = duplicate_groups(df["norm"])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=FOLD_SEED).split(texts, y, groups))
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISIONS.get(args.model))

    name = args.model.split("/")[-1] + ("_smoke" if args.limit else "")
    out = {
        "config": vars(args) | {"revision": REVISIONS.get(args.model)},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "seeds": {},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / f"encoder_{name}.json"
    for seed in args.seeds:
        start = time.time()
        model = fit(tokenizer, texts[~test], y[~test], args, seed, device)
        published = score(y[test], predict(model, tokenizer, texts[test], args, device))
        if args.save_model and seed == args.seeds[0]:
            model.save_pretrained(ROOT / "models" / name)
            tokenizer.save_pretrained(ROOT / "models" / name)
        oof = np.zeros(len(y), dtype=int)
        for k, (tr, te) in enumerate(folds):
            del model
            model = fit(tokenizer, texts[tr], y[tr], args, seed, device)
            oof[te] = predict(model, tokenizer, texts[te], args, device)
            print(f"seed {seed} fold {k + 1}/5 done, {time.time() - start:.0f}s", flush=True)
        grouped = {"all": score(y, oof)}
        for script, idx in df.groupby("script").indices.items():
            grouped[script] = score(y[idx], oof[idx])
        out["seeds"][str(seed)] = {
            "published_test_split": published,
            "grouped_5fold": grouped,
            "seconds": round(time.time() - start),
            "oof_predictions": oof.tolist(),
        }
        path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"seed": seed, "published": published, "grouped": grouped["all"]}), flush=True)


if __name__ == "__main__":
    main()
