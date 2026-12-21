"""Type a message and see what the saved detector says."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "models" / "MARBERTv2"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()

print("Type a message, or press Enter on an empty line to quit.")
while text := input("> ").strip():
    with torch.no_grad():
        enc = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        p = model(**enc).logits.softmax(-1)[0, 1].item()
    print(f"{'MALICIOUS' if p >= 0.5 else 'safe'}  (malicious score {p:.2f})")
