"""A small window for trying the detector. Consoles draw Arabic reversed, Tk on Windows does not."""
import tkinter as tk
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def check(_event=None):
        text = entry.get().strip()
        if not text:
            return
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
            p = model(**enc).logits.softmax(-1)[0, 1].item()
        bad = p >= 0.5
        result.config(text=f"{'MALICIOUS' if bad else 'safe'}   {p:.2f}", fg="#c62828" if bad else "#2e7d32")

    root = tk.Tk()
    root.title("masri-guard")
    entry = tk.Entry(root, width=50, font=("Segoe UI", 16), justify="right")
    entry.pack(padx=20, pady=(20, 10))
    entry.bind("<Return>", check)
    entry.focus()
    tk.Button(root, text="Check", font=("Segoe UI", 12), command=check).pack()
    result = tk.Label(root, font=("Segoe UI", 20, "bold"))
    result.pack(padx=20, pady=20)
    root.mainloop()


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "models" / "MARBERTv2")
