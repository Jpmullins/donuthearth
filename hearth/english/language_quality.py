"""Evaluate English acceptability on independent minimal pairs without teacher hints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .language import Language, Shape


@torch.inference_mode()
def probabilities(model, sentences, device):
    text = [b"\n" + phrase.encode() for phrase in sentences]
    length = max(len(line) for line in text)
    if length > model.shape.context + 1:
        raise ValueError("An evaluation example exceeds the model context")
    raw = torch.tensor([list(line.ljust(length, b"\0")) for line in text], device=device)
    active = torch.arange(length - 1, device=device)[None] < torch.tensor([len(line) - 1 for line in text], device=device)[:, None]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(raw[:, :-1])
    logp = logits.float().log_softmax(-1).gather(-1, raw[:, 1:, None]).squeeze(-1)
    return (logp * active).sum(1).cpu().tolist()


def evaluate(paths, model, device, examples):
    choices = []
    for path in paths:
        material = [json.loads(line) for line in path.read_text().splitlines() if line]
        selection = np.random.default_rng(2913).choice(len(material), min(len(material), examples), replace=False)
        choices.extend(material[i] for i in selection)
    choices.sort(key=lambda e: max(len(e["sentence_good"].encode()), len(e["sentence_bad"].encode())))
    results = defaultdict(lambda: [0, 0])
    equal_bytes = [0, 0]
    for offset in range(0, len(choices), 72):
        rows = choices[offset:offset + 72]
        sentences = [sentence for row in rows for sentence in (row["sentence_good"], row["sentence_bad"])]
        scores = probabilities(model, sentences, device)
        for i, row in enumerate(rows):
            left, right = scores[2 * i:2 * i + 2]
            correct = 1 if left > right else 0.5 if left == right else 0
            category = results[row["UID"]]
            category[0] += correct
            category[1] += 1
            if len(row["sentence_good"].encode()) == len(row["sentence_bad"].encode()):
                equal_bytes[0] += correct
                equal_bytes[1] += 1
    return {"pairs": len(choices), "correct": sum(pair[0] for pair in results.values()), "equal_byte_pairs": equal_bytes,
            "categories": {category: values for category, values in sorted(results.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=180)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = sorted(args.data.glob("*.jsonl"))
    if not paths or args.per_category < 1:
        parser.error("Supply BLiMP JSONL files and a positive sample size")
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Language(Shape(**saved["shape"])).eval().to(device)
    model.load_state_dict(saved["weights"])
    report = {"updates": saved["updates"], "training_bytes": saved["training_bytes"],
              **evaluate(paths, model, device, args.per_category)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "categories"}, flush=True)


if __name__ == "__main__":
    main()
