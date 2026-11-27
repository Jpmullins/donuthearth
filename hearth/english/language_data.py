"""Prepare a raw-byte reading and conversation corpus for a fresh language learner."""

from __future__ import annotations

import argparse
from hashlib import blake2b
import json
from pathlib import Path

import pyarrow.parquet as pq


DIALOGUE_SETS = {"everyday-conversations", "smol-constraints", "smol-summarize", "smol-rewrite"}


def reading(paths):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
            yield from batch.column(0).to_pylist()


def dialogues(paths):
    roles = {"user": "Partner", "assistant": "Reply"}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["source", "messages"]):
            for source, turns in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                if source in DIALOGUE_SETS:
                    exchange = [f"{roles[turn['role']]}: {turn['content'].strip()}" for turn in turns
                                if turn["role"] in roles and turn["content"].strip()]
                    if len(exchange) >= 2:
                        yield "\n".join(exchange)


def partition(directory: Path, name: str, documents, limit: int):
    total = {"train": [0, 0], "held_out": [0, 0]}
    with (directory / f"{name}-train.bytes").open("wb") as train, (directory / f"{name}-held_out.bytes").open("wb") as held:
        for document in documents:
            data = document.strip().encode("utf-8")
            if len(data) < 64:
                continue
            # Identical documents always land in the same partition.
            key = int.from_bytes(blake2b(data, digest_size=8).digest(), "big")
            part = "held_out" if key % 80 == 0 else "train"
            (held if part == "held_out" else train).write(data + b"\n\n")
            size = total[part]
            size[0] += 1
            size[1] += len(data) + 2
            if limit and total["train"][1] >= limit:
                break
    return {part: {"documents": counts[0], "bytes": counts[1]} for part, counts in total.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reading", type=Path, nargs="+", required=True)
    parser.add_argument("--dialogue", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reading-bytes", type=int, default=360_000_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {"reading": partition(args.out, "reading", reading(args.reading), args.reading_bytes),
              "conversation": partition(args.out, "conversation", dialogues(args.dialogue), 0)}
    (args.out / "corpus.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts, flush=True)


if __name__ == "__main__":
    main()
