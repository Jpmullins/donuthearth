"""Train and test Ember's microphone-to-byte model from random weights."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .town_hearing import BLANK, TownEar, decode
from .town_hearing_data import QUANTIZATION


class Recordings:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            self.signal = source["signal"]
            self.lengths = source["lengths"]
            self.speech = source["speech"]
            self.sizes = source["speech_lengths"]
            self.questions = source["questions"]
            self.town = source["town"]
            self.voices = source["voices"]
        self.signal_at = np.r_[0, self.lengths.cumsum()]
        self.words_at = np.r_[0, self.sizes.cumsum()]
        self.buckets = [ids for ids in np.array_split(np.argsort(self.lengths), 16) if len(ids)]

    def labels(self, ids):
        return [self.speech[self.words_at[i]:self.words_at[i + 1]] for i in ids]

    def batch(self, ids, device, rng=None):
        lengths = self.lengths[ids]
        frames = np.zeros((len(ids), int(lengths.max()), self.signal.shape[-1]), dtype=np.float32)
        for index, i in enumerate(ids):
            frames[index, :lengths[index]] = self.signal[self.signal_at[i]:self.signal_at[i+1]]
        frames /= QUANTIZATION
        if rng is not None:
            frames *= rng.uniform(0.75, 1.2, (len(ids), 1, 1)).astype(np.float32)
            band = int(rng.integers(frames.shape[-1]))
            frames[:, :, band] *= 0.7
        result = (frames, lengths.astype(np.int64), np.concatenate(self.labels(ids)).astype(np.int64),
                  self.sizes[ids].astype(np.int64), self.questions[ids].astype(np.float32))
        return [torch.from_numpy(data).to(device) for data in result]


def edit_distance(left, right):
    prior = list(range(len(right) + 1))
    for i, token in enumerate(left, 1):
        next_row = [i]
        for j, truth in enumerate(right, 1):
            next_row.append(min(prior[j] + 1, next_row[-1] + 1, prior[j - 1] + (token != truth)))
        prior = next_row
    return prior[-1]


@torch.inference_mode()
def assess(model, recordings, device, batch, output=None):
    model.eval()
    totals = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    examples = []
    for ids in np.array_split(np.argsort(recordings.lengths), math.ceil(len(recordings.lengths) / batch)):
        frames, lengths, _, _, wants_reply = recordings.batch(ids, device)
        bytes_, turn = model(frames, lengths)
        choices = bytes_.argmax(-1).cpu().numpy()
        invitation = turn.sigmoid().cpu().numpy()
        labels = wants_reply.cpu().numpy()
        for offset, row in enumerate(ids):
            gold = recordings.labels([row])[0].tobytes()
            made = decode(choices[offset, :recordings.lengths[row]])
            score = float(invitation[offset])
            guess = score >= 0.67
            stats = [edit_distance(made, gold), len(gold), edit_distance(made.split(), gold.split()),
                     len(gold.split()), int(made == gold), int(labels[offset] and guess),
                     int(labels[offset]), int(not labels[offset] and guess)]
            origin = "town" if recordings.town[row] else "public"
            totals[origin] += stats
            totals[f"{origin}:{recordings.voices[row]}"] += stats
            if output is not None:
                examples.append({"intended": gold.decode(), "heard": made.decode(errors="replace"),
                                 "invitation": round(score, 4), "addressed": bool(labels[offset]), "source": origin,
                                 "voice": str(recordings.voices[row])})
    if output is not None:
        output.write_text(json.dumps(examples, indent=2) + "\n")
    counts = {name: int(sum(key.startswith(name + ":") for key in totals)) for name in ("town", "public")}
    report = {name: {"character_error": round(int(stats[0]) / int(stats[1]), 4),
                     "word_error": round(int(stats[2]) / int(stats[3]), 4), "exact": int(stats[4]),
                     "detected": int(stats[5]), "invitations": int(stats[6]), "false_invitations": int(stats[7])}
              for name, stats in totals.items() if counts.get(name.split(":")[0], 0)}
    model.train()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=144)
    parser.add_argument("--save-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=762001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.width, args.save_every) < 1 or args.width % 2:
        parser.error("Training needs positive sizes and an even model width")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    training = Recordings(args.data / "train.npz")
    held = Recordings(args.data / "held.npz")
    model = TownEar(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.015, fused=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "hearing.pt"
    start_update = 0
    best = float("inf")
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["random"]
        start_update = saved["updates"]
        best = saved["best"]
        del saved
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(training.lengths):,} lessons, "
          f"{len(held.lengths):,} held-out recordings, {device}", flush=True)
    since = monotonic()
    running = 0
    for step in range(start_update + 1, args.steps + 1):
        bucket = training.buckets[int(rng.integers(len(training.buckets)))]
        ids = rng.choice(bucket, size=args.batch, replace=len(bucket) < args.batch)
        signal, lengths, speech, sizes, wants_reply = training.batch(ids, device, rng)
        prediction, invitation = model(signal, lengths)
        spelling = F.ctc_loss(prediction.log_softmax(-1).transpose(0, 1), speech, lengths, sizes,
                              blank=BLANK, zero_infinity=True)
        loss = spelling + 0.26 * F.binary_cross_entropy_with_logits(invitation, wants_reply)
        left = 0.2 + 0.8 * (1 + math.cos(math.pi * step / args.steps)) / 2
        optimizer.param_groups[0]["lr"] = 0.0012 * min(step / 120, 1) * left
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()
        running += float(loss.detach())
        if step % 100 == 0:
            print(f"{step}: {running/100:.3f} training loss, {monotonic()-since:.1f}s", flush=True)
            running = 0
        if step % args.save_every and step != args.steps:
            continue
        report = assess(model, held, device, args.batch, args.out / "held-examples.json")
        score = (report["town"]["word_error"] + report["public"]["word_error"]) / 2
        improved = score < best
        best = min(best, score)
        summary = {"updates": step, **report}
        with (args.out / "progress.jsonl").open("a") as log:
            log.write(json.dumps(summary) + "\n")
        print(json.dumps({"updates": step, "town": report["town"], "public": report["public"]}), flush=True)
        model_state = {"format": "hearth-town-hearing-v1", "width": model.width,
                       "weights": model.state_dict(), "updates": step}
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({**model_state, "optimizer": optimizer.state_dict(), "random": rng.bit_generator.state, "best": best},
                   temporary)
        temporary.replace(checkpoint)
        if improved:
            temporary = args.out / "best.tmp"
            torch.save(model_state, temporary)
            temporary.replace(args.out / "best.pt")
            (args.out / "best.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
