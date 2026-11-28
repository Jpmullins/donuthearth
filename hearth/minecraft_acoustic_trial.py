"""Compare acoustic prediction with and without correcting for Hearth's hearing buffer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .minecraft_ember import experiences, tensors
from .minecraft_mind import CUE_SAMPLES, HEARING_DELAY, MODALITIES, AcousticOutcome, Ember, Senses


class AcousticCorrection(nn.Module):
    """Learn a restrained correction to a prediction made from past experience alone."""

    def __init__(self, width):
        super().__init__()
        hidden = 96
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.baseline = nn.Linear(hidden, width)
        self.sound = nn.Sequential(nn.LayerNorm(CUE_SAMPLES * width), nn.Linear(CUE_SAMPLES * width, hidden), nn.GELU())
        self.correct = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, past, actual, foil, wanted):
        context = self.context(past)
        baseline = self.baseline(context)
        sound = self.sound(torch.stack((actual, foil), dim=1))
        joined = torch.cat((context.detach()[:, None].expand_as(sound), sound), dim=-1)
        correction = 0.25 * self.correct(joined).tanh()
        heard = baseline.detach()[:, None] + correction
        return torch.cat(((heard - wanted[:, None]).square().mean(-1),
                          (baseline - wanted).square().mean(-1, keepdim=True)), dim=-1)

    @staticmethod
    def loss(errors):
        matched, swapped, silent = errors.unbind(-1)
        return matched.mean() + silent.mean() + 0.2 * F.relu(0.01 + matched - swapped).mean()


@torch.no_grad()
def encode(windows, mind, target, device):
    pairs = {0: [], HEARING_DELAY: []}
    for first in range(0, len(windows), 8):
        batch = tensors(windows[first:first + 8], device)
        data = tuple(batch[key] for key in MODALITIES)
        seen = mind.senses(*data)
        memory = mind.remember(mind.events(seen, batch["previous"], batch["printed"]))
        visual = target.light(batch["light"].flatten(0, 1).float() / 255).unflatten(0, seen.shape[:2])
        audible = batch["air"].flatten(2).any(-1)
        for delay, examples in pairs.items():
            sample = AcousticOutcome.examples(memory, seen[:, :, 2], visual, audible, batch["tick"],
                                              delay_ticks=delay)
            if sample is not None:
                examples.append(sample)
    if not all(pairs.values()):
        raise ValueError("Both clocks need audible examples in this time range")
    return {delay: tuple(torch.cat(column) for column in zip(*examples, strict=True))
            for delay, examples in pairs.items()}


def fit(head, width, train, device, seed, steps):
    torch.manual_seed(seed)
    model = head(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(steps):
        indexes = torch.randperm(len(train[0]), device=device)[:48]
        errors = model(*(column[indexes] for column in train))
        optimizer.zero_grad(set_to_none=True)
        model.loss(errors).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def score(model, held):
    matched, swapped, silent = model(*held).unbind(-1)
    return {"pairs": len(matched), "matched_error": float(matched.mean()),
            "swapped_error": float(swapped.mean()), "silent_error": float(silent.mean()),
            "matched_beats_swap": int((matched < swapped).sum()),
            "matched_beats_silence": int((matched < silent).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seeds", type=int, nargs="+", default=[241, 318, 427])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    saved = torch.load(args.run / "ember.pt", map_location="cpu", mmap=True, weights_only=True)
    mind = Ember(**saved["architecture"]).eval()
    mind.load_state_dict(saved["weights"])
    target = Senses(mind.width).eval()
    target.load_state_dict(saved["target"])
    mind, target = mind.to(device), target.to(device)
    context = mind.context
    records = list(experiences(args.run, saved["frames"]))
    windows = [records[first:first + context] for first in range(0, len(records) - context + 1, context)
               if records[first].segment == records[first + context - 1].segment]
    if len(windows) < 32:
        parser.error("At least 32 continuous camera windows are needed")
    split = 3 * len(windows) // 4
    train = encode(windows[:split], mind, target, device)
    held = encode(windows[split:], mind, target, device)
    result = {"checkpoint_frames": saved["frames"], "ear_buffer_ticks": HEARING_DELAY, "steps": args.steps,
              "encoder_saw_held_period": True, "train_before_tick": windows[split][0].tick,
              "training_pairs": {delay: len(examples[0]) for delay, examples in train.items()}, "runs": []}
    comparisons = ((AcousticOutcome, 0), (AcousticOutcome, HEARING_DELAY), (AcousticCorrection, HEARING_DELAY))
    for seed in args.seeds:
        for head, delay in comparisons:
            model = fit(head, mind.width, train[delay], device, seed, args.steps)
            trial = {"seed": seed, "head": head.__name__, "training_offset": delay, "held_at_delivery": score(model, held[0]),
                     "held_at_sound_time": score(model, held[HEARING_DELAY])}
            result["runs"].append(trial)
            print(json.dumps(trial), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
