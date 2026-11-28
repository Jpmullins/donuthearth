"""Compare sound-to-scene objectives on time-separated recordings from one Hearth life."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import json
from math import dist
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .minecraft_grounding import (
    Encounter, SceneSound, alignment_loss, ambiguous_pairs, encode_scene_sound, match_scores, read_encounter,
)
from .minecraft_mind import Senses
from .minecraft_phrases import HOLDOUT_GAP
from .minecraft_residents import words_in
from .minecraft_review import diagnostic_windows, outside_diagnostics
from .minecraft_voice import Mouth, restore


def encoders(run: Path, device: torch.device) -> tuple[torch.nn.Module, Mouth, dict]:
    checkpoint = torch.load(run / "ember.pt", map_location="cpu", mmap=True, weights_only=True)
    eye = Senses(checkpoint["architecture"]["width"]).light
    eye.load_state_dict({name.removeprefix("light."): value for name, value in checkpoint["target"].items()
                         if name.startswith("light.")})
    mouth, practice = restore(run / "voice-mixed/mouth.pt", device)
    return eye.to(device).eval(), mouth.eval(), {"vision_frames": checkpoint.get("frames"),
                                               "mouth_updates": practice.get("steps")}


@torch.no_grad()
def encode_archive(eye, mouth, device, episodes: list[Encounter], *, detail: bool = False) -> tuple[torch.Tensor, ...]:
    chunks = [encode_scene_sound(episodes[start:start + 24], eye, mouth, device, include_listening=True,
                                 preserve_detail=detail)
              for start in range(0, len(episodes), 24)]
    lengths = [max(chunk[i].size(1) for chunk in chunks) for i in range(4)]
    return tuple(torch.cat([F.pad(values, (0, 0, 0, length - values.size(1))) if values.ndim == 3
                            else F.pad(values, (0, length - values.size(1))) for values in column])
                 for length, column in zip(lengths, zip(*chunks, strict=True), strict=True))


def grounded_pairs(path: Path, episodes: list[Encounter], held: list[int]) -> list[tuple[int, int]]:
    """Use observer annotations only to score recorded encounters after fitting."""
    windows = diagnostic_windows(path.parent)
    with path.open() as stream:
        events = [json.loads(line) for line in stream if line.endswith("\n")]
    labels = {(event["who"], event["tick"]): event["content"] for event in events
              if event["kind"] in ("showed", "showed display", "hand reference")}
    indexed = sorted((episodes[index].hearing_window[0], index) for index in held
                     if episodes[index].hearing_window is not None)
    onsets = [onset for onset, _ in indexed]
    named = []
    for event in events:
        if event["kind"] != "speech" or event.get("ear") is None or not outside_diagnostics(event, windows):
            continue
        when = event["tick"]
        name = labels.get((event["who"], when))
        if not name or not words_in(name, event["content"]):
            continue
        first, last = bisect_left(onsets, when - 1), bisect_right(onsets, when + 7)
        if first < last:
            _, index = min(indexed[first:last], key=lambda item: abs(item[0] - when))
            named.append((index, event, name))
    used = set()
    pairs = []
    for cursor in range(len(named) - 1, -1, -1):
        index, event, name = named[cursor]
        if index in used:
            continue
        candidates = [(other, prior) for other, prior, alternative in named[:cursor]
                      if other not in used and other != index and event["who"] == prior["who"]
                      and 0 < event["tick"] - prior["tick"] <= 10_000
                      and dist(event["origin"], prior["origin"]) <= 12
                      and dist(event["ear"][:3], prior["ear"][:3]) <= 12
                      and not words_in(name, alternative) and not words_in(alternative, name)]
        if candidates:
            other, _ = min(candidates, key=lambda item: dist(event["origin"], item[1]["origin"]))
            pairs.append((index, other))
            used.update((index, other))
    return pairs


def train(model, samples, features, neutral):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for indexes in samples:
        loss = alignment_loss(model(*(column[indexes] for column in features)), neutral[indexes[:, None], indexes])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()


def nearby_batches(baseline: np.ndarray, past: list[int], episodes: list[Encounter], seed: int) -> np.ndarray:
    """Use neighboring sensory encounters as distractors in half of the original batches."""
    rng = np.random.default_rng(seed)
    result = baseline.copy()
    for step in range(0, len(result), 2):
        groups = [past[start:start + 4] for start in range(int(rng.integers(4)), len(past) - 3, 4)
                  if episodes[past[start + 3]].onset - episodes[past[start]].onset <= 1200]
        if len(groups) >= 4:
            result[step] = np.asarray(groups)[rng.choice(len(groups), 4, replace=False)].flatten()
    return result


@torch.no_grad()
def evaluate(model, groups, pairs, features, neutral):
    model.eval()
    metrics = [match_scores(model(*(column[indexes] for column in features)), neutral[indexes[:, None], indexes])
               for indexes in groups]
    totals = {key: sum(group[key] for group in metrics)
              for key in ("held", "scene_to_sound", "sound_to_scene", "chance_hits")}
    margins = []
    for pair in pairs:
        left, right = pair
        if neutral[left, right]:
            continue
        indexes = torch.tensor(pair, device=features[0].device)
        scores = model(*(column[indexes] for column in features))
        margins.append(float(scores.diag().mean() - scores.flip(1).diag().mean()))
    return {"retrieval": totals, "spoken_object_pairs": {
        "tested": len(margins), "correct": sum(score > 0 for score in margins), "ties": sum(score == 0 for score in margins),
        "median_margin": float(np.median(margins)) if margins else None,
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, nargs="+", default=[241, 318, 427])
    parser.add_argument("--recordings", type=int, help="Limit to this many earliest recordings to repeat an earlier split")
    variant_options = parser.add_mutually_exclusive_group()
    variant_options.add_argument("--nearby", action="store_true",
                                 help="Compare uniform and nearby sampling with the same model")
    variant_options.add_argument("--detail", action="store_true",
                                 help="Compare coarse visual regions with regions retaining earlier visual features")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    paths = sorted((args.run / "voice-mixed/scenes").glob("*.npz"))
    if args.recordings is not None:
        paths = paths[:args.recordings]
    episodes = sorted(map(read_encounter, paths), key=lambda event: (event.onset, event.finished))
    if len(episodes) < 128 or args.steps < 1:
        parser.error("At least 128 recordings and a positive step count are needed.")
    boundary = int(len(episodes) * 0.70)
    cutoff = episodes[boundary].onset
    past = [index for index, episode in enumerate(episodes[:boundary]) if episode.finished < cutoff - HOLDOUT_GAP]
    held = list(range(boundary, len(episodes)))
    eye, mouth, encoder_history = encoders(args.run, device)
    width = mouth.start.size(-1)
    features = encode_archive(eye, mouth, device, episodes, detail=args.detail)
    baseline_features = (features[0][..., :64], *features[1:])
    neutral = ambiguous_pairs(episodes, torch.device("cpu")).to(device)
    pairs = grounded_pairs(args.events, episodes, held)
    order = np.random.default_rng(19).permutation(held)
    groups = [torch.as_tensor(order[start:start + 16], device=device) for start in range(0, len(order), 16)
              if len(order[start:start + 16]) >= 4]
    result = {"recordings": len(episodes), "cutoff": cutoff, "training_recordings": len(past), "held_recordings": len(held),
              "encoder_history": encoder_history, "steps_per_run": args.steps, "runs": []}
    for seed in args.seed:
        rng = np.random.default_rng(seed)
        samples = np.stack([rng.choice(past, 16, replace=False) for _ in range(args.steps)])
        torch.manual_seed(seed)
        mean = SceneSound(width).to(device)
        visual_width = features[0].size(-1)
        variant = SceneSound(width, focus_on_spans=not (args.nearby or args.detail), visual_width=visual_width).to(device)
        initial = mean.state_dict()
        if args.detail:
            initial["vision.0.weight"] = F.pad(initial["vision.0.weight"], (0, visual_width - 64))
        variant.load_state_dict(initial)
        variant_name = "visual_detail" if args.detail else "nearby_recordings" if args.nearby else "short_spans"
        variant_samples = nearby_batches(samples, past, episodes, seed) if args.nearby else samples
        for label, model, batches, inputs in (("utterance_mean", mean, samples, baseline_features),
                                               (variant_name, variant, variant_samples, features)):
            train(model, torch.as_tensor(batches, device=device), inputs, neutral)
            measured = {"seed": seed, "model": label, **evaluate(model, groups, pairs, inputs, neutral)}
            result["runs"].append(measured)
            print(json.dumps(measured), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "runs"}))


if __name__ == "__main__":
    main()
