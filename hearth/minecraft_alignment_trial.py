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
    Encounter, SceneSound, alignment_loss, encode_scene_sound, match_scores, read_encounter, recording_relationships,
)
from .minecraft_mind import Senses
from .minecraft_phrases import HOLDOUT_GAP
from .minecraft_residents import words_in
from .minecraft_review import diagnostic_windows, outside_diagnostics
from .minecraft_voice import Mouth, contour_match, restore


def encoders(run: Path, device: torch.device) -> tuple[torch.nn.Module, Mouth, dict]:
    checkpoint = torch.load(run / "ember.pt", map_location="cpu", mmap=True, weights_only=True)
    eye = Senses(checkpoint["architecture"]["width"]).light
    eye.load_state_dict({name.removeprefix("light."): value for name, value in checkpoint["target"].items()
                         if name.startswith("light.")})
    mouth, practice = restore(run / "voice-mixed/mouth.pt", device)
    return eye.to(device).eval(), mouth.eval(), {"vision_frames": checkpoint.get("frames"),
                                               "mouth_updates": practice.get("steps")}


@torch.no_grad()
def encode_archive(eye, mouth, device, episodes: list[Encounter], *, detail: bool = False,
                   focus_on_change: bool = False) -> tuple[torch.Tensor, ...]:
    chunks = [encode_scene_sound(episodes[start:start + 24], eye, mouth, device, include_listening=True,
                                 preserve_detail=detail, focus_on_change=focus_on_change)
              for start in range(0, len(episodes), 24)]
    lengths = [max(chunk[i].size(1) for chunk in chunks) for i in range(4)]
    return tuple(torch.cat([F.pad(values, (0, 0, 0, length - values.size(1))) if values.ndim == 3
                            else F.pad(values, (0, length - values.size(1))) for values in column])
                 for length, column in zip(lengths, zip(*chunks, strict=True), strict=True))


def prepared_durations(path: Path) -> dict[str, int]:
    recordings = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                turn = json.loads(line)
            except ValueError:
                continue
            for clip, duration in (("audio", "speech_ticks"), ("received_audio", "received_ticks"),
                                   ("invitation_audio", "invitation_ticks")):
                if turn.get(clip) and turn.get(duration):
                    recordings[turn[clip]] = turn[duration]
    return recordings


def observed_speech_spans(path: Path) -> dict[str, tuple[int, int]]:
    spans = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                    spans[entry["voice"]] = tuple(entry["audible_ticks"])
                except (ValueError, KeyError):
                    continue
    return spans


def observed_names(path: Path, episodes: list[Encounter], held: list[int], durations: dict[str, int] | None = None
                   ) -> list[tuple[int, dict, str]]:
    """Link observer annotations to the physical onset of held-out sensory recordings."""
    windows = diagnostic_windows(path.parent)
    with path.open() as stream:
        events = [json.loads(line) for line in stream if line.endswith("\n")]
    labels = {(event["who"], event["tick"]): event["content"] for event in events
              if event["kind"] in ("showed", "showed display", "hand reference", "neighbor hand reference")}
    indexed = sorted((episodes[index].hearing_window[0], index) for index in held
                     if episodes[index].hearing_window is not None)
    onsets = [onset for onset, _ in indexed]
    spans = observed_speech_spans(path.with_name("speech-audio.jsonl")) if durations is not None else {}
    named = []
    for event in events:
        if event["kind"] != "speech" or event.get("ear") is None or not outside_diagnostics(event, windows):
            continue
        when = event["tick"]
        name = labels.get((event["who"], when))
        if not name or not words_in(name, event["content"]):
            continue
        first, last = bisect_left(onsets, when - 1), bisect_right(onsets, when + 7)
        clips = indexed[first:last]
        if durations is not None:
            if not words_in(event["content"], name):
                continue
            voice = event.get("voice")
            if voice in spans:
                start, stop = spans[voice]
                clips = [(onset, index) for onset, index in clips if when + start - 2 <= onset <= when + start + 2
                         and when + stop - 2 <= episodes[index].hearing_window[1] <= when + stop + 4]
            elif duration := durations.get(voice):
                clips = [(onset, index) for onset, index in clips if onset <= when + 4
                         and when + max(duration - 5, 0.75 * duration) <= episodes[index].hearing_window[1] + 1
                         <= when + duration + 4]
            else:
                continue
        if clips:
            _, index = min(clips, key=lambda item: abs(item[0] - when))
            named.append((index, event, name.casefold()))
    return list({index: (index, event, name) for index, event, name in named}.values())


def grounded_pairs(named: list[tuple[int, dict, str]]) -> list[tuple[int, int]]:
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


def transfer_pairs(named: list[tuple[int, dict, str]], pairs: list[tuple[int, int]], *,
                   cross_speaker: bool = False) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Swap in separate clips, keeping both alternatives in the same voice."""
    labels = {index: (event, name) for index, event, name in named}
    result = []
    for left, right in pairs:
        anchors = (labels[left][0]["tick"], labels[right][0]["tick"])
        choices = []
        for scene in (left, right):
            heard_here, target = labels[scene]
            nearest = {}
            for index, heard, name in named:
                speaker = heard["who"]
                if (name != target or (speaker != heard_here["who"]) != cross_speaker
                        or any(abs(heard["tick"] - anchor) < 240 for anchor in anchors)):
                    continue
                candidate = (abs(heard["tick"] - heard_here["tick"]), index)
                if speaker not in nearest or candidate < nearest[speaker]:
                    nearest[speaker] = candidate
            choices.append(nearest)
        first, second = choices
        common = first.keys() & second.keys()
        if common:
            speaker = min(common, key=lambda voice: (first[voice][0] + second[voice][0], voice))
            result.append(((left, right), (first[speaker][1], second[speaker][1])))
    return result


def train(model, samples, features, neutral, recurrent=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for indexes in samples:
        pairs = indexes[:, None], indexes
        loss = alignment_loss(model(*(column[indexes] for column in features)), neutral[pairs],
                              recurrent[pairs] if recurrent is not None else None)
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


def recurrence_batches(baseline: np.ndarray, candidates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = baseline.copy()
    for row in result:
        pair = candidates[rng.integers(len(candidates))]
        # Include an actual recurrence in both models' minibatches.
        shuffled = np.concatenate((pair, row[~np.isin(row, pair)]))
        row[:] = shuffled[:len(row)]
    return result


def decision_totals(margins):
    return {"tested": len(margins), "correct": sum(score > 0 for score in margins),
            "ties": sum(score == 0 for score in margins),
            "median_margin": float(np.median(margins)) if margins else None}


@torch.no_grad()
def sensory_transfer(episodes, features, transfers, neutral):
    """Measure whether repeated encounters are distinguishable in either channel alone."""
    regions, _, _, visible = features
    appearances = F.normalize((regions * visible[..., None]).sum(1), dim=1).cpu()
    acoustic, visual, isolated = [], [], []
    for scenes, voices in transfers:
        if neutral[voices[0], voices[1]]:
            continue
        tracks = []
        for index in (*scenes, *voices):
            episode = episodes[index]
            tracks.append(torch.from_numpy(episode.full_sound if episode.full_sound is not None else episode.sound).float())
        left, right, first, second = tracks
        sound_margin = (contour_match(left, first) + contour_match(right, second)
                        - contour_match(left, second) - contour_match(right, first)) / 2
        acoustic.append(sound_margin)
        if all(track.size(-1) <= 200 for track in tracks):
            isolated.append(sound_margin)
        a, b = appearances[list(scenes)]
        c, d = appearances[list(voices)]
        visual.append(float((a - b).dot(c - d)) / 2)
    return {"acoustic_contour": decision_totals(acoustic), "short_acoustic_contour": decision_totals(isolated),
            "pooled_vision": decision_totals(visual)}


@torch.no_grad()
def evaluate(model, groups, pairs, transfers, cross_speaker, features, neutral):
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
    result = {"retrieval": totals, "spoken_object_pairs": decision_totals(margins)}
    regions, sounds, audible, visible = features
    for label, rehearsals in (("spoken_object_transfer", transfers), ("spoken_object_cross_speaker", cross_speaker)):
        transfer_margins = []
        for scenes, voices in rehearsals:
            sight = torch.tensor(scenes, device=regions.device)
            heard = torch.tensor(voices, device=regions.device)
            if neutral[heard[0], heard[1]]:
                continue
            scores = model(regions[sight], sounds[heard], audible[heard], visible[sight])
            transfer_margins.append(float(scores.diag().mean() - scores.flip(1).diag().mean()))
        result[label] = decision_totals(transfer_margins)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--resident-log", type=Path,
                        help="Limit the name test to isolated names with a near-complete audible recording")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coverage-only", action="store_true",
                        help="Check how many held-out names can be scored without training a model")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, nargs="+", default=[241, 318, 427])
    parser.add_argument("--recordings", type=int, help="Limit to this many earliest recordings to repeat an earlier split")
    variant_options = parser.add_mutually_exclusive_group()
    variant_options.add_argument("--nearby", action="store_true",
                                 help="Compare uniform and nearby sampling with the same model")
    variant_options.add_argument("--detail", action="store_true",
                                 help="Compare coarse visual regions with regions retaining earlier visual features")
    variant_options.add_argument("--recurrence", action="store_true",
                                 help="Compare treating repeated sounds as ambiguous or as weak matches")
    variant_options.add_argument("--focus-on-change", action="store_true",
                                 help="Compare ordinary scenes with close-ups of local visual changes")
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
    # Observer annotations are used only by the evaluation functions.
    durations = prepared_durations(args.resident_log) if args.resident_log else None
    named = observed_names(args.events, episodes, held, durations)
    pairs = grounded_pairs(named)
    transfers = transfer_pairs(named, pairs)
    cross_speaker = transfer_pairs(named, pairs, cross_speaker=True)
    coverage = {"recordings": len(episodes), "cutoff": cutoff, "training_recordings": len(past),
                "held_recordings": len(held), "name_examples": len(named),
                "isolated_complete_names": durations is not None, "comparable_pairs": len(transfers),
                "cross_speaker_pairs": len(cross_speaker),
                "cross_speaker_recording_pairs": len({tuple(sorted(voices)) for _, voices in cross_speaker})}
    if args.coverage_only:
        if args.output:
            args.output.write_text(json.dumps(coverage, indent=2) + "\n")
        print(json.dumps(coverage))
        return
    eye, mouth, encoder_history = encoders(args.run, device)
    width = mouth.start.size(-1)
    features = encode_archive(eye, mouth, device, episodes, detail=args.detail)
    baseline_features = (features[0][..., :64], *features[1:])
    if args.focus_on_change:
        features = encode_archive(eye, mouth, device, episodes, focus_on_change=True)
    neutral, repeated = recording_relationships(episodes, torch.device("cpu"))
    candidates = None
    if args.recurrence:
        early = torch.tensor(past)
        repeated_early = repeated[early[:, None], early].triu(1).nonzero()
        if not len(repeated_early):
            parser.error("No early recordings with acoustic recurrences.")
        candidates = early[repeated_early].numpy()
    neutral, repeated = neutral.to(device), repeated.to(device)
    order = np.random.default_rng(19).permutation(held)
    groups = [torch.as_tensor(order[start:start + 16], device=device) for start in range(0, len(order), 16)
              if len(order[start:start + 16]) >= 4]
    sensory_features = baseline_features if args.focus_on_change else features
    result = {**coverage, "encoder_history": encoder_history, "steps_per_run": args.steps,
              "training_recurrences": len(candidates) if candidates is not None else None,
              "sensory_transfer": sensory_transfer(episodes, sensory_features, transfers, neutral),
              "cross_speaker_sensory_transfer": sensory_transfer(episodes, sensory_features, cross_speaker, neutral),
              "runs": []}
    if args.focus_on_change:
        result["focused_vision"] = {key: sensory_transfer(episodes, features, comparisons, neutral)["pooled_vision"]
                                    for key, comparisons in (("same_voice", transfers), ("cross_voice", cross_speaker))}
    for seed in args.seed:
        rng = np.random.default_rng(seed)
        samples = np.stack([rng.choice(past, 16, replace=False) for _ in range(args.steps)])
        if candidates is not None:
            samples = recurrence_batches(samples, candidates, seed + 1)
        torch.manual_seed(seed)
        mean = SceneSound(width).to(device)
        visual_width = features[0].size(-1)
        variant = SceneSound(width, focus_on_spans=not (args.nearby or args.detail or args.recurrence or args.focus_on_change),
                             visual_width=visual_width).to(device)
        initial = mean.state_dict()
        if args.detail:
            initial["vision.0.weight"] = F.pad(initial["vision.0.weight"], (0, visual_width - 64))
        variant.load_state_dict(initial)
        variant_name = "visual_detail" if args.detail else "nearby_recordings" if args.nearby else "short_spans"
        if args.recurrence:
            variant_name = "recurring_sound"
        if args.focus_on_change:
            variant_name = "local_visual_change"
        variant_samples = nearby_batches(samples, past, episodes, seed) if args.nearby else samples
        for label, model, batches, inputs in (("utterance_mean", mean, samples, baseline_features),
                                               (variant_name, variant, variant_samples, features)):
            train(model, torch.as_tensor(batches, device=device), inputs, neutral,
                  repeated if label == "recurring_sound" else None)
            measured = {"seed": seed, "model": label,
                        **evaluate(model, groups, pairs, transfers, cross_speaker, inputs, neutral)}
            result["runs"].append(measured)
            print(json.dumps(measured), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "runs"}))


if __name__ == "__main__":
    main()
