"""Learn from time-aligned sound and inspection outcomes, starting with fresh weights."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_END
from .experience_training import _grade, grounding
from .hearing_stream import BANDS, HISTORY_TICKS, HOP, SLICES, WINDOW, read_wave, spectrum
from .model import PAD, encode
from .speak import hear_caregiver
from .stream_experience import GroupedExperience, StreamExperience


class WorkshopAudio:
    """Place excerpts of recorded workshop speech on a common clock."""

    def __init__(self, phrases: list[bytes], synth: str, speeds: tuple[int, ...], *, recent_event: bool = False,
                 voices: tuple[str, ...] = ("en-us",), workers: int = 1) -> None:
        self.phrases = phrases
        self.recent_event = recent_event

        def record(phrase):
            variants = []
            for voice in voices:
                for speed in speeds:
                    signal = read_wave(hear_caregiver(synth, phrase, speed, voice=voice))
                    variants.append(spectrum(np.pad(signal, (WINDOW - HOP, WINDOW))))
            return phrase, variants

        unique = dict.fromkeys(phrases)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                self.clips = dict(pool.map(record, unique))
        else:
            self.clips = dict(map(record, unique))
        self.width = HISTORY_TICKS * SLICES

    def render(self, rows: np.ndarray, rng: np.random.Generator, *, mode: str = "ordinary",
               swaps: np.ndarray | None = None, previous_speech: bool = True) -> np.ndarray:
        stream = np.zeros((len(rows), self.width, BANDS), dtype=np.float32)
        for i, row in enumerate(rows):
            cue, earlier = self.phrases[row], self.phrases[rng.integers(len(self.phrases))]
            voice = int(rng.integers(len(self.clips[cue])))
            previous, current = self.clips[earlier][voice], self.clips[cue][voice]
            # These are emission times on the workshop clock. No boundary marker enters the ear.
            start = int(rng.integers(self.width // 5, self.width // 2))
            if self.recent_event:
                elapsed = len(current) + int(rng.integers(8 * SLICES))
                if mode == "prefix" or (mode == "training" and rng.random() < 0.28):
                    elapsed = int(len(current) * rng.uniform(0.15, 0.92))
                start = max(0, self.width - max(1, elapsed))
            elif mode == "training" and rng.random() < 0.34:
                start = int(rng.integers(self.width // 3, self.width - 20))
            end_previous = max(0, start - int(rng.integers(8, 96)))
            keep = min(end_previous, len(previous))
            if previous_speech and keep and rng.random() < 0.76:
                stream[i, end_previous - keep:end_previous] = previous[-keep:]
            if mode == "swapped":
                current = self.clips[self.phrases[swaps[row]]][voice]
            count = min(self.width - start, len(current))
            if not self.recent_event and (mode == "prefix" or (mode == "training" and rng.random() < 0.23)):
                count = min(count, int(len(current) * rng.uniform(0.18, 0.85)))
            if mode != "context_only" and not (mode == "training" and rng.random() < 0.13):
                stream[i, start:start + count] = current[:count]
        return stream


def corpus(path: Path, device: torch.device) -> tuple[Tensor, list[bytes]]:
    with np.load(path) as data:
        return torch.as_tensor(data["physical"], device=device), data["said"].tolist()


def missing_sound(model: GroupedExperience, hearing: Tensor) -> tuple[Tensor, Tensor]:
    step = model.ear[0].stride[0] * model.local_groups.stride
    energy = hearing[:, ::step].square().mean(-1)
    group = torch.multinomial(energy + 0.00001, 1).squeeze(-1)
    distance = torch.arange(hearing.size(1), device=hearing.device) - step * group[:, None]
    missing = distance.abs().le(3)
    erased = hearing.masked_fill(missing[..., None], 0)
    target = (hearing * missing[..., None]).sum(1) / missing.sum(1, keepdim=True)
    return model.fill_sound(erased, group), target


def train(args: argparse.Namespace, device: torch.device) -> StreamExperience:
    events, lines = corpus(args.encounters, device)
    sound = WorkshopAudio(lines, args.teacher_voice, (132, 158, 186), recent_event=args.recent_event)
    writing_frames, writing = events, encode(lines, device)
    if args.visible_encounters:
        visible, labels = corpus(args.visible_encounters, device)
        writing_frames = torch.cat((events, visible))
        writing = torch.cat((writing, encode(labels, device)))
    rng = np.random.default_rng(args.seed)
    model = (GroupedExperience(adaptive=args.grouping == "adaptive") if args.grouping
             else StreamExperience()).to(device)
    slow_vision = deepcopy(model.vision).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00042)

    for step in range(args.steps):
        selected = rng.integers(len(events), size=args.batch)
        audition = torch.from_numpy(sound.render(selected, rng, mode="training")).to(device)
        trace = events[selected]
        before, after = trace[:, :1], trace[:, -1, :LIGHT_END]
        latest = before[:, 0, :LIGHT_END]
        ways_it_changed = 1 + 10 * (latest - after).abs()
        state, _ = model.remember(before, audition)
        view, latent = model.anticipate(state, before)
        error = ((view - after).square() * ways_it_changed).mean(-1)
        unchanged = ((latest - after).square() * ways_it_changed).mean(-1)
        useful = (1 - error.detach() / unchanged.clamp_min(0.001)).clamp(0, 1)
        trust = F.binary_cross_entropy_with_logits(model.ready(state), useful)
        with torch.no_grad():
            target = slow_vision(trace[:, -3:, :LIGHT_END]).mean(1) - slow_vision(latest)
        write_rows = rng.integers(len(writing_frames), size=args.batch)
        expected = writing[write_rows]
        expected = expected[:, :(expected != PAD).sum(1).max().item()]
        visible = writing_frames[write_rows]
        if args.surrounding_speech and step % 2:
            context = rng.integers(len(events), size=len(visible))
            during_writing = torch.from_numpy(sound.render(context, rng, mode="context_only")).to(device)
        else:
            during_writing = audition.new_zeros((len(visible), SLICES, BANDS))
        memory, mask = model.remember(visible + torch.randn_like(visible) * 0.008, during_writing)
        logits = model.write_logits(memory, mask, expected[:, :-1])
        compose = F.cross_entropy(logits.flatten(0, 1), expected[:, 1:].flatten(), ignore_index=PAD)
        loss = compose + 4 * error.mean() + 0.12 * grounding(latent, target) + 0.14 * trust
        if isinstance(model, GroupedExperience):
            reconstructed, acoustic_target = missing_sound(model, audition)
            loss = loss + 0.5 * F.mse_loss(reconstructed, acoustic_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for slower, current in zip(slow_vision.parameters(), model.vision.parameters(), strict=True):
                slower.lerp_(current, 0.012)
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(f"{step + 1:5} updates  camera {error.mean().item():.4f}  writing {compose.item():.3f}", flush=True)
    return model.eval()


@torch.inference_mode()
def evaluate(model: StreamExperience, args: argparse.Namespace, device: torch.device) -> dict:
    scenes, phrases = corpus(args.held_out, device)
    with np.load(args.held_out) as data:
        traits = data["traits"]
    audio = WorkshopAudio(phrases, args.teacher_voice, (145, 174), recent_event=args.recent_event)
    rows = np.arange(len(scenes))
    rng = np.random.default_rng(args.seed + 912)
    ordered = rng.permutation(rows)
    swaps = np.array([next(j for j in ordered if not np.array_equal(t, traits[j])) for t in traits])
    before = scenes[:, :1]
    initial, observed = before[:, 0, :LIGHT_END], scenes[:, -1, :LIGHT_END]
    weight = 1 + 10 * (initial - observed).abs()
    camera = {"unchanged_view": float(((initial - observed).square() * weight).mean())}
    trust = {}
    for mode in ("ordinary", "prefix", "context_only", "swapped"):
        samples = audio.render(rows, np.random.default_rng(args.seed + 210), mode=mode, swaps=swaps)
        memory, _ = model.remember(before, torch.from_numpy(samples).to(device))
        prediction, _ = model.anticipate(memory, before)
        camera[mode] = float(((prediction.clamp(0, 1) - observed).square() * weight).mean())
        trust[mode] = float(model.ready(memory).sigmoid().mean())
    blank = scenes.new_zeros((len(scenes), SLICES, BANDS))
    written = model.write(*model.remember(scenes, blank))
    complete = sum(all(_grade(line, reference)) for line, reference in zip(written, traits, strict=True))
    return {"jobs": len(scenes), "weighted_camera_error": camera, "estimated_usefulness": trust,
            "written_complete": int(complete)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounters", type=Path, required=True)
    parser.add_argument("--visible-encounters", type=Path)
    parser.add_argument("--surrounding-speech", action="store_true", help="Include earlier speech in writing practice")
    parser.add_argument("--grouping", choices=("adaptive", "fixed"),
                        help="Train a fresh ear with short and long overlapping sound groups")
    parser.add_argument("--recent-event", action="store_true",
                        help="Vary the time since the caregiver started speaking, including speech still in progress")
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=730142)
    parser.add_argument("--steps", type=int, default=2100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) <= 0:
        parser.error("Choose positive training counts")
    with np.load(args.held_out) as held_out:
        fresh = set(held_out["seed"])
    for path in (args.encounters, args.visible_encounters):
        if path:
            with np.load(path) as seen:
                origins = seen["source_seed"] if "source_seed" in seen else seen["seed"]
                if fresh & (set(origins) | set(seen["seed"])):
                    parser.error("Use different recorded demonstrations for training and evaluation")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = train(args, device)
    checkpoint = {"format": "hearth-stream-v1", "weights": model.state_dict(), "steps": args.steps,
                  "seed": args.seed, "recent_event": args.recent_event}
    if args.grouping:
        checkpoint.update(format="hearth-grouped-stream-v1", adaptive=args.grouping == "adaptive")
    torch.save(checkpoint, args.out / "ember.pt")
    scores = evaluate(model, args, device)
    (args.out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
