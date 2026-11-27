"""Train a shared sensory memory on movement and words from the same Hearth visits."""

from __future__ import annotations

import argparse
from collections import deque
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .english.hearing_stream import BANDS, SLICES, TICK_SAMPLES, read_wave
from .english.speak import hear_caregiver
from .town import Town, Streets
from .town_motor import COMMANDS, FEATURES, VISUAL, drive, encode
from .town_people import Neighbors


PLACES = ("Market", "Workshop", "Library", "Kitchen")
PRACTICE = ("We can go to the {place} together.", "I'm taking you with me to the {place}.",
            "Let's visit the {place} this morning.", "I wonder who's at the {place} right now.",
            "Are you ready to see the {place}?", "I want to show you the {place}.",
            "After we get there you'll see the {place} sign.", "Come and see the {place} with me.")
HELD_OUT = ("Would you like a little trip to the {place}?", "I'll carry you as far as the {place}.",
            "There's time to stop by the {place} before we eat.", "I thought we might look around the {place}.")
HISTORY = 5
AUDIO = 42 * SLICES
PRINT = 10
END = 256


def remember(sensed, command):
    return np.r_[encode(sensed, command), round(255 * sensed.support)].astype(np.uint8)


class SharedExperience(nn.Module):
    def __init__(self, width=144):
        super().__init__()
        self.eye = nn.Sequential(nn.Linear(VISUAL, 96), nn.LayerNorm(96), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(FEATURES + 1 - VISUAL, 32), nn.LayerNorm(32), nn.SiLU())
        self.ear = nn.Sequential(nn.Conv1d(BANDS, 64, 7, stride=2, padding=3), nn.SiLU(),
                                 nn.Conv1d(64, 72, 7, stride=3, padding=3), nn.SiLU(),
                                 nn.Conv1d(72, 48, 5, stride=2, padding=2), nn.SiLU())
        self.voice_context = nn.Linear(96, 64)
        self.memory = nn.GRU(96 + 32 + 64, width, batch_first=True)
        self.intent = nn.Embedding(COMMANDS, 24)
        self.effect = nn.Sequential(nn.Linear(width + 24, width), nn.SiLU(), nn.Linear(width, 2))
        self.expected_light = nn.Sequential(nn.Linear(width + 24, width), nn.SiLU(), nn.Linear(width, 96))
        self.print = nn.Linear(width, PRINT * (END + 1))

    def see(self, photos):
        return self.eye(photos.float() / 255)

    def forward(self, history, noise, command):
        light = self.see(history[..., :VISUAL])
        body = self.body(history[..., VISUAL:].float() / 255)
        sounds = self.ear(torch.asinh(noise.float() * 5).transpose(1, 2))
        audible = self.voice_context(torch.cat((sounds.mean(-1), sounds.amax(-1)), -1))
        joined = torch.cat((light, body, audible[:, None].expand(-1, history.size(1), -1)), -1)
        memories, _ = self.memory(joined)
        current = memories[:, -1]
        acting = torch.cat((current, self.intent(command)), -1)
        return self.effect(acting), self.expected_light(acting), self.print(current).reshape(-1, PRINT, END + 1)


class Visits:
    """Mara supplies public examples. Both tasks use the sensors of one actual body."""

    def __init__(self, seed, synthesizer, held=False):
        self.streets = Streets()
        self.rng = np.random.default_rng(seed)
        self.held = held
        self.seed = seed
        self.counter = 0
        self.synthesizer = synthesizer

    @lru_cache(maxsize=256)
    def pronounce(self, speech, voice, speed):
        return read_wave(hear_caregiver(self.synthesizer, speech.encode(), speed, voice=voice))

    def collect(self, destination):
        rng = self.rng
        world = Town(self.seed + self.counter, streets=self.streets)
        self.counter += 1
        world.position[:] += rng.uniform(-0.18, 0.18, 2)
        people = Neighbors(world, None, None, development=True)
        mara = people.residents[0]
        mara.position[:] = world.ember + np.array((-0.39, 0.0), dtype=np.float32)
        carried = rng.random() < 0.55
        lesson = {"goal": "Share a visit with Ember", "walk": "stay", "take": "", "put_down": False,
                  "lantern": "keep", "note": "", "say": ""}
        if carried:
            people.apply(mara, {**lesson, "carry": "pick up"})
        words = str(rng.choice(HELD_OUT if self.held else PRACTICE)).format(place=destination)
        voice = str(rng.choice(("en-us+f4", "en-us+m3") if self.held else ("en-us", "en-us+f2", "en-us+m2")))
        speed = int(rng.choice((149, 159, 171, 183)))
        spoken = self.pronounce(words, voice, speed)
        people.play("Mara", mara.position, "", spoken)
        prior = deque(maxlen=HISTORY)
        rest = 0

        def look():
            return world.observe(people.figures())

        def advance(command):
            nonlocal rest
            prior.append(remember(look(), rest))
            world.step(*drive(command), people.advance())
            rest = command

        def example():
            seen = look()
            command = int(rng.integers(COMMANDS))
            sounds = seen.hearing[-AUDIO:].astype(np.float16)
            advance(command)
            observed = look()
            after = remember(observed, command)
            return np.stack(prior), sounds, command, observed.body[:2].copy(), after[:VISUAL], float(seen.support)

        for _ in range((len(spoken) + TICK_SAMPLES - 1) // TICK_SAMPLES + 3):
            advance(0)
        entry = example()
        people.apply(mara, {**lesson, "carry": "pick up", "walk": destination})
        if people.carrier is None:
            raise RuntimeError("The caregiver began out of reach for this training visit")
        records = []
        observed_sign = None
        expected = destination.encode()
        for tick in range(150):
            if tick == 8 or tick == 28:
                records.append(example())
            else:
                advance(0)
            reading = look().writing
            if expected in reading:
                observed_sign = reading[reading.index(expected)]
            if not mara.waypoints:
                break
        if observed_sign is None:
            raise RuntimeError("The public sign remained out of sight on this visit")
        labeled = np.full(PRINT, END, dtype=np.int64)
        labeled[:len(observed_sign)] = np.frombuffer(observed_sign, dtype=np.uint8)
        people.apply(mara, {**lesson, "carry": "set down"})
        for _ in range(7):
            advance(0)
        records.append(example())
        available = world.local(mara.position).things
        if available:
            named = str(rng.choice([name for name, _ in available]))
            people.apply(mara, {**lesson, "point": named})
            phrase = f"Look here. This is a {named}."
            people.play("Mara", mara.position, "", self.pronounce(phrase, voice, speed))
            for _ in range(17):
                advance(0)
            records.append(example())
        people.close()
        mute_print = np.full(PRINT, -100, dtype=np.int64)
        return [(entry, labeled), *((record, mute_print) for record in records)]

    def data(self, visits):
        weather = [self.collect(PLACES[i % len(PLACES)]) for i in range(visits)]
        rows = [(entry + (label,)) for trial in weather for entry, label in trial]
        return tuple(np.stack(column) for column in zip(*rows, strict=True))


def batch(dataset, ids, device):
    return tuple(torch.from_numpy(values[ids]).to(device) for values in dataset)


@torch.inference_mode()
def assess(model, data, device):
    model.eval()
    scores = {"sign_trials": 0, "sign_correct": 0, "sign_shuffled": 0}
    errors = []
    losses = []
    ground = []
    held = []
    for ids in np.array_split(np.arange(len(data[0])), max(1, len(data[0]) // 96)):
        memory, sounds, action, actual, _, support, reading = batch(data, ids, device)
        movement, _, written = model(memory, sounds, action)
        covered = memory.clone()
        covered[..., -1] = 0
        without, _, _ = model(covered, sounds, action)
        delta = (movement - actual).abs().mean(-1).cpu().numpy()
        errors.extend(delta)
        losses.extend((without - actual).abs().mean(-1).cpu().numpy())
        ground.extend(delta[support.cpu().numpy() < 0.12])
        held.extend(delta[support.cpu().numpy() > 0.70])
        public = reading[:, 0] != -100
        correct = written[public].argmax(-1)
        scores["sign_trials"] += int(public.sum())
        scores["sign_correct"] += int((correct == reading[public]).all(-1).sum())
        if int(public.sum()) > 1:
            _, _, swapped = model(memory[public], sounds[public].roll(1, 0), action[public])
            scores["sign_shuffled"] += int((swapped.argmax(-1) == reading[public]).all(-1).sum())
    scores.update({"motion_error": round(float(np.mean(errors)), 4), "motion_error_support_covered": round(float(np.mean(losses)), 4),
                   "held_motion_error": round(float(np.mean(held)), 4), "ground_motion_error": round(float(np.mean(ground)), 4)})
    model.train()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthesizer", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--visits", type=int, default=640)
    parser.add_argument("--held", type=int, default=120)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.visits, args.held, args.steps) < 4:
        parser.error("Use at least four visits, assessment visits, and updates")
    torch.set_num_threads(3)
    torch.manual_seed(740725)
    rng = np.random.default_rng(789531)
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "visits.npz"
    example = args.out / "held.npz"

    def obtain(path, visits, seed, held):
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                return tuple(saved[key] for key in saved.files)
        print(f"Recording {visits} {'held-out' if held else 'practice'} visits", flush=True)
        data = Visits(seed, args.synthesizer, held).data(visits)
        np.savez(path, *data)
        return data

    train = obtain(source, args.visits, 385033, False)
    held = obtain(example, args.held, 133764, True)
    device = torch.device(args.device)
    model = SharedExperience().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0013, weight_decay=0.015, fused=device.type == "cuda")
    since = monotonic()
    baseline = assess(model, held, device)
    print(json.dumps({"updates": 0, **baseline}), flush=True)
    for step in range(1, args.steps + 1):
        memory, sounds, action, actual, picture, _, reading = batch(train, rng.integers(len(train[0]), size=72), device)
        motion, predicted, words = model(memory, sounds, action)
        print_loss = F.cross_entropy(words.flatten(0, 1), reading.flatten())
        intended = model.see(picture).detach()
        contrast = F.normalize(predicted) @ F.normalize(intended).T / 0.12
        visual_loss = F.cross_entropy(contrast, torch.arange(len(action), device=device))
        move_loss = F.smooth_l1_loss(motion * 5, actual * 5)
        loss = print_loss + move_loss + 0.04 * visual_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()
        if step % 250 == 0 or step == args.steps:
            score = {"updates": step, **assess(model, held, device)}
            print(json.dumps(score), f"{monotonic()-since:.1f}s", flush=True)
            (args.out / "metrics.json").write_text(json.dumps({"untrained": baseline, **score}, indent=2) + "\n")
            temporary = args.out / "experience.tmp"
            torch.save({"format": "hearth-shared-experience-v1", "weights": model.state_dict(),
                        "updates": step}, temporary)
            temporary.replace(args.out / "experience.pt")


if __name__ == "__main__":
    main()
