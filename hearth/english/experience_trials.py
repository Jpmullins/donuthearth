"""Evaluate a new Ember through sound, its own movements, and physical outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import LIGHT_END
from .air import CaregiverEar
from .ear import BANDS, TIME
from .experience import load_experience
from .experience_motor import load_motor
from .experience_training import _grade, evaluate
from .inventory import InventoryBench
from .voice import load_voice, pcm


class GuidedRack(InventoryBench):
    """The caregiver works on the same fitting regardless of what Ember can hear."""

    def __init__(self, seed: int, scenes: np.ndarray) -> None:
        self.scenes = scenes
        super().__init__(len(scenes), seed, access="partner", quiet=True)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            size, color, condition = self.scenes[mask].T
            site = ((self.sizes[mask] == size[:, None]) & (self.colors[mask] == color[:, None])).argmax(1)
            self.fault_site[mask], self.fault[mask] = site, condition
            self.partner_site[mask], self.tool[mask] = site, condition

    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=np.bool_)

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        self.connected[first_grip] = nearest[first_grip]

    def observe(self) -> np.ndarray:
        return self.physical_view()


class GuidedLife:
    def __init__(self, learner, body, sounds: torch.Tensor, scenes: np.ndarray, seed: int) -> None:
        self.learner, self.body, self.sounds = learner, body, sounds
        self.world = GuidedRack(seed, scenes)
        self.senses = self.world.observe()
        self.memory = body.start(self.world.count)
        self.drives = torch.full((self.world.count, 5), -1, dtype=torch.long, device=sounds.device)
        self.audible = sounds.ne(0).any(-1, keepdim=True)

    @torch.inference_mode()
    def anticipated_light(self) -> torch.Tensor:
        frame = torch.as_tensor(self.senses, device=self.sounds.device)
        if not bool(self.audible.any()):
            return frame[:, :LIGHT_END]
        present = frame[:, None]
        events, _ = self.learner.remember(present, self.sounds)
        predicted, _ = self.learner.anticipate(events, present)
        return torch.where(self.audible, predicted.clamp(0, 1), frame[:, :LIGHT_END])

    @torch.inference_mode()
    def step(self) -> dict:
        latest = torch.as_tensor(self.senses[:, LIGHT_END:], device=self.sounds.device)
        frame = torch.cat((self.anticipated_light(), latest), dim=-1)
        scores, _, _, self.memory = self.body(frame[None], self.drives[None], self.memory)
        self.drives = muscle_drives(scores[0].argmax(-1))
        self.senses, _, events = self.world.step(self.drives.cpu().numpy())
        return events


@torch.inference_mode()
def movement(learner, body, sounds: torch.Tensor, scenes: np.ndarray, seed: int) -> dict:
    life = GuidedLife(learner, body, sounds, scenes, seed)
    room = life.world
    completed = np.zeros(room.count, np.bool_)
    repaired = np.zeros(room.count, np.bool_)
    first_grip = np.zeros(room.count, np.bool_)
    while not completed.all():
        events = life.step()
        ended = events["done"] & ~completed
        repaired[ended] = events["finished"][ended]
        first_grip[ended] = events["grip"][ended] == 1
        completed |= ended
    return {"jobs": room.count, "repairs": int(repaired.sum()), "correct_first_grips": int(first_grip.sum())}


@torch.inference_mode()
def spoken(learner, voice, ear: CaregiverEar, physical: torch.Tensor, scenes: np.ndarray, out: Path) -> dict:
    silent = physical.new_zeros((len(physical), TIME * BANDS))
    lines = learner.write(*learner.remember(physical, silent))
    phrases = list(dict.fromkeys(lines))
    transcripts = {}
    for i, (line, wave) in enumerate(zip(phrases, voice.express(phrases), strict=True)):
        wav = pcm(wave)
        name = f"report-{i + 1:02d}.wav"
        (out / name).write_bytes(wav)
        transcripts[line] = ear.hear(wav), name
    graded = np.array([_grade(transcripts[line][0], traits) for line, traits in zip(lines, scenes, strict=True)])
    return {"jobs": len(scenes), "size": int(graded[:, 0].sum()), "color": int(graded[:, 1].sum()),
            "condition": int(graded[:, 2].sum()), "all_three": int(graded.all(1).sum()),
            "recordings": [{"wav": name, "expression": line.decode("utf-8", errors="replace"),
                            "recognized": heard.decode("utf-8", errors="replace")}
                           for line, (heard, name) in transcripts.items()]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--seed", type=int, default=676123)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_experience(args.checkpoint, device)
    body, _ = load_motor(args.body, device)
    voice = load_voice(args.voice, device)
    ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.episodes) as data:
        physical = torch.as_tensor(data["physical"], device=device)
        sound = torch.as_tensor(data["sound"], device=device)
        traits = data["traits"]
    order = np.random.default_rng(args.seed).permutation(len(traits))
    swapped = [next(j for j in order if not np.array_equal(traits[i], traits[j])) for i in range(len(traits))]
    scores = {"observation": evaluate(learner, args.episodes, device), "movement": {}}
    for label, waves in (("ordinary", sound), ("muted", torch.zeros_like(sound)), ("swapped", sound[swapped])):
        scores["movement"][label] = movement(learner, body, waves, traits, args.seed)
        print(label, scores["movement"][label], flush=True)
    scores["speech"] = spoken(learner, voice, ear, physical, traits, args.out)
    print({key: value for key, value in scores["speech"].items() if key != "recordings"}, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
