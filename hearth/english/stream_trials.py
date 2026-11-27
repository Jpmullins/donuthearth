"""Measure what timed sound changes when Ember acts in the rack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import LIGHT_END
from .experience_motor import load_motor
from .experience_trials import GuidedRack
from .hearing_stream import Microphone, Mouth, TICK_SAMPLES, read_wave
from .speak import hear_caregiver
from .stream_experience import load_stream


@torch.inference_mode()
def trial(actor, body, signals: list[np.ndarray], scenes: np.ndarray, seed: int,
          device: torch.device) -> dict:
    room = GuidedRack(seed, scenes)
    ears = [Microphone() for _ in signals]
    mouths = [Mouth() for _ in signals]
    for source, samples in zip(mouths, signals, strict=True):
        source.enqueue(samples)
    memory = body.start(len(scenes))
    drive = torch.full((len(scenes), 5), -1, dtype=torch.long, device=device)
    samples = room.observe()
    ended = np.zeros(len(scenes), dtype=bool)
    correct = np.zeros_like(ended)
    repairs = np.zeros_like(ended)
    while not ended.all():
        hearing = torch.tensor(np.stack([ear.history for ear in ears]), device=device)
        current = torch.as_tensor(samples, device=device)
        predicted, trust = actor.look_ahead(current, hearing)
        camera = torch.lerp(current[:, :LIGHT_END], predicted, trust[:, None])
        frame = torch.cat((camera, current[:, LIGHT_END:]), dim=1)
        motors, _, _, memory = body(frame[None], drive[None], memory)
        drive = muscle_drives(motors[0].argmax(-1))
        samples, _, audit = room.step(drive.cpu().numpy())
        for i, (ear, source) in enumerate(zip(ears, mouths, strict=True)):
            proximity = 1 / (1 + 0.16 * abs(room.partner_x[i] - room.body_position[i]))
            ear.advance(source.advance() * proximity)
        done = audit["done"] & ~ended
        correct[done] = audit["grip"][done] == 1
        repairs[done] = audit["finished"][done]
        ended |= done
    return {"jobs": len(scenes), "correct_first_grips": int(correct.sum()), "repairs": int(repairs.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=714396)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--voice-variant", default="en-us", help="Caregiver timbre for the held-out trial")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    actor, _ = load_stream(args.checkpoint, device)
    body, _ = load_motor(args.body, device)
    rng = np.random.default_rng(args.seed)
    with np.load(args.episodes) as data:
        phrases, traits = data["said"].tolist(), data["traits"]
    waves = [read_wave(hear_caregiver(args.teacher_voice, line, int(rng.integers(142, 177)),
                                     voice=args.voice_variant)) for line in phrases]
    earlier = rng.integers(len(waves), size=len(waves))
    order = rng.permutation(len(waves))
    leads = [np.concatenate((waves[j][-3 * TICK_SAMPLES:],
                             np.zeros(int(rng.integers(2, 10)) * TICK_SAMPLES, dtype=np.float32))) for j in earlier]
    swaps = [next(j for j in order if not np.array_equal(traits[i], traits[j])) for i in range(len(waves))]
    conditions = {"ordinary": [np.concatenate((lead, speech)) for lead, speech in zip(leads, waves, strict=True)],
                  "context_only": leads,
                  "swapped": [np.concatenate((lead, waves[j])) for lead, j in zip(leads, swaps, strict=True)]}
    scores = {}
    for label, signals in conditions.items():
        scores[label] = trial(actor, body, signals, traits, args.seed, device)
        print(label, scores[label], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
