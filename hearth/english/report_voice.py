"""Test grounded reporting with a sound barrier between the two participants."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .air import CaregiverEar, SoundLink
from .ear import CaregiverVoice, auditory_encoder, auditory_impression
from .reference_voice import AudibleReferenceBench, load_auditory_reference
from .reporting import ReportingBench, ReportingListener, load_reporting, validate
from .voice import load_voice


class AudibleReportingBench(ReportingBench, AudibleReferenceBench):
    """Caregiver statements are emitted as sound in both roles of the pointing task."""


class AuditoryReporter(ReportingListener):
    def __init__(self) -> None:
        super().__init__()
        self.ear = auditory_encoder()

    def hearing_context(self, samples: Tensor) -> Tensor:
        return auditory_impression(self.ear, samples)


def load_auditory_reporter(path: Path, device: torch.device) -> tuple[AuditoryReporter, dict]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "hearth-auditory-indexical-v1":
        raise ValueError("Expected an auditory indexical conversation checkpoint")
    actor = AuditoryReporter().to(device)
    actor.load_state_dict({"social_gate.weight": actor.social_gate.weight.detach(), **data["weights"]})
    return actor.eval(), data


def rehear(actor: AuditoryReporter, text: ReportingListener, synthesizer: str, seed: int, steps: int) -> None:
    physical, utterances = [], []
    device = actor.motor.weight.device
    for speed in (147, 159, 174):
        world = AudibleReportingBench(144, seed, caregiver=CaregiverVoice(synthesizer, speed), question_rate=1)
        spoken = world.heard.any(axis=1)
        physical.extend(world.audible[spoken])
        utterances.extend(world.heard[spoken])
    waves = torch.as_tensor(np.stack(physical), device=device)
    with torch.no_grad():
        targets = text.hearing_context(torch.as_tensor(np.stack(utterances), device=device))
    scale = targets.square().mean(0).sqrt().clamp_min(0.2)
    optim = torch.optim.AdamW(actor.ear.parameters(), lr=0.0004)
    for _ in range(steps):
        batch = torch.randint(len(waves), (32,), device=device)
        signal = waves[batch] + torch.randn_like(waves[batch]) * 0.018
        heard = actor.hearing_context(signal.clamp_min(0))
        loss = F.mse_loss(heard / scale, targets[batch] / scale)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    print(f"Learned from {len(waves)} paired dialogue recordings", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexical", type=Path, default=Path("runs/english-indexical-curriculum/ember.pt"))
    parser.add_argument("--ear", type=Path, default=Path("runs/english-attention-audio/ember.pt"))
    parser.add_argument("--voice", type=Path, default=Path("runs/english-indexical-voice/voice.pt"))
    parser.add_argument("--teacher-voice", default=shutil.which("espeak-ng"))
    parser.add_argument("--recognizer", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/english-indexical-audio"))
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=918612)
    parser.add_argument("--dialogue-steps", type=int, default=420)
    args = parser.parse_args()
    if not args.teacher_voice or args.worlds <= 0 or args.dialogue_steps < 0:
        parser.error("Supply eSpeak NG for the caregiver and a positive workshop count")
    torch.set_num_threads(2)
    device = torch.device("cpu")
    textual, lineage = load_reporting(args.indexical, device)
    ear, _ = load_auditory_reference(args.ear, device)
    body = AuditoryReporter().to(device)
    body.load_state_dict(textual.state_dict(), strict=False)
    body.ear.load_state_dict(ear.ear.state_dict())
    rate = lineage.get("question_rate", 0.0)
    manual = lineage.get("manual_supply", False)
    if rate and args.dialogue_steps:
        rehear(body, textual, args.teacher_voice, args.seed + 19, args.dialogue_steps)
    body.eval()
    organ = load_voice(args.voice, device)
    caregiver_ear = CaregiverEar(args.recognizer, args.recognizer_model)
    caregiver_voice = CaregiverVoice(args.teacher_voice)

    def transmission(world: ReportingBench):
        if world.muted:
            return lambda messages: None
        return SoundLink(organ, caregiver_ear.hear, world).send

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-auditory-indexical-v1", "weights": body.state_dict(), "ticks": lineage["ticks"],
                "question_rate": rate, "manual_supply": manual},
               args.out / "ember.pt")
    tests = validate(body, args.worlds, args.seed, bench=partial(AudibleReportingBench, caregiver=caregiver_voice),
                     transmitter=transmission, question_rate=rate, manual_supply=manual)
    (args.out / "metrics.json").write_text(json.dumps({"seed": args.seed, "sound_only": tests}, indent=2) + "\n")


if __name__ == "__main__":
    main()
