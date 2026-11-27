"""Keep the pointing task intact when only the caregiver's audio reaches Ember."""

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

from .anticipation import AnticipatingListener, load_anticipation
from .ear import BANDS, TIME, CaregiverVoice, auditory_encoder, auditory_impression
from .reference import ReferenceBench, assess


class AudibleReferenceBench(ReferenceBench):
    def __init__(self, count: int, seed: int, *, caregiver: CaregiverVoice, **options) -> None:
        self.caregiver_voice = caregiver
        self.recorded: dict[int, bytes] = {}
        self.audible = np.zeros((count, TIME * BANDS), dtype=np.float32)
        super().__init__(count, seed, **options)

    def _partner_speech(self) -> None:
        super()._partner_speech()
        self.recorded = {}
        if not self.quiet:
            for index, heard in enumerate(self.delivered):
                if heard is not None:
                    self.recorded[index], self.audible[index] = self.caregiver_voice.report(heard.content)
        self.audible[self.clock - self.hearing_time > 23] = 0

    def observe(self) -> np.ndarray:
        return np.concatenate((self.physical_view(), self.audible), axis=1)


class AuditoryAnticipation(AnticipatingListener):
    def __init__(self) -> None:
        super().__init__()
        self.ear = auditory_encoder()

    def hearing_context(self, samples: Tensor) -> Tensor:
        return auditory_impression(self.ear, samples)


def load_auditory_reference(path: Path, device: torch.device) -> tuple[AuditoryAnticipation, dict]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "hearth-auditory-reference-v1":
        raise ValueError("Expected an auditory reference bench checkpoint")
    actor = AuditoryAnticipation().to(device)
    actor.load_state_dict(data["weights"])
    return actor.eval(), data


@torch.no_grad()
def pair_observations(teacher: AnticipatingListener, voices: list[CaregiverVoice], device: torch.device,
                      seed: int) -> tuple[Tensor, Tensor]:
    spoken, observed = [], []
    for voice in voices:
        world = AudibleReferenceBench(180, seed, caregiver=voice, open_inspection=True)
        for index, event in enumerate(world.delivered):
            if event is not None:
                raw = torch.as_tensor(world.heard[index, :], device=device)
                observed.append(teacher.hearing_context(raw))
                spoken.append(world.audible[index].copy())
    return torch.as_tensor(np.stack(spoken), device=device), torch.stack(observed)


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    text, checkpoint = load_anticipation(args.reference, device)
    voice = CaregiverVoice(args.teacher_voice)
    training_voices = [CaregiverVoice(args.teacher_voice, speed) for speed in (135, 145, 159, 174, 187)]
    observed, expected = pair_observations(text, training_voices, device, args.seed)
    actor = AuditoryAnticipation().to(device)
    actor.load_state_dict(text.state_dict(), strict=False)
    actor.requires_grad_(False)
    actor.ear.requires_grad_(True)
    optim = torch.optim.AdamW(actor.ear.parameters(), lr=0.0014)
    history = []
    weights = expected.square().mean(0).sqrt().clamp_min(0.2)
    for epoch in range(args.steps):
        pick = torch.randint(len(observed), (48,), device=device)
        samples = observed[pick]
        heard = actor.hearing_context((samples + torch.randn_like(samples) * 0.022).clamp_min(0))
        loss = F.mse_loss(heard / weights, expected[pick] / weights)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if epoch % 250 == 0 or epoch + 1 == args.steps:
            history.append(float(loss.detach()))
            print(f"{epoch + 1:>5} hearing updates   error {history[-1]:.6f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-auditory-reference-v1", "weights": actor.state_dict(),
                "ticks": checkpoint["ticks"], "ear_updates": args.steps}, args.out / "ember.pt")
    actor.eval()
    audible = assess(actor, args.worlds, 847758, bench=partial(AudibleReferenceBench, caregiver=voice))
    revised_tempo = CaregiverVoice(args.teacher_voice, 166)
    other_tempo = assess(actor, args.worlds, 847758, controls=False,
                         bench=partial(AudibleReferenceBench, caregiver=revised_tempo))
    report = {"paired_encounters": len(observed), "learning_loss": history, "matched_opening_jobs": audible,
              "new_speaking_rate": other_tempo["normal"]}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("runs/english-attention/ember.pt"))
    parser.add_argument("--teacher-voice", default=shutil.which("espeak-ng"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-attention-audio"))
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--worlds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=166726)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.teacher_voice or min(args.steps, args.worlds) <= 0:
        parser.error("Supply the caregiver's eSpeak NG and positive training counts")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
