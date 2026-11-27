"""Teach and evaluate the four-fitting agent through the actual audio channel."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ear import BANDS, TIME, CaregiverVoice, auditory_encoder, auditory_impression
from .inventory import AudibleInventoryBench
from .inventory_training import INVENTORY_CASES, InventoryListener, load_inventory, sample_phrases
from .reporting import validate


class AcousticMotifs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.consonant = nn.Sequential(nn.Conv1d(BANDS, 96, 5, padding=2), nn.GELU(),
                                       nn.Conv1d(96, 128, 7, padding=3), nn.GELU(),
                                       nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU())
        self.context = nn.Sequential(nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 80))

    def forward(self, samples: Tensor) -> Tensor:
        timing = samples.reshape(-1, TIME, BANDS).transpose(1, 2)
        present = timing.abs().amax(1, keepdim=True) > 1e-4
        patterns = self.consonant(timing)
        prominent = patterns.masked_fill(~present, -1e6).amax(-1)
        prominent = torch.where(present.any(-1), prominent, 0)
        background = (patterns * present).sum(-1) / present.sum(-1).clamp_min(1)
        return self.context(torch.cat((prominent, background), dim=-1)).reshape(*samples.shape[:-1], 80)


class AudibleInventoryListener(InventoryListener):
    def __init__(self, acoustic_motifs: bool = False) -> None:
        super().__init__()
        self.acoustic_motifs = acoustic_motifs
        self.ear = AcousticMotifs() if acoustic_motifs else auditory_encoder()

    def hearing_context(self, samples: Tensor) -> Tensor:
        if self.acoustic_motifs:
            return self.ear(samples) * samples.ne(0).any(-1, keepdim=True)
        return auditory_impression(self.ear, samples)


def load_audible_inventory(path: Path, device: torch.device) -> tuple[AudibleInventoryListener, dict]:
    learned = torch.load(path, map_location="cpu", weights_only=True)
    if learned.get("format") != "hearth-audible-inventory-v1":
        raise ValueError("Expected an audible four-fitting checkpoint")
    actor = AudibleInventoryListener(learned.get("acoustic_motifs", False)).to(device)
    actor.load_state_dict(learned["weights"])
    return actor.eval(), learned


@torch.no_grad()
def pair_frames(text: InventoryListener, synthesizer: str, seed: int, device: torch.device,
                forms: dict, withheld: bool) -> tuple[Tensor, Tensor]:
    air, names = [], []
    for i, speed in enumerate((132, 144, 151, 159, 170, 183, 193)):
        room = AudibleInventoryBench(288, seed + 111 * i, caregiver=CaregiverVoice(synthesizer, speed),
                                     question_rate=0.90, withheld=withheld, forms=forms)
        for _ in range(12):
            observed = np.array([word is not None for word in room.delivered])
            air.extend(room.audible[observed])
            names.extend(room.heard[observed])
            room.step(np.broadcast_to((0, 0, 0, 1, 0), (room.count, 5)))
    targets = text.hearing_context(torch.as_tensor(np.stack(names), device=device))
    return torch.as_tensor(np.stack(air), device=device), targets


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    teacher, lineage = load_inventory(args.inventory, device)
    samples, targets = pair_frames(teacher, args.teacher_voice, args.seed, device, sample_phrases(args.forms),
                                   not args.include_withheld)
    actor = AudibleInventoryListener(args.motifs).to(device)
    actor.load_state_dict(teacher.state_dict(), strict=False)
    actor.requires_grad_(False)
    actor.ear.requires_grad_(True)
    optimizer = torch.optim.AdamW(actor.ear.parameters(), lr=0.0011)
    scale = targets.square().mean(0).sqrt().clamp_min(0.2)
    history = []
    for step in range(args.steps):
        pick = torch.randint(len(samples), (48,), device=device)
        signal = samples[pick] + torch.randn_like(samples[pick]) * 0.022
        heard = actor.hearing_context(signal.clamp_min(0))
        loss = F.mse_loss(heard / scale, targets[pick] / scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 400 == 0 or step + 1 == args.steps:
            history.append(float(loss.detach()))
            print(f"{step + 1:5,} hearing updates  error {history[-1]:.6f}", flush=True)
    actor.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-audible-inventory-v1", "weights": actor.state_dict(), "ticks": lineage["ticks"],
                "ear_updates": args.steps, "acoustic_motifs": args.motifs}, args.out / "ember.pt")
    # Written output lets this test isolate the hearing channel. The separate live test uses waves both ways.
    voice = CaregiverVoice(args.teacher_voice)
    controls = validate(actor, args.eval_worlds, 241728, question_rate=0.84, extra_cases=INVENTORY_CASES,
                        bench=partial(AudibleInventoryBench, caregiver=voice))
    changed_voice = CaregiverVoice(args.teacher_voice, 166)
    different_speed = validate(actor, args.eval_worlds, 241728, full=False, question_rate=0.84,
                               bench=partial(AudibleInventoryBench, caregiver=changed_voice))["ordinary"]
    report = {"paired_observations": len(samples), "learning_errors": history, "audible_input": controls,
              "unseen_speaking_rate": different_speed}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("runs/english-inventory/ember.pt"))
    parser.add_argument("--forms", action="append", type=Path, default=[])
    parser.add_argument("--include-withheld", action="store_true")
    parser.add_argument("--motifs", action="store_true", help="Learn sound patterns that can occur anywhere in a phrase")
    parser.add_argument("--out", type=Path, default=Path("runs/english-inventory-audio"))
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--eval-worlds", type=int, default=280)
    parser.add_argument("--seed", type=int, default=987752)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.eval_worlds) <= 0:
        parser.error("Provide positive training and evaluation counts")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
