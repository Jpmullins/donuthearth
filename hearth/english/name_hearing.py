"""Learn to recognize a spoken name across the different things Mara says."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hearing_stream import BANDS
from .name_lessons import NameSpeech, name_examples


NAME_WIDTH = 96


class NameHearing(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sounds = nn.Sequential(nn.Conv1d(BANDS, 96, 13, stride=4, padding=6), nn.GroupNorm(8, 96), nn.SiLU(),
                                    nn.Conv1d(96, 96, 7, padding=3), nn.GroupNorm(8, 96), nn.SiLU(),
                                    nn.Conv1d(96, 96, 5, padding=4, dilation=2), nn.GroupNorm(8, 96), nn.SiLU())
        self.context = nn.Sequential(nn.Conv1d(96, 96, 7, stride=2, padding=3), nn.SiLU(),
                                     nn.AdaptiveAvgPool1d(12), nn.Flatten(1), nn.Linear(12 * 96, 96), nn.LayerNorm(96), nn.SiLU())
        self.role = nn.Linear(96, 4)
        self.weight = nn.Sequential(nn.Conv1d(96, 64, 7, padding=3), nn.SiLU(), nn.Conv1d(64, 2, 1))
        self.impression = nn.Sequential(nn.Linear(5 * 96, 144), nn.LayerNorm(144), nn.SiLU(), nn.Linear(144, NAME_WIDTH))
        self.match_slope = nn.Parameter(torch.tensor(9.0))
        self.match_limit = nn.Parameter(torch.tensor(0.35))
        self.recall_threshold = 0.68

    def forward(self, hearing: Tensor) -> tuple[Tensor, Tensor]:
        features = self.sounds(hearing[:, -480:].transpose(1, 2))
        role = self.role(self.context(features))
        likelihood, extent = self.weight(features).unbind(1)
        positions = torch.arange(features.size(-1), device=features.device, dtype=features.dtype)
        salience = (likelihood + 0.016 * positions).softmax(1)
        center = (salience * positions).sum(1)
        spread = 4.0 + 6.5 * (salience * extent).sum(1).sigmoid()
        centers = center[:, None] + spread[:, None] * torch.linspace(-1, 1, 5, device=features.device)
        windows = (-0.5 * ((positions - centers[..., None]) / 2.0).square()).softmax(-1)
        span = torch.einsum("bpr,bdr->bpd", windows, features).flatten(1)
        return F.normalize(self.impression(span), dim=1), role

    def matches(self, similarities: Tensor) -> Tensor:
        return self.match_slope.clamp_min(1) * (similarities - self.match_limit)


def load_name_hearing(path: Path, device: torch.device) -> NameHearing:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-name-hearing-v1":
        raise ValueError("Expected an acoustic listener trained on naming encounters")
    model = NameHearing().to(device)
    model.load_state_dict(saved["weights"])
    model.recall_threshold = float(saved.get("recall_threshold", 0.68))
    return model.eval()


@torch.inference_mode()
def check(ear, teacher, seed, device):
    rng = np.random.default_rng(seed)
    right = role = wrong = misses = 0
    trials = 0
    groups = 12
    for _ in range(groups):
        rows = rng.permutation(len(teacher.names))
        audio, act = teacher.pair(rows, rng, fresh=True)
        impressions, gates = ear(torch.from_numpy(audio).to(device))
        count = len(rows)
        first, second, _ = impressions.split(count)
        paired = (second[:, None, :] * first.reshape(count // 4, 4, NAME_WIDTH).repeat_interleave(4, dim=0)).sum(-1)
        strength, selected = paired.max(-1)
        correct = torch.arange(count, device=device) % 4 == selected
        confident = ear.matches(strength).sigmoid() > 0.68
        expected = torch.from_numpy(act).to(device)
        kinds = gates.argmax(1)
        heard = (kinds[:count] == expected[:count]) & (kinds[count:2 * count] == expected[count:2 * count])
        right += int((correct & confident & heard).sum())
        wrong += int((~correct & confident & heard).sum())
        role += int(heard.sum())
        # A neighboring episode has other names with equally fresh traces.
        unrelated = (second[:, None, :] * first.roll(4, dims=0).reshape(count // 4, 4, NAME_WIDTH)
                     .repeat_interleave(4, dim=0)).sum(-1)
        misses += int((ear.matches(unrelated.max(-1).values).sigmoid() > 0.68).sum())
        trials += count
    return {"comparisons": trials, "both_turns_recognized": role, "four_names_matched_correctly": right,
            "accepted_wrong_name": wrong, "accepted_name_absent_from_memory": misses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4917307)
    parser.add_argument("--steps", type=int, default=4400)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--extra-names", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--repeat-names", action="store_true", help="Practice with Mara saying the name by itself as well")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.extra_names < 0 or not 4 <= args.batch <= 176 + args.extra_names or args.steps <= 0:
        parser.error("Choose a positive step count and at least four names per sample")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    learning, withheld = name_examples(args.seed, assessment=48 + args.extra_names)
    learning = learning + withheld[48:]
    fresh = withheld[:48]
    teacher = NameSpeech.make(learning, args.teacher_voice, args.seed + int(args.repeat_names) * 221,
                              varied=bool(args.extra_names), isolated=args.repeat_names)
    ear = load_name_hearing(args.resume, device).train() if args.resume else NameHearing().to(device)
    optimizer = torch.optim.AdamW(ear.parameters(), lr=0.00042 if args.resume else 0.00055)
    rng = np.random.default_rng(args.seed + 12584)
    last = args.batch
    classes = torch.arange(last, device=device)
    diagonal = torch.eye(last, device=device, dtype=torch.bool)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for step in range(args.steps):
        rows = rng.choice(len(learning), size=last, replace=False)
        air, role = teacher.pair(rows, rng)
        if args.extra_names and step % 2:
            if step % 4 == 1:
                air[:last, :, 1:] = air[:last, :, :-1].copy()
            else:
                air[last:2 * last, :, :-1] = air[last:2 * last, :, 1:].copy()
        impressions, choices = ear(torch.from_numpy(air).to(device))
        named, used, *other = impressions.split(last)
        similarity = named @ used.T
        word = 0.5 * (F.cross_entropy(similarity * 13, classes) + F.cross_entropy(similarity.T * 13, classes))
        confidence = ear.matches(similarity)
        genuine = F.softplus(-confidence[diagonal]).mean()
        mistaken = F.softplus(confidence[~diagonal]).mean()
        hearing = F.cross_entropy(choices, torch.from_numpy(role).to(device))
        loss = word + 0.48 * genuine + 0.85 * mistaken + 1.03 * hearing
        if args.repeat_names:
            pronunciation = other[-1]
            isolated = torch.cat((named @ pronunciation.T, used @ pronunciation.T))
            loss = loss + 0.65 * F.cross_entropy(isolated * 13, classes.repeat(2))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ear.parameters(), 1.7)
        optimizer.step()
        if step == 0 or (step + 1) % 300 == 0 or step + 1 == args.steps:
            accuracy = (similarity.argmax(1) == classes).float().mean().item()
            print(f"{step + 1} sound updates, matched {accuracy:.3f}, turn loss {hearing.item():.3f}", flush=True)
    torch.save({"format": "hearth-name-hearing-v1", "weights": ear.state_dict(), "updates": args.steps, "seed": args.seed},
               out / "hearing.pt")
    (out / "names.json").write_text(json.dumps({"practice": learning, "assessment": fresh}, indent=2) + "\n")
    report = check(ear.eval(), NameSpeech.make(fresh, args.teacher_voice, args.seed + 361, fresh=True), args.seed + 443, device)
    (out / "hearing-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
