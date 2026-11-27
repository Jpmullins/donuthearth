"""Learn when Ember has heard enough of a spatial question to answer it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .answer_readiness import practice
from .hearing_stream import BANDS
from .speech_policy import SpeechPolicy, load_speech_policy
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_training import correct, vocabulary


@torch.inference_mode()
def examples(actor, args, device: torch.device, rng: np.random.Generator):
    with np.load(args.visits) as data:
        selected = rng.permutation(len(data["anchor"]))[:args.samples]
        templates = json.loads(args.phrases.read_text())["questions"]
        catalog, base = vocabulary(templates, data["anchor"][selected], data["direction"][selected])
        audio = WorkshopAudio(catalog, args.teacher_voice, (146, 176), recent_event=True)
        current = torch.as_tensor(data["visible"][selected], device=device)
        moved = torch.as_tensor(data["rearranged"][selected], device=device)
        target, other = (data[key][selected] for key in ("target", "other"))
    heard, owners, audible = [], [], []
    for i, row in enumerate(base):
        sound = audio.clips[catalog[row + rng.integers(len(templates))]][rng.integers(2)]
        for portion in (0.0, rng.uniform(.2, .48), rng.uniform(.5, .65), rng.uniform(.70, .91), 1.0):
            completed = int(len(sound) * portion)
            memory = np.zeros((audio.width, BANDS), dtype=np.float32)
            end = len(memory) - (int(rng.integers(0, 30)) if portion == 1 else 0)
            take = min(end, completed)
            if take:
                memory[end - take:end] = sound[completed - take:completed]
            heard.append(memory)
            owners.append(i)
            audible.append(bool(take))
    experience, padding, eligible = [], [], []
    for begin in range(0, len(heard), 48):
        end = begin + 48
        rows = owners[begin:end]
        audible_view = torch.from_numpy(np.stack(heard[begin:end])).to(device)
        encoded, mask = actor.remember_for_answer(current[rows], audible_view)
        usual = actor.write(encoded, mask)
        reordered = actor.write(*actor.remember_for_answer(moved[rows], audible_view))
        eligible.extend(talking and correct(heard_back, target[i]) and correct(changed, other[i])
                        for i, heard_back, changed, talking in zip(rows, usual, reordered, audible[begin:end], strict=True))
        experience.append(encoded.cpu())
        padding.append(mask.cpu())
    labels = torch.tensor(eligible, dtype=torch.float32)
    group = torch.from_numpy(selected[np.array(owners)] + 790000)
    return torch.cat(experience), torch.cat(padding), labels, group


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visits", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearse", type=Path, nargs="*", default=[])
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=2601707)
    parser.add_argument("--samples", type=int, default=432)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.samples < 20:
        parser.error("Supply at least twenty visits for training and validation")
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, _ = load_stream(args.checkpoint, device)
    previous = [practice(actor, path, args.teacher_voice, args.seed + i, device, paired=True)
                for i, path in enumerate(args.rehearse)]
    survey = examples(actor, args, device, rng)
    data, padding, ready, group = (torch.cat(values).to(device) for values in zip(survey, *previous, strict=True))
    validation = torch.isin(group, survey[-1].unique()[::5].to(device))
    train = (~validation).nonzero().flatten()
    policy = load_speech_policy(args.previous, device).train() if args.previous else SpeechPolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.00055)
    for _ in range(1050):
        rows = train[torch.randint(len(train), (56,), device=device)]
        already_answered = torch.rand(len(rows), device=device) > .83
        recent = (0.68 * already_answered) + torch.rand(len(rows), device=device) * .21
        estimate = policy(data[rows] + .010 * torch.randn_like(data[rows]), padding[rows], recent)
        actual = ready[rows] * ~already_answered
        loss = F.binary_cross_entropy_with_logits(estimate, actual)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        estimated = policy(data[validation], padding[validation], ready.new_zeros(int(validation.sum())))
        actual = ready[validation].bool()
        cutoffs = torch.quantile(estimated, torch.linspace(.05, .95, 28, device=device))
        starts = estimated[:, None] > cutoffs
        timely = (starts & actual[:, None]).sum(0)
        unsupported = (starts & ~actual[:, None]).sum(0)
        pick = (timely - 2 * unsupported).argmax()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-speech-policy-v1", "weights": policy.state_dict(), "answer_aware": True,
                "cutoff": float(cutoffs[pick])}, args.out / "speech.pt")
    summary = {"examples": len(data), "validation": int(validation.sum()), "answerable": int(actual.sum()),
               "starts_with_supported_answer": int(timely[pick]), "starts_without_supported_answer": int(unsupported[pick])}
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
