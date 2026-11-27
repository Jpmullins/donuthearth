"""Teach Ember to try an answer when the sound supplies a useful question."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .care_data import classify as care_classify
from .ear import CaregiverVoice
from .experience_training import _grade
from .hearing_stream import BANDS, HISTORY_TICKS, SLICES
from .question_data import answer_correct, states_answer
from .question_training import physical
from .speech_policy import SpeechPolicy
from .stream_experience import load_stream
from .stream_training import WorkshopAudio


@torch.inference_mode()
def practice(actor, source: Path, teacher: str, seed: int, device: torch.device,
             *, paired: bool = False) -> tuple[torch.Tensor, ...]:
    with np.load(source) as data:
        bodily = "open_frames" in data
        if bodily:
            outcomes = ("open_frames", "blocked_frames", "comfortable_frames") if "comfortable_frames" in data else (
                "open_frames", "blocked_frames")
            questions = data["question"].tolist() * len(outcomes)
            takes = len(data["question"])
            camera = np.concatenate([data[field] for field in outcomes])
            topics = np.tile(data["topic"], len(outcomes))
            scenes = np.tile(data["seed"], len(outcomes))
            wants = [[True] * len(data["topic"]), [False] * len(data["topic"])]
            if len(outcomes) == 3:
                wants.append([bool(topic != 0) for topic in data["topic"]])
            agrees = [value for outcome in wants for value in outcome]
        else:
            keep = np.array([not states_answer(q, t, k)
                             for q, t, k in zip(data["question"], data["traits"], data["topic"], strict=True)])
            questions = data["question"][keep].tolist()
            traits, topics, agreements, scenes = (data[key][keep] for key in ("traits", "topic", "agrees", "seed"))
            agrees = agreements.tolist()
            camera = physical(CaregiverVoice(teacher), traits, (scenes + 4_600_000).tolist())
            if paired:
                changed = traits.copy()
                changed[np.arange(len(traits)), np.where(topics == 3, data["verify"][keep], topics)] ^= 1
                alternate = physical(CaregiverVoice(teacher), changed, (scenes + 4_600_000).tolist())
    recordings = WorkshopAudio(questions, teacher, (136, 157, 180))
    rng = np.random.default_rng(seed)
    histories, views, answers, group = [], [], [], []
    readings = []
    for i, question in enumerate(questions):
        if not paired or not bodily or i < takes:
            signal = recordings.clips[question][rng.integers(3)]
            full = len(signal)
            beginnings = (rng.uniform(0.05, 0.14), rng.uniform(0.15, 0.30),
                          rng.uniform(0.31, 0.51), rng.uniform(0.52, 0.86))
            reading = []
            for heard in (0, *(int(full * part) for part in beginnings), full):
                memory = np.zeros((HISTORY_TICKS * SLICES, BANDS), dtype=np.float32)
                end = len(memory) - int(rng.integers(42) if heard == full else 0)
                retained = min(heard, end)
                if retained:
                    memory[end - retained:end] = signal[heard - retained:heard]
                reading.append((memory, heard > 0))
            readings.append(reading)
        else:
            reading = readings[i % takes]
        for memory, has_sound in reading:
            histories.append(memory)
            views.append(camera[i])
            answers.append((i, has_sound))
            group.append(scenes[i])
    sensory, masks, ready = [], [], []
    for first in range(0, len(histories), 32):
        last = first + 32
        visible = torch.as_tensor(np.stack(views[first:last]), device=device)
        heard = torch.as_tensor(np.stack(histories[first:last]), device=device)
        evidence, mask = actor.remember_for_answer(visible, heard)
        written = actor.write(evidence, mask)
        window = answers[first:last]
        if paired and not bodily:
            changed_view = torch.as_tensor(np.stack([alternate[i] for i, _ in window]), device=device)
            changed_answer = actor.write(*actor.remember_for_answer(changed_view, heard))
        for idx, (answer, (i, any_question)) in enumerate(zip(written, window, strict=True)):
            topic = topics[i]
            if bodily:
                correct = care_classify(answer, int(topic)) is agrees[i]
                focused = True
            else:
                correct = answer_correct(answer, traits[i], int(topic), agrees[i])
                focused = topic == 3 or sum(_grade(answer, traits[i])) == 1
                if paired:
                    compared = changed_answer[idx]
                    agreement = not agrees[i] if topic == 3 else agrees[i]
                    correct &= answer_correct(compared, changed[i], int(topic), agreement)
                    focused &= topic == 3 or sum(_grade(compared, changed[i])) == 1
            ready.append(bool(any_question and correct and focused))
        sensory.append(evidence.cpu())
        masks.append(mask.cpu())
    ready = torch.tensor(ready, dtype=torch.bool)
    if paired and bodily:
        joint = ready.reshape(len(outcomes), takes, -1).all(0)
        ready = joint.repeat(len(outcomes), 1).flatten()
    return torch.cat(sensory), torch.cat(masks), ready.float(), torch.tensor(group)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--rehearse", type=Path, nargs="+", default=[], help="Include questions from earlier lessons")
    parser.add_argument("--paired", action="store_true", help="Practice waiting until a reply follows the current sensory evidence")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=282147)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, _ = load_stream(args.checkpoint, device)
    examples = [practice(model, path, args.teacher_voice, args.seed + i, device, paired=args.paired)
                for i, path in enumerate((args.questions, *args.rehearse))]
    memory, mask, targets, group = (torch.cat(items).to(device) for items in zip(*examples, strict=True))
    groups = group.unique()
    validation = torch.isin(group, groups[torch.randperm(len(groups), device=device)[:len(groups) // 5]])
    train = (~validation).nonzero().flatten()
    if not len(train) or not bool(validation.any()):
        parser.error("Use demonstrations from at least five separate openings")
    policy = SpeechPolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0007)
    # Exercise the same hearing representation the answer writer uses.
    for _ in range(850):
        rows = train[torch.randint(len(train), (52,), device=device)]
        estimate = policy(memory[rows] + 0.012 * torch.randn_like(memory[rows]), mask[rows], memory.new_zeros(len(rows)))
        loss = F.binary_cross_entropy_with_logits(estimate, targets[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
    with torch.inference_mode():
        logits = policy(memory[validation], mask[validation], memory.new_zeros(int(validation.sum())))
        actual = targets[validation].bool()
        cutoffs = torch.cat((logits.new_zeros(1), torch.quantile(logits, torch.linspace(0.1, 0.9, 9, device=device))))
        proposed = logits[:, None] > cutoffs
        right = (proposed & actual[:, None]).sum(0)
        incorrect = (proposed & ~actual[:, None]).sum(0)
        selected = (right - 2 * incorrect).argmax()
        cutoff = float(cutoffs[selected])
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-speech-policy-v1", "weights": policy.state_dict(), "answer_aware": True,
                "cutoff": cutoff, "examples": len(targets)}, args.out / "speech.pt")
    result = {"opportunities": len(targets), "validation_openings": int(group[validation].unique().numel()),
              "validation_samples": int(validation.sum()), "ready_samples": int(actual.sum()),
              "correct_starts": int(right[selected]), "incorrect_starts": int(incorrect[selected])}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
