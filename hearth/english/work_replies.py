"""Practice telling a request to describe a fitting from a request to grip it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .followup_training import RESPONSES, SpokenPractice, TOPICS
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_data import words
from .work_attention import load_work_attention
from .work_dialogue import TURNS


class Exchanges:
    def __init__(self, lesson, work, synthesizer, seed, speaker) -> None:
        draw = np.random.default_rng(seed)
        self.questions = [line.encode() for topic in TOPICS for line in lesson[topic]]
        work_turns = [[words(line, label) for line in work[kind] for label in range(4)] for kind in TURNS]
        others = [line for group in work_turns for line in draw.choice(group, size=min(len(group), 112), replace=False)]
        others += [line.encode() for line in lesson["aside"]]
        others += [words(line, label, side) for line in lesson["reference"][:32] for label in range(4) for side in range(2)]
        self.echoes = [words(line, label) for line in RESPONSES for label in range(4)]
        others += self.echoes
        self.others = list(dict.fromkeys(others))
        self.pressure = WorkshopAudio(self.questions + self.others, synthesizer, (150, 173), voices=speaker, workers=8).clips

    def hear(self, batch: int, rng: np.random.Generator):
        activity, targets = [], []
        for i in range(batch):
            mode = i % 10
            question = mode <= 4
            complete = mode not in (3, 7, 8)
            possibilities = self.questions if question else self.others
            clips = self.pressure[rng.choice(possibilities)]
            current = clips[rng.integers(len(clips))]
            prior = None
            if mode in (1, 2, 6, 7, 8, 9):
                previous = self.pressure[rng.choice(self.questions)][0]
                if mode in (2, 6, 8, 9):
                    echo = self.pressure[rng.choice(self.echoes)][0] * 0.22
                    gap = np.zeros((rng.integers(22, 46), previous.shape[-1]), dtype=previous.dtype)
                    previous = np.concatenate((previous, gap, echo))
                prior = previous
            elif mode != 0:
                prior = self.pressure[rng.choice(self.others)][0]
            activity.append(SpokenPractice.context(current, rng, complete=complete, earlier=prior, stale=mode in (4, 9)))
            targets.append(mode <= 2)
        return np.stack(activity), np.array(targets, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-attention", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--work-dialogue", type=Path, required=True)
    parser.add_argument("--held-questions", type=Path, required=True)
    parser.add_argument("--held-work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--batch", type=int, default=84)
    parser.add_argument("--seed", type=int, default=9416665)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) <= 0:
        parser.error("Choose positive training counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    learner, _ = load_stream(args.checkpoint, device)
    policy = load_work_attention(args.work_attention, device).requires_grad_(False)
    policy.add_reply_gate()
    policy.reply.requires_grad_(True)
    examples, requests, test, new_work = (json.loads(path.read_text()) for path in
                                         (args.lesson, args.work_dialogue, args.held_questions, args.held_work))
    if any(set(examples[k]) & set(test[k]) for k in TOPICS) or any(set(requests[k]) & set(new_work[k]) for k in TURNS):
        parser.error("Use different lesson and comparison wording")
    speaker = ("en-us", "en-us+m2", "en-us+f2")
    dialogue = Exchanges(examples, requests, args.teacher_voice, args.seed, speaker)
    optimizer = torch.optim.AdamW(policy.reply.parameters(), lr=0.0016)
    for step in range(args.steps):
        audio, expected = dialogue.hear(args.batch, rng)
        sound = torch.from_numpy(audio).to(device)
        with torch.no_grad():
            acting = policy.hear_turn(learner, sound)
            conversing, _ = learner.followup_listen(sound)
        predicted = policy.reply_to(acting, conversing)
        loss = F.binary_cross_entropy_with_logits(predicted, torch.from_numpy(expected).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(f"{step + 1} response updates, loss {loss.item():.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    stored = torch.load(args.work_attention, map_location="cpu", weights_only=True)
    torch.save({**stored, "weights": policy.state_dict(), "reply_gate": True, "reply_updates": args.steps},
               args.out / "attention.pt")
    comparison = Exchanges(test, new_work, args.teacher_voice, args.seed + 80515, ("en-us+m3",))
    scores = {"samples": 0, "questions": 0, "old": 0, "new": 0, "old_false_replies": 0, "new_false_replies": 0}
    with torch.inference_mode():
        for _ in range(10):
            audio, expected = comparison.hear(96, rng)
            sound = torch.from_numpy(audio).to(device)
            acting = policy.hear_turn(learner, sound)
            conversing, existing = learner.followup_listen(sound)
            revised = policy.reply_to(acting, conversing).sigmoid().cpu().numpy() >= 0.76
            previous = existing[:, 1].sigmoid().cpu().numpy() >= 0.76
            scores["samples"] += len(expected)
            scores["questions"] += int(expected.sum())
            for name, read in (("old", previous), ("new", revised)):
                scores[name] += int((read & (expected == 1)).sum())
                scores[f"{name}_false_replies"] += int((read & (expected == 0)).sum())
    (args.out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores, flush=True)


if __name__ == "__main__":
    main()
