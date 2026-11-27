"""Learn when speech calls for a bodily response, and where that response belongs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, RAYS
from .followup_training import FRAMES, RESPONSES, SpokenPractice
from .hearing_stream import BANDS
from .stream_experience import GroupedExperience, load_stream
from .stream_training import WorkshopAudio
from .survey_data import QuietSurvey, words
from .work_attention import NAMED, RELEASE, SHARED, TALK, WorkAttention


class WorkshopTurns:
    def __init__(self, lines: dict, context: dict, synthesizer: str, voices: tuple[str, ...], *, vary: bool = False) -> None:
        self.forms = {(kind, label): [words(form, label) for form in lines[name]]
                      for kind, name in enumerate(("talk", "named", "shared", "release")) for label in range(4)}
        self.dialogue = [line.encode() for key, group in context.items() if key != "reference" for line in group]
        self.dialogue.extend(words(line, label, side) for line in context["reference"] for label in range(4) for side in range(2))
        self.dialogue.extend(words(line, label) for line in RESPONSES for label in range(4))
        turns = [line for group in self.forms.values() for line in group]
        self.vary = vary
        self.recordings = WorkshopAudio(turns + self.dialogue, synthesizer, (150, 177) if vary else (149, 160, 178),
                                        voices=voices, workers=8).clips

    def line(self, kind: int, label: int, rng: np.random.Generator) -> bytes:
        return rng.choice(self.forms[kind, label])

    def sound(self, line: bytes, rng: np.random.Generator) -> np.ndarray:
        clips = self.recordings[line]
        selected = clips[rng.integers(len(clips))]
        if not self.vary:
            return selected
        clock = np.linspace(0, len(selected) - 1, round(len(selected) * rng.uniform(0.89, 1.13)))
        before = clock.astype(int)
        portion = (clock - before).astype(np.float32)[:, None]
        return selected[before] * (1 - portion) + selected[(before + 1).clip(max=len(selected) - 1)] * portion

    def experience(self, label: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        count = len(label)
        audio = np.zeros((count * 2, FRAMES, BANDS), dtype=np.float32)
        kind = rng.integers(0, 4, size=count)
        for i, (role, target) in enumerate(zip(kind, label, strict=True)):
            old = self.sound(rng.choice(self.dialogue), rng)
            line = self.line(role, target, rng)
            current = self.sound(line, rng)
            audio[i] = SpokenPractice.context(current, rng, complete=True, earlier=old if i % 3 else None)
            if i % 4 == 0:
                audio[count + i] = SpokenPractice.context(current, rng, complete=True, stale=True)
            elif i % 4 == 1:
                audio[count + i] = SpokenPractice.context(current, rng, complete=False, earlier=old)
            else:
                audio[count + i] = SpokenPractice.context(old, rng, complete=True)
        return audio, np.concatenate((kind, np.zeros(count, dtype=int)))


def physical_examples(seed: int, count: int) -> tuple[np.ndarray, ...]:
    """Record two views of the same fitting from different body positions."""
    rng = np.random.default_rng(seed)
    room = QuietSurvey(count, seed, access="partner", quiet=True)
    row = np.arange(count)
    site = rng.integers(4, size=count)
    fitting = room.centers[row, site]
    original = rng.uniform(-0.43, 0.43, count)
    approaching = original + rng.uniform(-0.35, 1.32, count) * (fitting - original) + rng.uniform(-0.22, 0.22, count)
    approaching = np.clip(approaching, fitting - 2.19, fitting + 2.19).clip(-2.05, 2.05)

    def take(position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        views = []
        for offset in np.linspace(-1.0, 0.0, 8):
            moving = position + offset * rng.uniform(-0.15, 0.15, count)
            room.feet += (moving - room.body_position)[:, None]
            views.append(room.physical_view())
        room.marked[row, site] = True
        flash = (room.physical_view() - views[-1])[:, :LIGHT_END].reshape(count, RAYS, LIGHT_CHANNELS)
        room.marked[row, site] = False
        weights = flash.clip(min=0).sum(-1)
        return np.stack(views, axis=1), weights / weights.sum(1, keepdims=True).clip(min=1e-6)

    seen, marker = take(original)
    later, later_marker = take(approaching)
    return seen, marker, later, later_marker, 2 * room.sizes[row, site] + room.colors[row, site]


def attended(learner, physical: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    light = learner.survey_navigation.lights(physical)
    return (learner.survey_navigation.glimpse(light) * weights[:, None]).sum(-1)


def learn(learner, policy: WorkAttention, speech: WorkshopTurns, args, device: torch.device) -> None:
    views, markers, current, targets, labels = physical_examples(args.seed + 6916, 4400)
    views, markers, current, targets = (torch.from_numpy(value).to(device) for value in (views, markers, current, targets))
    draws = np.random.default_rng(args.seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.00067)
    for step in range(args.steps):
        rows = draws.integers(len(labels), size=args.batch)
        air, role = speech.experience(labels[rows], draws)
        with torch.no_grad():
            noise = torch.rand_like(markers[rows]) * 0.026
            teacher = markers[rows] + noise
            teacher = teacher / teacher.sum(1, keepdim=True).clamp_min(1e-6)
            held = attended(learner, views[rows], teacher)
        saying, logits = policy.listen(learner, torch.from_numpy(air).to(device))
        kinds = torch.from_numpy(role).to(device)
        ready = F.cross_entropy(logits, kinds)
        heard_named = kinds[:args.batch] == NAMED
        scene = current[rows] if step % 2 else views[rows]
        mark = targets[rows] if step % 2 else markers[rows]
        resolved = policy.detail(learner, scene)
        named = policy.aim(resolved[heard_named], saying[:args.batch][heard_named])
        recall = policy.aim(resolved, policy.recollection(held))

        def selecting(scores, target):
            return -(scores.log_softmax(-1) * target).sum(-1).sum() / max(1, len(scores))

        location = selecting(named, mark[heard_named])
        remembered = selecting(recall, mark)
        loss = ready + location + remembered
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"{step + 1} updates, heard action {ready.item():.3f}, named view {location.item():.3f}, "
                  f"remembered view {remembered.item():.3f}", flush=True)


@torch.inference_mode()
def grade(learner, policy, speech: WorkshopTurns, seed: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    views, markers, current, targets, labels = physical_examples(seed, 512)
    frames, marker, latter = (torch.from_numpy(value).to(device) for value in (views, markers, current))
    result = {}
    for role, name in ((TALK, "conversation"), (NAMED, "named"), (SHARED, "shared"), (RELEASE, "release")):
        windows = np.stack([SpokenPractice.context(speech.sound(speech.line(role, label, rng), rng), rng, complete=True)
                            for label in labels])
        chosen, focus = [], []
        for start in range(0, len(windows), 48):
            rows = slice(start, start + 48)
            query, logits = policy.listen(learner, torch.from_numpy(windows[rows]).to(device))
            chosen.extend(logits.argmax(-1).tolist())
            if role in (NAMED, SHARED):
                if role == SHARED:
                    query = policy.recollection(attended(learner, frames[rows], marker[rows]))
                focus.extend(policy.aim(policy.detail(learner, latter[rows]), query).argmax(-1).tolist())
        result[name] = {"heard": int((np.array(chosen) == role).sum()), "trials": len(windows)}
        if focus:
            correct = np.abs(np.array(focus) - targets.argmax(-1)) <= 1
            result[name]["focused"] = int(correct.sum())
            result[name]["heard_and_focused"] = int((correct & (np.array(chosen) == role)).sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--earlier-dialogue", type=Path, required=True)
    parser.add_argument("--work-held-out", type=Path, required=True)
    parser.add_argument("--earlier-held-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=919991)
    parser.add_argument("--steps", type=int, default=2900)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--local-evidence", action="store_true", help="Practice with more tempi, voices and acoustic contexts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Choose positive training counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    learner, _ = load_stream(args.checkpoint, device)
    if not isinstance(learner, GroupedExperience) or learner.followup is None:
        parser.error("Use the learner with the delayed-reference practice")
    learner.requires_grad_(False)
    lesson, previous, later, fresh = (json.loads(p.read_text()) for p in
                                      (args.lesson, args.earlier_dialogue, args.work_held_out, args.earlier_held_out))
    if any(set(lesson[k]) & set(later[k]) for k in lesson):
        parser.error("Use independent practice and test turns")
    policy = WorkAttention(local_evidence=args.local_evidence).to(device)
    voices = ("en-us", "en-us+f2", "en-us+m2") if args.local_evidence else ("en-us", "en-us+f2")
    sound = WorkshopTurns(lesson, previous, args.teacher_voice, voices, vary=args.local_evidence)
    learn(learner, policy, sound, args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-work-attention-v1", "weights": policy.state_dict(), "updates": args.steps,
                "local_evidence": args.local_evidence},
               args.out / "attention.pt")
    sound = WorkshopTurns(later, fresh, args.teacher_voice, ("en-us+m3",))
    result = grade(learner, policy.eval(), sound, args.seed + 159336, device)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
