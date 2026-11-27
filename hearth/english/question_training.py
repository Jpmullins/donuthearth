"""Learn to answer the question heard in a shared workshop scene."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .ear import CaregiverVoice
from .experience_data import InspectionReplay, physical_trace
from .experience_training import _grade
from .hearing_stream import BANDS, SLICES
from .model import PAD, encode
from .question_data import TOPICS, answer_correct, states_answer
from .stream_experience import DialogueExperience, StreamExperience, load_stream
from .stream_training import WorkshopAudio


def physical(voice: CaregiverVoice, traits: np.ndarray, seeds: list[int]) -> np.ndarray:
    return np.stack([physical_trace(InspectionReplay(seed, clue, b"", voice, True), seed, already_visible=True)
                     for seed, clue in zip(seeds, traits, strict=True)])


def paired_examples(path: Path, rng: np.random.Generator) -> tuple[list[bytes], list[bytes], np.ndarray]:
    with np.load(path) as data:
        questions, answers, traits = data["question"], data["answer"], data["traits"]
        topics, agrees, checks, proposals = data["topic"], data["agrees"], data["verify"], data["proposed"]
    prompts, spoken, scenes = [], [], []
    for i, question in enumerate(questions):
        topic = topics[i]
        if states_answer(question, traits[i], topic):
            continue
        prompts.append(bytes(question))
        spoken.append(bytes(answers[i]))
        scenes.append(traits[i])
        changed = traits[i].copy()
        changed[checks[i] if topic == 3 else topic] ^= 1
        suitable = (topics == topic) & (traits == changed).all(axis=1)
        if topic == 3:
            suitable &= (agrees != agrees[i]) & (checks == checks[i]) & (proposals == proposals[i])
        partners = np.flatnonzero(suitable)
        if len(partners):
            alternate = rng.choice(partners)
            prompts.append(bytes(question))
            spoken.append(bytes(answers[alternate]))
            scenes.append(changed)
    return prompts, spoken, np.stack(scenes)


def learn(model: DialogueExperience, args: argparse.Namespace, device: torch.device) -> None:
    rng = np.random.default_rng(args.seed)
    prompts, spoken_lines, traits = paired_examples(args.questions, rng)
    spoken = encode(spoken_lines, device)
    print(f"{len(prompts)} grounded dialogue examples including matched scenes", flush=True)
    voice = CaregiverVoice(args.teacher_voice)
    ear = WorkshopAudio(prompts, args.teacher_voice, (134, 157, 181))
    variants = [physical(voice, traits, rng.integers(2_000_000, 9_000_000, len(traits)).tolist())
                for _ in range(10)]
    scenes = torch.tensor(np.stack(variants), device=device)
    with np.load(args.reports) as reports:
        past_frames = torch.as_tensor(reports["physical"], device=device)
        past_words = encode(reports["said"].tolist(), device)
    model.requires_grad_(False)
    for part in (model.compose, model.bytes, model.expression, model.dialogue_ear):
        part.requires_grad_(True)
        part.train()
    model.writing_order.requires_grad_(True)
    model.dialogue_order.requires_grad_(True)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.00027)
    for step in range(args.steps):
        row = rng.integers(len(prompts), size=args.batch)
        variant = rng.integers(len(scenes), size=args.batch)
        questions_heard = torch.from_numpy(ear.render(row, rng, previous_speech=step % 3 == 0)).to(device)
        rehearsal = rng.integers(len(past_frames), size=args.batch // 3)
        camera = torch.cat((scenes[variant, row], past_frames[rehearsal]))
        audible = F.pad(questions_heard, (0, 0, 0, 0, 0, len(rehearsal)))
        words = torch.cat((spoken[row], past_words[rehearsal]))
        length = (words != PAD).sum(1).max().item()
        target = words[:, :length]
        remembered, hidden = model.remember_for_answer(camera + torch.randn_like(camera) * 0.008, audible)
        logits = model.write_logits(remembered, hidden, target[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), target[:, 1:].flatten(), ignore_index=PAD)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(f"{step + 1:5} updates  answer and report loss {loss.item():.3f}", flush=True)
    model.eval()


@torch.inference_mode()
def evaluate(model: StreamExperience, args: argparse.Namespace, device: torch.device,
             *, listen_back: Callable[[list[bytes]], list[bytes]] | None = None) -> dict:
    voice = CaregiverVoice(args.teacher_voice)
    with np.load(args.held_out) as data:
        usable = np.array([not states_answer(q, t, i)
                           for q, t, i in zip(data["question"], data["traits"], data["topic"], strict=True)])
        prompts = data["question"][usable].tolist()
        traits, topics, agrees, checked, original_seeds = (
            data[key][usable] for key in ("traits", "topic", "agrees", "verify", "seed"))
    changed_traits = traits.copy()
    for row, topic in enumerate(topics):
        changed_traits[row, checked[row] if topic == 3 else topic] ^= 1
    seeds = [int(seed) + 8_810_000 for seed in original_seeds]
    camera = torch.tensor(physical(voice, traits, seeds), device=device)
    changed = torch.tensor(physical(voice, changed_traits, seeds), device=device)
    recorder = WorkshopAudio(prompts, args.teacher_voice, (146, 174),
                             recent_event=getattr(args, "recent_event", False),
                             voices=(getattr(args, "voice_variant", "en-us"),))
    rows = np.arange(len(prompts))
    waves = torch.from_numpy(recorder.render(rows, np.random.default_rng(args.seed + 157), previous_speech=False)).to(device)
    blank = waves.new_zeros((len(waves), SLICES, BANDS))
    ordinary = model.write(*model.remember_for_answer(camera, waves))
    unheard = model.write(*model.remember_for_answer(camera, blank))
    counterfactual = model.write(*model.remember_for_answer(changed, waves))
    if listen_back:
        ordinary, unheard, counterfactual = (listen_back(lines) for lines in (ordinary, unheard, counterfactual))
    flip = np.where(topics == 3, ~agrees, agrees)
    correct = np.array([answer_correct(line, fact, int(topic), bool(agree))
                        for line, fact, topic, agree in zip(ordinary, traits, topics, agrees, strict=True)])
    revised = np.array([answer_correct(line, fact, int(topic), bool(agree))
                        for line, fact, topic, agree in zip(counterfactual, changed_traits, topics, flip, strict=True)])
    silent = np.array([answer_correct(line, fact, int(topic), bool(agree))
                       for line, fact, topic, agree in zip(unheard, traits, topics, agrees, strict=True)])
    # Each row has one desired detail. A general description can contain it while missing the turn's purpose.
    def keep_focus(lines: list[bytes]) -> np.ndarray:
        return np.array([not any(s for k, s in enumerate(_grade(line, fact)) if k != topic) if topic < 3 else True
                         for line, fact, topic in zip(lines, traits, topics, strict=True)])

    focused, silence_focused = keep_focus(ordinary), keep_focus(unheard)
    by_topic = {}
    for i, topic in enumerate(TOPICS):
        subset = topics == i
        by_topic[topic] = {"cases": int(subset.sum()), "answered": int((subset & correct).sum()),
                           "focused": int((subset & correct & focused).sum()),
                           "muted": int((subset & silent).sum()),
                           "muted_focused": int((subset & silent & silence_focused).sum()),
                           "both_physical_cases": int((subset & correct & revised).sum())}
    negative = np.flatnonzero((topics == 3) & ~agrees)
    corrections = sum(correct[i] and _grade(ordinary[i], traits[i])[checked[i]] for i in negative)
    return {"false_observations": len(negative), "specific_corrections": int(corrections),
            "examples": [{"question": question.decode("utf-8", errors="replace"),
                          "answer": answer.decode("utf-8", errors="replace"),
                          "changed_scene": other.decode("utf-8", errors="replace")}
                         for question, answer, other in zip(prompts[:25], ordinary[:25], counterfactual[:25], strict=True)],
            "scores": by_topic}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=68140)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) <= 0:
        parser.error("Choose positive training counts")
    with np.load(args.questions) as known, np.load(args.held_out) as unknown:
        if set(known["seed"]) & set(unknown["seed"]):
            parser.error("Use different inspected scenes as test cases")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    previous, source = load_stream(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=True)
    before = evaluate(previous, args, device)
    print("Before question practice", before["scores"], flush=True)
    if isinstance(previous, DialogueExperience):
        model = previous
    else:
        model = DialogueExperience().to(device)
        model.load_state_dict(previous.state_dict(), strict=False)
        model.dialogue_ear.load_state_dict(previous.ear.state_dict())
        with torch.no_grad():
            model.dialogue_order.copy_(previous.acoustic_order)
        model.eval()
    learn(model, args, device)
    torch.save({**source, "format": "hearth-dialogue-v1", "weights": model.state_dict(),
                "dialogue_updates": args.steps}, args.out / "ember.pt")
    after = evaluate(model, args, device)
    print("After question practice", after["scores"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps({"before": before, "learned": after}, indent=2) + "\n")


if __name__ == "__main__":
    main()
