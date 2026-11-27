"""Learn to answer an audible question about a fitting mentioned earlier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .air import CaregiverEar
from .experience import WIDTH
from .followup_data import KINDS, TOPICS
from .followup_memory import Referent
from .hearing_stream import BANDS, HISTORY_TICKS, SLICES
from .inventory import SIZES
from .model import encode
from .stream_experience import GroupedExperience, load_stream
from .stream_training import WorkshopAudio
from .survey_data import words
from .survey_training import writing_loss
from .voice import load_voice, pcm
from .world import COLORS


FRAMES = HISTORY_TICKS * SLICES
RESPONSES = ("It's <color>.", "It's <size>.", "It's <size> and <color>.")


class SpokenPractice:
    def __init__(self, lesson: dict, anchors, synth: str, voices: tuple[str, ...]) -> None:
        self.references = {(int(anchor), side): [words(form, anchor, side) for form in lesson["reference"]]
                           for anchor in set(anchors) for side in range(2)}
        self.others = {kind: [line.encode() for line in lesson[kind]] for kind in KINDS[1:]}
        self.others["echo"] = [words(line, label) for line in RESPONSES for label in range(4)]
        phrases = [p for alternatives in (*self.references.values(), *self.others.values()) for p in alternatives]
        self.recordings = WorkshopAudio(phrases, synth, (149, 164, 177), voices=voices).clips

    def clip(self, line: bytes, variant: int) -> np.ndarray:
        return self.recordings[line][variant % len(self.recordings[line])]

    def sample(self, kind: str, anchor: int, direction: int, rng: np.random.Generator) -> np.ndarray:
        lines = self.references[(anchor, direction)] if kind == "reference" else self.others[kind]
        return self.clip(lines[rng.integers(len(lines))], int(rng.integers(100)))

    @staticmethod
    def context(clip: np.ndarray, rng: np.random.Generator, *, complete: bool,
                earlier: np.ndarray | None = None, stale: bool = False) -> np.ndarray:
        stream = np.zeros((FRAMES, BANDS), dtype=np.float32)
        if stale:
            end = max(0, FRAMES - int(rng.integers(51, 635)))
        elif complete:
            end = FRAMES - int(rng.integers(0, 47))
        else:
            # This clock stops while sound is still arriving, with its future outside the ear.
            end = FRAMES + int(rng.integers(min(9, len(clip) - 1), len(clip)))
        start = end - len(clip)
        if earlier is not None:
            old_end = max(0, start - int(rng.integers(30, 240)))
            size = min(old_end, len(earlier))
            if size:
                stream[old_end - size:old_end] = earlier[-size:] * rng.uniform(0.55, 1.03)
        stream[max(start, 0):min(end, FRAMES)] = clip[max(0, -start):min(len(clip), FRAMES - start)] * rng.uniform(0.57, 1.05)
        return stream

    def examples(self, anchors: np.ndarray, directions: np.ndarray, topics: np.ndarray,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = len(anchors)
        heard = np.zeros((4 * count, FRAMES, BANDS), dtype=np.float32)
        targets = np.zeros((len(heard), 2), dtype=np.float32)
        for i, (anchor, side, topic) in enumerate(zip(anchors, directions, topics, strict=True)):
            aside = self.sample("aside", anchor, side, rng)
            lead = self.sample("reference", anchor, side, rng)
            question = self.sample(TOPICS[topic], anchor, side, rng)
            heard[i] = self.context(lead, rng, complete=True, earlier=aside if i % 3 == 0 else None)
            heard[count + i] = self.context(question, rng, complete=True, earlier=aside if i % 3 else lead)
            targets[i, 0] = targets[count + i, 1] = 1
            echo = self.sample("echo", anchor, side, rng)
            distractor = (aside, lead, question, question, aside, echo)[i % 6]
            heard[2 * count + i] = self.context(distractor, rng, complete=i % 6 in (0, 4, 5), earlier=aside)
            heard[3 * count + i] = self.context((aside, lead, question, echo)[i % 4], rng, complete=True, stale=True)
        return heard, targets, heard[:count]


def learn(actor: GroupedExperience, data, lesson: dict, args, device: torch.device) -> None:
    draws = np.random.default_rng(args.seed)
    chosen = np.flatnonzero(np.isin(data["anchor"], (1, 2)))
    practice = SpokenPractice(lesson, data["anchor"][chosen], args.teacher_voice, ("en-us", "en-us+f2"))
    locations = torch.from_numpy(np.stack((data["visible"], data["rearranged"]))).to(device)
    names = np.stack((data["target"], data["other"]))
    answers = encode([words(line, label) for line in RESPONSES for label in range(4)], device)
    actor.requires_grad_(False)
    actor.followup.requires_grad_(True)
    optimizer = torch.optim.AdamW(actor.followup.parameters(), lr=0.00058)
    for step in range(args.steps):
        rows = draws.choice(chosen, size=args.batch)
        options = draws.integers(2, size=args.batch)
        reversed_side = draws.integers(2, size=args.batch)
        directions = data["direction"][rows] ^ reversed_side
        topics = draws.integers(len(TOPICS), size=args.batch)
        heard, expected, lead = practice.examples(data["anchor"][rows], directions, topics, draws)
        with torch.no_grad():
            physical = locations[options, rows]
            held, _ = actor.followup_view(physical, torch.from_numpy(lead).to(device))
        context, opening = actor.followup_listen(torch.from_numpy(heard).to(device))
        decide = F.binary_cross_entropy_with_logits(opening, torch.from_numpy(expected).to(device))
        memory, masks = actor.followup.retrieve(held, context[args.batch:2 * args.batch])
        reply = writing_loss(actor, memory, masks, answers[topics * 4 + names[options ^ reversed_side, rows]])
        loss = decide + 1.8 * reply
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.followup.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"{step + 1} follow-up updates, turn loss {decide.item():.3f}, reply loss {reply.item():.3f}", flush=True)


def ground(answer: bytes, label: int, topic: str) -> bool:
    said = set(re.findall(rb"[a-z]+", answer.lower()))
    size, color = divmod(int(label), 2)
    sizes = ({b"small", b"little"}, {b"large", b"big"})
    colors = ({b"red"}, {b"blue"})
    if said & (sizes[1 - size] | colors[1 - color]):
        return False
    return bool(said & sizes[size]) == (topic != "color") and bool(said & colors[color]) == (topic != "size")


def place(timeline: np.ndarray, start: int, clip: np.ndarray) -> None:
    offset = start * SLICES
    timeline[offset:offset + len(clip)] = clip


@torch.inference_mode()
def exchanges(actor, data, lesson: dict, args, device: torch.device) -> list[dict]:
    rng = np.random.default_rng(args.seed + 641)
    practice = SpokenPractice(lesson, data["anchor"], args.teacher_voice, (args.voice_variant,))
    rows = []
    for i, (anchor, first_side) in enumerate(zip(data["anchor"], data["direction"], strict=True)):
        offset = int(rng.integers(len(lesson["reference"])))
        leads = [practice.references[(anchor, side)][offset] for side in (first_side, 1 - first_side)]
        topics = ("description", "color", "size")
        kind = topics[i % len(topics)]
        aside = practice.others["aside"][rng.integers(len(practice.others["aside"]))]
        query = practice.others[kind][rng.integers(len(practice.others[kind]))]
        rate = int(rng.integers(3))
        shared = (practice.clip(aside, rate), practice.clip(query, rate))
        start = int(rng.integers(113, 129))
        if max(len(practice.clip(line, rate)) for line in leads) + FRAMES > (start - 2) * SLICES:
            raise ValueError("The reference must leave the microphone before the question arrives")
        cases = [("original", leads[0], None), ("opposite", leads[1], None), ("without_reference", None, None)]
        if args.corrections:
            cases.append(("corrected", leads[0], leads[1]))
        for mode, first, second in cases:
            pause = 52 if second else 0
            question_start = start + pause
            timeline = np.zeros(((190 + (52 if args.corrections else 0)) * SLICES, BANDS), dtype=np.float32)
            if first:
                place(timeline, 2, practice.clip(first, rate))
            if second:
                place(timeline, 2 + pause, practice.clip(second, rate))
            place(timeline, 59 + pause, shared[0])
            place(timeline, question_start, shared[1])
            rows.append({"layout": i, "case": mode, "question": query.decode(), "topic": kind,
                         "reference": first.decode() if first else "", "question_start": question_start,
                         "correction": second.decode() if second else "", "question_end": question_start + len(shared[1]) // SLICES,
                         "target": int(data["other" if mode in ("opposite", "corrected") else "target"][i]),
                         "ticks": [], "saved_tick": None, "timeline": timeline, "said": []})
    for start in range(0, len(rows), 42):
        trials = rows[start:start + 42]
        scene = torch.from_numpy(data["visible"][[row["layout"] for row in trials]]).to(device)
        state = Referent.start(scene, WIDTH)
        hearing = scene.new_zeros((len(scene), FRAMES, BANDS))
        air = torch.from_numpy(np.stack([row.pop("timeline") for row in trials])).to(device)
        for tick in range(air.size(1) // SLICES):
            hearing = torch.cat((hearing[:, SLICES:], air[:, tick * SLICES:(tick + 1) * SLICES]), dim=1)
            heard, gates = actor.followup_listen(hearing)
            store, recall = state.openings(gates)
            if bool(store.any()):
                held, gaze = actor.followup_view(scene[store], hearing[store])
                state.keep(store, held)
                for i, spot in zip(store.nonzero().flatten().tolist(), gaze.tolist(), strict=True):
                    trials[i]["saved_tick"] = tick
                    trials[i]["gaze"] = spot
            if bool(recall.any()):
                replies = actor.write(*actor.followup.retrieve(state.held[recall], heard[recall]))
                for i, reply in zip(recall.nonzero().flatten().tolist(), replies, strict=True):
                    trials[i]["ticks"].append(tick)
                    trials[i]["said"].append(reply.decode(errors="replace"))
    return rows


def grade(rows: list[dict], listen_back=None) -> dict:
    scores = {}
    for trial in rows:
        after_question = [said for tick, said in zip(trial["ticks"], trial["said"], strict=True)
                          if tick >= trial["question_start"]]
        answer = after_question[0].encode() if after_question else b""
        heard = listen_back(answer) if listen_back and answer else answer
        trial["heard"] = heard.decode(errors="replace")
        trial["correct"] = bool(heard) and ground(heard, trial["target"], trial["topic"])
    for mode in dict.fromkeys(row["case"] for row in rows):
        trials = [row for row in rows if row["case"] == mode]
        scores[mode] = {"trials": len(trials), "answered": sum(bool(row["ticks"]) for row in trials),
                        "correct": sum(row["correct"] for row in trials),
                        "spoke_before_question": sum(any(t < row["question_start"] for t in row["ticks"]) for row in trials),
                        "spoke_before_final_250ms": sum(any(row["question_start"] <= t < row["question_end"] - 2
                                                            for t in row["ticks"]) for row in trials),
                        "multiple_turns": sum(len(row["ticks"]) > 1 for row in trials),
                        "by_question": {topic: sum(row["topic"] == topic and row["correct"] for row in trials)
                                        for topic in TOPICS}}
    right = {(row["case"], row["layout"]) for row in rows if row["correct"]}
    scores["both_references"] = sum(mode == "original" and ("opposite", layout) in right for mode, layout in right)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visits", type=Path)
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--new-utterances", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--corrections", action="store_true", help="Also replace the original reference across a pause")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--voice-variant", default="en-us+m3")
    parser.add_argument("--steps", type=int, default=1750)
    parser.add_argument("--batch", type=int, default=54)
    parser.add_argument("--seed", type=int, default=686523)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    actor, checkpoint = load_stream(args.checkpoint, device)
    if not isinstance(actor, GroupedExperience) or actor.survey_navigation is None:
        parser.error("Use Ember's learner with the survey practice")
    held = json.loads(args.new_utterances.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.lesson:
        if args.visits is None or min(args.steps, args.batch) < 1:
            parser.error("Training requires practice layouts and positive update and batch counts")
        lesson = json.loads(args.lesson.read_text())
        if any(set(held[kind]) & set(lesson[kind]) for kind in KINDS):
            parser.error("Use different wording in practice and evaluation")
        actor.add_followup()
        with np.load(args.visits) as data:
            learn(actor, data, lesson, args, device)
        torch.save({**checkpoint, "weights": actor.state_dict(), "with_followup": True, "followup_updates": args.steps},
                   args.out / "ember.pt")
    elif actor.followup is None:
        parser.error("Use a follow-up checkpoint or supply a lesson")
    with np.load(args.held_out) as check:
        if set(check["anchor"]) & {1, 2}:
            parser.error("Keep the two practice references outside of the evaluation")
        trials = exchanges(actor, check, held, args, device)
    written = grade(trials)
    result = {"clock_seconds": 0.125, "written": written, "exchanges": trials}
    if args.voice:
        ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
        voice = load_voice(args.voice, device)
        heard = {}

        def listen_back(line: bytes) -> bytes:
            if line not in heard:
                heard[line] = ear.hear(pcm(voice.express([line])[0]))
            return heard[line]

        result["heard_aloud"] = grade(trials, listen_back)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "exchanges"}, flush=True)


if __name__ == "__main__":
    main()
