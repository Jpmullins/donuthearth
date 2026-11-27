"""Train Ember to bind a heard description and direction to a visible neighbor."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .air import CaregiverEar
from .care_training import care_examples
from .ear import CaregiverVoice
from .hearing_stream import BANDS, SLICES
from .model import PAD, encode
from .question_training import paired_examples, physical
from .stream_experience import GroupedExperience, load_stream
from .stream_training import WorkshopAudio
from .survey_data import words
from .voice import load_voice, pcm


def correct(line: bytes, label: int) -> bool:
    """Score the observer's interpretation of the whole description."""
    vocabulary = set(re.findall(rb"[a-z]+", line.lower()))
    sizes = ({b"small", b"little"}, {b"large", b"big"})
    colors = ({b"red"}, {b"blue"})
    size, color = divmod(int(label), 2)
    return bool(vocabulary & sizes[size] and vocabulary & colors[color]
                and not vocabulary & (sizes[1 - size] | colors[1 - color]))


def vocabulary(templates: list[str], anchors: np.ndarray, directions: np.ndarray) -> tuple[list[bytes], np.ndarray]:
    combinations = sorted(set(zip(anchors.tolist(), directions.tolist(), strict=True)))
    catalog = [words(form, anchor, side) for anchor, side in combinations for form in templates]
    indices = {pair: offset * len(templates) for offset, pair in enumerate(combinations)}
    rows = np.array([indices[(int(anchor), int(side))] for anchor, side in zip(anchors, directions, strict=True)])
    return catalog, rows


class EarlierLearning:
    def __init__(self, args, device: torch.device, rng: np.random.Generator) -> None:
        prompts, answers, shapes = paired_examples(args.rack, rng)
        placement = physical(CaregiverVoice(args.teacher_voice), shapes,
                             rng.integers(21_200_000, 25_000_000, len(shapes)).tolist())
        questions, replies, sensations = care_examples([args.care])
        self.frames = torch.as_tensor(np.concatenate((placement, sensations)), device=device)
        self.audio = WorkshopAudio(prompts + questions, args.teacher_voice, (147, 171), recent_event=True)
        self.answers = encode(answers + replies, device)
        with np.load(args.requests) as requests, np.load(args.request_words) as descriptions:
            self.request_frames = torch.as_tensor(requests["still_hungry"], device=device)
            self.request_answers = encode(descriptions["said"].tolist(), device)

    def sample(self, actor, rng: np.random.Generator):
        previous = rng.integers(len(self.frames), size=16)
        heard = torch.from_numpy(self.audio.render(previous, rng)).to(self.frames.device)
        asking = rng.integers(len(self.request_frames), size=6)
        names = rng.integers(len(self.request_answers), size=len(asking))
        silence = heard.new_zeros((len(asking), SLICES, BANDS))
        request, private = actor.remember_for_answer(self.request_frames[asking], silence)
        earlier, received = actor.remember_for_answer(self.frames[previous], heard)
        return ((earlier, received, self.answers[previous]),
                (actor.intend_to_ask(request), private, self.request_answers[names]))


def writing_loss(actor, memory, mask, expression) -> torch.Tensor:
    target = expression[:, :(expression != PAD).sum(1).max().item()]
    logits = actor.write_logits(memory, mask, target[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), target[:, 1:].flatten(), ignore_index=PAD)


def learn(actor: GroupedExperience, args, data, templates: dict, device: torch.device) -> None:
    rng = np.random.default_rng(args.seed)
    mentor, question_base = vocabulary(templates["questions"], data["anchor"], data["direction"])
    listening = WorkshopAudio(mentor, args.teacher_voice, (143, 175), voices=("en-us", "en-us+f2"), recent_event=True)
    possible = sorted(templates["answers"], key=len)[:14]
    responses = encode([words(text, target) for target in range(4) for text in possible], device)
    frame = [torch.as_tensor(data[key], device=device) for key in ("visible", "rearranged")]
    mark = [torch.as_tensor(data[key], device=device) for key in ("flashes", "moved_flashes")]
    labels = [data[key] for key in ("target", "other")]
    earlier = EarlierLearning(args, device, rng)
    actor.add_survey_focus()
    actor.requires_grad_(False)
    for part in (actor.compose, actor.expression, actor.bytes, actor.survey_focus):
        part.requires_grad_(True)
        part.train()
    actor.writing_order.requires_grad_(True)
    speaking = [value for value in actor.parameters() if value.requires_grad]
    for part in (actor.vision, actor.local_light, actor.events, actor.ear, actor.local_sound,
                 actor.local_groups, actor.broad_groups, actor.view_change):
        part.requires_grad_(True)
    retained = {id(param) for param in speaking}
    perception = [p for p in actor.parameters() if p.requires_grad and id(p) not in retained]
    optimizer = torch.optim.AdamW([{"params": speaking}, {"params": perception, "lr": 0.00013}], lr=0.00031)
    for step in range(args.steps):
        variation = step % 2
        rows = rng.integers(len(frame[0]), size=args.batch)
        heard = listening.render(question_base[rows] + rng.integers(len(templates["questions"]), size=len(rows)), rng)
        views = frame[variation][rows]
        memory, mask = actor.remember_for_answer(views + .002 * torch.randn_like(views), torch.from_numpy(heard).to(device))
        target = responses[labels[variation][rows] * len(possible) + rng.integers(len(possible), size=len(rows))]
        spoken = writing_loss(actor, memory, mask, target)
        flashes = mark[variation][rows]
        shown = flashes / flashes.sum(1, keepdim=True).clamp_min(1e-6)
        focus = -(actor.where_to_look(memory, views.size(1)).log_softmax(dim=1) * shown).sum(1).mean()
        rehearsal = sum(writing_loss(actor, *lesson) for lesson in earlier.sample(actor, rng))
        loss = spoken + .32 * focus + .31 * rehearsal
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 300 == 0 or step + 1 == args.steps:
            print(f"{step + 1} survey updates, reply loss {spoken.item():.3f}, looking loss {focus.item():.3f}", flush=True)
    actor.eval()


@torch.inference_mode()
def evaluate(actor, args, data, templates: list[str], device: torch.device,
             *, listen_back: Callable[[list[bytes]], list[bytes]] | None = None) -> dict:
    rng = np.random.default_rng(args.seed + 125)
    forms = [templates[i] for i in rng.integers(len(templates), size=len(data["anchor"]))]
    original = [words(form, anchor, side) for form, anchor, side in zip(forms, data["anchor"], data["direction"], strict=True)]
    reverse = [words(form, anchor, 1 - side) for form, anchor, side in zip(forms, data["anchor"], data["direction"], strict=True)]
    sound = WorkshopAudio(original + reverse, args.teacher_voice, (149, 172), recent_event=True,
                          voices=(args.voice_variant,))
    count = len(original)
    spoken_seed = args.seed + 1252
    heard = torch.from_numpy(sound.render(np.arange(count), np.random.default_rng(spoken_seed),
                                         previous_speech=False)).to(device)
    opposite = torch.from_numpy(sound.render(np.arange(count, count * 2), np.random.default_rng(spoken_seed),
                                            previous_speech=False)).to(device)
    normal = torch.as_tensor(data["visible"], device=device)
    moved = torch.as_tensor(data["rearranged"], device=device)
    outputs = {}
    focus_check = None
    for name, camera, utterance in (("heard", normal, heard), ("swapped_neighbors", moved, heard),
                                    ("reversed_direction", normal, opposite), ("silent", normal, torch.zeros_like(heard))):
        answers = []
        points = []
        turns, routes = [], []
        for physical_view, audio_view in zip(camera.split(48), utterance.split(48), strict=True):
            memory, mask = actor.remember_for_answer(physical_view, audio_view)
            answers.extend(actor.write(memory, mask))
            if name == "heard" and actor.survey_focus is not None:
                if actor.survey_navigation is not None:
                    base, _ = actor.remember(physical_view, audio_view)
                    anchor = actor.where_to_look(base, physical_view.size(1))[:, :, 0].softmax(-1)
                    _, neighbor = actor.survey_navigation.attended_view(physical_view, audio_view, anchor)
                    coordinates = torch.stack((anchor.argmax(1), neighbor.argmax(1)), dim=-1)
                    turns.extend(actor.survey_navigation.direction_logits(audio_view).argmax(-1).cpu().tolist())
                    routes.extend((actor.survey_navigation.activate(base[:, 0]) > 0).cpu().tolist())
                else:
                    coordinates = actor.where_to_look(memory, physical_view.size(1)).argmax(1)
                points.extend(coordinates.cpu().tolist())
        outputs[name] = listen_back(answers) if listen_back else answers
        if points:
            glow = data["flashes"]
            seen = np.count_nonzero(glow.sum(1), axis=0)
            distance = np.abs(np.array(points) - glow.argmax(1))
            focus_check = {name: int(((distance[:, i] <= 1) & (glow[..., i].sum(1) > 0)).sum())
                           for i, name in enumerate(("reference_within_one_ray", "neighbor_within_one_ray"))}
            focus_check["visibly_marked"] = seen.tolist()
            if turns:
                focus_check["heard_direction"] = int((np.array(turns) == data["direction"]).sum())
                focus_check["looked_to_answer"] = int(np.count_nonzero(routes))
    grade = {name: np.array([correct(line, int(truth)) for line, truth in zip(answers, label, strict=True)])
             for (name, answers), label in zip(outputs.items(), (data["target"], data["other"], data["other"], data["target"]), strict=True)}
    examples = [{"question": q.decode(errors="replace"), "answer": a.decode(errors="replace"),
                 "rearranged": b.decode(errors="replace"), "opposite": c.decode(errors="replace")}
                for q, a, b, c in zip(original[:14], outputs["heard"][:14], outputs["swapped_neighbors"][:14],
                                      outputs["reversed_direction"][:14], strict=True)]
    metrics = {key: int(values.sum()) for key, values in grade.items()}
    metrics.update({"both_physical_cases": int((grade["heard"] & grade["swapped_neighbors"]).sum()),
                    "both_spoken_directions": int((grade["heard"] & grade["reversed_direction"]).sum())})
    return {"layouts": count, "scores": metrics, "focus": focus_check, "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visits", type=Path)
    parser.add_argument("--phrases", type=Path)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--new-wordings", type=Path, required=True)
    parser.add_argument("--care", type=Path)
    parser.add_argument("--rack", type=Path)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--request-words", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only-evaluate", action="store_true")
    parser.add_argument("--voice", type=Path, help="Score the audio heard by an independent recognizer")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--voice-variant", default="en-us+m3")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--steps", type=int, default=4300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=971472)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.only_evaluate and not all((args.visits, args.phrases, args.care, args.rack, args.requests, args.request_words)):
        parser.error("Supply layouts, mentor phrases and earlier dialogue for training")
    if min(args.steps, args.batch) <= 0:
        parser.error("Choose positive training counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, existing = load_stream(args.checkpoint, device)
    if not isinstance(actor, GroupedExperience):
        parser.error("Use the grouped workshop learner")
    test = json.loads(args.new_wordings.read_text())["questions"]
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.held_out) as check:
        result = {}
        if not args.only_evaluate:
            with np.load(args.visits) as data:
                if set(zip(data["anchor"], data["direction"])) & set(zip(check["anchor"], check["direction"])):
                    parser.error("Use independent combinations of reference description and direction in the test")
                phrases = json.loads(args.phrases.read_text())
                if set(test) & set(phrases["questions"]):
                    parser.error("Use independent wordings in the test")
                result["before"] = evaluate(actor, args, check, test, device)
                print("Before survey practice", result["before"]["scores"], flush=True)
                learn(actor, args, data, phrases, device)
            torch.save({**existing, "weights": actor.state_dict(), "survey_updates": args.steps,
                        "with_survey_focus": True}, args.out / "ember.pt")
        result["written"] = evaluate(actor, args, check, test, device)
        if args.voice:
            voice = load_voice(args.voice, device)
            ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
            seen = {b"": b""}

            def hear_back(lines: list[bytes]) -> list[bytes]:
                new = list(dict.fromkeys(line for line in lines if line not in seen))
                if new:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        seen.update(zip(new, pool.map(ear.hear, map(pcm, voice.express(new))), strict=True))
                return [seen[line] for line in lines]

            result["recognized"] = evaluate(actor, args, check, test, device, listen_back=hear_back)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print({mode: values["scores"] for mode, values in result.items()}, flush=True)


if __name__ == "__main__":
    main()
