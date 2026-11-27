"""Rehearse descriptions the listener can understand through Ember's own voice."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from .air import CaregiverEar
from .model import encode
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_data import words
from .survey_training import EarlierLearning, correct, evaluate, vocabulary, writing_loss
from .voice import load_voice, pcm


class Earshot:
    def __init__(self, args, device: torch.device) -> None:
        self.voice = load_voice(args.voice, device)
        self.ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
        self.decoded = {b"": b""}

    def __call__(self, expressions: list[bytes]) -> list[bytes]:
        new = list(dict.fromkeys(line for line in expressions if line not in self.decoded))
        if new:
            with ThreadPoolExecutor(max_workers=6) as workers:
                heard = workers.map(self.ear.hear, map(pcm, self.voice.express(new)))
                self.decoded.update(zip(new, heard, strict=True))
        return [self.decoded[line] for line in expressions]


def practice_forms(teacher: list[str], ear: Earshot) -> list[list[bytes]]:
    # This is listener feedback on a lesson. Runtime speech still comes only from the writer.
    proposed = [[words(form, label) for form in teacher] for label in range(4)]
    distinct = list(dict.fromkeys(line for phrases in proposed for line in phrases))
    heard = dict(zip(distinct, ear(distinct), strict=True))
    return [[line for line in forms if correct(heard[line], label)] for label, forms in enumerate(proposed)]


def learn(actor, args, visits, phrases, by_label, device: torch.device) -> None:
    rng = np.random.default_rng(args.seed)
    catalog, base = vocabulary(phrases["questions"], visits["anchor"], visits["direction"])
    classroom = WorkshopAudio(catalog, args.teacher_voice, (147, 171), recent_event=True)
    views = [torch.as_tensor(visits[key], device=device) for key in ("visible", "rearranged")]
    labels = [visits["target"], visits["other"]]
    previous = EarlierLearning(args, device, rng)
    encoded = [encode(forms, device) for forms in by_label]
    actor.requires_grad_(False)
    for part in (actor.compose, actor.bytes, actor.expression):
        part.requires_grad_(True)
        part.train()
    actor.writing_order.requires_grad_(True)
    optimizer = torch.optim.AdamW((param for param in actor.parameters() if param.requires_grad), lr=.00017)
    for step in range(args.steps):
        between = step % 2
        rows = rng.integers(len(base), size=28)
        form = rng.integers(len(phrases["questions"]), size=len(rows))
        heard = torch.from_numpy(classroom.render(base[rows] + form, rng)).to(device)
        target = torch.stack([encoded[label][rng.integers(len(encoded[label]))] for label in labels[between][rows]])
        with torch.no_grad():
            memory, mask = actor.remember_for_answer(views[between][rows], heard)
            rehearsal = previous.sample(actor, rng)
        loss = writing_loss(actor, memory, mask, target) + .26 * sum(writing_loss(actor, *item) for item in rehearsal)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"{step + 1} feedback updates, loss {loss.item():.3f}", flush=True)
    actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--visits", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--new-wordings", type=Path, required=True)
    parser.add_argument("--care", type=Path, required=True)
    parser.add_argument("--rack", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--request-words", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--voice-variant", default="en-us+m3")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--steps", type=int, default=1050)
    parser.add_argument("--seed", type=int, default=971472)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Choose a positive number of feedback updates")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, source = load_stream(args.checkpoint, device)
    ear = Earshot(args, device)
    phrases = json.loads(args.phrases.read_text())
    fresh = json.loads(args.new_wordings.read_text())["questions"]
    acceptable = practice_forms(phrases["answers"], ear)
    print([[line.decode(errors="replace") for line in forms] for forms in acceptable], flush=True)
    if not all(acceptable):
        raise RuntimeError("The current voice needs more acoustic practice on an unheard description")
    with np.load(args.visits) as visits, np.load(args.held_out) as check:
        if set(zip(visits["anchor"], visits["direction"])) & set(zip(check["anchor"], check["direction"])):
            parser.error("Keep held-out combinations out of the feedback lesson")
        if set(fresh) & set(phrases["questions"]):
            parser.error("Use independent wording for the test")
        learn(actor, args, visits, phrases, acceptable, device)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({**source, "weights": actor.state_dict(), "listen_back_updates": args.steps}, args.out / "ember.pt")
        result = {"written": evaluate(actor, args, check, fresh, device),
                  "recognized": evaluate(actor, args, check, fresh, device, listen_back=ear)}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print({key: value["scores"] for key, value in result.items()}, flush=True)


if __name__ == "__main__":
    main()
