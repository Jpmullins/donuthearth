"""Teach a byte language model to answer from seen town events and public writing."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .english.language import ByteSource, Language, Shape, loss
from .town import ITEM_LIGHT, Item, Town


TRAIN_WORDS = {
    "count": ("How many red apples are on the table now?", "What's the number of red apples in view?",
              "Can you count the red apples you see?", "Tell me the current number of red apples."),
    "claim": ("The note claims there are {claim} red apples here now. Is it accurate?",
              "Iona says there are {claim} red apples on the table. Do you agree?",
              "Check this report. It says the table holds {claim} red apples now. Is that true?"),
    "change": ("How many red apples did we take off the table since we last looked?",
               "Look at the two visits. How many red apples were taken away?",
               "We took some away. How many fewer red apples are here now?"),
    "fiction": ("In Nell's made-up story the table held {claim} red apples. How many does the story say there were?",
                "Imagine a table with {claim} red apples. How many apples does the imagined table hold?",
                "Listen to the story. There were {claim} red apples on a dragon's table. How many were in the tale?"),
}
TEST_WORDS = {
    "count": ("After that, give me the tally of red apples you can see.",
              "Please count just the red apples that are still there.",
              "What count would you put on the ledger for the red apples now?"),
    "claim": ("Someone wrote down {claim} for the red apples. Does that match what you see?",
              "The latest ledger entry puts the red apples at {claim}. Is the entry correct?",
              "Is this account reliable? It gives {claim} as the number of red apples remaining."),
    "change": ("By how many did the red apple count drop between those looks?",
               "How many red apples are missing, compared with the first time you looked?"),
    "fiction": ("Nell is inventing a scene with {claim} red apples. In her story what was the count?",
                "These events are imaginary. A fox laid out {claim} red apples. How many did it lay out?"),
}
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")


def modeled_reply(kind, answer):
    if kind == "claim":
        return f"{answer}."
    opening = {"count": "I count", "change": "We took away", "fiction": "The story describes"}[kind]
    label = "red apple" if answer == "1" else "red apples"
    return f"{opening} {NUMBERS[int(answer)]} {label}."


@dataclass(frozen=True)
class Exercise:
    seen: np.ndarray
    question: str
    reply: str
    kind: str


def public_count(image):
    """The teaching resident counts the same visible pixels that Ember can see."""
    return int(np.all(image == ITEM_LIGHT["red apple"], axis=-1).sum())


class Lessons:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.world = Town(seed)

    def scenes(self, before, amounts, *, assess=False):
        rng, world = self.rng, self.world
        place = ((6, 14) if rng.random() < 0.45 else (24, 4)) if assess else (
            ((24, 4), (5, 4), (24, 14))[rng.integers(3)]
        )
        world.position[:] = np.asarray(place) + rng.uniform(-0.32, 0.32, 2)
        x, y = place
        shelf = [(x+dx, y+dy) for dx in range(-3, 4) for dy in range(-2, 3)
                 if abs(dx)+abs(dy) <= 4 and (dx or dy) and not world.streets.blocked((x+dx, y+dy))]
        where = rng.choice(len(shelf), before + 4, replace=False)
        names = ["red apple"] * before + ["green apple"] * 3 + ["blue spool"]
        world.items = [Item(name, np.array(shelf[i], dtype=np.float32)) for name, i in zip(names, where, strict=True)]
        witnessed = [world.observe().light]
        for removed in amounts:
            for i in range(before):
                world.items[i].position[:] = (15, 9) if i < removed else shelf[where[i]]
            witnessed.append(world.observe().light)
        return np.stack(witnessed)

    def draw(self, count, *, assess=False, vocabulary=None):
        vocabulary = vocabulary or (TEST_WORDS if assess else TRAIN_WORDS)
        rng = self.rng
        material = []
        kinds = ("count", "claim", "change", "fiction")
        for i in range(count):
            kind = kinds[i % len(kinds)]
            current = int(rng.integers(0, 9))
            before = int(rng.integers(current, 9))
            removed = before - current
            if kind == "change":
                removed = int(rng.integers(0, 9))
                before = int(rng.integers(removed, 9))
            seen = self.scenes(before, (removed,), assess=assess)
            previous, current = map(public_count, seen)
            claim = current if i % 8 == 1 else (current + int(rng.integers(1, 9))) % 9
            if kind == "fiction":
                claim = int(rng.integers(0, 9))
                if not assess and rng.random() < 0.45:
                    seen[:] = 0
            reply = {"count": str(current), "claim": "Yes" if claim == current else "No",
                     "change": str(previous - current), "fiction": str(claim)}[kind]
            spoken = NUMBERS[claim] if not assess and rng.random() < 0.36 else str(claim)
            prompt = rng.choice(vocabulary[kind]).format(claim=spoken)
            material.append(Exercise(seen, prompt, reply, kind))
        return material

    def pairs(self, count, *, vocabulary=None):
        """Keep the exact same writing while the real number of apples changes."""
        first, second = [], []
        rng = self.rng
        for i in range(count):
            claim = int(rng.integers(0, 9))
            alternative = (claim + int(rng.integers(1, 9))) % 9
            if vocabulary is None:
                prompt = TEST_WORDS["claim"][i % len(TEST_WORDS["claim"])].format(claim=claim)
                before = 8
            else:
                spoken = NUMBERS[claim] if rng.random() < 0.33 else str(claim)
                prompt = rng.choice(vocabulary["claim"]).format(claim=spoken)
                before = int(rng.integers(max(claim, alternative), 9))
            exchange = self.scenes(before, (before-claim, before-alternative), assess=vocabulary is None)
            factual, contrary = exchange[[0, 1]], exchange[[0, 2]]
            first.append(Exercise(factual, prompt, "Yes" if public_count(factual[1]) == claim else "No", "claim"))
            second.append(Exercise(contrary, prompt, "Yes" if public_count(contrary[1]) == claim else "No", "claim"))
        return first, second


class GroundedReader(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.language = language
        width = language.shape.width
        self.sight = nn.Sequential(nn.Conv2d(3, 40, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(40, 72, 3, padding=1), nn.GELU())
        self.connect = nn.Sequential(nn.Linear(72, width), nn.LayerNorm(width))
        self.moment = nn.Parameter(torch.zeros(1, 2, 1, width))

    def look(self, scenes):
        surface = self.sight(scenes.flatten(0, 1).permute(0, 3, 1, 2).float() / 255)
        patches = F.adaptive_avg_pool2d(surface, (3, 3)).flatten(2)
        patches = torch.cat((patches, surface.mean((2, 3), keepdim=False)[..., None]), dim=-1)
        tokens = self.connect(patches.transpose(1, 2)).reshape(len(scenes), 2, 10, -1) + self.moment
        return tokens.flatten(1, 2)

    def forward(self, raw, scenes):
        return self.language(raw, self.look(scenes))

    @torch.inference_mode()
    def reply(self, question: bytes, scenes: np.ndarray, *, on_predict=None) -> bytes:
        device = self.moment.device
        raw = list(b"Partner: " + question + b"\nReply: ")
        seen = self.look(torch.from_numpy(scenes[None]).to(device))
        answer = bytearray()
        for _ in range(50):
            prefix = torch.tensor([raw], device=device)
            logits = self.language(prefix, seen)[0, -1]
            byte = int(logits.argmax())
            if on_predict is not None:
                on_predict(byte, logits)
            if byte == 10:
                break
            answer.append(byte)
            raw.append(byte)
        return bytes(answer).strip()


def load_reader(path: Path, device="cpu") -> GroundedReader:
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved.get("format") != "hearth-grounded-reader-v1":
        raise ValueError("Expected a grounded town language checkpoint")
    model = GroundedReader(Language(Shape(**saved["shape"])))
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()


class Exchanges:
    def __init__(self, examples):
        self.examples = examples
        self.scenes = np.stack([row.seen for row in examples])
        lead = [f"Partner: {row.question}\nReply: ".encode() for row in examples]
        answers = [(modeled_reply(row.kind, row.reply) + "\n\n").encode() for row in examples]
        width = max(len(q + a) for q, a in zip(lead, answers, strict=True))
        self.raw = np.zeros((len(lead), width), dtype=np.int64)
        self.answers = np.zeros_like(self.raw, dtype=bool)
        self.weights = np.zeros_like(self.raw, dtype=np.float32)
        self.position = np.asarray([len(q)-1 for q in lead], dtype=np.int64)
        for i, (initial, reply) in enumerate(zip(lead, answers, strict=True)):
            line = initial + reply
            self.raw[i, :len(line)] = np.frombuffer(line, dtype=np.uint8)
            self.answers[i, len(initial):len(line)] = True
            self.weights[i, len(initial):len(line)] = 1
            if examples[i].kind != "claim":
                value = NUMBERS[int(examples[i].reply)].encode()
                offset = line.rindex(value)
                self.weights[i, offset:offset + len(value)] = 4

    def batch(self, rows, device, *, blank=False):
        light = np.zeros_like(self.scenes[rows]) if blank else self.scenes[rows]
        return tuple(torch.from_numpy(data).to(device) for data in (self.raw[rows], self.answers[rows], self.weights[rows], light))


@torch.inference_mode()
def assess(model, dialogue, device, *, blank=False):
    passed, made = [], []
    counts = defaultdict(lambda: [0, 0])
    order = np.argsort(dialogue.position)
    for i in range(0, len(dialogue.raw), 80):
        rows = order[i:i+80]
        raw, _, _, seen = dialogue.batch(rows, device, blank=blank)
        position = torch.from_numpy(dialogue.position[rows]).to(device)
        prefix = raw[:, :position.max().item()+1].clone()
        prefix.masked_fill_(torch.arange(prefix.size(1), device=device)[None] > position[:, None], 0)
        finished = torch.zeros(len(rows), dtype=torch.bool, device=device)
        emitted = []
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lasting = model.look(seen)
            indices = torch.arange(len(rows), device=device)
            for tick in range(50):
                predicted = model.language(prefix, lasting)[indices, position + tick].argmax(-1)
                predicted = predicted.masked_fill(finished, 10)
                emitted.append(predicted)
                finished |= predicted == 10
                if finished.all():
                    break
                prefix = F.pad(prefix, (0, 1))
                prefix[indices, position + tick + 1] = predicted
        phrases = [bytes(parts).decode(errors="replace").split("\n")[0] for parts in torch.stack(emitted, 1).cpu().tolist()]
        for row, phrase in zip(rows, phrases, strict=True):
            ex = dialogue.examples[row]
            words = re.findall(r"[a-z]+|\d+", phrase.lower())
            if ex.kind == "claim":
                answer = words[0] if words else ""
                right = answer == ex.reply.lower()
            else:
                values = [str(NUMBERS.index(word)) if word in NUMBERS else word for word in words
                          if word in NUMBERS or word.isdigit()]
                answer = values[0] if len(values) == 1 else ""
                right = answer == ex.reply
            passed.append((row, right))
            made.append((row, answer))
            counts[ex.kind][0] += int(right)
            counts[ex.kind][1] += 1
    return ({name: {"correct": score, "trials": total} for name, (score, total) in counts.items()},
            [right for _, right in sorted(passed)], [answer for _, answer in sorted(made)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--reading", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2700)
    parser.add_argument("--practice", type=int, default=9200)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--forms", type=Path)
    parser.add_argument("--continue-reader", type=Path)
    parser.add_argument("--contrasts", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.practice, args.updates, args.batch) < 1 or args.contrasts < 0 or (args.contrasts and args.batch < 2):
        parser.error("Choose positive counts and at least two examples per batch for contrasting views")
    torch.set_num_threads(2)
    torch.manual_seed(77561)
    device = torch.device(args.device)
    saved = torch.load(args.language, map_location="cpu", weights_only=True, mmap=True)
    language = Language(Shape(**saved["shape"]))
    language.load_state_dict(saved["weights"])
    del saved["optimizer"], saved["weights"]
    language.to(device)
    model = GroundedReader(language).to(device)
    if args.continue_reader:
        previous = torch.load(args.continue_reader, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(previous["weights"])
        del previous
    language.requires_grad_(False)
    language.layers[-4:].requires_grad_(True)
    language.readout.requires_grad_(True)
    changed = [p for p in language.parameters() if p.requires_grad]
    eyes = [*model.sight.parameters(), *model.connect.parameters(), model.moment]
    optimizer = torch.optim.AdamW([{"params": changed, "lr": 0.000095}, {"params": eyes, "lr": 0.00060}],
                                  fused=device.type == "cuda")
    source = ByteSource(args.reading, 224)
    rng = np.random.default_rng(60417)
    since = monotonic()
    forms = None if args.forms is None else json.loads(args.forms.read_text())
    train = Exchanges(Lessons(9443868).draw(args.practice, vocabulary=forms))
    opposing = None
    if args.contrasts:
        cases = Lessons(3771292).pairs(args.contrasts, vocabulary=forms or TRAIN_WORDS)
        opposing = Exchanges([side for pair in zip(*cases, strict=True) for side in pair])
    held = Exchanges(Lessons(5817784).draw(720, assess=True))
    paired = tuple(Exchanges(cases) for cases in Lessons(3125891).pairs(240))
    print(f"Prepared {len(train.raw)} observed scenes and {len(held.raw)} new observations", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.updates + 1):
        contrastive = opposing is not None and step % 3 != 0
        if contrastive:
            ids = rng.integers(0, len(opposing.raw) // 2, args.batch // 2)
            selected = (ids[:, None] * 2 + np.array([0, 1])).ravel()
            batch = opposing
        else:
            selected = rng.integers(0, len(train.raw), args.batch)
            batch = train
        raw, answer, emphasis, sight = batch.batch(selected, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            expression = model(raw[:, :-1], sight)
            mask = answer[:, 1:]
            weight = emphasis[:, 1:][mask]
            detail = F.cross_entropy(expression[mask], raw[:, 1:][mask], reduction="none")
            talked = (detail * weight).sum() / weight.sum()
            if contrastive:
                offset = torch.from_numpy(batch.position[selected]).to(device)
                candidates = expression[torch.arange(len(selected), device=device), offset]
                confidence = (candidates[:, ord("Y")] - candidates[:, ord("N")]).reshape(-1, 2)
                talked = talked + 0.35 * F.softplus(1.6 + confidence[:, 1] - confidence[:, 0]).mean()
            regular = loss(language, source.sample(10, rng, device)) if step % 4 == 0 else talked.new_zeros(())
            objective = talked + 0.35 * regular
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(changed + eyes, 1)
        optimizer.step()
        if step == 1 or step % 200 == 0:
            print(f"{step} updates, reply loss {talked.item():.3f}, {monotonic()-since:.1f}s", flush=True)
    with_view, _, _ = assess(model.eval(), held, device)
    blank, _, _ = assess(model, held, device, blank=True)
    _, yes, actual = assess(model, paired[0], device)
    _, no, altered = assess(model, paired[1], device)
    paired_correct = sum(x and y and a != b for x, y, a, b in zip(yes, no, actual, altered, strict=True))
    report = {"ordinary": with_view, "blank_view": blank,
              "paired_claims": {"correct_on_both_views": paired_correct, "pairs": len(yes)}}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"format": "hearth-grounded-reader-v1", "shape": saved["shape"], "weights": model.state_dict(),
                "language_bytes": saved["training_bytes"], "updates": args.updates}, args.out / "reader.pt")
    print(report, flush=True)


if __name__ == "__main__":
    main()
