"""Practice referring to what moves, where it goes, and what arrived."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import RAYS
from .delivery_body import QuietDelivery
from .delivery_dialogue import KINDS, SPOOL_COLORS, TRAY_COLORS, render
from .delivery_mind import ASK_SPOOL, ASK_TRAY, DELIVER, PICK, PLACE, SPEECH, DeliveryMind
from .followup_training import FRAMES, SpokenPractice
from .hearing_stream import BANDS
from .inventory import SIZES
from .model import encode
from .stream_experience import GroupedExperience, load_stream
from .stream_training import WorkshopAudio
from .survey_training import writing_loss


ROLE = {"talk": SPEECH, "deliver": DELIVER, "pick_up": PICK, "put_down": PLACE, "ask_spool": ASK_SPOOL, "ask_tray": ASK_TRAY}
SPOOL_REPLIES = tuple(f"It was the {size} {color} spool.".encode() for size in SIZES for color in SPOOL_COLORS)
TRAY_REPLIES = tuple(f"I put it in the {color} tray.".encode() for color in TRAY_COLORS)
UNSEEN = {(0, 2, 0), (1, 2, 1)}
WRITER_PARTS = ("compose.", "bytes.", "expression.", "writing_order")


def load_writer(learner, stored: dict) -> None:
    if "writer" in stored:
        learner.load_state_dict(stored["writer"], strict=False)


class DeliverySpeech:
    def __init__(self, lesson: dict, args, *, fresh: bool = False) -> None:
        self.lines = {}
        for kind, action in ROLE.items():
            for size in range(2):
                for color in range(3):
                    for tray in range(2):
                        if action == DELIVER and ((size, color, tray) in UNSEEN) != fresh:
                            continue
                        self.lines[action, size, color, tray] = [render(form, size, color, tray) for form in lesson[kind]]
        all_lines = list(dict.fromkeys(line for forms in self.lines.values() for line in forms))
        all_lines.extend(SPOOL_REPLIES + TRAY_REPLIES)
        self.memory = WorkshopAudio(all_lines, args.teacher_voice, (146, 169, 181) if fresh else (148, 174),
                                    voices=(args.novel_voice,) if fresh else ("en-us", "en-us+f2"), workers=8).clips
        self.words = all_lines

    def sample(self, action, size, color, tray, rng) -> np.ndarray:
        lines = self.lines[action, size, color, tray]
        return self.clip(lines[rng.integers(len(lines))], rng)

    def clip(self, line: bytes, rng) -> np.ndarray:
        voices = self.memory[line]
        return voices[rng.integers(len(voices))]

    def windows(self, labels: np.ndarray, actions: np.ndarray, rng, *, fresh: bool = False) -> tuple[np.ndarray, np.ndarray]:
        width = len(actions)
        n = width if fresh else 2 * width
        result = np.zeros((n, FRAMES, BANDS), dtype=np.float32)
        categories = np.zeros(n, dtype=np.int64)
        categories[:width] = actions
        for i, (action, (size, color, tray)) in enumerate(zip(actions, labels, strict=True)):
            wave = self.sample(action, size, color, tray, rng)
            prior = self.clip(self.words[rng.integers(len(self.words))], rng) if i % 3 else None
            result[i] = SpokenPractice.context(wave, rng, complete=True, earlier=prior)
            if not fresh:
                case = i % 4
                if case == 0:
                    result[width + i] = SpokenPractice.context(wave, rng, complete=True, stale=True, earlier=prior)
                elif case in (1, 2):
                    result[width + i] = SpokenPractice.context(wave, rng, complete=False, earlier=prior)
                elif prior is not None:
                    result[width + i] = SpokenPractice.context(prior, rng, complete=True, stale=True)
        return result, categories


def camera_samples(seed: int, count: int, *, fresh: bool = False) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    world = QuietDelivery(count, seed, held_pairs=fresh, quiet=True, decision_model=None, caregiver=None)
    rows = np.arange(count)
    slot = world.fault_site.copy()
    tray_slot = world.wanted_tray.copy()
    if not fresh:
        for i in rows:
            if (world.sizes[i, slot[i]], world.colors[i, slot[i]], tray_slot[i]) in UNSEEN:
                tray_slot[i] ^= 1
    item = world.centers[rows, slot].copy()
    tray = world.trays[rows, tray_slot]
    trait = np.column_stack((world.sizes[rows, slot], world.colors[rows, slot], tray_slot))

    def see(where):
        sample = []
        for moment in range(3):
            offset = rng.uniform(-0.065, 0.065, count) if moment < 2 else 0
            world.feet += (where + offset - world.body_position)[:, None]
            sample.append(world.physical_view())
        return np.stack(sample, axis=1)

    motion = rng.uniform(-0.10, 1.0, count)
    orbit = np.where(rng.random(count) < 0.5, motion * tray, -motion * item)
    present = see(orbit)
    aim = np.stack((item, tray), axis=1) - orbit[:, None]
    labels = (1 - abs(aim[:, :, None] - world.offsets) / 0.79).clip(min=0)
    labels /= labels.sum(2, keepdims=True).clip(min=1e-6)
    pickup = see(item + rng.uniform(-0.26, 0.26, count))
    world.centers[rows, slot] = tray
    landing = see(tray + rng.uniform(-0.28, 0.28, count))
    return present, labels.astype(np.float32), pickup, landing, trait


def answers(traits, actions, device):
    forms = [SPOOL_REPLIES[3 * size + color] if act == ASK_SPOOL else TRAY_REPLIES[tray]
             for (size, color, tray), act in zip(traits, actions, strict=True)]
    return encode(forms, device)


def train(mind: DeliveryMind, learner, voices: DeliverySpeech, args, device):
    frame, spots, pickup, landing, labels = camera_samples(args.seed + 6425, args.scenes)
    frame, spots, pickup, landing = (torch.from_numpy(arr).to(device) for arr in (frame, spots, pickup, landing))
    rng = np.random.default_rng(args.seed)
    learner.requires_grad_(False)
    writing = []
    for key, param in learner.named_parameters():
        if key.startswith(WRITER_PARTS):
            param.requires_grad_(True)
            writing.append(param)
    optimizer = torch.optim.AdamW([{"params": mind.parameters()}, {"params": writing, "lr": 0.00017}], lr=0.00055)
    known = np.array([DELIVER, DELIVER, DELIVER, PICK, PICK, PLACE, PLACE, ASK_SPOOL, ASK_SPOOL, ASK_TRAY, ASK_TRAY, SPEECH])
    for step in range(args.steps):
        rows = rng.integers(len(labels), size=args.batch)
        plan = rng.choice(known, size=args.batch)
        audio, roles = voices.windows(labels[rows], plan, rng)
        sound = torch.from_numpy(audio).to(device)
        target, opening, event = mind.listen(learner, sound)
        selected = mind.locate(mind.see(frame[rows]), target[:args.batch])
        categories = torch.from_numpy(roles).to(device)
        listen = F.cross_entropy(opening, categories)
        part = categories[:args.batch]
        asked = torch.stack(((part == DELIVER) | (part == PICK), (part == DELIVER) | (part == PLACE)), dim=-1)
        gaze = -(selected.log_softmax(-1) * spots[rows]).sum(-1)
        grounding = (gaze * asked).sum() / asked.sum().clamp_min(1)

        asking = (plan == ASK_SPOOL) | (plan == ASK_TRAY)
        reply = listen.new_zeros(())
        if asking.any():
            memories = torch.stack((mind.see(pickup[rows[asking]])[:, 0, :, RAYS // 2],
                                    mind.see(landing[rows[asking]])[:, 1, :, RAYS // 2]), dim=1)
            public, hidden = mind.compose(memories, event[:args.batch][asking])
            reply = writing_loss(learner, public, hidden, answers(labels[rows[asking]], plan[asking], device))
        loss = listen + grounding + 0.68 * reply
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 225 == 0 or step + 1 == args.steps:
            print(f"{step + 1} handover updates  hearing {listen.item():.3f}  gaze {grounding.item():.3f}  reply {reply.item():.3f}",
                  flush=True)


@torch.inference_mode()
def grade(mind, learner, voices, args, device):
    rng = np.random.default_rng(args.seed + 810529)
    frame, spots, pickup, landing, labels = camera_samples(args.seed + 8917, 480, fresh=True)
    result = {}
    for role, kind in ((DELIVER, "delivery"), (PICK, "pickup"), (PLACE, "destination"),
                       (ASK_SPOOL, "reported_spool"), (ASK_TRAY, "reported_tray"), (SPEECH, "side_conversation")):
        actions = np.full(len(labels), role)
        audio, _ = voices.windows(labels, actions, rng, fresh=True)
        hits, gazes, written = [], [], []
        for start in range(0, len(audio), 48):
            rows = slice(start, start + 48)
            target, choice, event = mind.listen(learner, torch.from_numpy(audio[rows]).to(device))
            probability, answer = choice.softmax(-1).max(-1)
            hits.extend(torch.where(probability >= 0.79, answer, SPEECH).tolist())
            if role in (DELIVER, PICK, PLACE):
                current = torch.from_numpy(frame[rows]).to(device)
                gazes.extend(mind.locate(mind.see(current), target).argmax(-1).cpu().tolist())
            if role in (ASK_SPOOL, ASK_TRAY):
                memories = torch.stack((mind.see(torch.from_numpy(pickup[rows]).to(device))[:, 0, :, RAYS // 2],
                                        mind.see(torch.from_numpy(landing[rows]).to(device))[:, 1, :, RAYS // 2]), dim=1)
                written.extend(learner.write(*mind.compose(memories, event)))
        recognized = np.array(hits) == role
        result[kind] = {"samples": len(labels), "right_turn": int(recognized.sum())}
        if gazes:
            gaze = np.abs(np.array(gazes) - spots.argmax(-1)) <= 1
            axes = [0, 1] if role == DELIVER else [int(role == PLACE)]
            result[kind]["turn_and_focus"] = int((recognized & gaze[:, axes].all(1)).sum())
        if written:
            expected = [SPOOL_REPLIES[3 * row[0] + row[1]] if role == ASK_SPOOL else TRAY_REPLIES[row[2]] for row in labels]
            correct = np.array([line == reply for line, reply in zip(written, expected, strict=True)])
            result[kind]["turn_and_answer"] = int((correct & recognized).sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--novel-voice", default="en-us+m3")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--scenes", type=int, default=7800)
    parser.add_argument("--seed", type=int, default=552371)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.width, args.depth, args.steps, args.batch, args.scenes) < 1 or args.width % 4:
        parser.error("Choose positive dimensions, with a width divisible by four")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_stream(args.checkpoint, device)
    if not isinstance(learner, GroupedExperience):
        parser.error("Use Ember's learned continuous ear")
    past, test = (json.loads(p.read_text()) for p in (args.lesson, args.fresh))
    if any(set(past[k]) & set(test[k]) for k in KINDS):
        parser.error("Keep new phrasing out of the training set")
    model = DeliveryMind(args.width, args.depth).to(device)
    capacity = sum(p.numel() for p in model.parameters())
    args.out.mkdir(parents=True, exist_ok=True)
    train(model, learner, DeliverySpeech(past, args), args, device)
    writer = {k: p for k, p in learner.state_dict().items() if k.startswith(WRITER_PARTS)}
    torch.save({"format": "hearth-delivery-mind-v1", "weights": model.state_dict(), "writer": writer,
                "width": args.width, "depth": args.depth, "updates": args.steps, "scenes": args.scenes},
               args.out / "mind.pt")
    result = grade(model.eval(), learner.eval(), DeliverySpeech(test, args, fresh=True), args, device)
    (args.out / "metrics.json").write_text(json.dumps({"parameters": capacity, **result}, indent=2) + "\n")
    print(capacity, result, flush=True)


if __name__ == "__main__":
    main()
