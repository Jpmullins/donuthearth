"""Practice reporting a delivery by observing exchanges between workshop partners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import HEARING_END, LIGHT_CHANNELS, LIGHT_END
from .delivery_body import QuietDelivery, load_carry_body
from .delivery_dialogue import render
from .delivery_mind import load_delivery_mind
from .delivery_training import WRITER_PARTS
from .delivery_world import SPOOL_LIGHT
from .experience_training import train_voice
from .followup_training import SpokenPractice
from .model import encode
from .name_world import DETAILED_VIEW, lamp_reflections
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_training import writing_loss
from .witness_dialogue import SUBJECTS


def open_questions(lines) -> list[bytes]:
    return sorted({line for line in lines if line.endswith(b"?") and not re.search(
        rb"\b(i|my|red|blue|amber|green|violet|small|large)\b", line, re.I)})


def read_witness_view(held: np.ndarray, dropped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What a partner at the demonstration can say about the two visible events."""
    center = len(DETAILED_VIEW) // 2
    paint = held[:, center, :3]
    normalized = SPOOL_LIGHT / np.linalg.norm(SPOOL_LIGHT, axis=1, keepdims=True)
    color = (paint @ normalized.T).argmax(1)
    broad = held[:, center, 3] > 0.35
    trays = dropped[:, center - 2:center + 3]
    green_light = np.where(trays[..., 4] > 0.39, trays[..., 1], 0).max(1)
    return broad.astype(int) * 3 + color, 6 + (green_light < 0.685).astype(int)


@torch.inference_mode()
def capture(args: argparse.Namespace, device: torch.device) -> None:
    body = load_carry_body(args.body, device)
    dialogue = json.loads(args.dialogue.read_text())
    question_bank = [open_questions(pair["question"].encode() for subject in stations for pair in dialogue[subject])
                     for stations in (SUBJECTS[:6], SUBJECTS[6:])]
    rng = np.random.default_rng(args.seed)
    samples, questions, remarks = [], [], []
    for start in range(0, args.scenes, 256):
        world = QuietDelivery(min(256, args.scenes - start), args.seed + start, quiet=True, after_drop=0,
                              decision_model=None, caregiver=None)
        n = world.count
        rows = np.arange(n)
        # Mara puts light on the places she's asking her partner to use. The body follows the light.
        show = np.column_stack((world.centers[rows, world.fault_site], world.trays[rows, world.wanted_tray]))
        world.feet += rng.uniform(-0.55, 0.55, n)[:, None]
        frame = world.observe()
        current = torch.from_numpy(frame.copy()).to(device)
        recent = current[:, None].repeat(1, 3, 1)
        past_grip = recent.clone()
        picture = np.zeros((n, len(DETAILED_VIEW), LIGHT_CHANNELS), dtype=np.float32)
        memory = body.start(n)
        previous = torch.full((n, 5), -1, dtype=torch.long, device=device)
        finished = np.zeros(n, dtype=bool)
        ever_held = finished.copy()
        prior_contact = finished.copy()
        steady_contact = finished.copy()
        for _ in range(127):
            visual = torch.from_numpy(lamp_reflections(world, show, frame)).to(device)
            previous, memory = body.carry(current, visual, previous, memory)
            frame, _, _ = world.step(previous.cpu().numpy())
            current = torch.from_numpy(frame.copy()).to(device)
            recent = torch.cat((recent[:, 1:], current[:, None]), dim=1)
            in_grip = (frame[:, LIGHT_END + 5] > 0.45) & ~finished
            impression = in_grip & prior_contact & ~steady_contact
            remembered = impression | (in_grip & ~prior_contact)
            past_grip[remembered] = recent[remembered]
            steady_contact = in_grip & (prior_contact | steady_contact)
            prior_contact = in_grip
            ever_held |= impression
            if impression.any():
                picture[impression] = world.light_view(DETAILED_VIEW)[impression]
            landed = (frame[:, HEARING_END] >= 1) & ~finished & ever_held
            if landed.any():
                seen = world.light_view(DETAILED_VIEW)[landed]
                grip, tray = read_witness_view(picture[landed], seen)
                events = torch.stack((past_grip[landed], recent[landed]), dim=1).cpu().numpy()
                samples.append(events)
                for moments in zip(grip, tray, strict=True):
                    for topic, observed in enumerate(moments):
                        choices = dialogue[SUBJECTS[observed]]
                        pair = choices[rng.integers(len(choices))]
                        # The partner asking has no view of the outcome and chooses words independently.
                        questions.append(rng.choice(question_bank[topic]))
                        remarks.append(pair["answer"].encode())
            finished |= landed
            if finished.all():
                break
        if (start // 256 + 1) % 5 == 0 or start + n >= args.scenes:
            print(f"{start + n} handovers, {sum(len(piece) for piece in samples)} witnessed landings", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, seen=np.concatenate(samples), question=np.asarray(questions).reshape(-1, 2),
                        answer=np.asarray(remarks).reshape(-1, 2), said=np.concatenate((questions, remarks)))


def train(args: argparse.Namespace, device: torch.device) -> None:
    learner, _ = load_stream(args.ear, device)
    mind, stored = load_delivery_mind(args.mind, device)
    with np.load(args.encounters, allow_pickle=False) as sensory:
        traces = torch.from_numpy(sensory["seen"]).to(device)
        questions, heard_replies = sensory["question"], sensory["answer"]
    question_bank = [open_questions(group) for group in questions.T]
    extras = json.loads(args.lesson.read_text())
    alongside = [line.encode() for line in extras["talk"]]
    for category in ("deliver", "pick_up", "put_down"):
        alongside.extend(render(line, i % 2, i % 3, i % 2) for i, line in enumerate(extras[category]))
    heard = WorkshopAudio([*question_bank[0], *question_bank[1], *heard_replies.ravel(), *alongside], args.teacher_voice, (148, 175),
                          voices=("en-us", "en-us+f2", "en-us+m2"), workers=10).clips
    rng = np.random.default_rng(args.seed)
    learner.requires_grad_(False)
    writing = [p.requires_grad_(True) for key, p in learner.named_parameters() if key.startswith(WRITER_PARTS)]
    mind.requires_grad_(False)
    mind.add_recorder()
    mind.answer.requires_grad_(True)
    optimizer = torch.optim.AdamW([*writing, *mind.witness.parameters(), *mind.questions.parameters(),
                                    *mind.answer.parameters()], lr=0.00051)
    for step in range(1, args.steps + 1):
        rows = rng.integers(len(traces), size=args.batch)
        topic = rng.integers(2, size=args.batch)
        prompt = [rng.choice(question_bank[which]) for which in topic]
        answer = heard_replies[rows, topic].tolist()
        air = []
        for i, line in enumerate(prompt):
            choices = heard[line]
            clip = choices[rng.integers(len(choices))]
            elsewhere = heard[alongside[rng.integers(len(alongside))]][0]
            # Hear a partner ask, and also encounter pauses, brief speech and other workshop talk.
            air.append(SpokenPractice.context(clip, rng, complete=True, earlier=elsewhere if i % 3 else None))
            air.append(SpokenPractice.context(elsewhere if i % 4 == 0 else clip, rng, complete=i % 4 != 1,
                                               stale=i % 4 in (2, 3)))
        with torch.no_grad():
            wave = torch.from_numpy(np.stack(air)).to(device)
            groups = mind.sound_groups(learner, wave)
            _, _, listening = mind.listen_to_groups(groups)
        asked, question = mind.question_impression(groups, listening)
        reply_due = torch.arange(len(air), device=device).add(1).remainder(2)
        turn = F.cross_entropy(asked, reply_due)
        view = traces[rows]
        past = torch.stack((mind.witness_view(view[:, 0])[:, 0], mind.witness_view(view[:, 1])[:, 1]), dim=1)
        public, hidden = mind.compose(past, question[::2])
        saying = writing_loss(learner, public, hidden, encode(answer, device))
        optimizer.zero_grad(set_to_none=True)
        (turn + 2.0 * saying).backward()
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(f"{step} report updates, turn {turn.item():.3f}, speech {saying.item():.3f}", flush=True)
        if step % 1000 == 0 or step == args.steps:
            writer = {k: p for k, p in learner.state_dict().items() if k.startswith(WRITER_PARTS)}
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({**stored, "weights": mind.state_dict(), "writer": writer, "recorder": True,
                        "public_witness": True, "public_witnesses": len(traces), "report_updates": step},
                       args.out / "mind.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=5612941)
    parser.add_argument("--out", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("capture")
    recording.add_argument("--body", type=Path, required=True)
    recording.add_argument("--dialogue", type=Path, required=True)
    recording.add_argument("--scenes", type=int, default=4000)
    learning = commands.add_parser("train")
    for key in ("ear", "mind", "encounters", "lesson"):
        learning.add_argument("--" + key, type=Path, required=True)
    learning.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    learning.add_argument("--steps", type=int, default=3500)
    learning.add_argument("--batch", type=int, default=64)
    voicing = commands.add_parser("voice")
    voicing.add_argument("--encounters", type=Path, required=True)
    voicing.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    voicing.add_argument("--steps", type=int, default=2100)
    voicing.add_argument("--speed", type=int, default=159)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.command == "voice":
        voice = train_voice(args.encounters, args.steps, args.teacher_voice, device, args.speed)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"format": "hearth-acoustic-v1", "weights": voice.state_dict(), "updates": args.steps},
                   args.out / "voice.pt")
    else:
        (train if args.command == "train" else capture)(args, device)


if __name__ == "__main__":
    main()
