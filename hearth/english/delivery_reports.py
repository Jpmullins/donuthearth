"""Learn to report the event Ember actually witnessed when she handled a spool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import FRAME_SIZE, RAYS
from .delivery_body import DeliveryPractice, load_carry_body
from .delivery_dialogue import SPOOL_COLORS, TRAY_COLORS, render
from .delivery_mind import ASK_SPOOL, ASK_TRAY, load_delivery_mind
from .delivery_training import SPOOL_REPLIES, TRAY_REPLIES, WRITER_PARTS, answers, load_writer
from .followup_training import SpokenPractice
from .inventory import SIZES
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_training import writing_loss


@torch.inference_mode()
def demonstrate(body, number: int, seed: int, device):
    memories = []
    outcomes = []
    for start in range(0, number, 320):
        count = min(320, number - start)
        world = DeliveryPractice(count, seed + start)
        samples = world.observe()
        current = torch.from_numpy(samples[:, :FRAME_SIZE]).to(device)
        view = current[:, None].expand(-1, 3, -1).clone()
        retained = view.clone()
        hidden = body.start(count)
        earlier = torch.full((count, 5), -1, dtype=torch.long, device=device)
        done = np.zeros(count, dtype=bool)
        while not done.all():
            trace = torch.from_numpy(samples).to(device)
            focus = trace[:, FRAME_SIZE:].reshape(count, 2, RAYS)
            earlier, hidden = body.carry(current, focus, earlier, hidden)
            samples, _, audit = world.step(earlier.cpu().numpy())
            current = torch.from_numpy(samples[:, :FRAME_SIZE]).to(device)
            view = torch.cat((view[:, 1:], current[:, None]), dim=1)
            touching = torch.from_numpy((world.carrying >= 0) & ~done).to(device)
            retained[touching] = view[touching]
            landed = audit["finished"] & ~done
            rows = np.flatnonzero(landed)
            if len(rows):
                memory = torch.stack((retained[rows], view[rows]), dim=1)
                spool = world.placed_spool[rows]
                traits = np.column_stack((world.sizes[rows, spool], world.colors[rows, spool], world.placed_tray[rows]))
                memories.append(memory.cpu())
                outcomes.append(traits)
            done |= audit["done"]
    return torch.cat(memories), np.concatenate(outcomes)


class QuestionPractice:
    def __init__(self, lesson, voice, seed: int, *, fresh: bool = False):
        rng = np.random.default_rng(seed)
        self.questions = [list(dict.fromkeys(render(form, rng.integers(2), rng.integers(3), rng.integers(2))
                                             for form in lesson[key] for _ in range(2)))
                          for key in ("ask_spool", "ask_tray")]
        self.elsewhere = [form.encode() for form in lesson["talk"]]
        for key in ("deliver", "pick_up", "put_down"):
            self.elsewhere.extend(render(form, rng.integers(2), rng.integers(3), rng.integers(2)) for form in lesson[key])
        self.elsewhere.extend(SPOOL_REPLIES + TRAY_REPLIES)
        self.speech = WorkshopAudio(self.questions[0] + self.questions[1] + self.elsewhere, voice, (150, 174),
                                    voices=("en-us+m3",) if fresh else ("en-us", "en-us+f2", "en-us+m2"), workers=8).clips

    def sample(self, lines, rng):
        line = lines[rng.integers(len(lines))]
        versions = self.speech[line]
        return versions[rng.integers(len(versions))]

    def practice(self, kinds, rng):
        sessions, roles = [], []
        for i, kind in enumerate(kinds):
            current = self.sample(self.questions[kind], rng)
            old = self.sample(self.questions[1 - kind] if i % 4 == 0 else self.elsewhere, rng)
            sessions.append(SpokenPractice.context(current, rng, complete=True, earlier=old if i % 3 else None))
            roles.append(kind + 1)
        for i, kind in enumerate(kinds):
            current = self.sample(self.questions[kind] if i % 3 else self.elsewhere, rng)
            old = self.sample(self.questions[1 - kind] if i % 4 else self.elsewhere, rng)
            sessions.append(SpokenPractice.context(current, rng, complete=i % 3 != 1, earlier=old, stale=i % 3 == 2))
            roles.append(0)
        return np.stack(sessions), np.array(roles, dtype=np.int64)


def witnessed(mind, traces, kinds, generator=None):
    picked = mind.witness_view(traces[:, 0])[:, 0]
    received = mind.witness_view(traces[:, 1])[:, 1]
    if generator is not None:
        other = torch.randperm(len(picked), device=picked.device, generator=generator)
        asks_spool = torch.as_tensor(kinds == 0, device=picked.device)[:, None]
        # Mix the unrelated part of the experience independently in question practice.
        picked = torch.where(asks_spool, picked, picked[other])
        received = torch.where(asks_spool, received[other], received)
    return torch.stack((picked, received), dim=1)


def learn(mind, learner, practice, traces, delivered, args, device):
    rng = np.random.default_rng(args.seed)
    shuffle = torch.Generator(device=device).manual_seed(args.seed + 1734)
    learner.requires_grad_(False)
    language = []
    for key, part in learner.named_parameters():
        if key.startswith(WRITER_PARTS):
            part.requires_grad_(True)
            language.append(part)
    mind.requires_grad_(False)
    if mind.witness is None:
        mind.add_recorder()
    for part in (mind.questions, mind.witness, mind.answer):
        part.requires_grad_(True)
    learning = [p for p in mind.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": learning}, {"params": language, "lr": 0.00011}], lr=0.00062)
    for step in range(args.steps):
        rows = rng.integers(len(delivered), size=args.batch)
        kinds = rng.integers(2, size=args.batch)
        heard, intents = practice.practice(kinds, rng)
        sound = torch.from_numpy(heard).to(device)
        with torch.no_grad():
            groups = mind.sound_groups(learner, sound)
            _, _, event = mind.listen_to_groups(groups)
        choosing = F.cross_entropy(mind.spoken_questions(groups, event), torch.from_numpy(intents).to(device))
        memory = witnessed(mind, traces[rows], kinds, shuffle)
        receipt = ASK_SPOOL + kinds
        answer = answers(delivered[rows], receipt, device)
        reply = writing_loss(learner, *mind.compose(memory, event[:args.batch]), answer)
        loss = choosing + 2.0 * reply
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 175 == 0 or step + 1 == args.steps:
            print(f"{step + 1} report updates, question {choosing.item():.3f}, reply {reply.item():.3f}", flush=True)


@torch.inference_mode()
def check(mind, learner, questions, traces, labels, seed, device):
    rng = np.random.default_rng(seed)
    result = {}
    for kind, name in ((0, "spool"), (1, "tray")):
        vocabulary = set(SIZES + SPOOL_COLORS if kind == 0 else TRAY_COLORS)
        correctly_heard = correctly_said = both = false_replies = 0
        for start in range(0, len(labels), 48):
            rows = slice(start, start + 48)
            n = len(labels[rows])
            audio, _ = questions.practice(np.full(n, kind), rng)
            groups = mind.sound_groups(learner, torch.from_numpy(audio).to(device))
            _, _, context = mind.listen_to_groups(groups)
            probability, role = mind.spoken_questions(groups, context).softmax(-1).max(1)
            responding = (role == kind + 1) & (probability >= 0.74)
            correctly_heard += int(responding[:n].sum())
            false_replies += int(((role[n:] > 0) & (probability[n:] >= 0.74)).sum())
            answers_spoken = learner.write(*mind.compose(witnessed(mind, traces[rows], None), context[:n]))
            for spoken, (size, color, tray), heard in zip(answers_spoken, labels[rows], responding[:n].tolist(), strict=True):
                said = set(re.findall(r"[a-z]+", spoken.decode(errors="replace").lower()))
                wanted = {SIZES[size], SPOOL_COLORS[color]} if kind == 0 else {TRAY_COLORS[tray]}
                right = said & vocabulary == wanted
                correctly_said += right
                both += right and heard
        result[name] = {"encounters": len(labels), "right_question": correctly_heard, "right_answer_if_asked": correctly_said,
                        "right_question_and_answer": both, "false_replies": false_replies}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ear", type=Path, required=True)
    parser.add_argument("--mind", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=6381703)
    parser.add_argument("--episodes", type=int, default=1920)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1900)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.episodes, args.batch, args.steps) < 1:
        parser.error("Choose positive demonstration and training counts")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    learner, _ = load_stream(args.ear, device)
    mind, saved = load_delivery_mind(args.mind, device)
    load_writer(learner, saved)
    body = load_carry_body(args.body, device)
    traces, outcomes = demonstrate(body, args.episodes, args.seed + 8125557, device)
    test, placements = demonstrate(body, 480, args.seed + 11807561, device)
    print(len(outcomes), "training handovers and", len(placements), "new handovers", flush=True)
    before, new = (json.loads(path.read_text()) for path in (args.lesson, args.fresh))
    if any(set(before[k]) & set(new[k]) for k in ("ask_spool", "ask_tray")):
        parser.error("Keep evaluation questions out of the lesson")
    learn(mind, learner, QuestionPractice(before, args.teacher_voice, args.seed), traces.to(device), outcomes, args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    writer = {k: p for k, p in learner.state_dict().items() if k.startswith(WRITER_PARTS)}
    torch.save({**saved, "weights": mind.state_dict(), "writer": writer, "recorder": True,
                "witnessed_handover_episodes": len(outcomes), "report_updates": args.steps}, args.out / "mind.pt")
    result = check(mind.eval(), learner.eval(), QuestionPractice(new, args.teacher_voice, args.seed + 7017, fresh=True),
                   test.to(device), placements, args.seed + 20157, device)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
