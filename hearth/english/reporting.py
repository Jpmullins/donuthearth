"""Learn to tell the caregiver about an independently seen fitting."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.__main__ import freeze
from hearth.embodied.model import MOTOR_GROUPS, muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import EMBER_SEES, FRAME_SIZE, PARTNER_SEES, SHARED
from .__main__ import load_speaker
from .anticipation import AnticipatingListener, load_anticipation
from .converse import TextMotor, evaluate_supply
from .interaction import Body, experience
from .model import Speaker, encode
from .reference import ReferenceBench
from .world import CONDITIONS, Heard


REPORT = re.compile(rb"(this|the other) (?:canister|one) is (leaking|jammed)[.!]?")
STATEMENTS = ("{side} one is {fault}.", "{side} canister is {fault}.")
QUESTIONS = (b"Which fitting needs work?", b"Can you tell me what you see?", b"Which one should I check?")


class ReportingBench(ReferenceBench):
    def __init__(self, count: int, seed: int, *, access: str = "mixed", report_swap: bool = False,
                 question_rate: float = 0.0, **options) -> None:
        self.report_swap = report_swap
        self.question_rate = question_rate
        self.asks = np.zeros(count, dtype=np.bool_)
        self.social_rng = np.random.default_rng(seed + 78123)
        super().__init__(count, seed, access=access, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        self.asks[mask] = self.social_rng.random(int(mask.sum())) < self.question_rate

    def _caregiver_words(self, index: int) -> bytes | None:
        if self.access[index] == EMBER_SEES and self.asks[index] and self.received[index] == 0:
            return QUESTIONS[self.social_rng.integers(len(QUESTIONS))]
        if self.access[index] == SHARED:
            proximal = self.pointed[index] == self.fault_site[index]
            form = STATEMENTS[self.talk.integers(len(STATEMENTS))]
            return form.format(side="This" if proximal else "The other", fault=CONDITIONS[self.fault[index]]).encode()
        return super()._caregiver_words(index)

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        super()._on_first_grip(first_grip & (self.access != EMBER_SEES), nearest)

    def _read_report(self, i: int, message: bytes) -> tuple[int, int] | None:
        heard = REPORT.fullmatch(b" ".join(message.lower().split()))
        if heard is None:
            return None
        proximal = (heard[1] == b"this") != self.report_swap
        selected = self.pointed[i] if proximal else 1 - self.pointed[i]
        return int(selected), CONDITIONS.index(heard[2].decode())

    def receive_from_ember(self, messages: list[bytes]) -> None:
        if len(messages) != self.count:
            raise ValueError("Expected one utterance per body")
        if self.muted:
            return
        near = np.abs(self.body_position - self.partner_x) < 4.5
        for i, message in enumerate(messages):
            if not message or not (near[i] and self.active[i] and self.access[i] == EMBER_SEES):
                continue
            report = self._read_report(i, message)
            if report is None:
                self.replies[i] = Heard("caregiver", b"Which fitting do you mean?")
                continue
            selected, tool = report
            is_right = selected == self.fault_site[i] and tool == self.fault[i]
            if self.received[i] == 0:
                self.first_report[i] = int(is_right)
                self.report_at[i] = self.age[i]
            elif self.misdirected[i] and is_right:
                self.repaired[i] = True
            self.misdirected[i] |= not is_right
            self.received[i] += 1
            self.partner_site[i], self.tool[i] = selected, tool
            self.replies[i] = Heard("caregiver", b"I will check that fitting.")


class ReportingListener(AnticipatingListener):
    def __init__(self) -> None:
        super().__init__()
        self.writer = Speaker().requires_grad_(False)
        self.initiate = nn.Linear(self.size, 2)
        self.social_gate = nn.Linear(80, 2, bias=False)
        nn.init.zeros_(self.initiate.weight)
        nn.init.zeros_(self.social_gate.weight)
        with torch.no_grad():
            self.initiate.bias.copy_(torch.tensor([0.0, -0.4]))

    def forward(self, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor]) -> tuple:
        other_voice = self.hearing_context(frames[..., FRAME_SIZE:])
        image = self.imagine(frames, other_voice)
        motor, value, event, updated = self.move_from(image, frames, previous, memory)
        write = self.initiate(event) + self.social_gate(other_voice)
        write = F.pad(write, (0, max(MOTOR_GROUPS) - 2), value=-1e9)
        return torch.cat((motor[..., :2, :], write.unsqueeze(-2)), dim=-2), value, event, updated


class ReportTraining(Training):
    def advance(self, drives: Tensor) -> tuple[np.ndarray, np.ndarray, dict]:
        return self.text_motor.advance(drives)


def rehearsal(actor: AnticipatingListener, count: int, seed: int, device: torch.device,
              bench=ReportingBench) -> tuple[np.ndarray, list[bytes]]:
    world = bench(160, seed, access="shared")
    body = Body(actor, world, device)
    camera, heard = [], []
    while len(heard) < count:
        traces = body.recent()[..., :FRAME_SIZE]
        for i, message in enumerate(world.delivered):
            if message is not None:
                camera.append(traces[i].copy())
                heard.append(message.content)
        body.step()
    return np.stack(camera[:count]), heard[:count]


def work_response(actor: AnticipatingListener, writer: Speaker, device: torch.device, seed: int,
                  count: int, bench=ReportingBench) -> tuple[Tensor, Tensor]:
    world = bench(count, seed, access="ember")
    body = Body(actor, world, device)
    for _ in range(5):
        body.step()
    view = torch.as_tensor(body.recent()[..., :FRAME_SIZE], device=device)
    expressions, logp = writer.utter(view, sample=True)
    world.receive_from_ember(expressions)
    experienced = np.zeros(count, np.float32)
    working = np.ones(count, np.bool_)
    for _ in range(60):
        reward, audit = body.step()
        experienced += reward * working
        working &= ~audit["done"]
        if not working.any():
            break
    return torch.as_tensor(experienced, device=device), logp


@torch.inference_mode()
def validate(actor: ReportingListener, count: int, seed: int, *, full: bool = True,
             bench: Callable[..., ReportingBench] = ReportingBench,
             transmitter: Callable[[ReportingBench], Callable[[list[bytes]], None]] | None = None,
             question_rate: float = 0, manual_supply: bool = False,
             extra_cases: dict | None = None) -> dict:
    cases = {"ordinary": {}}
    if full:
        cases.update({"outgoing_blocked": {"mute_ember": True}, "outgoing_referent_reversed": {"report_swap": True},
                      "caregiver_quiet": {"quiet": True}})
        if question_rate:
            cases["no_questions"] = {"question_rate": 0.0}
    if extra_cases:
        cases.update(extra_cases)
    device = actor.motor.weight.device
    result = {}
    for name, changes in cases.items():
        world = bench(count, seed, **{"question_rate": question_rate, "manual_supply": manual_supply, **changes})
        motor = TextMotor(actor.writer, world, device, transmitter(world) if transmitter else None)
        roles = world.access.copy()
        view = world.observe()
        memory = actor.start(count)
        previous = torch.full((count, 5), -1, dtype=torch.long, device=device)
        done, repaired = np.zeros(count, np.bool_), np.zeros(count, np.bool_)
        reports, grips = np.full(count, -1), np.full(count, -1)
        samples = []
        while not done.all():
            logits, _, _, memory = actor(torch.as_tensor(view, device=device)[None], previous[None], memory)
            previous = muscle_drives(logits[0].argmax(-1))
            view, _, audit = motor.advance(previous)
            ended = audit["done"] & ~done
            repaired[ended] = audit["finished"][ended]
            reports[ended], grips[ended] = audit["report"][ended], audit["grip"][ended]
            if len(samples) < 30:
                for i in np.flatnonzero((roles == EMBER_SEES) & ~done):
                    if motor.emitted[i]:
                        samples.append(motor.emitted[i].decode("utf-8", errors="replace"))
                        if len(samples) == 30:
                            break
            done |= ended
        must_speak, must_hear = roles == EMBER_SEES, roles == PARTNER_SEES
        result[name] = {"jobs": count, "repairs": int(repaired.sum()), "reports_required": int(must_speak.sum()),
                        "reports_correct": int(((reports == 1) & must_speak).sum()),
                        "reports_repaired": int((repaired & must_speak).sum()),
                        "listening_jobs": int(must_hear.sum()),
                        "listening_first_grips": int(((grips == 1) & must_hear).sum()),
                        "listening_repairs": int((repaired & must_hear).sum()), "heard_from_ember": samples}
    return result


def load_reporting(path: Path, device: torch.device) -> tuple[ReportingListener, dict]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "hearth-indexical-v1":
        raise ValueError("Expected an indexical conversation checkpoint")
    actor = ReportingListener().to(device)
    actor.load_state_dict({"social_gate.weight": actor.social_gate.weight.detach(), **data["weights"]})
    return actor.eval(), data


def learn_writer(args: argparse.Namespace, device: torch.device) -> ReportingListener:
    watched, _ = load_anticipation(args.reference, device)
    writer, lineage = load_speaker(args.writer, device)
    writer.train()
    recent, spoken = rehearsal(watched, 6500, args.seed, device)
    previous_body, _ = freeze(Path(lineage["motor_checkpoint"]), device)
    old_recent, old_spoken = experience(previous_body, device, 3200, args.seed + 3, held_out=False)
    context = torch.as_tensor(np.concatenate((recent, old_recent)), device=device)
    phrases = encode(spoken + old_spoken, device)
    optim = torch.optim.AdamW(writer.parameters(), lr=0.00145)
    for update in range(args.word_steps + args.active_steps):
        if update == args.word_steps:
            optim = torch.optim.AdamW(writer.parameters(), lr=0.00017)
        draw = torch.randint(len(context), (72,), device=device)
        loss = writer.listening_loss(context[draw], phrases[draw])
        if update >= args.word_steps:
            witnessed, logp = work_response(watched, writer, device, args.seed + update, 96)
            loss = loss * 0.65 - ((witnessed - witnessed.mean()) * logp).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        optim.step()
        if update % 250 == 0 or update + 1 == args.word_steps + args.active_steps:
            print(f"{update + 1:5,} expression updates  error {loss.item():.4f}", flush=True)

    body = ReportingListener().to(device)
    body.load_state_dict(watched.state_dict(), strict=False)
    body.writer.load_state_dict(writer.state_dict())
    return body


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    body = load_reporting(args.resume, device)[0] if args.resume else learn_writer(args, device)
    body.train()
    body.inspect.requires_grad_(False)
    body.hearing.requires_grad_(False)
    trainer = ReportTraining(args.worlds, args.seed + 8192, 0, device)
    trainer.agent = body
    trainer.memory = body.start(args.worlds)
    trainer.teacher.load_state_dict(body.perception.state_dict())
    trainer.optim = torch.optim.Adam((p for p in body.parameters() if p.requires_grad), lr=0.00029, eps=1e-5)
    trainer.world = ReportingBench(args.worlds, args.seed + 49, access="ember" if args.report_warmup else "mixed",
                                   question_rate=args.questions, manual_supply=args.manual_supply)
    trainer.text_motor = TextMotor(body.writer, trainer.world, device, effort=0.018)
    history = []
    supply = {}
    supply_positions = trainer.world.dispenser_x.copy()
    supply_bench = partial(ReportingBench, question_rate=args.questions)
    if args.manual_supply:
        supply["before"] = evaluate_supply(body, 96, 88319, 360, workshop=supply_bench)
    args.out.mkdir(parents=True, exist_ok=True)
    while trainer.frames < args.ticks:
        if trainer.frames >= args.report_warmup and trainer.world.conditions.access == "ember":
            trainer.world.configure(replace(trainer.world.conditions, access="mixed"))
        if args.near_supply_ticks:
            progress = min(trainer.frames / args.near_supply_ticks, 1)
            trainer.world.dispenser_x[:] = supply_positions * (0.62 + 0.38 * progress)
        length = min(40, (args.ticks - trainer.frames + args.worlds - 1) // args.worlds)
        batch, _ = trainer.gather(length)
        trainer.train_batch(batch)
        if trainer.updates % 16 == 0 or trainer.frames >= args.ticks:
            test = validate(body, 96, 621936, full=False, question_rate=args.questions,
                            manual_supply=args.manual_supply)["ordinary"]
            print(f"{trainer.frames:>9,} ticks  spoken reports repaired {test['reports_repaired']}/"
                  f"{test['reports_required']} and correct listening grips {test['listening_first_grips']}/"
                  f"{test['listening_jobs']}", flush=True)
            history.append({"ticks": trainer.frames, **test})
            torch.save({"format": "hearth-indexical-v1", "weights": body.state_dict(), "ticks": trainer.frames,
                        "question_rate": args.questions, "manual_supply": args.manual_supply},
                       args.out / "ember.pt")
    if args.manual_supply:
        supply["normal"] = evaluate_supply(body, 96, 88319, 360, workshop=supply_bench)
        supply["blocked"] = evaluate_supply(body, 96, 88319, 360, blocked=True, workshop=supply_bench)
        print(f"Replenishment interventions {supply}", flush=True)
    report = {"seed": args.seed, "heard_reports": 6500 if not args.resume else 0, "body_training_ticks": trainer.frames,
              "development": history, "matched_openings": validate(body, args.evaluate_worlds, 918612,
                                                                    question_rate=args.questions,
                                                                    manual_supply=args.manual_supply), "supply": supply}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("runs/english-attention/ember.pt"))
    parser.add_argument("--writer", type=Path, default=Path("runs/english-new-experiences/speaker.pt"))
    parser.add_argument("--resume", type=Path, help="Continue bodily learning with an existing report writer")
    parser.add_argument("--out", type=Path, default=Path("runs/english-indexical/"))
    parser.add_argument("--ticks", type=int, default=1550000)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--word-steps", type=int, default=2350)
    parser.add_argument("--active-steps", type=int, default=34)
    parser.add_argument("--evaluate-worlds", type=int, default=320)
    parser.add_argument("--report-warmup", type=int, default=350000)
    parser.add_argument("--questions", type=float, default=0.0,
                        help="Fraction of turns where a caregiver without a view asks for a report")
    parser.add_argument("--manual-supply", action="store_true")
    parser.add_argument("--near-supply-ticks", type=int, default=0)
    parser.add_argument("--seed", type=int, default=842665)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.ticks, args.worlds, args.word_steps, args.evaluate_worlds) <= 0 or args.active_steps < 0:
        parser.error("Use positive workshop counts and a nonnegative active rehearsal count")
    if not 0 <= args.report_warmup < args.ticks:
        parser.error("Choose a report warmup shorter than the full training run")
    if not 0 <= args.questions <= 1:
        parser.error("The question rate must be between zero and one")
    if not 0 <= args.near_supply_ticks < args.ticks or (args.near_supply_ticks and not args.manual_supply):
        parser.error("Use a shorter first stage with --manual-supply")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
