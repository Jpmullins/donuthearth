"""Train a single bodily policy to move, listen, and choose when to write."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.evaluation import counts
from hearth.embodied.model import MOTOR_GROUPS, muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import EMBER_SEES, FRAME_SIZE, PARTNER_SEES, SHARED
from .__main__ import load_speaker
from .listen import AUDIT_FIELDS, Listener, ListeningWorld, load_listener
from .model import CONTEXT, Speaker


VIEWPOINTS = {"ember_view": EMBER_SEES, "caregiver_view": PARTNER_SEES, "shared_view": SHARED}


class Conversation(Listener):
    def __init__(self) -> None:
        super().__init__()
        self.writer = Speaker().requires_grad_(False)
        self.initiate = nn.Linear(self.size, 2)
        nn.init.zeros_(self.initiate.weight)
        with torch.no_grad():
            self.initiate.bias.copy_(torch.tensor([0.0, -2.2]))

    def forward(self, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor]) -> tuple:
        motor, value, event, updated = super().forward(frames, previous, memory)
        write = F.pad(self.initiate(event), (0, max(MOTOR_GROUPS) - 2), value=-1e9)
        scores = torch.cat((motor[..., :2, :], write.unsqueeze(-2)), dim=-2)
        return scores, value, event, updated


class TextMotor:
    def __init__(self, writer: Speaker, world: ListeningWorld, device: torch.device,
                 transmit: Callable[[list[bytes]], None] | None = None, effort: float = 0.035) -> None:
        self.writer, self.world, self.device = writer, world, device
        self.transmit = transmit if transmit is not None else world.receive_from_ember
        self.effort = effort
        visible = world.observe()[:, :FRAME_SIZE]
        self.history = deque([visible] * CONTEXT, maxlen=CONTEXT)
        self.emitted: list[bytes] = [b""] * world.count

    @torch.no_grad()
    def advance(self, drives: Tensor) -> tuple[np.ndarray, np.ndarray, dict]:
        raw = drives.cpu().numpy()
        writing = raw[:, 4] == 1
        self.emitted = [b""] * self.world.count
        if writing.any():
            traces = np.stack([frame[writing] for frame in self.history], axis=1)
            lines, _ = self.writer.utter(torch.as_tensor(traces, device=self.device))
            for i, line in zip(np.flatnonzero(writing), lines, strict=True):
                self.emitted[i] = line
            self.transmit(self.emitted)
        samples, reward, audit = self.world.step(raw)
        self.history.append(samples[:, :FRAME_SIZE])
        reward -= self.effort * writing
        return samples, reward, audit


class ConversationTraining(Training):
    def __init__(self, body: Listener, writer: Speaker, count: int, seed: int, device: torch.device,
                 *, manual_supply: bool = False):
        super().__init__(count, seed, 0, device)
        self.agent = body if isinstance(body, Conversation) else Conversation().to(device)
        if self.agent is not body:
            self.agent.load_state_dict(body.state_dict(), strict=False)
        self.agent.writer.load_state_dict(writer.state_dict())
        self.agent.train()
        self.teacher.load_state_dict(body.perception.state_dict())
        self.optim = torch.optim.Adam(filter(lambda p: p.requires_grad, self.agent.parameters()),
                                      lr=0.00028, eps=1e-5)
        self.memory = self.agent.start(count)
        self.world = ListeningWorld(count, seed, access="mixed", hold=False, manual_supply=manual_supply)
        self.text_motor = TextMotor(self.agent.writer, self.world, device)

    def advance(self, drives: Tensor) -> tuple[np.ndarray, np.ndarray, dict]:
        return self.text_motor.advance(drives)


@torch.inference_mode()
def evaluate(model: Conversation, count: int, seed: int, *, controls: bool = True, jobs: int = 2,
             manual_supply: bool = False,
             transmitter: Callable[[ListeningWorld], Callable[[list[bytes]], None]] | None = None,
             workshop: Callable[..., ListeningWorld] = ListeningWorld) -> dict:
    device = model.motor.weight.device
    cases = [("ordinary", {})]
    if controls:
        cases.extend((
            ("ember_text_blocked", {"mute_ember": True}),
            ("ember_referent_swapped", {"swap_reports": True}),
            ("caregiver_text_blocked", {"quiet": True}),
            ("caregiver_referent_swapped", {"swapped": True}),
        ))
    results = {}
    for name, changes in cases:
        world = workshop(count, seed, access="mixed", hold=False, manual_supply=manual_supply, **changes)
        text = TextMotor(model.writer, world, device, transmitter(world) if transmitter else None)
        memory = model.start(count)
        previous = torch.full((count, 5), -1, device=device, dtype=torch.long)
        completed = np.zeros(count, np.int32)
        attempted = np.zeros(count, np.int32)
        latencies: list[int] = []
        records = {key: [] for key in AUDIT_FIELDS}
        emissions = {role: [] for role in VIEWPOINTS}
        trace = []
        samples = world.observe()
        while (completed < jobs).any():
            logits, _, _, memory = model(torch.as_tensor(samples, device=device)[None], previous[None], memory)
            previous = muscle_drives(logits[0].argmax(-1))
            attempted += world.active & (previous[:, 4].cpu().numpy() == 1)
            samples, _, audit = text.advance(previous)
            if name == "ordinary" and text.emitted[0] and completed[0] < jobs:
                trace.append({"tick": world.clock, "text": text.emitted[0].decode("utf-8", errors="replace")})
            take = audit["done"] & (completed < jobs)
            for key, history in records.items():
                history.extend(audit[key][take].tolist())
            for role, history in emissions.items():
                history.extend(attempted[take & (audit["access"] == VIEWPOINTS[role])].tolist())
            latencies.extend(world.report_at[take & (audit["report"] == 1)].tolist())
            completed[take] += 1
            attempted[audit["done"]] = 0
        results[name] = {
            **counts({key: np.asarray(values) for key, values in records.items()}),
            "writing_attempts": {role: int(sum(values)) for role, values in emissions.items()},
            "jobs_with_at_least_one_attempt": {role: sum(v > 0 for v in values) for role, values in emissions.items()},
            "median_ticks_before_correct_first_report": float(np.median(latencies)) if latencies else None,
            "utterances_in_first_life": trace,
        }
    return results


@torch.inference_mode()
def evaluate_supply(model: Conversation, count: int, seed: int, ticks: int, *, blocked: bool = False,
                    workshop: Callable[..., ListeningWorld] = partial(ListeningWorld, access="mixed", hold=False)) -> dict:
    device = model.motor.weight.device
    world = workshop(count, seed, manual_supply=True, blocked_supply=blocked)
    text = TextMotor(model.writer, world, device)
    samples = world.observe()
    memory = model.start(count)
    previous = torch.full((count, 5), -1, device=device, dtype=torch.long)
    first = np.full(count, -1, np.int32)
    contacted = np.zeros(count, np.bool_)
    ticks_on_port, repaired, hungry_ticks = 0, 0, 0
    for tick in range(ticks):
        logits, _, _, memory = model(torch.as_tensor(samples, device=device)[None], previous[None], memory)
        previous = muscle_drives(logits[0].argmax(-1))
        samples, _, audit = text.advance(previous)
        contact = world.pump_contact > 0
        first[contact & ~contacted] = tick + 1
        contacted |= contact
        ticks_on_port += int(contact.sum())
        hungry_ticks += int(np.count_nonzero(world.sensation > 0.75))
        repaired += int(audit["finished"].sum())
    return {"lives": count, "ticks_per_life": ticks, "contacted": int(contacted.sum()),
            "contact_ticks": ticks_on_port, "hungry_ticks": hungry_ticks, "repairs": repaired,
            "median_first_contact": float(np.median(first[contacted])) if contacted.any() else None}


def load_conversation(path: Path, device: torch.device) -> tuple[Conversation, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "hearth-conversation-v1":
        raise ValueError("Expected a conversation checkpoint")
    model = Conversation().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint


def run(args: argparse.Namespace, device: torch.device) -> None:
    if args.resume:
        listener, _ = load_conversation(args.resume, device)
        writer = listener.writer
    else:
        listener = load_listener(args.listener, device)
        writer, _ = load_speaker(args.speaker, device)
    training = ConversationTraining(listener, writer, args.worlds, args.seed, device,
                                    manual_supply=args.manual_supply)
    before = evaluate(training.agent, 48, 481917, controls=False, jobs=1, manual_supply=args.manual_supply)
    supply = {}
    if args.manual_supply:
        supply["before"] = evaluate_supply(training.agent, 96, 88319, 360)
    history = []
    destination = training.world.dispenser_x.copy()
    while training.frames < args.ticks:
        if args.near_supply_ticks:
            progress = min(training.frames / args.near_supply_ticks, 1.0)
            training.world.dispenser_x[:] = destination * (0.55 + 0.45 * progress)
        length = min(48, (args.ticks - training.frames + args.worlds - 1) // args.worlds)
        sequence, _ = training.gather(length)
        training.train_batch(sequence)
        if training.updates % 12 == 0 or training.frames >= args.ticks:
            test = evaluate(training.agent, 48, 481917, controls=False, jobs=1,
                            manual_supply=args.manual_supply)["ordinary"]
            history.append({"ticks": training.frames, **test})
            print(f"{training.frames:>9,} ticks  repairs {test['finished']}/48  "
                  f"first reports {test['first_reports_correct']}/{test['ember_informs_jobs']}  "
                  f"writing attempts {test['writing_attempts']}", flush=True)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "hearth-conversation-v1", "weights": training.agent.state_dict(),
                        "ticks": training.frames, "manual_supply": args.manual_supply}, args.out / "ember.pt")
    final = evaluate(training.agent, args.evaluate_worlds, 976324, jobs=3, manual_supply=args.manual_supply)
    if args.manual_supply:
        supply["ordinary"] = evaluate_supply(training.agent, 96, 88319, 360)
        supply["blocked"] = evaluate_supply(training.agent, 96, 88319, 360, blocked=True)
        print(f"Supply intervention {supply}", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({"before": before, "development": history,
                                                       "final": final, "supply": supply}, indent=2) + "\n",
                                          encoding="utf-8")
    print((args.out / "ember.pt").resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", type=Path, default=Path("runs/english-new-experiences/speaker.pt"))
    parser.add_argument("--listener", type=Path, default=Path("runs/english-listener/listener.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-conversation"))
    parser.add_argument("--evaluate", type=Path, help="Evaluate a saved policy in matched opening workshops")
    parser.add_argument("--resume", type=Path, help="Continue learning from a saved policy in a new population")
    parser.add_argument("--manual-supply", action="store_true", help="Replenishment requires finding and using a port")
    parser.add_argument("--near-supply-ticks", type=int, default=0,
                        help="Gradually move the replenishment port farther from the workbench during this many ticks")
    parser.add_argument("--ticks", type=int, default=920000)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--evaluate-worlds", type=int, default=96)
    parser.add_argument("--seed", type=int, default=22132)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.ticks, args.worlds, args.evaluate_worlds) <= 0:
        parser.error("Training ticks and workshop counts must be positive")
    if not 0 <= args.near_supply_ticks < args.ticks or (args.near_supply_ticks and not args.manual_supply):
        parser.error("The near-port curriculum must fit within a manual supply training run")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if args.evaluate:
        model, checkpoint = load_conversation(args.evaluate, device)
        final = evaluate(model, args.evaluate_worlds, args.seed, jobs=1,
                         manual_supply=checkpoint.get("manual_supply", False))
        report = {"seed": args.seed, "workshops": args.evaluate_worlds, "training_ticks": checkpoint["ticks"],
                  "matched_opening_jobs": final}
        args.out.mkdir(parents=True, exist_ok=True)
        output = args.out / "matched-controls.json"
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(output.resolve())
    else:
        run(args, device)


if __name__ == "__main__":
    main()
