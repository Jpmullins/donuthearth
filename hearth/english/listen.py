"""Learn to act on a caregiver's English in the embodied workplace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from hearth.embodied.__main__ import freeze
from hearth.embodied.evaluation import counts
from hearth.embodied.model import Ember, muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE
from .world import EnglishWorkshop

WIDTH = 60
AUDIT_FIELDS = ("finished", "access", "report", "grip", "repair", "age", "walk", "fault", "jaw")


class ListeningWorld(EnglishWorkshop):
    def __init__(self, count: int, seed: int, *, access: str = "partner", quiet: bool = False,
                 swapped: bool = False, novel: bool = False, hold: bool = True,
                 mute_ember: bool = False, swap_reports: bool = False,
                 manual_supply: bool = False, blocked_supply: bool = False):
        self.heard = np.zeros((count, WIDTH), dtype=np.float32)
        self.hearing_time = np.full(count, -500, np.int64)
        self.quiet = quiet
        super().__init__(count, seed, access=access, hold=hold, novel=novel, shift_words=swapped,
                         muted=mute_ember, shift_reports=swap_reports, report_delay=0,
                         manual_supply=manual_supply, blocked_supply=blocked_supply)

    def _partner_speech(self) -> None:
        super()._partner_speech()
        for i, message in enumerate(self.delivered):
            if message is not None and not self.quiet:
                raw = np.frombuffer(message.content[:WIDTH], dtype=np.uint8)
                self.heard[i].fill(0)
                self.heard[i, :len(raw)] = raw
                self.hearing_time[i] = self.clock
        self.heard[self.clock - self.hearing_time > 23] = 0

    def physical_view(self) -> np.ndarray:
        return super().observe()

    def observe(self) -> np.ndarray:
        return np.concatenate((self.physical_view(), self.heard), axis=1)


class Listener(Ember):
    def __init__(self) -> None:
        super().__init__()
        self.hearing = nn.Sequential(nn.Linear(8 * WIDTH, 112), nn.SiLU(), nn.Linear(112, 80, bias=False))
        self.register_buffer("bits", 1 << torch.arange(8, dtype=torch.int32), persistent=False)
        nn.init.zeros_(self.hearing[-1].weight)

    def hearing_context(self, samples: Tensor) -> Tensor:
        heard = samples.to(torch.int32)
        syllables = heard.unsqueeze(-1).bitwise_and(self.bits).ne(0).flatten(-2).float()
        context = self.hearing(syllables)
        return context * heard.ne(0).any(-1, keepdim=True)

    def forward(self, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor]) -> tuple:
        context = self.hearing_context(frames[..., FRAME_SIZE:])
        return super().forward(frames[..., :FRAME_SIZE], previous, memory, language=context)


def load_listener(path: Path, device: torch.device) -> Listener:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "hearth-listener-v1":
        raise ValueError("Expected an English listener checkpoint")
    model = Listener().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


@torch.inference_mode()
def evaluate(listener: Listener, device: torch.device, count: int, jobs: int, seed: int) -> dict:
    result = {}
    for name, quiet, swap, novel in (
        ("ordinary", False, False, False), ("words_blocked", True, False, False),
        ("color_word_swapped", False, True, False), ("new_combination", False, False, True),
    ):
        world = ListeningWorld(count, seed, quiet=quiet, swapped=swap, novel=novel)
        memory = listener.start(count)
        previous = torch.full((count, 5), -1, device=device, dtype=torch.long)
        finished = np.zeros(count, np.int64)
        outcomes = {k: [] for k in AUDIT_FIELDS}
        samples = world.observe()
        while (finished < jobs).any():
            logits, _, _, memory = listener(torch.as_tensor(samples, device=device)[None], previous[None], memory)
            previous = muscle_drives(logits[0].argmax(-1))
            samples, _, events = world.step(previous.cpu().numpy())
            record = events["done"] & (finished < jobs)
            finished[record] += 1
            for key, values in outcomes.items():
                values.extend(events[key][record].tolist())
        result[name] = counts({k: np.asarray(v) for k, v in outcomes.items()})
    return result


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    device = torch.device(args.device)
    base, _ = freeze(args.motor, device)
    learner = Training(args.worlds, args.seed, 0, device)
    learner.agent = Listener().to(device)
    learner.agent.load_state_dict(base.state_dict(), strict=False)
    learner.teacher.load_state_dict(base.perception.state_dict())
    learner.optim = torch.optim.Adam(learner.agent.parameters(), lr=0.00035, eps=1e-5)
    learner.world = ListeningWorld(args.worlds, args.seed)
    learner.memory = learner.agent.start(args.worlds)
    start = perf_counter()
    baseline = evaluate(learner.agent, device, 48, 1, 663902)
    history = []
    while learner.frames < args.ticks:
        length = min(48, (args.ticks - learner.frames + args.worlds - 1) // args.worlds)
        batch, observed = learner.gather(length)
        learner.train_batch(batch)
        if learner.updates % 25 == 0:
            test = evaluate(learner.agent, device, 40, 1, 481917)
            history.append({"ticks": learner.frames, "record": test})
            print(f"{learner.frames:>9,} ticks  first correct grip "
                  f"{test['ordinary']['first_listener_grips_correct']}/40 heard, "
                  f"{test['words_blocked']['first_listener_grips_correct']}/40 quiet", flush=True)
    final = evaluate(learner.agent, device, args.eval_worlds, 3, 730241)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-listener-v1", "weights": learner.agent.state_dict()}, args.out / "listener.pt")
    report = {"training_ticks": learner.frames, "seconds": round(perf_counter() - start, 1),
              "baseline": baseline, "development": history, "fresh": final}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motor", type=Path, default=Path("runs/embodied-optical/ember.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-listener"))
    parser.add_argument("--ticks", type=int, default=3500000)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=96182)
    parser.add_argument("--eval-worlds", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.ticks, args.worlds, args.eval_worlds) <= 0:
        parser.error("Training frames and workshop counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
