"""Learn compound descriptions by listening, watching, and doing four-fitting repairs."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import torch
from torch import Tensor, nn

from hearth.embodied.world import LIGHT_END
from .anticipation import demonstrations
from .converse import TextMotor
from .inventory import InventoryBench
from .model import encode
from .reporting import ReportTraining, ReportingListener, load_reporting, rehearsal, validate, work_response


INVENTORY_CASES = {"wrong_size_word": {"size_swap": True}, "wrong_color_word": {"color_swap": True},
                   "unheard_word_order": {"new_request": True}, "wider_rack": {"farther": True},
                   "withheld_description": {"withheld_only": True}}


class InventoryListener(ReportingListener):
    def __init__(self) -> None:
        super().__init__()
        self.bytes = nn.Embedding(256, 40, padding_idx=0)
        self.local_words = nn.Sequential(nn.Conv1d(40, 96, 5, padding=2), nn.SiLU(),
                                         nn.Conv1d(96, 96, 7, padding=3), nn.SiLU())
        self.discourse = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 80))

    def hearing_context(self, samples: Tensor) -> Tensor:
        words = samples.to(torch.long)
        present = words.ne(0)
        features = self.bytes(words).reshape(-1, words.size(-1), 40).transpose(1, 2)
        window = present.reshape(-1, 1, words.size(-1))
        motifs = self.local_words(features) * window
        longest = motifs.masked_fill(~window, -1e6).amax(-1)
        longest = torch.where(window.any(-1), longest, 0)
        average = motifs.sum(-1) / window.sum(-1).clamp_min(1)
        context = self.discourse(torch.cat((longest, average), dim=-1)).reshape(*words.shape[:-1], 80)
        return context * present.any(-1, keepdim=True)


def load_inventory(path: Path, device: torch.device) -> tuple[InventoryListener, dict]:
    learned = torch.load(path, map_location="cpu", weights_only=True)
    if learned.get("format") != "hearth-inventory-v1":
        raise ValueError("Expected a four-fitting checkpoint")
    actor = InventoryListener().to(device)
    actor.load_state_dict(learned["weights"])
    return actor.eval(), learned


def learn_attention(actor: InventoryListener, device: torch.device, args: argparse.Namespace, bench) -> dict:
    inputs, revealed = demonstrations(device, 18, 640, args.seed, bench)
    fresh, truth = demonstrations(device, 4, 440, args.seed + 155104,
                                partial(InventoryBench, withheld=True, new_request=True))
    params = [param for module in (actor.bytes, actor.local_words, actor.discourse, actor.inspect)
              for param in module.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.00055 if args.resume else 0.00145)
    progress = []
    for step in range(args.watching):
        pick = torch.randint(len(inputs), (192,), device=device)
        predicted = actor.imagine(inputs[pick])
        observed = revealed[pick]
        movement = (observed - inputs[pick, :LIGHT_END]).abs()
        loss = ((predicted - observed).square() * (1 + 9 * movement)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        optimizer.step()
        if step % 500 == 0 or step + 1 == args.watching:
            with torch.no_grad():
                error = (actor.imagine(fresh) - truth).square().mean().item()
            print(f"{step + 1:5,} visual learning updates   unseen wording error {error:.5f}", flush=True)
            progress.append({"steps": step + 1, "error": error})
    for param in params:
        param.requires_grad_(False)
    return {"encounters": len(inputs), "progress": progress,
            "without_prediction": float((fresh[:, :LIGHT_END] - truth).square().mean())}


def learn_expression(actor: InventoryListener, device: torch.device, args: argparse.Namespace, bench) -> None:
    recent, spoken = rehearsal(actor, 9500, args.seed + 71, device, bench)
    scenes = torch.as_tensor(recent, device=device)
    phrases = encode(spoken, device)
    writer = actor.writer.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(writer.parameters(), lr=0.00055 if args.resume else 0.0012)
    for step in range(args.writing + args.repair_feedback):
        draw = torch.randint(len(recent), (96,), device=device)
        loss = writer.listening_loss(scenes[draw], phrases[draw])
        if step == args.writing:
            optimizer = torch.optim.AdamW(writer.parameters(), lr=0.00013)
        if step >= args.writing:
            witnessed, logp = work_response(actor, writer, device, args.seed + step, 96, bench)
            loss = 0.7 * loss - ((witnessed - witnessed.mean()) * logp).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        optimizer.step()
        if step % 500 == 0 or step + 1 == args.writing + args.repair_feedback:
            print(f"{step + 1:5,} expression updates   loss {loss.item():.4f}", flush=True)
    writer.requires_grad_(False)


def sample_phrases(paths: list[Path]) -> dict:
    groups: dict[tuple, list[bytes]] = {}
    for path in paths:
        for item in json.loads(path.read_text()):
            groups.setdefault(tuple(item["description"]), []).append(item["utterance"].encode())
    return groups


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    if args.resume:
        actor, _ = load_inventory(args.resume, device)
        actor.train()
    else:
        previous, _ = load_reporting(args.previous, device)
        actor = InventoryListener().to(device)
        actor.load_state_dict(previous.state_dict(), strict=False)
    actor.hearing.requires_grad_(False)
    bench = partial(InventoryBench, withheld=not args.include_withheld, forms=sample_phrases(args.forms))
    prior = validate(actor, args.eval_worlds, 241728, full=False, question_rate=0.84, bench=InventoryBench,
                     extra_cases={"withheld_description": {"withheld_only": True}}) if args.resume else None
    attention = learn_attention(actor, device, args, bench)
    learn_expression(actor, device, args, bench)
    learner = ReportTraining(args.worlds, args.seed + 12, 0, device)
    learner.agent = actor
    learner.teacher.load_state_dict(actor.perception.state_dict())
    learner.memory = actor.start(args.worlds)
    learner.optim = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=0.00030, eps=1e-5)
    learner.world = bench(args.worlds, args.seed + 574, question_rate=0.84)
    learner.text_motor = TextMotor(actor.writer, learner.world, device, effort=0.012)
    normal_before = validate(actor, 160, 241728, full=False, question_rate=0.84, bench=InventoryBench)["ordinary"]
    report = {"seed": args.seed, "prediction_training": attention, "before_practice": normal_before,
              "before_new_experience": prior, "development": []}
    args.out.mkdir(parents=True, exist_ok=True)
    while learner.frames < args.ticks:
        length = min(40, (args.ticks - learner.frames + args.worlds - 1) // args.worlds)
        batch, _ = learner.gather(length)
        learner.train_batch(batch)
        if learner.updates % 18 == 0 or learner.frames >= args.ticks:
            matched = validate(actor, 112, 60817, full=False, question_rate=0.84, bench=InventoryBench)["ordinary"]
            report["development"].append({"ticks": learner.frames, **matched})
            print(f"{learner.frames:>9,} ticks   report repairs {matched['reports_repaired']}/{matched['reports_required']}"
                  f"   first English-guided grips {matched['listening_first_grips']}/{matched['listening_jobs']}", flush=True)
            torch.save({"format": "hearth-inventory-v1", "weights": actor.state_dict(), "ticks": learner.frames},
                       args.out / "ember.pt")
    report["matched_openings"] = validate(actor, args.eval_worlds, 241728, question_rate=0.84, bench=InventoryBench,
                                         extra_cases=INVENTORY_CASES)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/english-indexical-supply/ember.pt"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--include-withheld", action="store_true", help="Learn from new large-red jam encounters")
    parser.add_argument("--out", type=Path, default=Path("runs/english-inventory"))
    parser.add_argument("--forms", action="append", type=Path, default=[])
    parser.add_argument("--watching", type=int, default=2300)
    parser.add_argument("--writing", type=int, default=2600)
    parser.add_argument("--repair-feedback", type=int, default=32)
    parser.add_argument("--ticks", type=int, default=2550000)
    parser.add_argument("--worlds", type=int, default=160)
    parser.add_argument("--eval-worlds", type=int, default=384)
    parser.add_argument("--seed", type=int, default=730583)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.watching, args.writing, args.ticks, args.worlds, args.eval_worlds) <= 0 or args.repair_feedback < 0:
        parser.error("Use positive counts for the three stages and the evaluation")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
