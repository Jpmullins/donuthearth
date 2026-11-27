"""Learn whether to speak from matched workshop interactions with Mara."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from hearth.inspector.stream import StreamSession
from .mara import MaraCaregiver, MaraTurn, MaraView
from .speech_policy import SpeechPolicy
from .split_view import DETAILS, InspectionCaregiver


SPEAKING_EFFORT = 0.055


class MatchedMara(MaraCaregiver):
    """Share the reply to identical observations within one comparison."""

    def __init__(self, key: Path | None) -> None:
        super().__init__(key_file=key)
        self.observed: dict[MaraView, MaraTurn] = {}

    def decide(self, view: MaraView) -> MaraTurn:
        if view not in self.observed:
            self.observed[view] = super().decide(view)
        return self.observed[view]


@dataclass(frozen=True)
class Opening:
    seed: int
    access: str
    early: int
    late: int
    again: int


@dataclass
class Exchange:
    score: float
    repaired: bool
    context: dict[int, tuple[Tensor, Tensor, Tensor]]
    spoken: list[tuple[int, str]]
    recognized: str
    first_question_end: int | None = None


def openings(seed: int, count: int, immediate: bool = False) -> list[Opening]:
    rng = np.random.default_rng(seed + 277)
    views = ("ember", "partner", "ember", "shared", "ember", "partner")
    return [Opening(seed + 31 * i, views[i % len(views)], int(rng.integers(0, 4) if immediate else rng.integers(6, 17)),
                    int(rng.integers(19, 33)), int(rng.integers(49, 67))) for i in range(count)]


@torch.inference_mode()
def play(args: argparse.Namespace, opening: Opening, mara: MaraCaregiver, *, practice: tuple[int, ...] = (),
         capture: tuple[int, ...] = (), after_speaking: bool = False, after_question: bool = False,
         policy: Path | None = None) -> Exchange:
    launch = argparse.Namespace(**{**vars(args), "seed": opening.seed, "access": opening.access,
                                  "rehearse_at": None, "speech_policy": policy})
    session = StreamSession(launch, mara=mara, practice_at=practice)
    contexts = {}
    spoken = []
    score = 0.0
    heard = ""
    questioning = False
    question_end = None
    while session.world.active[0]:
        tick = session.world.clock
        caregiver = session.messages["caregiver"]
        questioning |= caregiver is not None and caregiver["text"].endswith("?")
        question_landed = after_question and questioning and question_end is None and not session.world.mara_voice[0].speaking
        if question_landed:
            question_end = tick
        just_finished = after_speaking and spoken and not contexts
        if (tick in capture or just_finished or question_landed) and not session.world.ember_voice[0].speaking:
            contexts[tick] = session.speech_context(answer=bool(getattr(args, "inspection", None)))
        session.step()
        score += session.last_reward
        said = session.messages["ember"]
        if said and said["tick"] == session.world.clock:
            spoken.append((tick, said["text"]))
            score -= SPEAKING_EFFORT
        if session.world.latest[0]:
            heard = session.world.latest[0]
    return Exchange(score, bool(session.tallies["repairs"]), contexts, spoken, heard, question_end)


def compare(args: argparse.Namespace, opening: Opening) -> tuple[list[tuple], dict]:
    mara = MatchedMara(args.key)
    if args.inspection:
        mara.instructions = InspectionCaregiver.instructions
    early, late, again = opening.early, opening.late, opening.again
    inspection = args.inspection is not None
    quiet = play(args, opening, mara, capture=(early, late), after_question=inspection)
    if inspection and quiet.first_question_end is not None and quiet.first_question_end != early:
        late = quiet.first_question_end
    early_report = play(args, opening, mara, practice=(early,), capture=() if args.immediate or inspection else (again,),
                        after_speaking=args.immediate and not inspection)
    late_report = play(args, opening, mara, practice=(late,))
    experiments = [(early, quiet, early_report), (late, quiet, late_report)]
    if args.immediate and early_report.context:
        again = min(early_report.context)
    if again in early_report.context and early_report.spoken and (args.immediate or opening.seed % 3 != 0):
        repeated = play(args, opening, mara, practice=(early, again))
        experiments.append((again, early_report, repeated))
    records = []
    for tick, control, treatment in experiments:
        if tick in control.context and any(at == tick for at, _ in treatment.spoken):
            memory, mask, speaking = control.context[tick]
            records.append((memory[0].float(), mask[0], speaking[0], treatment.score - control.score))
    scores = {"seed": opening.seed, "access": opening.access,
              "quiet": quiet.repaired, "early": early_report.repaired, "late": late_report.repaired,
              "early_recognized": early_report.recognized, "late_recognized": late_report.recognized,
              "benefits": [r[-1] for r in records]}
    return records, scores


def train(data: dict, device: torch.device, seed: int) -> SpeechPolicy:
    context, hidden, effort, reward = (data[name].to(device) for name in ("memory", "mask", "speaking", "reward"))
    if not torch.any(reward > 0):
        raise ValueError("No reporting trial improved a physical outcome")
    policy = SpeechPolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.00075)
    generator = torch.Generator(device=device).manual_seed(seed)
    group = data.get("seed")
    validation = torch.zeros(len(reward), dtype=torch.bool, device=device)
    if group is not None and len(group.unique()) >= 12:
        unique = group.unique().to(device)
        order = torch.randperm(len(unique), device=device, generator=generator)
        validation = torch.isin(group.to(device), unique[order[:len(unique) // 5]])
    fitted = (~validation).nonzero().flatten()
    has_validation = bool(validation.any())
    best_weights = None
    best_value = -float("inf")
    best_cutoff = 0.0
    for step in range(620):
        rows = fitted[torch.randint(len(fitted), (48,), device=device, generator=generator)]
        noise = torch.randn_like(context[rows]) * 0.015
        mask = hidden[rows] | (torch.rand(hidden[rows].shape, device=device, generator=generator) < 0.065)
        mask[:, 0] = False
        value = policy(context[rows] + noise, mask, effort[rows])
        loss = F.smooth_l1_loss(value, reward[rows].clamp(-2, 2), beta=0.16)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        if has_validation and (step + 1) % 20 == 0:
            with torch.no_grad():
                proposed = policy(context[validation], hidden[validation], effort[validation])
                quantiles = torch.linspace(0.15, 0.90, 6, device=device)
                cutoffs = torch.cat((proposed.new_zeros(1), torch.quantile(proposed.clamp_min(0), quantiles)))
                choices = proposed[:, None] > cutoffs
                values = (choices * reward[validation, None]).mean(0)
                selected = values.argmax()
                witnessed = values[selected].item()
            if witnessed > best_value:
                best_value = witnessed
                best_cutoff = cutoffs[selected].item()
                best_weights = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    if best_weights:
        policy.load_state_dict(best_weights)
        policy.cutoff = best_cutoff
    return policy.eval()


def evaluate(args: argparse.Namespace, opening: Opening, checkpoint: Path) -> dict:
    mara = MatchedMara(args.key)
    if args.inspection:
        mara.instructions = InspectionCaregiver.instructions
    quiet = play(args, opening, mara, after_question=bool(args.inspection))
    scheduled = play(args, opening, mara, practice=(quiet.first_question_end or opening.late,))
    learned = play(args, opening, mara, policy=checkpoint)
    return {"seed": opening.seed, "access": opening.access, "quiet": quiet.repaired, "learned": learned.repaired,
            "scheduled": scheduled.repaired, "scheduled_score": scheduled.score,
            "quiet_score": quiet.score, "learned_score": learned.score, "spoken": learned.spoken,
            "heard": learned.recognized}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--held-out", type=int, default=18)
    parser.add_argument("--seed", type=int, default=719142)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--immediate", action="store_true", help="Compare speaking before listening and immediately repeating")
    parser.add_argument("--inspection", choices=(*DETAILS, "mixed"), help="Practice speaking in front of the partial inspection window")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--practice", type=Path, nargs="+", help="Reuse saved matched interactions")
    args = parser.parse_args()
    if min(args.count, args.workers) <= 0 or args.held_out < 0:
        parser.error("Choose positive training and worker counts")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.practice:
        recordings = []
        for path in args.practice:
            recorded = torch.load(path, map_location="cpu", weights_only=True)
            audit = path.parent / "practice-audit.json"
            if "seed" not in recorded and audit.is_file():
                with audit.open() as stream:
                    source = json.load(stream)
                ids = [row["seed"] for row in source for _ in row["benefits"]]
                if len(ids) == len(recorded["reward"]):
                    recorded["seed"] = torch.tensor(ids)
            recordings.append(recorded)
        shared_keys = [key for key in recordings[0] if all(key in recording for recording in recordings)]
        data = {key: torch.cat([recording[key] for recording in recordings]) for key in shared_keys}
    else:
        records, audits = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            cases = openings(args.seed, args.count, args.immediate)
            for batch, audit in workers.map(lambda case: compare(args, case), cases):
                records.extend(batch)
                audits.append(audit)
                if len(audits) % 6 == 0:
                    print(f"{len(audits)} paired openings, {len(records)} comparisons", flush=True)
        if not records:
            raise RuntimeError("No paired speaking decisions were recorded")
        memory, mask, speaking, reward = zip(*records, strict=True)
        data = {"memory": torch.stack(memory), "mask": torch.stack(mask), "speaking": torch.stack(speaking),
                "seed": torch.tensor([row["seed"] for row in audits for _ in row["benefits"]]),
                "reward": torch.tensor(reward)}
        torch.save(data, args.out / "practice.pt")
        (args.out / "practice-audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    print(f"{int((data['reward'] > 0).sum())}/{len(data['reward'])} opportunities improved experienced feedback", flush=True)
    policy = train(data, torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.seed)
    checkpoint = args.out / "speech.pt"
    torch.save({"format": "hearth-speech-policy-v1", "weights": policy.state_dict(), "cutoff": policy.cutoff,
                "answer_aware": bool(args.inspection),
                "examples": len(data["reward"])}, checkpoint)
    fresh = openings(args.seed + 196_613, args.held_out)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        results = list(workers.map(lambda case: evaluate(args, case, checkpoint), fresh))
    (args.out / "held-out.json").write_text(json.dumps(results, indent=2) + "\n")
    if results:
        print({mode: sum(row[mode] for row in results) for mode in ("quiet", "scheduled", "learned")},
              f"of {len(results)}", flush=True)


if __name__ == "__main__":
    main()
