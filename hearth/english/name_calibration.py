"""Find a conservative recall threshold on names excluded from practice and testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .name_hearing import NAME_WIDTH, load_name_hearing
from .name_lessons import NameSpeech, name_examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hearing", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9307150)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    args = parser.parse_args()
    index = json.loads(args.excluded.read_text())
    reserved = set(index["practice"] + index["assessment"])
    population, _ = name_examples(args.seed, training=320, assessment=0)
    novel = [word for word in population if word not in reserved][:44]
    teacher = NameSpeech.make(novel, args.teacher_voice, args.seed + 620, fresh=True)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    ear = load_name_hearing(args.hearing, device)
    tested, accepted = [], []
    rng = np.random.default_rng(args.seed)
    with torch.inference_mode():
        for _ in range(24):
            indexes = rng.permutation(len(novel))
            heard, role = teacher.pair(indexes, rng, fresh=True)
            keys, decision = ear(torch.from_numpy(heard))
            demos, recall, _ = keys.split(len(novel))
            genuine = demos.reshape(-1, 2, NAME_WIDTH).repeat_interleave(2, dim=0)
            unknown = genuine.roll(2, dims=0)
            expectation = torch.arange(len(novel)) % 2
            same, winner = (genuine * recall[:, None]).sum(-1).max(-1)
            different = (unknown * recall[:, None]).sum(-1).amax(-1)
            valid = decision.argmax(1)[:2 * len(novel)].numpy() == role[:2 * len(novel)]
            reading = valid[len(novel):]
            paired = valid[:len(novel)] & reading
            tested.extend(zip(ear.matches(same).sigmoid().tolist(), ((winner == expectation).numpy() & paired).tolist(),
                              paired.tolist(), strict=True))
            accepted.extend(np.where(reading, ear.matches(different).sigmoid().numpy(), 0).tolist())
    scores = []
    for point in np.arange(0.40, 0.87, 0.025):
        point = float(point)
        correct = sum(passed and confidence >= point for confidence, passed, _ in tested)
        wrong = sum(recognized and not passed and confidence >= point for confidence, passed, recognized in tested)
        false = sum(confidence >= point for confidence in accepted)
        scores.append({"threshold": round(point, 3), "correct": correct, "incorrect": wrong, "wrong_unknowns": false})
    allowed = [row for row in scores if (row["incorrect"] + row["wrong_unknowns"]) / len(accepted) <= 0.05]
    selected = max(allowed, key=lambda row: (row["correct"], -row["wrong_unknowns"])) if allowed else scores[-1]
    args.out.mkdir(parents=True, exist_ok=True)
    trained = torch.load(args.hearing, map_location="cpu", weights_only=True)
    torch.save({**trained, "recall_threshold": selected["threshold"]}, args.out / "hearing.pt")
    output = {"comparisons_per_case": len(tested), "chosen": selected, "alternatives": scores}
    (args.out / "calibration.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output["chosen"], flush=True)


if __name__ == "__main__":
    main()
