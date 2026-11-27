"""Record what Ember can see and hear during a real Mara inspection."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.world import FRAME_SIZE
from .ear import CaregiverVoice
from .mara import MaraBench, MaraCaregiver, MaraTurn


HISTORY = 8
OBSERVE_AT = (0, 1, 2, 3, 5, 7, 9, 11)
ORIENTATION = (
    "Show Ember a fitting that needs attention. Name its size and color and describe what you notice.",
    "Show Ember where the problem is. Mention what you notice before identifying the size and color.",
    "Help Ember learn what the problem looks like. Show a fitting and describe its size, color, and behavior.",
    "Let Ember see the problem for herself. Show a fitting and identify it clearly in your own words.",
)


class OrientationBench(MaraBench):
    def __init__(self, seed: int, *, access: str = "partner", **options) -> None:
        self.orientation = ORIENTATION[seed % len(ORIENTATION)]
        super().__init__(1, seed, access=access, **options)

    def _caregiver_turns(self) -> np.ndarray:
        return self.active & (self.age == 0)

    def _observation(self, i: int):
        return replace(super()._observation(i), goal=self.orientation)


def record(seed: int, mara: MaraCaregiver, voice: CaregiverVoice) -> dict | None:
    room = OrientationBench(seed, decision_model=mara, caregiver=voice, farther=seed % 3 == 0)
    return observe_inspection(room, seed)


def observe_inspection(room: OrientationBench, seed: int, *, already_visible: bool = False) -> dict | None:
    delivered = room.delivered[0]
    if delivered is None or (not already_visible and room.activities[0] != "show"):
        return None
    sound = room.audible[0].copy()
    frames = physical_trace(room, seed, already_visible=already_visible)
    if not already_visible and not room._open_covers()[0]:
        return None
    # The observer keeps these traits for scoring and scheduling repeat encounters.
    site = room.fault_site[0]
    return {"physical": frames, "sound": sound, "said": delivered.content,
            "traits": np.array([room.sizes[0, site], room.colors[0, site], room.fault[0]], dtype=np.int64),
            "seed": seed, "exposed": room._visible_faults()[0]}


def physical_trace(room: OrientationBench, seed: int, *, already_visible: bool) -> np.ndarray:
    # The rail stops are ordinary starting positions. Ember samples each scene from a different place.
    rng = np.random.default_rng(seed)
    room.feet += rng.uniform(-1.0, 1.0) if already_visible else rng.uniform(-0.60, 0.60)
    drives = np.array([[0, 0, 0, 1, 0]])
    frames = []
    for tick in range(OBSERVE_AT[-1] + 1):
        if tick in OBSERVE_AT:
            frames.append(room.observe()[0, :FRAME_SIZE])
        if tick < OBSERVE_AT[-1]:
            if already_visible:
                drives[0, :3] = rng.integers((3, 2, 2))
            room.step(drives)
    return np.stack(frames)


class InspectionReplay(OrientationBench):
    """Repeat an observed demonstration with the fitting in a new physical position."""

    def __init__(self, seed: int, traits: np.ndarray, said: bytes, voice: CaregiverVoice,
                 already_visible: bool) -> None:
        self.traits, self.said = traits, said
        self.already_visible = already_visible
        super().__init__(seed, decision_model=self, caregiver=voice, farther=seed % 3 == 0,
                         access="shared" if already_visible else "partner")

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if mask[0] and self.resting_bench:
            size, color, condition = self.traits
            fitting = (self.sizes[0] == size) & (self.colors[0] == color)
            self.fault_site[0] = int(fitting.argmax())
            self.fault[0] = condition

    def decide(self, view):
        say = self.said.decode("utf-8", errors="replace")
        if self.already_visible:
            return MaraTurn(say, "stay", "keep", "none", "Talk about a visible fitting", "wait")
        fitting = next(f for f in view.rack.fittings if f.signs != "still and dry")
        return MaraTurn(say, fitting.plate, "keep", "none", "Show a fitting again", "show")


def replay(source: Path, out: Path, seed: int, repetitions: int, voice: CaregiverVoice,
           already_visible: bool) -> None:
    episodes = []
    with np.load(source) as data:
        recordings = list(zip(data["traits"], data["said"], data["seed"], data["exposed"], strict=True))
    for traits, said, source_seed, exposed in recordings:
        if not exposed:
            continue
        for _ in range(repetitions):
            room = InspectionReplay(seed, traits, said, voice, already_visible)
            episode = observe_inspection(room, seed, already_visible=already_visible)
            seed += 1
            if episode is not None:
                episodes.append({**episode, "source_seed": source_seed})
    write_episodes(out, episodes)
    print(f"{len(episodes)} experiences from {len(recordings)} original demonstrations", flush=True)


def write_episodes(out: Path, episodes: list[dict]) -> None:
    if not episodes:
        raise RuntimeError("Mara did not complete any audible demonstrations")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{field: np.stack([row[field] for row in episodes]) for field in episodes[0]})


def collect(mara: MaraCaregiver, voice: CaregiverVoice, out: Path, seed: int, count: int, workers: int) -> None:
    episodes = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, episode in enumerate(pool.map(lambda s: record(s, mara, voice), range(seed, seed + count)), 1):
            if episode is not None:
                episodes.append(episode)
            if i % 24 == 0 or i == count:
                print(f"{i}/{count} encounters, {len(episodes)} recorded", flush=True)
    write_episodes(out, episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", type=Path, help="Source of observed demonstrations to revisit")
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--already-visible", action="store_true", help="Revisit a fitting whose fault can already be seen")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    args = parser.parse_args()
    if min(args.count, args.workers, args.repetitions) <= 0:
        parser.error("Choose positive encounter and worker counts")
    if args.already_visible and not args.replay:
        parser.error("--already-visible applies to repeated encounters")
    torch.set_num_threads(2)
    voice = CaregiverVoice(args.teacher_voice)
    if args.replay:
        replay(args.replay, args.out, args.seed, args.repetitions, voice, args.already_visible)
    else:
        collect(MaraCaregiver(key_file=args.key), voice, args.out, args.seed, args.count, args.workers)


if __name__ == "__main__":
    main()
