"""Learn when to hold still or act by experiencing repairs with a timed ear."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import FRAME_SIZE, LIGHT_END
from .experience import WIDTH
from .experience_motor import load_motor
from .experience_trials import GuidedRack
from .hearing_stream import Microphone, Mouth, TICK_SAMPLES, read_wave
from .speak import hear_caregiver
from .stream_experience import load_stream


class HoseRack(GuidedRack):
    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            self.tool[mask] = -1

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        super()._on_first_grip(first_grip, nearest)
        running = first_grip & (self.connected == self.partner_site)
        self.tool[running] = self.fault[running]


class TimingPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.control = nn.Sequential(nn.Linear(WIDTH + FRAME_SIZE - LIGHT_END + 1, 96), nn.Tanh())
        self.choose = nn.Linear(96, 3)
        self.value = nn.Linear(96, 1)
        nn.init.orthogonal_(self.choose.weight, gain=0.015)
        with torch.no_grad():
            self.choose.bias.copy_(torch.tensor([0.8, -0.2, 0.2]))

    def forward(self, experience: Tensor) -> tuple[Tensor, Tensor]:
        context = self.control(experience)
        return self.choose(context), self.value(context).squeeze(-1)


class ReleasePolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.control = nn.Sequential(nn.Linear(WIDTH + FRAME_SIZE - LIGHT_END + 1, 96), nn.LayerNorm(96),
                                     nn.SiLU(), nn.Linear(96, 1))

    def forward(self, experience: Tensor) -> Tensor:
        return self.control(experience).squeeze(-1)


def load_timing(path: Path, device: torch.device) -> TimingPolicy | ReleasePolicy:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    kinds = {"hearth-stream-motor-v1": TimingPolicy, "hearth-stream-release-v1": ReleasePolicy}
    kind = kinds.get(saved.get("format"))
    if kind is None:
        raise ValueError("Expected a sound-guided motor policy")
    policy = kind().to(device)
    policy.load_state_dict(saved["weights"])
    return policy.eval()


def drives_for(body, frame: Tensor, anticipated: Tensor, choice: Tensor, earlier: Tensor,
               memory: tuple[Tensor, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    camera = torch.where(choice[:, None] == 2, anticipated, frame[:, :LIGHT_END])
    body_input = torch.cat((camera, frame[:, LIGHT_END:]), dim=-1)
    motors, _, _, updated = body(body_input[None], earlier[None], memory)
    command = muscle_drives(motors[0].argmax(-1))
    rest = command.new_tensor([0, 0, 0, 1, 0])
    return torch.where(choice[:, None] == 0, rest, command), updated


def speech(path: Path, synthesizer: str, speed: int) -> tuple[list[np.ndarray], np.ndarray]:
    with np.load(path) as data:
        stimuli = data["said"].tolist()
        scenes = data["traits"]
    clips = {phrase: read_wave(hear_caregiver(synthesizer, phrase, speed)) for phrase in dict.fromkeys(stimuli)}
    return [clips[line] for line in stimuli], scenes


@torch.no_grad()
def encounter(actor, body, timing: TimingPolicy | ReleasePolicy | None, signals: list[np.ndarray],
              scenes: np.ndarray, seed: int,
              device: torch.device, explore: bool, *, wait_until: int = 0,
              sample: bool = False, capture: bool = False) -> tuple[dict, tuple[Tensor, ...]]:
    room = HoseRack(seed, scenes)
    count = len(scenes)
    mouths = [Mouth() for _ in signals]
    ears = [Microphone() for _ in signals]
    for mouth, wave in zip(mouths, signals, strict=True):
        mouth.enqueue(wave)
    frame = room.observe()
    previous = torch.full((count, 5), -1, dtype=torch.long, device=device)
    body_memory = body.start(count)
    ended = np.zeros(count, dtype=bool)
    repaired = np.zeros(count, dtype=bool)
    experiences, choices, rewards, alive = [], [], [], []
    random = torch.Generator(device=device).manual_seed(seed)
    started = torch.zeros(count, dtype=torch.bool, device=device)
    at_release = None
    while not ended.all():
        heard = torch.from_numpy(np.stack([ear.history for ear in ears])).to(device)
        physical = torch.from_numpy(frame).to(device)
        anticipated, trust, features = actor.consider(physical, heard)
        if capture and room.clock == wait_until:
            at_release = features
        if timing is None:
            anticipated = torch.lerp(physical[:, :LIGHT_END], anticipated, trust[:, None])
            option = 0 if room.clock < wait_until else 2
            choice = torch.full((count,), option, dtype=torch.long, device=device)
        elif isinstance(timing, ReleasePolicy):
            started |= timing(features) >= 0
            anticipated = torch.lerp(physical[:, :LIGHT_END], anticipated, trust[:, None])
            choice = 2 * started.long()
        else:
            logits, _ = timing(features)
            if explore or sample:
                choice = torch.multinomial(logits.softmax(-1), 1, generator=random).squeeze(-1)
            else:
                choice = logits.argmax(-1)
        previous, body_memory = drives_for(body, physical, anticipated, choice, previous, body_memory)
        frame, reward, audit = room.step(previous.cpu().numpy())
        for i, (mouth, ear) in enumerate(zip(mouths, ears, strict=True)):
            proximity = 1 / (1 + 0.16 * abs(room.partner_x[i] - room.body_position[i]))
            ear.advance(mouth.advance() * proximity)
        if explore:
            experiences.append(features)
            choices.append(choice)
            rewards.append(torch.from_numpy(reward.astype(np.float32)).to(device))
            alive.append(torch.from_numpy(~ended.copy()).to(device))
        complete = audit["done"] & ~ended
        repaired[complete] = audit["finished"][complete]
        ended |= complete
    if capture and at_release is not None:
        history = at_release, torch.from_numpy(repaired).to(device)
    else:
        history = tuple(torch.stack(field) for field in (experiences, choices, rewards, alive)) if explore else ()
    return {"jobs": count, "repairs": int(repaired.sum())}, history


def update(policy: TimingPolicy, optimizer: torch.optim.Optimizer, experience: tuple[Tensor, ...]) -> None:
    inputs, choices, reward, alive = experience
    returns = torch.zeros_like(reward)
    future = torch.zeros_like(reward[0])
    for tick in reversed(range(len(reward))):
        future = (reward[tick] + 0.983 * future) * alive[tick]
        returns[tick] = future
    logits, guessed = policy(inputs[alive])
    observed = returns[alive]
    advantage = observed - guessed.detach()
    chosen = -F.cross_entropy(logits, choices[alive], reduction="none")
    entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean()
    loss = -(chosen * advantage).mean() + 0.45 * F.mse_loss(guessed, observed) - 0.014 * entropy
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.8)
    optimizer.step()


def paired_practice(actor, body, signals: list[np.ndarray], scenes: np.ndarray, seed: int,
                    device: torch.device) -> ReleasePolicy:
    senses, success = [], []
    for delay in (0, 6, 12, 18, 24, 30):
        score, (features, repaired) = encounter(actor, body, None, signals, scenes, seed, device, False,
                                                wait_until=delay, capture=True)
        senses.append(features)
        success.append(repaired)
        print(f"Observed repair outcomes with an opportunity at tick {delay}: {score['repairs']}/{score['jobs']}",
              flush=True)
    repaired = torch.stack(success)
    can_still_repair = repaired.flip(0).cummax(0).values.flip(0)
    examples = torch.stack(senses)[can_still_repair]
    outcomes = repaired[can_still_repair].float()
    if not len(outcomes):
        raise RuntimeError("The sampled workshops yielded no usable repair outcomes")
    policy = ReleasePolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)
    for _ in range(550):
        rows = torch.randint(len(examples), (96,), device=device)
        estimate = policy(examples[rows])
        loss = F.binary_cross_entropy_with_logits(estimate, outcomes[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return policy.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--encounters", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=738056)
    parser.add_argument("--updates", type=int, default=45)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--paired-practice", action="store_true", help="Learn from matched earlier and later opportunities")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.updates, args.worlds) <= 0:
        parser.error("Choose positive training counts")
    with np.load(args.encounters) as recorded, np.load(args.held_out) as held_out:
        if set(recorded["seed"]) & set(held_out["seed"]):
            parser.error("Use independent held-out encounters")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    actor, _ = load_stream(args.checkpoint, device)
    body, _ = load_motor(args.body, device)
    train_waves, scenes = speech(args.encounters, args.teacher_voice, 158)
    test_waves, test_scenes = speech(args.held_out, args.teacher_voice, 147)
    earlier = np.zeros(TICK_SAMPLES * 2, dtype=np.float32)
    corrected = [np.concatenate((earlier, wave)) for wave in test_waves]
    quiet = [np.zeros(0, dtype=np.float32) for _ in test_scenes]
    order = rng.permutation(len(test_scenes))
    swapped = [next(j for j in order if not np.array_equal(traits, test_scenes[j]))
               for traits in test_scenes]
    args.out.mkdir(parents=True, exist_ok=True)
    progression = []
    if args.paired_practice:
        rows = rng.integers(len(scenes), size=args.worlds)
        signals = [np.concatenate((np.zeros(TICK_SAMPLES * rng.integers(6), dtype=np.float32), train_waves[i]))
                   for i in rows]
        policy = paired_practice(actor, body, signals, scenes[rows], args.seed, device)
        checkpoint_format = "hearth-stream-release-v1"
    else:
        policy = TimingPolicy().to(device)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002)
        for step in range(args.updates):
            rows = rng.integers(len(scenes), size=args.worlds)
            signals = [np.concatenate((np.zeros(TICK_SAMPLES * rng.integers(5), dtype=np.float32), train_waves[i]))
                       for i in rows]
            score, experienced = encounter(actor, body, policy, signals, scenes[rows], args.seed + step, device, True)
            update(policy, optimizer, experienced)
            if step == 0 or (step + 1) % 5 == 0 or step + 1 == args.updates:
                print(f"{step + 1} updates  {score['repairs']}/{score['jobs']} repairs in sampled workshops", flush=True)
                progression.append({"updates": step + 1, **score})
        checkpoint_format = "hearth-stream-motor-v1"
    baseline, _ = encounter(actor, body, None, corrected, test_scenes, args.seed + 127, device, False)
    print("before timing practice", baseline, flush=True)
    controls = {"before_timing_practice": baseline}
    for label, waves in (("ordinary", corrected), ("muted", quiet), ("swapped", [corrected[j] for j in swapped])):
        controls[label], _ = encounter(actor, body, policy, waves, test_scenes, args.seed + 127, device, False)
        print(label, controls[label], flush=True)
    torch.save({"format": checkpoint_format, "weights": policy.state_dict()},
               args.out / "timing.pt")
    (args.out / "metrics.json").write_text(json.dumps({"experience": progression, "held_out": controls}, indent=2) + "\n")


if __name__ == "__main__":
    main()
