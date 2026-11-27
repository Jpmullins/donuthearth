"""Use actual workshop trajectories for speech exposure, feedback, and evaluation."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from hearth.embodied.model import Ember, muscle_drives
from hearth.embodied.world import HEARING_END
from .model import CONTEXT, Speaker
from .world import EnglishWorkshop, interpret


class Body:
    def __init__(self, policy: Ember, world: EnglishWorkshop, device: torch.device) -> None:
        self.policy = policy
        self.world = world
        self.device = device
        self.motor = torch.full((world.count, 5), -1, device=device, dtype=torch.long)
        self.memory = policy.start(world.count)
        self.view = world.observe()
        self.history = deque([self.view] * CONTEXT, maxlen=CONTEXT)

    def recent(self) -> np.ndarray:
        return np.stack(self.history, axis=1)

    @torch.no_grad()
    def step(self) -> tuple[np.ndarray, dict]:
        samples = torch.as_tensor(self.view, device=self.device)
        logits, _, _, self.memory = self.policy(samples[None], self.motor[None], self.memory)
        self.motor = muscle_drives(logits[0].argmax(-1))
        self.view, reward, audit = self.advance()
        self.history.append(self.view)
        return reward, audit

    def advance(self) -> tuple[np.ndarray, np.ndarray, dict]:
        return self.world.step(self.motor.cpu().numpy())


def experience(body_policy: Ember, device: torch.device, samples: int, seed: int, count: int = 128,
               *, held_out: bool = True) -> tuple:
    world = EnglishWorkshop(count, seed, access="shared", hold=held_out)
    body = Body(body_policy, world, device)
    evidence: list[np.ndarray] = []
    utterances: list[bytes] = []
    while len(utterances) < samples:
        before = body.recent()
        body.step()
        for index, heard in enumerate(world.delivered):
            if heard is not None:
                evidence.append(before[index].copy())
                utterances.append(heard.content)
    return np.stack(evidence[:samples]), utterances[:samples]


def prepare(policy: Ember, device: torch.device, count: int, seed: int, *, novel: bool = False,
            muted: bool = False, swapped: bool = False, held_out: bool = True) -> Body:
    world = EnglishWorkshop(count, seed, access="ember", hold=held_out, novel=novel, muted=muted,
                            shift_reports=swapped)
    body = Body(policy, world, device)
    for _ in range(5):
        body.step()
    return body


def consequences(body: Body, voices: list[bytes], limit: int = 57) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world = body.world
    body.world.receive_from_ember(voices)
    observing = np.ones(world.count, dtype=np.bool_)
    tally = np.zeros(world.count, dtype=np.float32)
    success = np.zeros(world.count, dtype=np.bool_)
    understood = world.first_report.copy()
    for _ in range(limit):
        reward, _ = body.step()
        tally += observing * reward
        repaired = body.view[:, HEARING_END] == 1
        expired = body.view[:, HEARING_END + 2] == 1
        success |= observing & repaired
        observing &= ~(repaired | expired)
        if not observing.any():
            break
    return tally, success, understood


@torch.inference_mode()
def assess(policy: Ember, speaker: Speaker, device: torch.device, count: int, seed: int) -> dict:
    outcomes = {}
    examples = []
    for name, novel, silence, swapped in (
        ("shared_conventions", False, False, False),
        ("voice_blocked", False, True, False),
        ("listener_swaps_referent", False, False, True),
        ("withheld_combination", True, False, False),
    ):
        body = prepare(policy, device, count, seed, novel=novel, muted=silence, swapped=swapped)
        utterances, _ = speaker.utter(torch.as_tensor(body.recent(), device=device))
        _, success, interpreted = consequences(body, utterances)
        outcomes[name] = {
            "jobs": count,
            "grammatical_report": sum(interpret(phrase) is not None for phrase in utterances),
            "first_report_correct": int(np.count_nonzero(interpreted == 1)),
            "repairs_completed": int(np.count_nonzero(success)),
        }
        if name in {"shared_conventions", "withheld_combination"}:
            examples.extend({
                "case": name, "ember": phrase.decode("utf-8", errors="replace"),
                "correct": bool(accepted == 1), "repair": bool(completed),
            } for phrase, accepted, completed in zip(utterances[:24], interpreted[:24], success[:24], strict=True))
    return {"seed": seed, "results": outcomes, "examples": examples}
