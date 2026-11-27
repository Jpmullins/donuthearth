"""A shared rail for carrying spools and putting them down in trays."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import numpy as np

from hearth.embodied.world import LIGHT_END
from .delivery_dialogue import SPOOL_COLORS, TRAY_COLORS
from .hearing_stream import TICK_SAMPLES
from .inventory import SIZES
from .mara import MaraCaregiver, MaraTurn
from .stream_mara import StreamMaraBench
from .voice import RATE


SPOOL_LIGHT = np.array([[0.91, 0.30, 0.15], [0.15, 0.42, 0.93], [0.91, 0.68, 0.12]], np.float32)
TRAY_LIGHT = np.array([[0.17, 0.85, 0.39], [0.60, 0.24, 0.92]], np.float32)
SPOOL_RADIUS = np.array([0.36, 0.55], np.float32)


@dataclass(frozen=True)
class DeliveryView:
    request: str
    visible_spools: tuple[str, ...]
    reachable_trays: tuple[str, ...]
    last_heard: str
    delivery_sound: str
    recent: tuple[tuple[str, str], ...]
    current_goal: str
    how_long_waiting: float

    @property
    def heard(self) -> str:
        return self.last_heard


class DeliveryCaregiver(MaraCaregiver):
    def decide(self, view: DeliveryView) -> MaraTurn:
        rules = (
            "You are Mara, a patient workshop partner. Ember moves on two feet and holds spools with her jaw. "
            "Use your request, the visible objects, and what you have heard to choose what to say or ask next. "
            "You want help physically carrying one spool to a tray. Say both spool details and the tray color, "
            "or break the request into two turns. A clink tells you that a spool landed, but from here you can't "
            "see exactly which tray received it. Ask an open question about where it went. Take her answer seriously. "
            "Give her time while she is trying. An empty say means wait and listen. Use 60 characters or fewer. "
            "You can stay near the center or walk toward a tray to see better."
        )
        schema = {"type": "object", "additionalProperties": False, "required": ["say", "goal", "walk"], "properties": {
            "say": {"type": "string", "maxLength": 60}, "goal": {"type": "string", "minLength": 1, "maxLength": 96},
            "walk": {"type": "string", "enum": ["stay", "green", "violet"]}}}
        turn = self.respond(rules, json.dumps(asdict(view)), schema)
        speech = " ".join(turn["say"].split())
        if len(speech.encode()) > 60:
            raise ValueError("The delivery utterance exceeds the acoustic channel")
        return MaraTurn(speech, turn["walk"], "keep", "none", turn["goal"], "wait")


def tray_clink() -> np.ndarray:
    t = np.arange(round(0.18 * RATE), dtype=np.float32) / RATE
    return (0.27 * np.exp(-t * 27) * (np.sin(t * (2 * np.pi * 1247)) + 0.32 * np.sin(t * (2 * np.pi * 1863)))).astype(np.float32)


class DeliveryRack(StreamMaraBench):
    """A spool stays wherever Ember lets go. Either tray accepts it mechanically."""

    def __init__(self, count: int, seed: int, *, after_drop: int = 118, held_pairs: bool = False,
                 **options) -> None:
        self.after_drop = after_drop
        self.held_pairs = held_pairs
        self.human_turns = False
        self.delivery_random = np.random.default_rng(seed + 624083)
        self.material_random = np.random.default_rng(seed + 8709513)
        self.trays = np.zeros((count, 2), dtype=np.float32)
        self.wanted_tray = np.zeros(count, dtype=np.int64)
        self.carrying = np.full(count, -1, dtype=np.int64)
        self.mass = np.ones((count, self.fitting_count), dtype=np.float32)
        self.tray_spool = np.full((count, 2), -1, dtype=np.int64)
        self.placed_tray = np.full(count, -1, dtype=np.int64)
        self.placed_spool = np.full(count, -1, dtype=np.int64)
        self.placed_at = np.full(count, -1, dtype=np.int64)
        self.just_picked = np.full(count, -1, dtype=np.int64)
        self.just_dropped = np.full(count, -1, dtype=np.int64)
        self.walk_to = np.zeros(count, dtype=np.float32)
        self.clink = tray_clink()
        super().__init__(count, seed, access="partner", **options)
        self.offsets[:] = np.linspace(-3.66, 3.66, len(self.offsets), dtype=np.float32)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if not self.resting_bench:
            return
        rows = np.flatnonzero(mask)
        for i in rows:
            requested = self.delivery_random.choice((2, 5)) if self.held_pairs else self.delivery_random.integers(6)
            fillers = self.delivery_random.choice([k for k in range(6) if k != requested], size=3, replace=False)
            placement = self.delivery_random.permutation(np.append(fillers, requested))
            self.colors[i] = placement % 3
            self.sizes[i] = placement // 3
            self.mass[i] = (0.83 + 0.66 * self.sizes[i]) * self.material_random.uniform(0.79, 1.26, self.fitting_count)
            self.fault_site[i] = np.flatnonzero(placement == requested)[0]
            # A tray's color moves independently of any spool and its position.
            sides = self.delivery_random.permutation((-1, 1))
            self.trays[i] = sides * self.delivery_random.uniform(1.77, 2.01, 2)
            if self.held_pairs:
                self.wanted_tray[i] = int(requested == 5)
            else:
                self.wanted_tray[i] = self.delivery_random.integers(2)
            spread = self.delivery_random.uniform(0.75, 0.95)
            self.centers[i] = np.array([-1.19, -0.40, 0.40, 1.19]) * spread + self.delivery_random.uniform(-0.13, 0.13)
        self.carrying[mask] = -1
        self.tray_spool[mask] = -1
        self.placed_tray[mask] = self.placed_spool[mask] = self.placed_at[mask] = -1
        self.walk_to[mask] = 0
        self.deadline[mask] = 215

    def spool_name(self, i: int, site: int) -> str:
        return f"{SIZES[self.sizes[i, site]]} {SPOOL_COLORS[self.colors[i, site]]} spool"

    def _observation(self, i: int) -> DeliveryView:
        reachable = abs(self.centers[i] - self.partner_x[i]) < 1.48
        trays = abs(self.trays[i] - self.partner_x[i]) < 1.44
        heard = self.latest[i] if self.utterances[i] != self.last_addressed[i] else ""
        order = f"Bring the {self.spool_name(i, int(self.fault_site[i]))} to the {TRAY_COLORS[self.wanted_tray[i]]} tray."
        noise = "A spool clinked into a tray." if self.placed_at[i] >= 0 else "Quiet."
        return DeliveryView(order, tuple(self.spool_name(i, slot) for slot in np.flatnonzero(reachable)),
                            tuple(TRAY_COLORS[slot] for slot in np.flatnonzero(trays)), heard, noise,
                            tuple(self.memory[i][-5:]), self.goals[i], self.age[i].item() * 0.125)

    def _turn_event(self, i: int) -> tuple:
        return int(self.utterances[i]), int(self.placed_at[i]), int(self.review[i])

    def _caregiver_words(self, i: int) -> bytes | None:
        # Review pauses are on Mara's side of the interface. Her words may still differ on each review.
        if self.human_turns or (self.clock < self.review_at[i] and self.last_turn[i] == self._turn_event(i)):
            return None
        phrase = super()._caregiver_words(i)
        self.review_at[i] = self.clock + 36
        return phrase

    def _apply_turn(self, i: int, view: DeliveryView, turn: MaraTurn) -> None:
        self.goals[i] = turn.goal
        self.last_addressed[i] = self.utterances[i]
        if turn.move in TRAY_COLORS:
            self.walk_to[i] = self.trays[i, TRAY_COLORS.index(turn.move)]

    def _move_body(self, drives: np.ndarray) -> None:
        old = self.body_position
        super()._move_body(drives)
        carrying = self.carrying >= 0
        if carrying.any():
            rows = np.flatnonzero(carrying)
            weight = self.mass[rows, self.carrying[rows]]
            self.feet[rows] -= (self.speed[rows] * (0.13 * weight))[:, None]
            self.speed[:] = self.body_position - old

    def _work_at_bench(self) -> np.ndarray:
        self.just_picked.fill(-1)
        self.just_dropped.fill(-1)
        self.partner_x += np.clip(self.walk_to - self.partner_x, -0.20, 0.20)
        position = self.body_position
        carrying = self.carrying >= 0
        rows = np.flatnonzero(carrying)
        self.centers[rows, self.carrying[rows]] = position[rows]
        drop = carrying & (self.jaw < 0.25)
        rows = np.flatnonzero(drop)
        spool = self.carrying[rows]
        self.just_dropped[rows] = spool
        self.carrying[rows] = -1

        to_trays = abs(self.trays - position[:, None])
        nearest_tray = to_trays.argmin(1)
        land = drop & (to_trays.min(1) < 0.31) & (self.placed_tray < 0)
        landed = np.flatnonzero(land)
        landing_site, cargo = nearest_tray[landed], self.just_dropped[landed]
        self.tray_spool[landed, landing_site] = cargo
        self.placed_spool[landed] = cargo
        self.placed_tray[landed] = landing_site
        self.placed_at[landed] = self.clock
        self.centers[landed, cargo] = self.trays[landed, landing_site]
        self.deadline[landed] = np.maximum(self.deadline[landed], self.age[landed] + self.after_drop + 8)
        self.sound[land, 0] = 1
        self.sound[drop & ~land, 1] = 0.70

        distance = abs(position[:, None] - self.centers)
        nearest = distance.argmin(axis=1)
        grasp = self.active & ~carrying & (self.placed_tray < 0) & (self.jaw > 0.52) & (distance.min(1) < 0.28)
        self.carrying[grasp] = nearest[grasp]
        self.just_picked[grasp] = nearest[grasp]
        first = grasp & (self.first_grip < 0)
        self.first_grip[first] = nearest[first] == self.fault_site[first]
        weight = self.mass[np.arange(self.count), self.carrying.clip(min=0)]
        self.load[:] = np.where(self.carrying >= 0, 0.46 + 0.31 * self.jaw + 0.07 * weight, 0)
        self.connected[:] = self.carrying
        return (self.placed_at >= 0) & (self.clock >= self.placed_at + self.after_drop) & self.active

    def _partner_speech(self) -> None:
        super()._partner_speech()
        for i in np.flatnonzero(self.sound[:, 0] > 0):
            self.ending[i] = "A spool clinked into a tray."

    def _ambient_sound(self, row: int) -> np.ndarray | None:
        age = self.clock - self.placed_at[row] if self.placed_at[row] >= 0 else -1
        if 0 <= age * TICK_SAMPLES < len(self.clink):
            return self.clink[age * TICK_SAMPLES:(age + 1) * TICK_SAMPLES]
        return None

    def light_view(self, offsets: np.ndarray) -> np.ndarray:
        rays = self.body_position[:, None] + offsets[None, :]
        spot = (1 - abs(rays[:, :, None] - self.centers[:, None]) / SPOOL_RADIUS[self.sizes][:, None]).clip(min=0)
        well = (1 - abs(rays[:, :, None] - self.trays[:, None]) / 0.53).clip(min=0)
        tray_rgb = (well[..., None] * TRAY_LIGHT[None, None]).max(2)
        spool_rgb = (spot[..., None] * SPOOL_LIGHT[self.colors][:, None]).max(2)
        rgb = np.maximum(tray_rgb, spool_rgb)
        # A sensing element collects light across its width, so a wide spool and
        # a narrow spool still have different silhouettes when centered in its view.
        offset = np.array([-0.23, -0.12, 0.0, 0.12, 0.23], dtype=np.float32)
        within = rays[:, :, None, None] + offset[None, None, :, None]
        spread = (1 - abs(within - self.centers[:, None, None]) / SPOOL_RADIUS[self.sizes][:, None, None]).clip(min=0)
        upper = 0.52 * spread.max(3).mean(2)
        lower = 0.63 * well.max(2)
        return np.concatenate((rgb, upper[..., None], lower[..., None]), axis=-1)

    def physical_view(self) -> np.ndarray:
        view = self.light_view(self.offsets).reshape(self.count, LIGHT_END)
        gap = (self.feet[:, 1] - self.feet[:, 0]) / 1.18
        body = np.column_stack((gap, self.pad, 4 * self.speed, self.jaw, self.load, self.sensation, self.pump_contact))
        return np.concatenate((view, body, self.other_voice, self.own_voice, self.sound), axis=-1).astype(np.float32)
