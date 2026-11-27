"""Batched workshop mechanics. Only local sensory frames cross into the learner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


# Drive to the leg-length muscle, two foot presses, jaw effort, and vocal drive.
ACTUATORS = (3, 2, 2, 3, 5)
RAYS = 13
LIGHT_CHANNELS = 5
LIGHT_END = RAYS * LIGHT_CHANNELS
BODY_END = LIGHT_END + 8
HEARING_END = BODY_END + 8
FRAME_SIZE = HEARING_END + 3
SHARED, EMBER_SEES, PARTNER_SEES, EMBER_LOCATES, EMBER_DIAGNOSES = range(5)


@dataclass(frozen=True)
class Conditions:
    access: str = "mixed"
    spacing: float = 0.82
    timeout: int = 56
    varied: bool = True
    stale: bool = False
    friction: float = 1.0
    jaw_gain: float = 1.0
    mask_partner_voice: bool = False
    mute_ember: bool = False
    swap_report: bool = False
    garble_first: bool = False
    held_pair: bool = False
    novel_pair: bool = False
    novel_tool_use: bool = False
    partial_access: bool = False
    voice_shift: int = 0
    manual_supply: bool = False
    blocked_supply: bool = False


def convention(seed: int) -> NDArray[np.int64]:
    """The partner's local conventions. The policy never receives this array."""
    return np.random.default_rng(seed).permutation(4)


class Workshop:
    """Two colleagues, separately located, work on the same bench."""

    fitting_count = 2

    def __init__(self, count: int, seed: int, language: int = 127) -> None:
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.lexicon = convention(language)
        self.language = language
        self.clock = 0
        self.conditions = Conditions()
        self.offsets = np.linspace(-2.45, 2.45, RAYS, dtype=np.float32)
        initial = self.rng.uniform(-0.18, 0.18, count).astype(np.float32)
        self.feet = initial[:, None] + np.array([-0.22, 0.22], dtype=np.float32)
        self.pad = np.zeros((count, 2), np.float32)
        self.speed = np.zeros(count, np.float32)
        self.jaw = np.zeros(count, np.float32)
        self.reserve = np.full(count, 100, np.float32)
        self.tank = np.full(count, 100, np.float32)
        self.pump_contact = np.zeros(count, np.float32)
        self.transferred = np.zeros(count, np.float32)
        self.sensation = np.zeros(count, np.float32)
        self.service = np.zeros(count, np.int64)
        supply_variation = np.random.default_rng(seed + 126839)
        self.dispenser_x = (supply_variation.choice((-1, 1), count) *
                            supply_variation.uniform(1.45, 2.08, count)).astype(np.float32)
        self.supply_start = supply_variation.uniform(32, 78, count).astype(np.float32)
        self.centers = np.zeros((count, self.fitting_count), np.float32)
        self.colors = np.zeros((count, self.fitting_count), np.int64)
        self.marked = np.zeros((count, self.fitting_count), np.bool_)
        self.fault_site = np.zeros(count, np.int64)
        self.fault = np.zeros(count, np.int64)
        self.access = np.zeros(count, np.int64)
        self.age = np.zeros(count, np.int64)
        self.deadline = np.full(count, 56, np.int64)
        self.work = np.zeros(count, np.float32)
        self.partner_x = np.zeros(count, np.float32)
        self.partner_site = np.full(count, -1, np.int64)
        self.tool = np.full(count, -1, np.int64)
        self.partner_word = np.full((count, 2), -1, np.int64)
        self.echo = np.full(count, -1, np.int64)
        self.heard_color = np.full(count, -1, np.int64)
        self.heard_age = np.zeros(count, np.int64)
        self.received = np.zeros(count, np.int64)
        self.first_report = np.full(count, -1, np.int64)
        self.first_grip = np.full(count, -1, np.int64)
        self.initial_stale = np.zeros(count, np.bool_)
        self.misdirected = np.zeros(count, np.bool_)
        self.repaired = np.zeros(count, np.bool_)
        self.done = np.zeros(count, np.bool_)
        self.active = np.ones(count, np.bool_)
        self.cooldown = np.zeros(count, np.int64)
        self.sound = np.zeros((count, 3), np.float32)
        self.other_voice = np.zeros((count, 4), np.float32)
        self.own_voice = np.zeros((count, 4), np.float32)
        self.load = np.zeros(count, np.float32)
        self.job = np.zeros(count, np.int64)
        self.start_position = self.body_position.copy()
        self.motor_gain = np.ones(count, np.float32)
        self.report_at = np.full(count, -1, np.int64)
        self.configure(self.conditions, opening=True)

    def configure(self, conditions: Conditions, *, opening: bool = False) -> None:
        if conditions.manual_supply and not self.conditions.manual_supply and opening:
            self.reserve[:] = self.supply_start
            self.sensation[:] = np.clip((75 - self.reserve) / 52, 0, 1)
        self.conditions = conditions
        if opening:
            self._next_jobs(np.ones(self.count, dtype=np.bool_))
            self._partner_speech()

    @property
    def body_position(self) -> NDArray:
        return self.feet.mean(axis=1)

    def _choose_access(self, amount: int) -> NDArray:
        choice = {"shared": SHARED, "ember": EMBER_SEES, "partner": PARTNER_SEES}
        if self.conditions.access in choice:
            return np.full(amount, choice[self.conditions.access], np.int64)
        probs = [0.12, 0.30, 0.22, 0.18, 0.18] if self.conditions.partial_access else [0.15, 0.48, 0.37]
        return self.rng.choice(len(probs), amount, p=probs)

    def _next_jobs(self, mask: NDArray) -> None:
        indices = np.flatnonzero(mask)
        count = len(indices)
        if not count:
            return
        conditions = self.conditions
        offset = self.rng.uniform(-0.15, 0.15, count) if conditions.varied else 0
        spacing = conditions.spacing * (self.rng.uniform(0.88, 1.12, count) if conditions.varied else 1.0)
        self.centers[mask, 0] = offset - spacing
        self.centers[mask, 1] = offset + spacing
        flip = self.rng.integers(0, 2, count)
        self.colors[mask, 0] = flip
        self.colors[mask, 1] = 1 - flip
        self.marked[mask] = False
        site = self.rng.integers(0, 2, count)
        fault = self.rng.integers(0, 2, count)
        access = self._choose_access(count)
        if conditions.held_pair:
            # Partial jobs can expose either component, while withholding the complete exchange.
            color = self.colors[indices, site]
            outside = (color == 1) & (fault == 1) & (access < EMBER_LOCATES)
            fault[outside] = 0
        if conditions.novel_pair:
            site = (self.colors[mask, 0] != 1).astype(np.int64)
            fault.fill(1)
        self.fault_site[mask] = site
        self.fault[mask] = fault
        self.access[mask] = access
        self.partner_site[mask] = np.where((access == EMBER_SEES) | (access == EMBER_LOCATES), -1, site)
        self.tool[mask] = np.where((access == EMBER_SEES) | (access == EMBER_DIAGNOSES), -1, fault)
        self.initial_stale[mask] = conditions.stale & (access == EMBER_SEES)
        if conditions.stale:
            stale_indices = indices[access == EMBER_SEES]
            self.partner_site[stale_indices] = 1 - site[access == EMBER_SEES]
            self.tool[stale_indices] = 1 - fault[access == EMBER_SEES]
        self.partner_word[mask] = -1
        self.echo[mask] = -1
        self.age[mask] = 0
        self.start_position[mask] = self.body_position[mask]
        self.deadline[mask] = conditions.timeout
        self.work[mask] = 0
        self.heard_color[mask] = -1
        self.heard_age[mask] = 0
        self.received[mask] = 0
        self.first_report[mask] = -1
        self.first_grip[mask] = -1
        self.misdirected[mask] = self.initial_stale[mask]
        self.repaired[mask] = False
        self.report_at[mask] = -1
        self.active[mask] = True
        self.done[mask] = False
        self.job[mask] += 1
        tolerance = self.rng.uniform(0.91, 1.09, count) if conditions.varied else 1.0
        self.motor_gain[mask] = tolerance

    def _move_body(self, drives: NDArray) -> None:
        conditions = self.conditions
        jaw = drives[:, 3]
        self.pad *= 0.20
        self.pad += 0.80 * drives[:, 1:3]
        old_center = self.body_position
        gap = self.feet[:, 1] - self.feet[:, 0]
        extension = 0.26 + 0.46 * drives[:, 0]
        strength = 0.55 + 0.45 * np.minimum(1, self.reserve / 22)
        stroke = np.clip(extension - gap, -0.40, 0.40) * self.motor_gain * strength
        drag = 1.0 / (0.27 + 2.5 * conditions.friction * self.pad)
        motion = stroke[:, None] * drag / drag.sum(axis=1, keepdims=True)
        self.feet[:, 0] -= motion[:, 0]
        self.feet[:, 1] += motion[:, 1]
        # The two feet remain constrained to the same rail.
        shift = np.maximum(-2.55 - self.feet[:, 0], 0) - np.maximum(self.feet[:, 1] - 2.55, 0)
        self.feet += shift[:, None]
        self.speed[:] = self.body_position - old_center
        self.jaw[:] = np.clip(0.94 * self.jaw + (jaw - 1) * 0.36 * conditions.jaw_gain * strength, 0, 1)

    def _body_need(self) -> None:
        self.reserve[:] = np.clip(self.reserve - 0.25 - np.abs(self.speed) * 0.6 - self.load * 0.1, 0, 100)
        self.tank[:] = np.minimum(100, self.tank + 0.56)
        self.transferred.fill(0)
        if self.conditions.manual_supply:
            touching = (np.abs(self.body_position - self.dispenser_x) < 0.29) & (self.jaw > 0.48)
            room = np.minimum(100 - self.reserve, 10.0)
            transfer = touching * np.minimum(room, self.tank)
            transfer *= self.supply_open()
            self.tank -= transfer
            self.reserve += transfer
            self.transferred[:] = transfer
            self.pump_contact[:] = touching
        else:
            request = (self.reserve < 23) & (self.service == 0)
            self.service[request] = 10
            self.service[self.service > 0] -= 1
            supplied = (self.service == 0) & (self.reserve < 23)
            transfer = np.minimum(65, self.tank[supplied])
            self.tank[supplied] -= transfer
            self.reserve[supplied] += transfer
            self.transferred[supplied] = transfer
            self.pump_contact[:] = supplied
        target = np.clip((75 - self.reserve) / 52, 0, 1)
        self.sensation += 0.23 * (target - self.sensation)

    def supply_open(self) -> NDArray | bool:
        return not self.conditions.blocked_supply

    def _partner_destination(self, fitting: NDArray) -> NDArray:
        return fitting

    def _emit(self, drives: NDArray) -> None:
        # Voltage selects an oscillator response. Audible bands are sensed by both parties.
        self.own_voice.fill(0)
        speaking = drives[:, 4] > 0
        notes = (np.array([2, 0, 3, 1], dtype=np.int64)[drives[speaking, 4] - 1] + self.conditions.voice_shift) % 4
        self.own_voice[speaking, notes] = 1.0
        if self.conditions.mute_ember:
            return
        self.heard_age += 1
        self.heard_color[self.heard_age > 9] = -1
        # The partner interprets only the pulses it can hear.
        speech = self.own_voice.argmax(axis=1)
        near = np.abs(self.body_position - self.partner_x) < 4.5
        listening = speaking & near & self.active & ((self.access == EMBER_SEES) | (self.access >= EMBER_LOCATES))
        color = (speech[:, None] == self.lexicon[:2]).any(axis=1)
        heard_color = listening & color & (self.access == EMBER_SEES)
        self.heard_color[heard_color] = (speech[heard_color] == self.lexicon[1]).astype(np.int64)
        self.heard_age[heard_color] = 0
        full = listening & ~color & (self.access == EMBER_SEES) & (self.heard_color >= 0)
        location = listening & color & (self.access == EMBER_LOCATES)
        diagnosis = listening & ~color & (self.access == EMBER_DIAGNOSES)
        report = full | location | diagnosis
        if not report.any():
            return
        indices = np.flatnonzero(report)
        said_color = np.where(location[report], speech[report] == self.lexicon[1], self.heard_color[report])
        known_site = self.partner_site[indices].clip(min=0)
        said_color = np.where(diagnosis[report], self.colors[indices, known_site], said_color)
        said_fault = np.where(location[report], self.tool[report], speech[report] == self.lexicon[3])
        corrupt = np.ones(len(indices), np.bool_) if self.conditions.swap_report else (
            self.received[report] == 0 if self.conditions.garble_first else np.zeros(len(indices), np.bool_)
        )
        said_color[corrupt] = 1 - said_color[corrupt]
        site = (self.colors[report, 0] != said_color).astype(np.int64)
        correct = (site == self.fault_site[report]) & (said_fault == self.fault[report])
        first = self.first_report[report] < 0
        self.first_report[indices[first]] = correct[first]
        self.report_at[indices[first]] = self.age[indices[first]]
        self.repaired[report] |= self.misdirected[report] & correct
        self.misdirected[report] |= ~correct
        self.partner_site[report] = site
        self.tool[report] = said_fault
        self.partner_word[report, 0] = np.where(diagnosis[report], self.lexicon[2 + said_fault], self.lexicon[said_color])
        self.partner_word[report, 1] = np.where(full[report], self.lexicon[2 + said_fault], -1)
        self.echo[report] = 0
        self.received[report] += 1
        self.heard_color[report] = -1

    def _partner_speech(self) -> None:
        self.other_voice.fill(0)
        audience = ((self.access == SHARED) | (self.access == PARTNER_SEES)) & self.active
        for phase in (0, 1):
            broadcast = audience & (self.age % 11 == phase)
            rows = np.flatnonzero(broadcast)
            if phase == 0:
                color = self.colors[rows, self.fault_site[rows]]
                self.other_voice[rows, self.lexicon[color]] = 1
            else:
                self.other_voice[rows, self.lexicon[2 + self.fault[rows]]] = 1
        rows = np.flatnonzero((self.access == EMBER_LOCATES) & self.active & (self.age % 11 == 0))
        self.other_voice[rows, self.lexicon[2 + self.tool[rows]]] = 1
        rows = np.flatnonzero((self.access == EMBER_DIAGNOSES) & self.active & (self.age % 11 == 0))
        self.other_voice[rows, self.lexicon[self.colors[rows, self.partner_site[rows]]]] = 1
        replying = np.flatnonzero((self.echo >= 0) & (self.echo < 2) & self.active)
        notes = self.partner_word[replying, self.echo[replying]]
        self.other_voice[replying[notes >= 0], notes[notes >= 0]] = 1
        self.echo[self.echo >= 0] += 1
        self.echo[self.echo > 1] = -1

    def _work_at_bench(self) -> NDArray:
        indices = np.arange(self.count)
        where = self.body_position
        distance = np.abs(where[:, None] - self.centers)
        nearest = distance.argmin(axis=1)
        reachable = distance[indices, nearest] < 0.33
        held = self.active & reachable & (self.jaw > 0.42)
        self.load[:] = np.where(reachable, self.jaw, 0)
        first_grip = held & (self.first_grip < 0)
        self.first_grip[first_grip] = nearest[first_grip] == self.fault_site[first_grip]
        self._on_first_grip(first_grip, nearest)

        selected = self.partner_site >= 0
        fitting = self.centers[indices, self.partner_site.clip(min=0)]
        partner_goal = self._partner_destination(np.where(selected, fitting, 0))
        self.partner_x += np.clip(partner_goal - self.partner_x, -0.24, 0.24)
        reached = selected & (np.abs(self.partner_x - fitting) < 0.10)
        beside = reachable & reached & (nearest == self.partner_site)
        suitable = (self.partner_site == self.fault_site) & (self.tool == self.fault)
        pressure = np.where(self.fault == 0, self.jaw < 0.74, self.jaw > 0.67)
        ready = self.active & held & beside & suitable & pressure
        # The jaw has to maintain contact while the other worker repairs the canister.
        rate = 0.36 + 0.49 * self.jaw
        self.work[:] = np.maximum(0, self.work + np.where(ready, rate, -0.11))
        if self.conditions.novel_tool_use:
            # The same report now directs an inspection mark applied with the tool.
            # A held canister still has to be in reach, but the mark is instantaneous.
            self.work[ready] = 1.80
        collision = self.active & held & beside & self._tool_in_contact() & (~suitable | ~pressure)
        self.sound[collision, 1] = 1
        finished = self.active & (self.work >= 1.75)
        if self.conditions.novel_tool_use:
            self.marked[finished, nearest[finished]] = True
        # Outward pump noise grows with physical work and becomes a click at completion.
        self.sound[ready, 0] = 0.12 * rate[ready]
        self.sound[finished, 0] = 1
        return finished

    def step(self, drives: NDArray) -> tuple[NDArray, NDArray, dict[str, NDArray]]:
        self.clock += 1
        self.age[self.active] += 1
        self.done.fill(False)
        self.sound.fill(0)
        self._move_body(drives)
        previous_sensation = self.sensation.copy()
        self._body_need()
        self._emit(drives)

        finished = self._work_at_bench()
        expired = self.active & (self.age >= self.deadline) & ~finished
        self.done[:] = finished | expired
        self.sound[expired, 2] = 1
        indices = np.arange(self.count)
        audit = {
            "finished": finished, "done": self.done.copy(), "access": self.access.copy(),
            "report": self.first_report.copy(), "grip": self.first_grip.copy(),
            "repair": self.repaired.copy(), "excursion": np.abs(self.body_position).copy(),
            "age": self.age.copy(), "site": self.fault_site.copy(), "fault": self.fault.copy(),
            "walk": np.abs(self.start_position - self.centers[indices, self.fault_site]) >= 0.85,
            "jaw": self.jaw.copy(),
        }
        self.active[self.done] = False
        self.cooldown[self.done] = 4
        idle = ~self.active
        self.cooldown[idle] -= 1
        self._next_jobs(idle & (self.cooldown == 0))
        self._partner_speech()
        sense = self.observe()
        # Completion and failed repair are physical sounds available to Ember.
        reward = sense[:, HEARING_END] - 0.24 * sense[:, HEARING_END + 2]
        reward -= 0.014 + 0.025 * sense[:, HEARING_END + 1] + 0.004 * self.sensation
        if self.conditions.manual_supply:
            reward += 2.3 * (previous_sensation - self.sensation) - 0.016 * self.sensation
        return sense, reward, audit

    def _on_first_grip(self, first_grip: NDArray, nearest: NDArray) -> None:
        """Called when a body first closes its jaw around a fitting on this job."""

    def _tool_in_contact(self) -> NDArray | bool:
        return True

    def _visible_faults(self) -> NDArray:
        return self.active & (self.access != PARTNER_SEES)

    def _visible_partner(self) -> NDArray:
        return (self.access != PARTNER_SEES) | (self.first_grip >= 0)

    def _reflections(self, distance: NDArray) -> NDArray:
        return np.maximum(0, 1 - distance / 0.46)

    def observe(self) -> NDArray[np.float32]:
        position = self.body_position
        rays = position[:, None] + self.offsets[None, :]
        rows = np.arange(self.count)
        seen = self._visible_faults()
        waves = np.sin(0.88 * self.age + 0.27 * self.job)
        displaced = self.centers.copy()
        displaced[rows, self.fault_site] += 0.15 * waves * seen * (self.fault == 1)
        distance = np.abs(rays[:, :, None] - displaced[:, None, :])
        reflection = self._reflections(distance)
        paint = np.array([[0.91, 0.30, 0.15], [0.15, 0.42, 0.93]], dtype=np.float32)
        rgb = (reflection[..., None] * paint[self.colors][:, None, :, :]).max(axis=2)
        highlight = (reflection * self.marked[:, None, :]).max(axis=2)
        rgb += highlight[..., None] * [0.50, 0.48, 0.24]
        # Fluid and vibration affect the same light samples as the rest of the room.
        failed = self.centers[rows, self.fault_site]
        puddle = np.maximum(0, 1 - np.abs(rays - (failed + 0.24)[:, None]) / 0.42)
        puddle *= (seen & (self.fault == 0))[:, None] * (0.66 + 0.24 * waves[:, None])
        gleam = reflection[rows, :, self.fault_site] * (seen & (self.fault == 1))[:, None]
        rgb += puddle[..., None] * [0.07, 0.59, 0.30] + gleam[..., None] * [0.39, 0.23, 0.07]
        partner = np.maximum(0, 1 - np.abs(rays - self.partner_x[:, None]) / 0.53) * self._visible_partner()[:, None]
        upper_scan = np.maximum(0.51 * reflection.max(axis=2), 0.73 * partner)
        lower_scan = 0.24 * reflection.max(axis=2) + 0.72 * puddle + 0.31 * gleam
        if self.conditions.manual_supply:
            bottle = np.maximum(0, 1 - np.abs(rays - self.dispenser_x[:, None]) / 0.36)
            rgb += bottle[..., None] * [0.25, 0.17, 0.64]
            upper_scan = np.maximum(upper_scan, 0.91 * bottle)
        light = np.concatenate((rgb, upper_scan[..., None], lower_scan[..., None]), axis=-1)
        light = np.clip(light, 0, 1).reshape(self.count, -1)
        gap = self.feet[:, 1] - self.feet[:, 0]
        body = np.column_stack((
            gap / 1.18, self.pad[:, 0], self.pad[:, 1], self.speed * 4, self.jaw,
            self.load, self.sensation, self.pump_contact,
        ))
        whisper = self.other_voice if not self.conditions.mask_partner_voice else np.zeros_like(self.other_voice)
        return np.concatenate((light, body, whisper, self.own_voice, self.sound), axis=1).astype(np.float32)

    def snapshot(self) -> dict:
        # Keep the two viewpoints and state of work together at the checkpoint.
        from dataclasses import asdict
        return {
            "version": 1, "clock": self.clock, "language": self.language, "rng": self.rng.bit_generator.state,
            "conditions": asdict(self.conditions),
            "arrays": {name: value.copy() for name, value in vars(self).items() if isinstance(value, np.ndarray)},
        }

    @classmethod
    def restore(cls, data: dict) -> Workshop:
        if data["version"] != 1:
            raise ValueError("Unsupported embodied workshop snapshot")
        world = cls(len(data["arrays"]["jaw"]), 0, data["language"])
        world.clock = data["clock"]
        world.rng.bit_generator.state = data["rng"]
        world.conditions = Conditions(**data["conditions"])
        for name, value in data["arrays"].items():
            setattr(world, name, np.asarray(value).copy())
        if "start_position" not in data["arrays"]:
            world.start_position[:] = world.body_position
        return world
