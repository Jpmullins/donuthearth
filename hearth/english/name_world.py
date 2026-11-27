"""A rail where Mara can show a spool, name it, and move the stock out of sight."""

from __future__ import annotations

import json
from dataclasses import replace
from urllib.error import URLError

import numpy as np

from hearth.embodied.world import LIGHT_END, RAYS
from .delivery_dialogue import TRAY_COLORS
from .delivery_world import DeliveryCaregiver, DeliveryRack


DETAILED_VIEW = np.linspace(-3.66, 3.66, 37, dtype=np.float32)


def illuminate(camera: np.ndarray, rays: np.ndarray, lamp: np.ndarray) -> None:
    distance = abs(rays - lamp[:, None])
    beam = (1 - np.nan_to_num(distance, nan=5) / 0.72).clip(min=0)
    camera[..., :3] += 0.16 * beam[..., None]
    camera[..., 3] += 0.68 * beam
    np.minimum(camera, 1, out=camera)


def lamp_reflections(room, positions: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Observe visible light changes through the camera when a partner points."""
    camera = frame[:, :LIGHT_END].reshape(room.count, RAYS, -1)
    glimpses = []
    for position in positions.T:
        bright = camera.copy()
        illuminate(bright, room.body_position[:, None] + room.offsets, position)
        reflection = (bright - camera).clip(min=0).mean(-1)**2
        glimpses.append(reflection / reflection.sum(-1, keepdims=True).clip(min=1e-6))
    return np.stack(glimpses, axis=1)


class NamingCaregiver(DeliveryCaregiver):
    def naming_turn(self, word: str, color_tray: str, *, showing: bool, earlier: list) -> bytes:
        task = ("While shining your lamp on this spool, give it the name in word. Say the name in a short sentence."
                if showing else "Ask Ember to put the spool named in word into the tray color in tray. Use the name.")
        rules = ("You are Mara, a patient workshop partner. Help Ember and the visitors get work done through what "
                 "you can show and say. " + task + " Keep the utterance under 59 characters.")
        schema = {"type": "object", "additionalProperties": False, "required": ["say"], "properties": {
            "say": {"type": "string", "minLength": 1, "maxLength": 60}}}
        response = self.respond(rules, json.dumps({"word": word, "tray": color_tray, "earlier": earlier}), schema)
        result = " ".join(response["say"].split()).encode()
        if not 0 < len(result) <= 60:
            raise ValueError("Mara's naming turn does not fit the spoken channel")
        return result


class NamingRail(DeliveryRack):
    """Shining a lamp and moving the stock change the camera view like other actions."""

    def __init__(self, count: int, seed: int, *, names: tuple[str, str] | None = None,
                 chosen: int = 0, **options) -> None:
        self.lesson_names = names
        self.chosen = chosen
        self.shown = np.zeros((count, 2), dtype=np.int64)
        self.show_light = np.full(count, np.nan, dtype=np.float32)
        self.put_away = np.zeros(count, dtype=np.int64)
        self.rearrangement = np.zeros((count, self.fitting_count), dtype=np.float32)
        self.phase = np.zeros(count, dtype=np.int64)
        self.naming_random = np.random.default_rng(seed + 617777)
        super().__init__(count, seed, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if not self.resting_bench:
            return
        for row in np.flatnonzero(mask):
            self.shown[row] = self.naming_random.choice(self.fitting_count, size=2, replace=False)
        self.show_light[mask] = np.nan
        self.put_away[mask] = 0
        self.phase[mask] = 0
        self.deadline[mask] = 259
        if self.lesson_names:
            self.fault_site[mask] = self.shown[mask, self.chosen]

    def show(self, row: int, target: int | None) -> None:
        self.show_light[row] = np.nan if target is None else self.centers[row, target]

    def _observation(self, i: int):
        view = super()._observation(i)
        if self.lesson_names is None:
            return view
        label = self.lesson_names[self.chosen]
        tray = TRAY_COLORS[self.wanted_tray[i]]
        return replace(view, request=f"Bring the {label} spool to the {tray} tray.")

    def rearrange(self, selected: np.ndarray) -> None:
        for i in np.flatnonzero(selected & (self.carrying < 0) & (self.placed_spool < 0)):
            self.show(i, None)
            self.rearrangement[i] = np.roll(self.centers[i], self.naming_random.integers(1, self.fitting_count))
            self.put_away[i] = 16

    def _work_at_bench(self) -> np.ndarray:
        moving = self.put_away > 0
        if moving.any():
            shift = (self.rearrangement[moving] - self.centers[moving]).clip(-0.21, 0.21)
            self.centers[moving] += shift
            self.put_away[moving] -= 1
        return super()._work_at_bench()

    def _caregiver_words(self, i: int) -> bytes | None:
        if self.human_turns or self.lesson_names is None:
            return None
        phase = self.phase[i]
        if phase >= 4:
            if self.placed_at[i] >= 0 or self.age[i] > 229:
                return super()._caregiver_words(i)
            return None
        if self.age[i] < (0, 39, 91, 129)[phase]:
            return None
        self.phase[i] += 1
        if phase == 2:
            rearrange = np.zeros(self.count, dtype=bool)
            rearrange[i] = True
            self.rearrange(rearrange)
            return b"I'll move these around before we go on."
        tray = TRAY_COLORS[self.wanted_tray[i]]
        name = self.lesson_names[phase if phase < 2 else self.chosen]
        if phase < 2:
            self.show(i, int(self.shown[i, phase]))
            phrase = f"I call this spool {name}.".encode()
            self.goals[i] = "Show Ember a name for this spool"
        else:
            self.show(i, None)
            phrase = f"Bring the {name} to the {tray} tray.".encode()
            self.goals[i] = f"Bring the {name} to the {tray} tray"
        teaching = getattr(self.decision_model, "naming_turn", None)
        if teaching is not None:
            try:
                phrase = teaching(name, tray, showing=phase < 2, earlier=self.memory[i][-3:])
            except (URLError, OSError, KeyError, TypeError, ValueError):
                self.errors[i] = "Mara used a practice phrasing."
        self.memory[i].append(("", phrase.decode()))
        return phrase

    def light_view(self, offsets: np.ndarray) -> np.ndarray:
        pictures = super().light_view(offsets)
        rays = self.body_position[:, None] + offsets[None]
        illuminate(pictures, rays, self.show_light)
        pictures[self.put_away > 0] *= 0.14
        return pictures

    def detail_view(self) -> np.ndarray:
        return self.light_view(DETAILED_VIEW)
