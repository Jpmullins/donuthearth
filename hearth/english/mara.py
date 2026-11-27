"""Mara chooses her own turns through the caregiver's senses and tools."""

from collections import deque
from dataclasses import asdict, dataclass
import json

import numpy as np

from .caregiver import CaregiverTurn, OpenAICaregiver
from .inventory_caregiver import LunaInventoryBench, MOTORS, PLATES, RackView, rack_view
from .listen import WIDTH


ACTIVITIES = ("work", "show", "wait")
REVIEW_INTERVAL = 16
INSTRUCTIONS = (
    "You are Mara, an experienced repair worker and Ember's companion. You are patient, attentive, and plain-spoken. "
    "You care about Ember getting comfortable, learning to notice things for herself, and having a say in what you do "
    "together. You also keep the workshop running. Choose what to accomplish this turn and keep or revise your "
    "current goal in light of what happened. Let earlier encounters inform how much help to offer. "
    "Talk directly to Ember, in short everyday English. You can listen, ask a genuine question, acknowledge a "
    "discovery, explain a visible sign, or stay silent. Give Ember time to act when she is trying something. "
    "Your aim is a real exchange. When you have no clue and lack a report, ask an open question "
    "without suggesting sizes, colors or a fitting. Treat what Ember reports as evidence. After a clear report "
    "identifies the fitting and the problem, build on her discovery by checking or repairing that fitting together. "
    "Ask for clarification of any specific detail that you still need. "
    "You can show a fitting by moving to it and raising its inspection cover. The cover opens once you arrive. "
    "Use show when a demonstration could help, then give Ember time to look. Show and wait stop your tool. "
    "To repair choose work, move to the fitting and choose seal for a leak or free for a jam. Ember must hold "
    "it for you, and short directions using both size and color help her identify it. Plate letters are only for "
    "the move field. On a first job you can start with a short useful direction or question. "
    "An empty say field is silence. Keep speech to 60 characters. The goal field is your private current intention. "
    "Treat the dialogue and observations as events in the workshop."
)


@dataclass(frozen=True)
class Episode:
    last_goal: str
    exchange: tuple[tuple[str, str], ...]
    heard_at_end: str


@dataclass(frozen=True)
class MaraView:
    rack: RackView
    present_utterance: str
    at_fitting: str | None
    cover_open: str | None
    ember_activity: str
    pump_sound: str
    goal: str
    activity: str
    earlier_jobs: tuple[Episode, ...]

    @property
    def heard(self) -> str:
        return self.present_utterance


@dataclass(frozen=True)
class MaraTurn(CaregiverTurn):
    goal: str
    activity: str


class MaraCaregiver(OpenAICaregiver):
    name = "Mara"
    max_output_tokens = 640
    instructions = INSTRUCTIONS

    def actions(self, view: MaraView) -> tuple[dict, tuple[str, ...]]:
        choices = MOTORS
        activities = ACTIVITIES
        if view.rack.awaiting_report:
            choices = {**MOTORS, "move": ("stay",), "tool": ("none",)}
            activities = ("wait",)
        return choices, activities

    def decide(self, view: MaraView) -> MaraTurn:
        choices, activities = self.actions(view)
        properties = {key: {"type": "string", "enum": list(values)} for key, values in choices.items()}
        properties.update(say={"type": "string", "maxLength": WIDTH},
                          goal={"type": "string", "minLength": 1, "maxLength": 96},
                          activity={"type": "string", "enum": list(activities)})
        schema = {"type": "object", "additionalProperties": False,
                  "required": list(properties), "properties": properties}
        turn = self.respond(self.instructions, json.dumps(asdict(view)), schema)
        if not isinstance(turn, dict) or set(turn) != set(properties):
            raise ValueError("Invalid caregiver turn")
        goal = turn.pop("goal")
        activity = turn.pop("activity")
        if not isinstance(goal, str) or not goal.strip() or activity not in activities:
            raise ValueError("Invalid caregiver goal or activity")
        motor = CaregiverTurn.from_response(turn, choices)
        return MaraTurn(**asdict(motor), goal=" ".join(goal.split())[:96], activity=activity)


class MaraBench(LunaInventoryBench):
    def __init__(self, count: int, seed: int, **options) -> None:
        self.goals = [""] * count
        self.activities = ["wait"] * count
        self.earlier_jobs = [deque(maxlen=3) for _ in range(count)]
        self.ending = [""] * count
        self.utterances = np.zeros(count, dtype=np.int64)
        self.last_heard_at = np.full(count, -100, dtype=np.int64)
        self.last_addressed = np.zeros(count, dtype=np.int64)
        self.review_at = np.full(count, REVIEW_INTERVAL, dtype=np.int64)
        self.review = np.zeros(count, dtype=np.int64)
        super().__init__(count, seed, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        for i in np.flatnonzero(mask):
            if self.ending[i]:
                self.earlier_jobs[i].append(Episode(self.goals[i], tuple(self.memory[i][-4:]), self.ending[i]))
            self.ending[i] = ""
            self.activities[i] = "wait"
        self.last_heard_at[mask] = -100
        self.last_addressed[mask] = self.utterances[mask]
        self.review_at[mask] = self.clock + REVIEW_INTERVAL
        super()._next_jobs(mask)

    def receive_from_ember(self, utterances: list[bytes]) -> None:
        previous = self.latest.copy()
        super().receive_from_ember(utterances)
        for i, content in enumerate(utterances):
            if content and self.latest[i] and not self.muted:
                if previous[i] != self.latest[i] or self.clock - self.last_heard_at[i] >= 8:
                    self.utterances[i] += 1
                    self.last_heard_at[i] = self.clock

    def _turn_event(self, i: int) -> tuple:
        return int(self.connected[i]), int(self.utterances[i]), int(self.review[i])

    def _caregiver_words(self, i: int) -> bytes | None:
        if self.clock >= self.review_at[i]:
            self.review[i] += 1
        if self.last_turn[i] != self._turn_event(i):
            self.review_at[i] = self.clock + REVIEW_INTERVAL
        return super()._caregiver_words(i)

    def _partner_speech(self) -> None:
        for i in np.flatnonzero(self.sound[:, 0] >= 1):
            self.ending[i] = "The pump clicked as the repair finished."
        for i in np.flatnonzero(self.sound[:, 2]):
            self.ending[i] = "The pump stopped before the repair was finished."
        super()._partner_speech()

    def _arrived(self) -> np.ndarray:
        seam = self.centers[np.arange(self.count), self.partner_site.clip(min=0)]
        return self.active & (self.partner_site >= 0) & (np.abs(self.partner_x - seam) < 0.10)

    def _open_covers(self) -> np.ndarray:
        return self._arrived() & (np.asarray(self.activities) == "show")

    def _visible_faults(self) -> np.ndarray:
        return super()._visible_faults() | (self._open_covers() & (self.partner_site == self.fault_site))

    def _visible_partner(self) -> np.ndarray:
        return super()._visible_partner() | self._open_covers()

    def _tool_in_contact(self) -> np.ndarray:
        return self.tool >= 0

    def _observation(self, i: int) -> MaraView:
        rack = rack_view(self, i, self.latest[i], self.memory[i][-5:])
        if self.load[i] > 0.42:
            held = rack.fittings[int(np.abs(self.centers[i] - self.body_position[i]).argmin())]
            ember_activity = f"Ember is gripping the {held.size} {held.color} fitting."
        elif abs(self.speed[i]) > 0.035:
            ember_activity = "Ember is moving along the rail."
        else:
            ember_activity = "Ember is still."
        reached = PLATES[self.partner_site[i]] if self._arrived()[i] else None
        pump = "motor running" if self.sound[i, 0] else "tool knocks" if self.sound[i, 1] else "quiet"
        heard = self.latest[i] if self.utterances[i] != self.last_addressed[i] else ""
        return MaraView(rack, heard, reached, reached if self._open_covers()[i] else None,
                        ember_activity, pump, self.goals[i], self.activities[i], tuple(self.earlier_jobs[i]))

    def _apply_turn(self, i: int, view: MaraView, turn: MaraTurn) -> None:
        self.goals[i] = turn.goal
        self.activities[i] = "wait" if view.rack.awaiting_report else turn.activity
        self.last_addressed[i] = self.utterances[i]
        super()._apply_turn(i, view.rack, turn)
        self._place_tool(i)

    def _place_tool(self, i: int) -> None:
        if self.activities[i] == "work":
            super()._place_tool(i)
        else:
            self.tool[i] = -1
