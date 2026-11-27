"""A caregiver who uses English through a local, fallible speech channel."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from hearth.embodied.world import EMBER_SEES, Conditions, Workshop


COLORS = ("red", "blue")
CONDITIONS = ("leaking", "jammed")
PARTNER_FORMS = (
    "The {color} canister is {condition}.",
    "I think the {color} one is {condition}.",
    "Look, the {color} canister is {condition}.",
    "The {condition} canister is the {color} one.",
)
REPORT_PATTERNS = (
    re.compile(r"(?:(?:i think|look)\s+)?(?:the|that)\s+(red|blue)\s+(?:canister|one)\s+is\s+(leaking|jammed)"),
    re.compile(r"the\s+(leaking|jammed)\s+canister\s+is\s+the\s+(red|blue)\s+one"),
)


@dataclass(frozen=True)
class Heard:
    source: str
    content: bytes


@dataclass(frozen=True)
class Report:
    color: int
    condition: int


def interpret(content: bytes) -> Report | None:
    """The caregiver's small English comprehension, private from Ember."""
    try:
        spoken = " ".join(content.decode("utf-8").lower().replace(",", " ").split()).rstrip(".!")
    except UnicodeError:
        return None
    direct = REPORT_PATTERNS[0].fullmatch(spoken)
    if direct:
        return Report(COLORS.index(direct[1]), CONDITIONS.index(direct[2]))
    reverse = REPORT_PATTERNS[1].fullmatch(spoken)
    if reverse:
        return Report(COLORS.index(reverse[2]), CONDITIONS.index(reverse[1]))
    return None


class EnglishWorkshop(Workshop):
    def __init__(self, count: int, seed: int, *, access: str, hold: bool = True, novel: bool = False,
                 muted: bool = False, shift_reports: bool = False, shift_words: bool = False,
                 report_delay: int = 5, manual_supply: bool = False, blocked_supply: bool = False) -> None:
        self.delivered: list[Heard | None] = [None] * count
        self.replies: list[Heard | None] = [None] * count
        self.talk = np.random.default_rng(seed + 417038)
        self.teacher_has_view = np.ones(count, np.bool_)
        self.muted = muted
        self.shift_reports = shift_reports
        self.shift_words = shift_words
        self.report_delay = report_delay
        super().__init__(count, seed)
        self.configure(Conditions(access=access, spacing=0.85, held_pair=hold, novel_pair=novel, timeout=60,
                                  manual_supply=manual_supply, blocked_supply=blocked_supply), opening=True)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        self.teacher_has_view[mask] = self.access[mask] != EMBER_SEES
        # The caregiver inspects before moving, from the same opening shift in each job.
        self.partner_site[mask] = -1
        self.tool[mask] = -1

    def _emit(self, drives: np.ndarray) -> None:
        # English bytes are produced through receive_from_ember, independently of body drives.
        self.own_voice.fill(0)

    def _partner_speech(self) -> None:
        self.other_voice.fill(0)
        self.delivered = self.replies
        self.replies = [None] * self.count
        speaking = np.flatnonzero(self.active & self.teacher_has_view & (self.age % 17 == self.report_delay))
        for i in speaking:
            site = self.fault_site[i]
            index = int(self.colors[i, site])
            color = COLORS[1 - index if self.shift_words else index]
            condition = CONDITIONS[self.fault[i]]
            phrase = PARTNER_FORMS[self.talk.integers(len(PARTNER_FORMS))]
            self.delivered[i] = Heard("caregiver", phrase.format(color=color, condition=condition).encode())
            self.partner_site[i] = site
            self.tool[i] = self.fault[i]

    def receive_from_ember(self, utterances: list[bytes]) -> None:
        if len(utterances) != self.count:
            raise ValueError("Expected one utterance per Ember body")
        if self.muted:
            return
        distance = np.abs(self.body_position - self.partner_x)
        for i, phrase in enumerate(utterances):
            if not phrase or not self.active[i] or self.teacher_has_view[i] or distance[i] >= 4.5:
                continue
            report = interpret(phrase)
            if report is None:
                self.replies[i] = Heard("caregiver", b"Which canister do you mean?")
                continue
            color = 1 - report.color if self.shift_reports else report.color
            selected = int(self.colors[i, 0] != color)
            correct = selected == self.fault_site[i] and report.condition == self.fault[i]
            if self.received[i] == 0:
                self.first_report[i] = int(correct)
                self.report_at[i] = self.age[i]
            self.repaired[i] |= bool(self.misdirected[i] and correct)
            self.misdirected[i] |= not correct
            self.received[i] += 1
            self.partner_site[i] = selected
            self.tool[i] = report.condition
            self.replies[i] = Heard("caregiver", f"I'll check the {COLORS[color]} one.".encode())

    def can_hear_ember(self) -> np.ndarray:
        distance = np.abs(self.body_position - self.partner_x)
        return self.active & ~self.teacher_has_view & (distance < 4.5)
