"""Give Ember and Mara a shared reference with a pause before the question."""

from dataclasses import asdict
import json
from urllib.error import URLError

import numpy as np

from .survey_data import words
from .survey_world import SurveyCaregiver, SurveyRack


class FollowUpCaregiver(SurveyCaregiver):
    instructions = SurveyCaregiver.instructions + (
        " You have just led a short exercise and asked Ember to describe the fitting you were discussing. "
        "If you heard a clear description, use it to select the matching plate and walk over. "
        "If anything was unclear, ask again about that same fitting. You can also walk over to inspect for yourself. "
        "When you start working, ask Ember to hold it steady so you can operate the tool. You can refer to the "
        "fitting you both discussed or say its size and color if she needs clarification. Ember travels along the "
        "rail with two feet and holds fittings with her jaw."
    )

    def teach(self, view, kind: str, example: str) -> tuple[bytes, str]:
        step = {
            "reference": "Ask Ember to look at the immediate neighbor given by both reference_fitting and relative_side. "
                         "Say the full reference and side. Leave the description for later.",
            "aside": "Make a brief natural remark about what you are doing while you give her time. "
                     "Leave the fitting and your question for later.",
            "description": "Ask her for the two visible traits of the same fitting in one question. "
                           "Use 'it' or 'that one' and leave the location and its traits unstated.",
        }[kind]
        instructions = ("You are Mara, a patient repair worker and Ember's companion. Talk the way a colleague would. "
                        "Decide what you hope to accomplish with this turn based on your view and recent dialogue. "
                        "Keep your spoken turn under 60 UTF-8 bytes. Keep the goal private. " + step)
        schema = {"type": "object", "additionalProperties": False, "required": ["say", "goal"], "properties": {
            "say": {"type": "string", "minLength": 1, "maxLength": 60},
            "goal": {"type": "string", "minLength": 1, "maxLength": 96}}}
        result = self.respond(instructions, json.dumps({"view": asdict(view), "example": example}), schema)
        speech = " ".join(result["say"].split()).encode()
        if not 0 < len(speech) <= 60:
            raise ValueError("Mara's teaching turn does not fit her speech channel")
        return speech, " ".join(result["goal"].split())


class FollowUpRack(SurveyRack):
    def __init__(self, count: int, seed: int, *, lesson: dict, adaptive: bool = False, **options) -> None:
        self.lesson = lesson
        self.adaptive_lesson = adaptive
        self.lesson_rng = np.random.default_rng(seed + 64561)
        self.lesson_phase = np.zeros(count, dtype=np.int64)
        self.question_tick = np.full(count, -1, dtype=np.int64)
        super().__init__(count, seed, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        self.lesson_phase[mask] = 0
        self.question_tick[mask] = -1
        self.deadline[mask] = 235

    def _caregiver_words(self, i: int) -> bytes | None:
        phase = self.lesson_phase[i]
        if phase == 3:
            if self.utterances[i] != self.last_addressed[i] or self.clock >= self.question_tick[i] + 52:
                return super()._caregiver_words(i)
            return None
        if self.age[i] < (0, 58, 118)[phase]:
            return None
        kind = ("reference", "aside", "description")[phase]
        utterance = self.lesson_rng.choice(self.lesson[kind])
        site = self.anchor_site[i]
        line = words(utterance, int(self.sizes[i, site] * 2 + self.colors[i, site]), int(self.relative_side[i]))
        self.goals[i] = "Find the fitting together without showing Ember the plate list."
        if self.adaptive_lesson:
            try:
                line, self.goals[i] = self.decision_model.teach(self._observation(i), kind, line.decode())
                self.errors[i] = None
            except (URLError, OSError, KeyError, ValueError, TypeError):
                self.errors[i] = "Mara used a recorded practice line."
        if phase == 2:
            self.question_tick[i] = self.clock
        self.lesson_phase[i] += 1
        self.memory[i].append(("", line.decode()))
        return line
