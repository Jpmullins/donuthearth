"""Audible naming exercises with independent invented names and wordings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .delivery_dialogue import TRAY_COLORS
from .followup_training import FRAMES, SpokenPractice
from .hearing_stream import BANDS
from .stream_training import WorkshopAudio


QUIET, NAMING, FETCHING, HANDOVER = range(4)


TRAIN_FORMS = (
    ("The pump is quiet.", "I'll check the rail.", "There's a spool on the bench.", "Let me move this light.",
     "What happened over there?", "Thanks for waiting.", "Which one is bigger?", "We can leave the trays here."),
    ("This one is called {name}.", "I call this spool {name}.", "Let's call this one {name}.",
     "{name} is my name for this spool.", "This spool here is a {name}.", "I'll name this one {name}.",
     "Remember the name {name} for this one.", "This is the piece I call {name}."),
    ("Could you pick up {name}?", "Please reach for {name}.", "Get the {name} spool.", "I need {name} now.",
     "Pick up the one we call {name}.", "Can you get the {name} for me?", "Please lift {name}.", "Could you grab {name}?"),
    ("Put {name} in the {tray} tray.", "Bring the {name} to the {tray} tray.", "Take {name} to the {tray} tray.",
     "In the {tray} tray, please put {name}.", "Carry {name} over to the {tray} tray.",
     "Please move the {name} spool to the {tray} tray.", "Get the {name} into the {tray} tray.",
     "The {tray} tray needs the {name} spool."),
)
TEST_FORMS = (
    ("The bench is tidy now.", "I'll leave the trays where they are.", "I'll take another look over here.",
     "We still have a spare spool.", "Could you tell me where the tray is?"),
    ("Here, we'll call this one {name}.", "This spool's name is {name}.", "I'll call the one I'm showing you {name}.",
     "Name this one {name}.", "I'll use {name} for this piece.", "We can call this one {name}."),
    ("Would you lift the {name} spool?", "Go ahead and pick up the {name}.", "Could you get {name} off the rail?",
     "Take hold of the {name} for me.", "Would you grab the one called {name}?"),
    ("Please put the {name} in the {tray} tray.", "Could you carry {name} to the {tray} tray?",
     "I'd like the {name} spool in the {tray} tray.", "Move {name} into the {tray} tray, please.",
     "The {name} spool goes in the {tray} tray."),
)


def name_examples(seed: int, training: int = 176, assessment: int = 48) -> tuple[list[str], list[str]]:
    beginnings = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "bl", "cl", "fl",
                  "gr", "kr", "pr", "sl", "tr", "br", "dr")
    vowels = ("a", "e", "i", "o", "u", "ai", "ee", "ow", "oo", "ay")
    ends = ("bak", "bin", "dac", "dun", "fen", "fok", "gim", "gop", "ket", "kul", "lat", "lem", "lop", "mik",
            "mun", "nap", "nel", "nor", "pel", "pin", "ram", "rek", "rim", "sak", "sim", "sot", "tam", "tan",
            "tik", "top", "vak", "ven", "vot", "zim", "zan")
    rng = np.random.default_rng(seed)
    # These strings are used by Mara's synthesizer and the researcher, never by Ember's name memory.
    words = [a + b + c for a in beginnings for b in vowels for c in ends]
    selection = rng.permutation(words)[:training + assessment].tolist()
    return selection[:training], selection[training:]


@dataclass
class NameSpeech:
    names: list[str]
    recordings: WorkshopAudio
    lines: dict
    isolated: bool = False

    @classmethod
    def make(cls, names: list[str], synthesizer: str, seed: int, *, fresh: bool = False,
             varied: bool = False, isolated: bool = False) -> "NameSpeech":
        rng = np.random.default_rng(seed)
        forms = TEST_FORMS if fresh else TRAIN_FORMS
        lines = {(QUIET, 0): [form.encode() for form in forms[QUIET]]}
        for row, word in enumerate(names):
            for action in (NAMING, FETCHING, HANDOVER):
                selected = rng.choice(forms[action], size=3 if varied else 4, replace=False)
                if action == HANDOVER:
                    lines[action, row] = [form.format(name=word, tray=tray).encode()
                                          for form in selected for tray in TRAY_COLORS]
                else:
                    lines[action, row] = [form.format(name=word).encode() for form in selected]
            if isolated:
                lines[-1, row] = [f"{word}.".encode()]
        phrases = [line for family in lines.values() for line in family]
        voices = ("en-us+f2", "en-us+m2", "en-us+f3") if varied else ("en-us", "en-us+f2")
        rendered = WorkshopAudio(phrases, synthesizer, (151, 177) if not fresh else (145, 166),
                                 voices=("en-us+m3",) if fresh else voices, workers=10)
        return cls(names, rendered, lines, isolated)

    def wave(self, action: int, row: int, rng) -> np.ndarray:
        choices = self.lines[action, row if action else 0]
        line = choices[rng.integers(len(choices))]
        takes = self.recordings.clips[line]
        return takes[rng.integers(len(takes))]

    def pair(self, rows, rng, *, fresh: bool = False):
        size = len(rows)
        count = 4 if self.isolated else 3
        sound = np.zeros((count * size, FRAMES, BANDS), dtype=np.float32)
        role = np.zeros(count * size, dtype=np.int64)
        role[:size] = NAMING
        role[size:2 * size] = rng.choice((FETCHING, HANDOVER), size=size)
        alternate = rng.integers(len(self.names), size=size)
        alternate = (alternate + (alternate == rows)) % len(self.names)
        for i, row in enumerate(rows):
            lead = self.wave(QUIET if i % 3 else NAMING, int(alternate[i]), rng)
            named = self.wave(NAMING, int(row), rng)
            used = self.wave(role[size + i], int(row), rng)
            sound[i] = SpokenPractice.context(named, rng, complete=True, earlier=lead if i % 4 else None)
            sound[size + i] = SpokenPractice.context(used, rng, complete=True, earlier=lead if i % 4 else None)
            if i % 5 == 0:
                sound[2 * size + i] = SpokenPractice.context(named, rng, complete=False, earlier=lead)
            elif i % 5 == 1:
                sound[2 * size + i] = SpokenPractice.context(used, rng, complete=True, stale=True, earlier=lead)
            elif i % 5 == 2:
                sound[2 * size + i] = SpokenPractice.context(self.wave(QUIET, 0, rng), rng, complete=True, earlier=lead)
            elif i % 5 == 3 and not fresh:
                sound[2 * size + i] = SpokenPractice.context(used, rng, complete=False)
            if self.isolated:
                exact = self.wave(-1, int(row), rng)
                sound[3 * size + i] = SpokenPractice.context(exact, rng, complete=True)
        return sound, role
