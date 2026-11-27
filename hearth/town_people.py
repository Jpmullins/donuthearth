"""Luna residents act from their own local observations and remembered conversations."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import json
from urllib.error import URLError

import numpy as np

from .english.hearing_stream import TICK_SAMPLES, read_wave
from .town import ITEM_LIGHT, PLACES, SQUARE, Inscription, Town, cell


DESTINATIONS = {"Square": SQUARE, **{p.name: (p.door[0] + (2 if p.door[0] > 15 else -2), p.door[1]) for p in PLACES}}


@dataclass(frozen=True)
class Person:
    name: str
    position: tuple[int, int]
    color: tuple[int, int, int]
    personality: str
    aim: str
    caregiver: bool = False


PEOPLE = (
    Person("Mara", (13, 9), (124, 205, 174), "Practical, warm and patient. You give Ember time to try.",
           "Care for Ember, keep her company, and help her explore Hearth at her pace.", caregiver=True),
    Person("Iona", (18, 8), (218, 153, 109), "Sociable and quick to make an estimate. Checks her stock when challenged.",
           "Open the market and find out how much produce is actually on the tables."),
    Person("Nell", (13, 11), (177, 155, 223), "Curious and fond of stories. She enjoys being corrected when a record is wrong.",
           "Meet people in the square and gather accounts for the library's collection."),
    Person("Idris", (19, 11), (121, 175, 219), "A thoughtful cook who listens first and likes practical questions.",
           "Make the kitchen welcoming and find out which neighbors need food."),
)


@dataclass
class Resident:
    person: Person
    position: np.ndarray
    goal: str
    waypoints: deque = field(default_factory=deque)
    heard: deque = field(default_factory=lambda: deque(maxlen=9))
    previous: deque = field(default_factory=lambda: deque(maxlen=6))
    future: Future | None = None
    held: int | None = None
    review_at: int = 0
    error: bool = False
    last_ember: tuple[int, int] | None = None


@dataclass(eq=False)
class Spoken:
    speaker: str
    position: np.ndarray
    words: str
    sound: np.ndarray
    begin: int
    cursor: int = 0
    coverage: dict[str, int] = field(default_factory=dict)


def decide(actor, person: Person, goal, observation, heard, prior, choices, situation, development=False):
    instruction = (
        f"You are {person.name}, a resident of Hearth. {person.personality} "
        f"Your standing goal is to {person.aim[0].lower()}{person.aim[1:]} "
        "Choose your own action and current goal. You learn about places through visiting them and hearing people. "
        "Your current view is local. Treat what somebody says as their account, and check it when useful. "
        "Tell people when you start to tell a story, so an imagined event can be distinguished from a report. "
        "If you teach Ember, show something physically and let her look. A lit lantern can invite Ember nearer. "
        "Only speak when somebody may hear. Keep each turn in everyday English. You can also walk or carry "
        "an object, or leave a short public note at your current location. A carried object can be set down. "
        "Use an empty string when you have nothing to say, write, or take."
    )
    if person.caregiver:
        instruction += (
            " You are Ember's primary caregiver. Her care comes before errands for any resident. "
            "When you are together, speak to her directly, watch what she does, and take turns. "
            "If you lose sight of her, look where you last saw her or check a public place such as the square. "
            "A quiet or still Ember may need company, time, or an offer of food. Ask and watch before drawing conclusions. "
            "When she can see you, you can set down food for her to explore or light your lantern and walk slowly "
            "to invite her along. Idris or the kitchen can help with food. If food is within view, walk to it before "
            "trying to pick it up. When carrying food, bring it back within Ember's reach and set it down. "
            "Use a short phrase with a visible action. Give her time to act and respond to what she actually does."
        )
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"say": {"type": "string", "maxLength": 105},
                             "goal": {"type": "string", "minLength": 1, "maxLength": 100},
                             "walk": {"type": "string", "enum": choices},
                             "take": {"type": "string", "enum": ["", *[name for name, _ in observation.things]]},
                             "put_down": {"type": "boolean"},
                             "note": {"type": "string", "maxLength": 96},
                             "lantern": {"type": "string", "enum": ["keep", "light", "darken"]}}}
    if person.caregiver and development:
        instruction += (
            " If Ember is close enough and you want to share a place with her, you can pick her up, "
            "walk with her, and set her down on clear ground. If you are showing something within view, "
            "point and describe it in the same turn. You can follow what Ember has been looking toward "
            "and give her room to try things herself."
        )
        schema["properties"]["carry"] = {"type": "string", "enum": ["keep", "pick up", "set down"]}
        schema["properties"]["point"] = {"type": "string", "enum": ["", *[name for name, _ in observation.things]]}
    schema["required"] = list(schema["properties"])
    text = json.dumps({"seen": asdict(observation), "heard": heard, "prior_actions": prior,
                       "goal": goal, **situation})
    return actor.respond(instruction, text, schema)


class Neighbors:
    def __init__(self, world: Town, actor, voice, *, development=False):
        self.world = world
        self.actor = actor
        self.voice = voice
        self.residents = [Resident(p, np.asarray(p.position, dtype=np.float32), p.aim, review_at=5 + 7 * i)
                          for i, p in enumerate(PEOPLE)]
        self.turns: deque[Spoken] = deque()
        self.events: deque[dict] = deque(maxlen=36)
        self.ember_events: deque[dict] = deque(maxlen=24)
        self.latest: dict | None = None
        self.lamp_owner: str | None = None
        self.development = development
        self.carrier: Resident | None = None
        self.workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="town-resident")

    def close(self):
        self.workers.shutdown(wait=False, cancel_futures=True)

    def figures(self):
        return [(resident.person.name, resident.position, resident.person.color) for resident in self.residents]

    def event(self, kind, text, *, actor=None, tick=None):
        event = {"tick": self.world.clock if tick is None else tick, "kind": kind, "text": text}
        self.events.append(event)
        if actor == "Ember":
            self.ember_events.append(event)

    def speak(self, name, position, text):
        words = " ".join(text.split())
        if words:
            source, _ = self.voice.report(words.encode())
            self.play(name, position, words, read_wave(source))

    def play(self, name, position, words, sound):
        if not len(sound):
            return
        # Leaving at least a few ticks between utterances keeps their onset audible.
        start = self.world.clock + 1
        for other in self.turns:
            if other.speaker == name or self.world.can_hear(other.position, position):
                end = other.begin + (len(other.sound) + TICK_SAMPLES - 1) // TICK_SAMPLES
                start = max(start, end + 2)
        self.turns.append(Spoken(name, position.copy(), words, sound, start))

    def light(self, position, *, owner):
        if position is not None and self.world.streets.blocked(position):
            raise ValueError("The lamp needs a clear spot")
        self.lamp_owner = owner if position is not None else None
        self.world.lamp = None if position is None else np.asarray(position, dtype=np.float32)

    def apply(self, resident, response):
        name = resident.person.name
        resident.goal = response["goal"]
        if self.development and resident.person.caregiver:
            lift = response.get("carry", "keep")
            if lift == "pick up" and self.carrier is None and self.world.streets.can_sense(
                resident.position, self.world.ember, 0.78
            ):
                self.carrier = resident
                self.event("carry", f"{name} picks Ember up.")
                self.event("support", f"Ember is held by {name}.", actor="Ember")
                resident.previous.append("Picked Ember up.")
            elif lift == "set down" and self.carrier is resident:
                self.carrier = None
                self.event("carry", f"{name} sets Ember down.")
                self.event("support", "Ember is back on the ground.", actor="Ember")
                resident.previous.append("Set Ember down.")
            pointed = response.get("point", "")
            if pointed:
                nearest = self.world.nearest(resident.position, name=pointed, distance=4.8)
                if nearest is not None:
                    self.world.gestures[name] = (resident.position, self.world.items[nearest].position.copy(),
                                                 self.world.clock + 52)
                    self.event("gesture", f"{name} points toward a {pointed}.")
        destination = response["walk"]
        local = self.world.local(resident.position, self.figures())
        if destination != "stay":
            if destination in DESTINATIONS:
                target = DESTINATIONS[destination]
            elif destination == "Ember" and self.sees_ember(resident):
                target = tuple(cell(self.world.ember))
            elif destination == "Last place I saw Ember":
                target = resident.last_ember
            else:
                nearest = self.world.nearest(resident.position, name=destination, distance=4.8)
                target = None if nearest is None else tuple(cell(self.world.items[nearest].position))
            if target is not None:
                resident.waypoints = self.world.route(resident.position, target)
                if resident.waypoints:
                    resident.previous.append(f"Started walking toward {destination}.")
                    self.event("walk", f"{name} heads toward {destination}.")
        if resident.held is not None and response["put_down"]:
            item = self.world.items[resident.held]
            item.holder = None
            item.position[:] = resident.position
            resident.previous.append(f"Set down a {item.name} in {local.place}.")
            self.event("transfer", f"{name} puts down a {item.name} in {local.place}.")
            resident.held = None
        taking = response["take"]
        if resident.held is None and taking:
            resident.held = self.world.nearest(resident.position, name=taking)
            if resident.held is not None:
                self.world.items[resident.held].holder = name
                resident.previous.append(f"Picked up a {taking}.")
                self.event("transfer", f"{name} picks up a {taking}.")
            else:
                resident.previous.append(f"Could not reach a {taking} from here.")
        if response["note"].strip():
            x, y = map(int, cell(resident.position))
            note = f"{name} wrote: {' '.join(response['note'].split())}"
            self.world.signs.append(Inscription((x, y), note))
            self.event("writing", note)
        if response["lantern"] == "light" and self.lamp_owner != "Visitor":
            self.light(resident.position, owner=name)
        elif response["lantern"] == "darken" and self.lamp_owner == name:
            self.light(None, owner=name)
        if response["say"].strip():
            self.speak(name, resident.position, response["say"])

    def sees_ember(self, resident):
        return self.world.streets.can_sense(resident.position, self.world.ember, 4.8)

    def advance(self) -> np.ndarray:
        people = self.figures()
        for resident in self.residents:
            name = resident.person.name
            if resident.waypoints:
                toward = np.asarray(resident.waypoints[0]) - resident.position
                distance = float(np.linalg.norm(toward))
                if distance <= 0.16:
                    resident.position[:] = resident.waypoints.popleft()
                    if not resident.waypoints:
                        resident.review_at = min(resident.review_at, self.world.clock + 10)
                else:
                    speed = 0.11 if resident.person.caregiver and self.lamp_owner == name else 0.16
                    resident.position += toward * (speed / distance)
            if resident.held is not None:
                self.world.items[resident.held].position[:] = resident.position
            if self.lamp_owner == name:
                self.world.lamp = resident.position.copy()
            if self.development and name in self.world.gestures and self.world.gestures[name][2] <= self.world.clock:
                del self.world.gestures[name]
            if resident.person.caregiver and self.sees_ember(resident):
                resident.last_ember = tuple(map(int, cell(self.world.ember)))
            if resident.future is not None:
                if not resident.future.done():
                    continue
                try:
                    self.apply(resident, resident.future.result())
                    resident.error = False
                except (KeyError, TypeError, ValueError, OSError, URLError):
                    resident.error = True
                    resident.review_at = self.world.clock + 120
                finally:
                    resident.future = None
            if self.actor is not None and self.world.clock >= resident.review_at and not any(
                turn.speaker == name for turn in self.turns
            ):
                seen = self.world.local(resident.position, [*people, ("Ember", self.world.ember, None)])
                choices = ["stay", *DESTINATIONS, *[item for item, _ in seen.things]]
                situation = {"carrying": None if resident.held is None else self.world.items[resident.held].name}
                if resident.person.caregiver and self.development:
                    situation["holding_ember"] = self.carrier is resident
                if "Ember" in seen.company:
                    choices.append("Ember")
                    if resident.person.caregiver:
                        situation["ember_in_view"] = {
                            "activity": "moving" if np.linalg.norm(self.world.velocity[0]) > 0.05 else "still",
                            "within_reach": bool(np.linalg.norm(self.world.ember - resident.position) <= 0.7),
                        }
                elif resident.last_ember is not None:
                    choices.append("Last place I saw Ember")
                    situation["last_place_seen"] = self.world.streets.name_at(resident.last_ember)
                seen = replace(seen, company=tuple(person for person in seen.company if person != name))
                resident.future = self.workers.submit(decide, self.actor, resident.person, resident.goal, seen,
                                                      list(resident.heard), list(resident.previous), choices, situation,
                                                      self.development)
                resident.review_at = self.world.clock + (88 if resident.person.caregiver else 125)
        self.world.support_position = self.carrier.position.copy() if self.carrier is not None else None
        return self.mix()

    def mix(self) -> np.ndarray:
        sample = np.zeros(TICK_SAMPLES, dtype=np.float32)
        tick = self.world.clock + 1
        locations = {name: position for name, position, _ in self.figures()}
        ear = self.carrier.position if self.carrier is not None else self.world.ember
        locations["Ember"] = ear
        for turn in tuple(self.turns):
            if tick < turn.begin:
                continue
            location = locations.get(turn.speaker, turn.position)
            if not turn.cursor:
                self.latest = {"speaker": turn.speaker, "words": turn.words, "tick": tick,
                               "audible": self.world.can_hear(location, ear)}
                self.event("speech", f"{turn.speaker}: {turn.words}", actor=turn.speaker, tick=tick)
            part = turn.sound[turn.cursor:turn.cursor + TICK_SAMPLES]
            if self.world.can_hear(location, ear):
                distance = np.linalg.norm(location - ear)
                sample[:len(part)] += part / (1 + 0.24 * distance)
            for resident in self.residents:
                name = resident.person.name
                if name != turn.speaker and self.world.can_hear(location, resident.position):
                    turn.coverage[name] = turn.coverage.get(name, 0) + len(part)
            turn.cursor += len(part)
            if turn.cursor >= len(turn.sound):
                for resident in self.residents:
                    if turn.words and turn.coverage.get(resident.person.name, 0) >= len(turn.sound) * 0.7:
                        resident.heard.append((turn.speaker, turn.words))
                        resident.review_at = min(resident.review_at, tick + 14)
                self.turns.remove(turn)
        return np.clip(sample, -1, 1)
