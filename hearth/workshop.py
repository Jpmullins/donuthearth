"""The workshop owns world state. Controllers receive only Observation values."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from random import Random


CALL = b"Over here."
ACROSS = b"Meet me across from here."
READY = b"I've got it now."


class Action(IntEnum):
    WAIT = 0
    LEFT = 1
    RIGHT = 2
    GRIP = 3
    RELEASE = 4
    SPEAK = 5
    CALL_FOR_SERVICE = 6


@dataclass(frozen=True)
class Speech:
    payload: bytes
    bearing: int


@dataclass(frozen=True)
class Observation:
    # Two rows of light samples looking across the bench, from Ember's left.
    surface: tuple[int, ...]
    across: tuple[int, ...]
    load: int
    sensation: int
    speech: Speech | None = None
    # Local mechanical sound patterns. Their meanings are absent from this view.
    sound: int = 0


@dataclass(frozen=True)
class Layout:
    starting_lane: int
    rendezvous_lane: int
    facing: int
    ember_carries: bool
    screened: bool
    grip_delay: int
    premature_report: bool
    cross_call: bool = False


@dataclass
class Job:
    layout: Layout
    start: int
    canister_lane: int
    partner_lane: int
    ember_holds: bool
    partner_holds: bool
    aligned_since: int | None = None
    partner_reported: bool = False


@dataclass(frozen=True)
class JobResult:
    outcome: str
    elapsed: int
    layout: Layout


def sign(value: int) -> int:
    return (value > 0) - (value < 0)


class Workshop:
    """One continuing body and partner, with successive jobs at a shared bench."""

    def __init__(self, seed: int, *, held_out: bool = False, opening: Layout | None = None):
        self.rng = Random(seed)
        self.held_out = held_out
        self.time = 0
        self.reserve = 100.0
        self.supply = 100.0
        self.response = 0.0
        self.service_at: int | None = None
        self.next_job_at: int | None = None
        self.last_result: JobResult | None = None
        self.sound = 0
        self.speech: Speech | None = None
        self._start_job(opening)

    def _layout(self) -> Layout:
        # Hold out ordinary starts at the bench ends and distinct grip delays.
        cross_call = self.rng.random() < 0.25
        starting_lane = 0 if cross_call else self.rng.choice((-2, 2) if self.held_out else (-1, 0, 1))
        lanes = [lane for lane in range(-2, 3) if lane != starting_lane]
        return Layout(
            starting_lane,
            self.rng.choice(lanes),
            self.rng.choice((-1, 1)),
            self.rng.random() < 0.5,
            self.rng.random() < 0.45,
            self.rng.choice((4, 5) if self.held_out else (1, 2, 3, 6, 8)),
            self.rng.random() < (0.7 if self.held_out else 0.35),
            cross_call,
        )

    def _start_job(self, opening: Layout | None = None) -> None:
        layout = opening if opening is not None else self._layout()
        self.lane = layout.starting_lane
        partner_lane = -layout.rendezvous_lane if layout.cross_call else layout.rendezvous_lane
        origin = self.lane if layout.ember_carries else partner_lane
        self.job = Job(layout, self.time, origin, partner_lane, layout.ember_carries, not layout.ember_carries)
        self.next_job_at = None
        self._speak(ACROSS if layout.cross_call else CALL)

    def _bearing(self) -> int:
        return sign((self.job.partner_lane - self.lane) * self.job.layout.facing)

    def _speak(self, payload: bytes) -> None:
        self.speech = Speech(payload, self._bearing())

    def _load(self) -> int:
        if not self.job.ember_holds:
            return 0
        return 2 if self.job.partner_holds else 4

    def observe(self) -> Observation:
        offsets = range(-2, 3)
        layout = self.job.layout
        lanes = [self.lane + offset * layout.facing for offset in offsets]
        active = self.next_job_at is None
        partner_visible = not layout.screened or self.lane == self.job.partner_lane
        casing_visible = self.job.ember_holds or partner_visible or self.job.canister_lane == self.lane
        return Observation(
            surface=tuple(
                210 if active and casing_visible and lane == self.job.canister_lane else 0
                for lane in lanes
            ),
            across=tuple(
                150 if active and partner_visible and lane == self.job.partner_lane else 0
                for lane in lanes
            ),
            load=self._load(),
            sensation=sum(self.response >= level for level in (0.20, 0.50, 0.80)),
            speech=self.speech,
            sound=self.sound,
        )

    def _finish(self, outcome: str, sound: int) -> None:
        self.last_result = JobResult(outcome, self.time - self.job.start, self.job.layout)
        self.sound = sound
        self.job.ember_holds = self.job.partner_holds = False
        self.next_job_at = self.time + 3

    def _body_step(self, action: Action) -> None:
        self.reserve = max(0.0, self.reserve - 0.45 - 0.1 * self._load())
        self.supply = min(100.0, self.supply + 0.75)
        if self.service_at == self.time:
            transferred = min(self.supply, 100.0 - self.reserve)
            self.reserve += transferred
            self.supply -= transferred
            self.service_at = None
            self.sound = 3
        if self.service_at is None and (action == Action.CALL_FOR_SERVICE or self.reserve <= 20):
            self.service_at = self.time + 5
        target = min(1.0, max(0.0, (75.0 - self.reserve) / 50.0))
        self.response += 0.25 * (target - self.response)

    def step(self, action: Action) -> Observation:
        self.time += 1
        self.last_result = None
        self.sound = 0
        self.speech = None
        self._body_step(action)
        if self.next_job_at is not None:
            if self.time == self.next_job_at:
                self._start_job()
            return self.observe()

        job = self.job
        layout = job.layout
        elapsed = self.time - job.start
        if action in (Action.LEFT, Action.RIGHT) and not (job.ember_holds and job.partner_holds):
            delta = -1 if action == Action.LEFT else 1
            self.lane = max(-2, min(2, self.lane + delta * layout.facing))
            if job.ember_holds:
                job.canister_lane = self.lane
        if job.partner_lane != layout.rendezvous_lane:
            # The open aisle on the partner's side permits a longer stride.
            remaining = layout.rendezvous_lane - job.partner_lane
            job.partner_lane += sign(remaining) * min(2, abs(remaining))
            if job.partner_holds:
                job.canister_lane = job.partner_lane
        at_transfer_site = job.partner_lane == layout.rendezvous_lane
        if action == Action.GRIP and at_transfer_site and self.lane == job.canister_lane and self.reserve > 0:
            job.ember_holds = True
        if action == Action.RELEASE and job.ember_holds:
            if layout.ember_carries:
                if job.partner_holds:
                    self._finish("handoff", 2)
                else:
                    self._finish("spill", 1)
                return self.observe()
            if not job.partner_holds:
                if self.lane == layout.rendezvous_lane:
                    self._finish("handoff", 2)
                else:
                    self._finish("spill", 1)
                return self.observe()
            job.ember_holds = False

        if action == Action.SPEAK and not layout.ember_carries and job.ember_holds and job.partner_holds:
            # The partner releases its end. Ember feels the load and can set it down.
            job.partner_holds = False
            return self.observe()

        if elapsed >= 20:
            self._finish("missed", 1)
            return self.observe()

        if self.lane != layout.rendezvous_lane or not at_transfer_site:
            job.aligned_since = None
            if not layout.cross_call and elapsed % 3 == 0:
                self._speak(CALL)
        elif layout.ember_carries and not job.partner_holds:
            if job.aligned_since is None:
                job.aligned_since = self.time
                if layout.premature_report:
                    self._speak(READY)
                    job.partner_reported = True
            if self.time - job.aligned_since >= layout.grip_delay and job.ember_holds:
                job.partner_holds = True
                if not job.partner_reported:
                    self._speak(READY)
                    job.partner_reported = True
        elif job.partner_holds and job.ember_holds and not job.partner_reported:
            self._speak(READY)
            job.partner_reported = True
        return self.observe()

    def snapshot(self) -> dict:
        return {
            "version": 3,
            "random_state": self.rng.getstate(),
            "held_out": self.held_out,
            "time": self.time,
            "reserve": self.reserve,
            "supply": self.supply,
            "response": self.response,
            "service_at": self.service_at,
            "next_job_at": self.next_job_at,
            "sound": self.sound,
            "speech": None if self.speech is None else [self.speech.payload.hex(), self.speech.bearing],
            "lane": self.lane,
            "job": asdict(self.job),
        }

    @classmethod
    def restore(cls, data: dict) -> Workshop:
        if data["version"] != 3:
            raise ValueError("Unsupported workshop snapshot version")
        world = cls(0, held_out=data["held_out"])
        rng_version, state, gaussian = data["random_state"]
        world.rng.setstate((rng_version, tuple(state), gaussian))
        for field in ("time", "reserve", "supply", "response", "service_at", "next_job_at", "sound", "lane"):
            setattr(world, field, data[field])
        if data["speech"] is None:
            world.speech = None
        else:
            payload, bearing = data["speech"]
            world.speech = Speech(bytes.fromhex(payload), bearing)
        job = data["job"]
        world.job = Job(**{**job, "layout": Layout(**job["layout"])})
        return world
